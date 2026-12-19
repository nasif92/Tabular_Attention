"""Cross-attention models over QuPath feature groups. Used by train_attn.py.

Tokens are made on the fly inside the model: each of the 108 QuPath values becomes a d-dim token
(value * W_j + b_j, FT-Transformer tokenizer). Nothing is extracted or saved beforehand.

Six groups, from the feature names (same split as config.py's nb_shape / nb_intensity / nb_texture):
    shape         Area, Circularity, Length, Max/Min diameter, Solidity, Aspect ratio
    intensity     DAB / Hematoxylin / OD Sum: Max, Mean, Median, Min
    texture       Haralick F0-F12, ROI entropy, Std.dev.
    nb_shape      Smoothed 50/75 um shape + Nearby detection counts
    nb_intensity  Smoothed 50/75 um Max, Mean, Median, Min
    nb_texture    Smoothed 50/75 um Std.dev.

Models
    pairwise  each listed pair of groups cross-attends in both directions (own weights per direction);
              each group then averages the outputs it received; mean of each group's tokens -> head
    hier      set 1: local pairs, set 2: neighbourhood pairs, set 3: each local pair output cross-attends its
              neighbourhood counterpart; mean of each set-3 output -> head (Abhineet's design)
    --within  self-attention inside each group before any cross-attention (Experiment 2)

Image tokens (emb_dim > 0, train_attn.py --input fusion)
    the model input is [QuPath features, embedding]. The embedding (e.g. 128-d Nuc2Vec) becomes
    emb_dim // d tokens of size d (one linear map, then reshape; 128 -> 8 tokens of 16, nothing compressed).
    pairwise  adds pairs shape-img, intensity-img, texture-img (two-way cross-attention); img joins the readout
    hier      adds set 4: each set-3 output cross-attends the image tokens; image tokens join the readout
"""
import torch
import torch.nn as nn

GROUPS = ["shape", "intensity", "texture", "nb_shape", "nb_intensity", "nb_texture"]
LOCAL_PAIRS = [("shape", "intensity"), ("shape", "texture"), ("intensity", "texture")]
NB_PAIRS = [("nb_" + a, "nb_" + b) for a, b in LOCAL_PAIRS]
STAINS = ("DAB", "Hematoxylin", "OD Sum")


def group_of(name):
    nb = "nb_" if name.startswith("Smoothed:") else ""
    if not any(s in name for s in STAINS):
        return nb + "shape"
    if name.endswith((": Max", ": Mean", ": Median", ": Min")):
        return nb + "intensity"
    return nb + "texture"


def parse_pairs(spec):
    if spec == "local":
        return LOCAL_PAIRS
    if spec == "local+nb":
        return LOCAL_PAIRS + NB_PAIRS
    out = [tuple(p.strip().split("-")) for p in spec.split(",")]
    for a, b in out:
        if a not in GROUPS or b not in GROUPS:
            raise SystemExit(f"--pairs: unknown group in {a}-{b}; groups are {GROUPS}")
    return out


class SelfBlock(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class CrossBlock(nn.Module):
    """queries from tgt, keys/values from src; residual on tgt, then feed-forward"""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, tgt, src):
        kv = self.nkv(src)
        x = tgt + self.attn(self.nq(tgt), kv, kv, need_weights=False)[0]
        print(f"CrossBlock forward: tgt shape {tgt.shape}, src shape {src.shape}, x shape {x.shape}")
        return x + self.ff(self.n2(x))


class BiCross(nn.Module):
    """two-way cross-attention between token sets a and b, separate weights per direction"""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.a_from_b, self.b_from_a = CrossBlock(d, heads, drop), CrossBlock(d, heads, drop)

    def forward(self, a, b):
        return self.a_from_b(a, b), self.b_from_a(b, a)


class _Base(nn.Module):
    def __init__(self, cols, d, heads, drop, within, emb_dim=0):
        super().__init__()
        if emb_dim and emb_dim % d:
            raise SystemExit(f"embedding dim {emb_dim} must be a multiple of d_token {d}")
        self.n_img = emb_dim // d
        self.img = nn.Linear(emb_dim, emb_dim) if emb_dim else None      # embedding -> n_img tokens of size d
        self.img_pos = nn.Parameter(torch.zeros(self.n_img, d)) if emb_dim else None
        g = [group_of(c) for c in cols]
        self.counts = {k: g.count(k) for k in GROUPS}
        for k in GROUPS:
            self.register_buffer("ix_" + k, torch.tensor([i for i, x in enumerate(g) if x == k], dtype=torch.long),
                                 persistent=False)
        self.W = nn.Parameter(torch.randn(len(cols), d) / d ** 0.5)       # tokenizer, applied on the fly
        self.b = nn.Parameter(torch.zeros(len(cols), d))
        self.mask_tok = nn.Parameter(torch.zeros(d))     # used only in pretraining: a hidden feature = b_j + mask_tok
        self.n_feat = len(cols)
        self.within = nn.ModuleDict({k: SelfBlock(d, heads, drop) for k in GROUPS if within and self.counts[k]})
        self.norm = nn.LayerNorm(d)

    def tokens(self, x, mask=None):
        e = x[:, self.n_feat:]
        x = x[:, :self.n_feat]
        t = x[:, :, None] * self.W + self.b                                 # (batch, n_features, d)
        if mask is not None:                                                # hidden features carry no value
            t = torch.where(mask[:, :, None], self.b + self.mask_tok, t)
        out = {}
        for k in GROUPS:
            if self.counts[k]:
                z = t[:, getattr(self, "ix_" + k)]
                out[k] = self.within[k](z) if k in self.within else z
        if self.n_img:
            out["img"] = self.img(e).view(len(e), self.n_img, -1) + self.img_pos
        return out

    def encode(self, x, mask=None):
        """one output state per input feature, (batch, n_features, d); used by pretraining"""
        out = torch.zeros(len(x), self.n_feat, self.W.shape[1], device=x.device, dtype=x.dtype)
        cnt = torch.zeros(self.n_feat, device=x.device, dtype=x.dtype)
        for ix, z in self._states(x, mask):
            out.index_add_(1, ix, z)
            cnt.index_add_(0, ix, torch.ones_like(ix, dtype=x.dtype))
        return out / cnt.clamp(min=1)[None, :, None]

    def forward(self, x, chunk=4096):
        if self.training or len(x) <= chunk:
            return self._forward(x)
        return torch.cat([self._forward(x[i:i + chunk]) for i in range(0, len(x), chunk)])


class Pairwise(_Base):
    def __init__(self, cols, n_out, pairs="local", d=32, heads=2, drop=0.1, within=False, emb_dim=0):
        super().__init__(cols, d, heads, drop, within, emb_dim)
        self.pairs = [p for p in parse_pairs(pairs) if self.counts[p[0]] and self.counts[p[1]]]
        if self.n_img:
            self.pairs += [(k, "img") for k in ("shape", "intensity", "texture") if self.counts[k]]
        self.cross = nn.ModuleList(BiCross(d, heads, drop) for _ in self.pairs)
        self.used = [k for k in GROUPS if self.counts[k]] + (["img"] if self.n_img else [])
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d * len(self.used), n_out))

    def describe(self):
        return (f"pairwise within={bool(self.within)} | groups " + ", ".join(f"{k} {n}" for k, n in self.counts.items())
                + " | pairs " + ", ".join(f"{a}-{b}" for a, b in self.pairs))

    def _groups(self, x, mask=None):
        h = self.tokens(x, mask)
        got = {k: [] for k in h}
        for (a, b), m in zip(self.pairs, self.cross):
            ya, yb = m(h[a], h[b])
            got[a].append(ya)
            got[b].append(yb)
        return {k: torch.stack(got[k]).mean(0) if got[k] else h[k] for k in self.used}

    def _states(self, x, mask=None):
        g = self._groups(x, mask)
        return [(getattr(self, "ix_" + k), g[k]) for k in self.used if k != "img"]

    def _forward(self, x):
        g = self._groups(x)
        return self.head(torch.cat([self.norm(g[k]).mean(1) for k in self.used], -1))


class Hier(_Base):
    def __init__(self, cols, n_out, d=16, heads=2, drop=0.1, within=False, emb_dim=0):
        super().__init__(cols, d, heads, drop, within, emb_dim)
        if not all(self.counts.values()):
            raise SystemExit(f"hier needs all six groups, got {self.counts}")
        self.set1 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS)
        self.set2 = nn.ModuleList(BiCross(d, heads, drop) for _ in NB_PAIRS)
        self.set3 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS)
        self.set4 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS) if self.n_img else None
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d * (len(LOCAL_PAIRS) + bool(self.n_img)), n_out))

    def describe(self):
        return (f"hier within={bool(self.within)} | groups " + ", ".join(f"{k} {n}" for k, n in self.counts.items())
                + " | set1 " + ", ".join(f"{a}-{b}" for a, b in LOCAL_PAIRS)
                + " | set2 " + ", ".join(f"{a}-{b}" for a, b in NB_PAIRS)
                + " | set3 each local pair - its nb pair"
                + (f" | set4 each set-3 output - {self.n_img} image tokens" if self.n_img else ""))

    def _nodes(self, x, mask=None):
        h = self.tokens(x, mask)
        out = []
        for k, ((a, b), (na, nb)) in enumerate(zip(LOCAL_PAIRS, NB_PAIRS)):
            loc = torch.cat(self.set1[k](h[a], h[b]), 1)        # e.g. shape+intensity tokens, after set 1
            nbr = torch.cat(self.set2[k](h[na], h[nb]), 1)      # the same pair, neighbourhood
            out.append(torch.cat(self.set3[k](loc, nbr), 1))    # set 3; token order a, b, na, nb
        if self.n_img:                                          # set 4: each node <-> image tokens
            img = []
            for k in range(len(out)):
                out[k], yi = self.set4[k](out[k], h["img"])
                img.append(yi)
            self._img = torch.stack(img).mean(0)
        return out

    def _states(self, x, mask=None):
        ix = lambda g: getattr(self, "ix_" + g)
        return [(torch.cat([ix(a), ix(b), ix(na), ix(nb)]), z)
                for ((a, b), (na, nb)), z in zip(zip(LOCAL_PAIRS, NB_PAIRS), self._nodes(x, mask))]

    def _forward(self, x):
        z = [self.norm(z).mean(1) for z in self._nodes(x)]
        if self.n_img:
            z.append(self.norm(self._img).mean(1))
        return self.head(torch.cat(z, -1))