"""Attention models over QuPath feature groups. Used by train_attn.py.

Six groups, from the feature names (same split as config.py's nb_shape / nb_intensity / nb_texture):
    shape         Area, Circularity, Length, Max/Min diameter, Solidity, Aspect ratio            (7)
    intensity     DAB / Hematoxylin / OD Sum: Max, Mean, Median, Min                           (12)
    texture       Haralick F0-F12, ROI entropy, Std.dev.                                       (45)
    nb_shape      Smoothed 50/75 um shape + Nearby detection counts (+ Delaunay, if added)     (14)
    nb_intensity  Smoothed 50/75 um Max, Mean, Median, Min                                     (24)
    nb_texture    Smoothed 50/75 um Std.dev.                                                   (6)
Any other name without a stain in it falls into shape: pass feature columns only, never metadata.

Models
    pairwise  per-feature tokens (value * W_j + b_j, FT-Transformer tokenizer); each listed pair of groups
              cross-attends in both directions (own weights per direction); each group averages the outputs it
              received; mean of each group's tokens -> head
    hier      per-feature tokens; set 1: local pairs, set 2: neighbourhood pairs, set 3: each local pair output
              cross-attends its neighbourhood counterpart; mean of each set-3 output -> head (Abhineet's design).
              Note: local texture (45: Haralick, entropy, Std.dev.) is paired with nb_texture (6: Std.dev. only),
              so the texture correspondence is weak until smoothed Haralick features exist.
    group     one token per group: each group has its own Linear encoder (group size -> d); self-attention across
              the 6 group tokens (n_layers pre-norm blocks); the 6 tokens are concatenated -> head.
              Imposes no local/neighbourhood pairing.
    --within  (pairwise, hier) self-attention inside each group before any cross-attention

Options set by train_attn.py through READOUT (defaults reproduce the original models)
    head       orig: Dropout -> Linear | mlp: Linear 48 -> 24 -> 12 (GELU, dropout) -> n_out
    pool       mean | attn: gated attention pooling over each readout set's tokens
    skip_raw   also feed the raw (z-scored, centred) features to the head
    skip_norm  ln: LayerNorm on that raw path | none: raw values as they are
    n_stain    > 0: the stain one-hot is the last n_stain input columns; a learned d-dim stain vector is added
               to every token (BERT-style segment embedding, starts at zero)

Image tokens (emb_dim > 0, train_attn.py --input fusion; pairwise and hier only)
    the model input is [QuPath features, embedding]. The embedding becomes emb_dim // d tokens of size d.
    pairwise  adds pairs shape-img, intensity-img, texture-img; img joins the readout
    hier      adds set 4: each set-3 output cross-attends the image tokens; image tokens join the readout
"""
import torch
import torch.nn as nn

GROUPS = ["shape", "intensity", "texture", "nb_shape", "nb_intensity", "nb_texture"]
LOCAL_PAIRS = [("shape", "intensity"), ("shape", "texture"), ("intensity", "texture")]
NB_PAIRS = [("nb_" + a, "nb_" + b) for a, b in LOCAL_PAIRS]
STAINS = ("DAB", "Hematoxylin", "OD Sum")
READOUT = {"head": "orig", "pool": "mean", "skip_raw": False, "skip_norm": "ln", "n_stain": 0, "token_norm": "ln"}


class AttentionPooling(nn.Module):
    """weighted mean over tokens, weights from a small scorer (gated-attention MIL style)"""

    def __init__(self, d):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, x):                                   # (batch, tokens, d)
        w = torch.softmax(self.scorer(x), dim=1)
        return (x * w).sum(1)


def group_of(name):
    nb = "nb_" if name.startswith(("Smoothed:", "Delaunay:")) else ""   # Delaunay describes the neighbourhood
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
        return x + self.ff(self.n2(x))


class BiCross(nn.Module):
    """two-way cross-attention between token sets a and b, separate weights per direction"""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.a_from_b, self.b_from_a = CrossBlock(d, heads, drop), CrossBlock(d, heads, drop)

    def forward(self, a, b):
        return self.a_from_b(a, b), self.b_from_a(b, a)


class _Base(nn.Module):
    def __init__(self, cols, d, heads, drop, within, emb_dim=0, feature_tokens=True):
        super().__init__()
        if emb_dim and emb_dim % d:
            raise SystemExit(f"embedding dim {emb_dim} must be a multiple of d_token {d}")
        self.d, self.drop = d, drop
        self.n_img = emb_dim // d
        self.img = nn.Linear(emb_dim, emb_dim) if emb_dim else None      # embedding -> n_img tokens of size d
        self.img_pos = nn.Parameter(torch.zeros(self.n_img, d)) if emb_dim else None
        g = [group_of(c) for c in cols]
        self.counts = {k: g.count(k) for k in GROUPS}
        for k in GROUPS:
            self.register_buffer("ix_" + k, torch.tensor([i for i, x in enumerate(g) if x == k], dtype=torch.long),
                                 persistent=False)
        self.n_feat = len(cols)
        if feature_tokens:                                                # per-feature tokenizer (pairwise, hier)
            self.W = nn.Parameter(torch.randn(len(cols), d) / d ** 0.5)
            self.b = nn.Parameter(torch.zeros(len(cols), d))
            self.mask_tok = nn.Parameter(torch.zeros(d))  # used only in pretraining: a hidden feature = b_j + mask_tok
        self.n_stain = READOUT.get("n_stain", 0)                        # stain one-hot as the last input columns
        self.stain_emb = nn.Parameter(torch.zeros(self.n_stain, d)) if self.n_stain else None
        if self.n_stain:
            print(f"  stain embedding: {self.n_stain} stains x {d}")
        self.within = nn.ModuleDict({k: SelfBlock(d, heads, drop) for k in GROUPS if within and self.counts[k]})
        self.norm = nn.LayerNorm(d)

    # ------------------------------------------------------------------ input split
    def _split(self, x):
        """x = [features, embedding?, stain one-hot?] -> (features, embedding, stain or None)"""
        s = None
        if self.n_stain:
            s, x = x[:, -self.n_stain:], x[:, :-self.n_stain]
        return x[:, :self.n_feat], x[:, self.n_feat:], s

    def _add_stain(self, t, s):
        """add the learned stain vector to every token of t (batch, tokens, d)"""
        return t if s is None else t + (s @ self.stain_emb)[:, None, :]

    # ------------------------------------------------------------------ readout
    def _make_readout(self, n_read, n_out):
        r = dict(READOUT)
        d, drop = self.d, self.drop
        self.pools = nn.ModuleList(AttentionPooling(d) for _ in range(n_read)) if r["pool"] == "attn" else None
        if r["skip_raw"]:
            self.raw_norm = nn.LayerNorm(self.n_feat) if r.get("skip_norm", "ln") == "ln" else nn.Identity()
        else:
            self.raw_norm = None
        n_in = d * n_read + (self.n_feat if r["skip_raw"] else 0)
        if r["head"] == "mlp":
            self.head = nn.Sequential(nn.Linear(n_in, 48), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(48, 24), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(24, 12), nn.GELU(), nn.Linear(12, n_out))
        else:
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(n_in, n_out))
        print(f"  readout: {r}, head input {n_in}")

    def _readout(self, zs, f):
        """zs: normalised (batch, tokens, d) sets; f: raw QuPath features (batch, n_feat)"""
        v = [p(z) for p, z in zip(self.pools, zs)] if self.pools is not None else [z.mean(1) for z in zs]
        if self.raw_norm is not None:
            v.append(self.raw_norm(f))
        return self.head(torch.cat(v, -1))

    # ------------------------------------------------------------------ per-feature tokens
    def tokens(self, x, mask=None):
        f, e, s = self._split(x)
        t = f[:, :, None] * self.W + self.b                                 # (batch, n_features, d)
        if mask is not None:                                                # hidden features carry no value
            t = torch.where(mask[:, :, None], self.b + self.mask_tok, t)
        t = self._add_stain(t, s)
        out = {}
        for k in GROUPS:
            if self.counts[k]:
                z = t[:, getattr(self, "ix_" + k)]
                out[k] = self.within[k](z) if k in self.within else z
        if self.n_img:
            out["img"] = self.img(e).view(len(e), self.n_img, -1) + self.img_pos
        return out

    def encode(self, x, mask=None):
        """one output state per input feature, (batch, n_features, d); used by pretraining (pairwise, hier)"""
        out = torch.zeros(len(x), self.n_feat, self.d, device=x.device, dtype=x.dtype)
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
        self._make_readout(len(self.used), n_out)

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
        return self._readout([self.norm(g[k]) for k in self.used], self._split(x)[0])


class Hier(_Base):
    def __init__(self, cols, n_out, d=16, heads=2, drop=0.1, within=False, emb_dim=0):
        super().__init__(cols, d, heads, drop, within, emb_dim)
        if not all(self.counts.values()):
            raise SystemExit(f"hier needs all six groups, got {self.counts}")
        self.set1 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS)
        self.set2 = nn.ModuleList(BiCross(d, heads, drop) for _ in NB_PAIRS)
        self.set3 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS)
        self.set4 = nn.ModuleList(BiCross(d, heads, drop) for _ in LOCAL_PAIRS) if self.n_img else None
        self._make_readout(len(LOCAL_PAIRS) + bool(self.n_img), n_out)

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
        z = [self.norm(z) for z in self._nodes(x)]
        if self.n_img:
            z.append(self.norm(self._img))
        return self._readout(z, self._split(x)[0])


class Group(_Base):
    """one token per feature group: own Linear encoder per group (group size -> d), self-attention across the
    group tokens, the tokens concatenated -> head (use --head mlp for 6*d -> 48 -> 24 -> 12 -> n_out)"""

    def __init__(self, cols, n_out, d=16, heads=2, drop=0.1, n_layers=1, emb_dim=0):
        if emb_dim:
            raise SystemExit("group model: image embeddings are not supported")
        super().__init__(cols, d, heads, drop, False, 0, feature_tokens=False)
        self.used = [k for k in GROUPS if self.counts[k]]
        self.enc = nn.ModuleDict({k: nn.Linear(self.counts[k], d) for k in self.used})
        self.blocks = nn.ModuleList(SelfBlock(d, heads, drop) for _ in range(n_layers))
        self._make_readout(len(self.used), n_out)

    def describe(self):
        return ("group | " + ", ".join(f"{k} {self.counts[k]}->{self.d}" for k in self.used)
                + f" | {len(self.blocks)} self-attention layer(s)")

    def group_tokens(self, x):
        """(batch, n_groups, d) after the encoders, stain vector and self-attention"""
        f, _, s = self._split(x)
        z = torch.stack([self.enc[k](f[:, getattr(self, "ix_" + k)]) for k in self.used], 1)
        z = self._add_stain(z, s)
        for blk in self.blocks:
            z = blk(z)
        return self.norm(z) if READOUT.get("token_norm", "ln") == "ln" else z

    def _forward(self, x):
        z = self.group_tokens(x)
        return self._readout([z[:, i:i + 1] for i in range(z.shape[1])], self._split(x)[0])
