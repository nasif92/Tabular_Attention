"""Train the MLP or the attention models (attn_models.py) on QuPath features.

Run from LEMON/:
    python3 attention_layers/train_attn.py --model mlp --subtypes Ki67 --seed 42
    python3 attention_layers/train_attn.py --model mlp --subtypes Ki67 ER PR --stain_input --seed 42   # one pooled model
    python3 attention_layers/train_attn.py --model pairwise --d_token 16 --seed 42                  # Experiment 1 (--within: 2)
    python3 attention_layers/train_attn.py --model hier --d_token 16 --seed 42
    python3 attention_layers/train_attn.py --model group --head mlp --d_token 16 --seed 42           # one token per group

Nuclei come from the ghost-filtered QuPath projects (qp_loader.py, cached): training from qp_loader.TRAIN_ROOT, the
annotated reference nuclei from qp_loader.REF_ROOT (--all_detections: also every reference detection, labelled
by the other classifier). --source geojson uses the old geojson exports instead (and then
also scores the all-detections set). Preprocessing as train.py: median fill, global z-score clipped at +-20,
optional whole-slide centring (--centre all: each slide's mean over a sample of its non-ghost detections, from the
same projects; cached).
--emb / --input: Nuc2Vec or LEMON embeddings for the same nuclei (make_qp_manifest.py, then embed them).

Attention-model options (passed to attn_models.READOUT; defaults reproduce the original models)
    --head orig|mlp, --pool mean|attn, --skip_raw (+ --skip_norm ln|none), --stain_emb (pooled stains),
    --n_layers (group model only)
Training options
    --border_weight a / --border_sigma s   sampling weight 1 + a*exp(-d/s), d = distance to another class (um)
    --cv_folds k --fold f                  hold out training slides (by patient); their accuracy is logged
    --best_epoch                           with --cv_folds: keep the epoch with the best holdout slide-mean accuracy
Saving and evaluating
    --out model.pt          save the trained model (weights, args, columns, normalisation)
    --load model.pt         skip training: load a model saved with --out and evaluate it (same flags as its run)
    --save_probs p.npz      per-nucleus tumour probabilities on the test sets, for ensemble.py
"""
import argparse
import copy
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # LEMON/
sys.path.insert(0, HERE)
import lemon_data as D          # noqa: E402
import lemon_paths as P         # noqa: E402
import patient_split as PS      # noqa: E402
import attn_models as AM        # noqa: E402
from train import MLP, report   # noqa: E402

# flags that change the model or its inputs: a --load checkpoint must have been trained with the same values
MODEL_ARGS = {"model": None, "subtypes": None, "d_token": 32, "n_heads": 2, "pairs": "local", "within": False,
              "hidden": [96, 48, 24, 12, 6], "stain_input": False, "stain_mode": "first", "stain_norm": False,
              "stain_emb": False, "feature_set": "all_derived", "extra_features": [], "centre": "none",
              "input": "qupath", "emb": [], "head": "orig", "pool": "mean", "skip_raw": False, "skip_norm": "ln",
              "n_layers": 1, "token_norm": "ln", "mlp_norm": "bn", "classes": ["Tumor", "Non Tumor"]}


class StainMLP(nn.Module):
    """MLP whose input ends in the one-hot stain (k columns).
    every: the one-hot is fed into every hidden layer, not only the first; heads: one output layer per stain."""

    def __init__(self, n_in, n_out, hidden, dropout, k, mode):
        super().__init__()
        self.k, self.mode = k, mode
        dims, self.blocks, prev = [], nn.ModuleList(), n_in
        for i, h in enumerate(hidden):
            extra = k if (mode == "every" and i > 0) else 0
            self.blocks.append(nn.ModuleDict({"lin": nn.Linear(prev + extra, h), "bn": nn.BatchNorm1d(h)}))
            prev = h
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(prev, n_out * (k if mode == "heads" else 1))
        self.n_out = n_out

    def forward(self, x):
        s = x[:, -self.k:]
        z = x
        for i, b in enumerate(self.blocks):
            if self.mode == "every" and i > 0:
                z = torch.cat([z, s], 1)
            z = self.drop(torch.relu(b["bn"](b["lin"](z))))
        o = self.out(z)
        if self.mode == "heads":                     # pick each nucleus's own stain head
            o = (o.view(len(x), self.k, self.n_out) * s.unsqueeze(2)).sum(1)
        return o


class LNMLP(nn.Module):
    """train.MLP with LayerNorm in place of BatchNorm: each nucleus is normalised on its own (no batch statistics)"""

    def __init__(self, n_in, n_out, hidden, dropout):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def border_weights(tr, y, sigma, alpha, um_per_px=0.25):
    """w = 1 + alpha * exp(-d / sigma); d = distance (um) to the nearest training nucleus of another class, same slide"""
    from scipy.spatial import cKDTree
    xy = tr[["cx_wsi", "cy_wsi"]].to_numpy(float) * um_per_px
    slides = tr["wsi_name"].to_numpy()
    d = np.full(len(tr), np.inf)
    for s in np.unique(slides):
        ix = np.flatnonzero(slides == s)
        for c in np.unique(y[ix]):
            own, other = ix[y[ix] == c], ix[y[ix] != c]
            if len(other):
                d[own] = cKDTree(xy[other]).query(xy[own])[0]
    w = 1 + alpha * np.exp(-d / sigma)
    near = d < 20
    print(f"  border weights: alpha {alpha}, sigma {sigma} um | {near.sum():,} of {len(d):,} nuclei within 20 um "
          f"({100 * near.mean():.2f}%), mean weight there {w[near].mean() if near.any() else 0:.1f}")
    return w


def load_nuclei(a, classes):
    """training, annotated reference and (geojson only) all-detections nuclei"""
    if a.source == "qupath":
        import qp_loader as QL
        tr = D.label_and_filter(QL.load("train", a.subtypes, a.cache_dir, a.qp_root), classes, "train")
        te = D.label_and_filter(QL.load("reference", a.subtypes, a.cache_dir, a.ref_root), classes, "reference")
        tl = (D.label_and_filter(QL.load("alldet", a.subtypes, a.cache_dir, a.ref_root), classes, "all detections")
              if a.all_detections else te.iloc[0:0].copy())
    else:
        tr = D.label_and_filter(D.load_training(a.subtypes, a.cache_dir), classes, "train")
        te = D.label_and_filter(D.load_reference(a.subtypes, a.cache_dir), classes, "reference")
        lb = D.load_reference_labelled(a.subtypes, a.cache_dir)
        tl = D.label_and_filter(lb, classes, "labelled test") if lb is not None else te.iloc[0:0].copy()
    if set(tr["wsi_name"]) & (set(te["wsi_name"]) | set(tl["wsi_name"])):
        raise SystemExit("reference slides also in training")
    return tr, te, tl


def features(a, sets):
    """QuPath features -> z-scored (training statistics), optionally centred per slide, plus optional stain one-hot"""
    tr = sets["tr"]
    wanted = list(D.FEATURE_SETS[a.feature_set])
    for pre in a.extra_features:                     # e.g. every 'Delaunay: ...' measurement QuPath added
        add = sorted(c for c in tr.columns if c.startswith(pre) and c not in wanted)
        if not add:
            raise SystemExit(f"--extra_features {pre!r}: no such columns in the training nuclei")
        print(f"  + {len(add)} '{pre}' features: {', '.join(add)}")
        wanted += add
    cols = [c for c in wanted if c in tr.columns and pd.api.types.is_numeric_dtype(tr[c]) and tr[c].notna().any()]
    for k, d in sets.items():
        gone = [c for c in cols if c not in d.columns] if len(d) else []
        if gone:
            raise SystemExit(f"{k}: nuclei lack {len(gone)} feature(s), e.g. {gone[:3]}")
    med = tr[cols].median()
    X = {k: d.reindex(columns=cols).astype(np.float64).fillna(med).to_numpy() for k, d in sets.items()}
    # z-score statistics: one set over all training nuclei, or (--stain_norm) one set per stain
    groups = sorted(set(tr["subtype"])) if a.stain_norm else [None]
    stats = {}
    for g in groups:
        x = X["tr"] if g is None else X["tr"][tr["subtype"].to_numpy() == g]
        m_, s_ = x.mean(0), x.std(0); s_[s_ == 0] = 1
        stats[g] = (m_, s_)
    MS = lambda st: stats[st if a.stain_norm else None]          # noqa: E731
    ws = None
    if a.centre == "all":                            # each slide's whole-slide mean, in z-scored units
        if a.source == "qupath":                     # non-ghost detections sampled from the projects
            import qp_loader as QL
            st_ = {**QL.slide_stats("train", a.subtypes, a.cache_dir, a.qp_root),
                   **QL.slide_stats("reference", a.subtypes, a.cache_dir, a.ref_root)}
            raw = {}
            for d in sets.values():
                for uid, nm in d.groupby("slide_uid")["wsi_name"].first().items():
                    if nm not in st_:
                        raise SystemExit(f"no slide means for {nm}")
                    c, m, _, _ = st_[nm]
                    ix = {x: i for i, x in enumerate(c)}
                    raw[uid] = np.array([m[ix[x]] if x in ix else np.nan for x in cols])
        else:                                        # geojson detection exports (slide_stats.py)
            import slide_stats as SS
            raw = {u: m for u, (m, s, _) in SS.whole_slide_stats(list(sets.values()), cols, a.subtypes, a.cache_dir).items()}
        uid_st = {u: g for d in sets.values() for u, g in d.groupby("slide_uid")["subtype"].first().items()}
        ws = {}
        for u, m in raw.items():
            mu, sd = MS(uid_st[u])
            ws[u] = np.where(np.isfinite(m), (m - mu) / sd, (med.to_numpy() - mu) / sd)
    Z = {}
    for k, d in sets.items():
        z = np.empty_like(X[k])
        for st, ix in (d.groupby("subtype").indices.items() if len(d) else []):
            mu, sd = MS(st)
            z[ix] = (X[k][ix] - mu) / sd
        z = np.clip(z, -20, 20)
        if ws is not None:
            for uid, ix in d.groupby("slide_uid").indices.items():
                z[ix] -= ws[uid]
        z = np.clip(z, -20, 20).astype(np.float32)
        if a.stain_input:
            oh = np.zeros((len(d), len(a.subtypes)), np.float32)        # works for empty sets too
            for j, st in enumerate(a.subtypes):
                oh[:, j] = d["subtype"].to_numpy() == st
            z = np.concatenate([z, oh], 1)
        Z[k] = z
    if a.stain_input:
        cols = cols + [f"stain={st}" for st in a.subtypes]
    print(f"  {len(cols)} model inputs ({a.feature_set}{', stain one-hot' if a.stain_input else ''}"
          f"{', z-score per stain' if a.stain_norm else ''}), centre={a.centre}")
    a._norm = {"cols": cols, "median": med.to_numpy(), "train_mean_sd": {str(k): v for k, v in stats.items()}}
    return Z, cols


def add_stain_columns(a, sets, Z):
    """--stain_emb: the stain one-hot as the last input columns (the attention model splits it off itself)"""
    S = list(a.subtypes)
    out = {}
    for k in Z:
        if len(sets[k]):
            idx = sets[k]["subtype"].map(S.index).to_numpy().astype(int)
            out[k] = np.concatenate([Z[k], np.eye(len(S), dtype=Z[k].dtype)[idx]], 1)
        else:
            out[k] = np.zeros((0, Z[k].shape[1] + len(S)), Z[k].dtype)
    return out


def embeddings(a, sets):
    """--emb: look each nucleus up in the embedding file(s) (joined side by side), drop nuclei with none,
    z-score on the training nuclei. Returns {set: array}; sets are filtered in place."""
    idxs = [D.EmbeddingIndex(f) for f in a.emb]
    for k, d in list(sets.items()):
        if not len(d):
            continue
        keys = D.nucleus_keys(d)
        have = np.all([ix.keys.get_indexer(keys) >= 0 for ix in idxs], 0)
        if not have.all():
            print(f"  {k}: dropping {(~have).sum():,} of {len(have):,} nuclei with no embedding")
            sets[k] = d[have].reset_index(drop=True)
    E = {k: (np.concatenate([ix.lookup(d, k).astype(np.float64) for ix in idxs], 1) if len(d)
             else np.zeros((0, sum(ix.dim for ix in idxs)))) for k, d in sets.items()}
    m, s = E["tr"].mean(0), E["tr"].std(0); s[s == 0] = 1
    return {k: np.clip((v - m) / s, -20, 20).astype(np.float32) for k, v in E.items()}


def save_probs(path, sets, Z, predict, classes):
    """per-nucleus tumour probability on the annotated (te) and all-detections (tl) sets, for ensemble.py"""
    if "Tumor" not in classes:
        raise SystemExit(f"--save_probs needs a 'Tumor' class, got {classes}")
    ti, parts = classes.index("Tumor"), []
    for k in ("te", "tl"):
        d = sets[k]
        if not len(d):
            continue
        p = torch.softmax(predict(Z[k]).float(), 1)[:, ti].numpy()
        parts.append(pd.DataFrame({"set": k, "subtype": d["subtype"].astype(str).to_numpy(),
                                   "wsi_name": d["wsi_name"].astype(str).to_numpy(),
                                   "det_index": d["det_index"].to_numpy(),
                                   "label": d["_label"].astype(str).to_numpy(),
                                   "y": (d["_label"] == "Tumor").to_numpy(), "p": p}))
    df = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **{c: (df[c].to_numpy() if pd.api.types.is_numeric_dtype(df[c])
                                     or pd.api.types.is_bool_dtype(df[c]) else df[c].to_numpy(dtype=str))
                                 for c in df.columns})
    print(f"  saved probabilities -> {path} ({len(df):,} nuclei)")


def holdout_acc(sets, Z, predict, c2i):
    """slide-mean accuracy on the holdout training slides (--cv_folds)"""
    d = sets["va"]
    ok = predict(Z["va"]).argmax(1).numpy() == d["_label"].map(c2i).to_numpy()
    return float(pd.Series(ok).groupby(d["slide_uid"].to_numpy()).mean().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mlp", "pairwise", "hier", "group"], required=True)
    ap.add_argument("--pairs", default="local", help="pairwise: local | local+nb | e.g. shape-intensity,shape-texture")
    ap.add_argument("--within", action="store_true", help="self-attention inside each group first (Experiment 2)")
    ap.add_argument("--d_token", type=int, default=32)
    ap.add_argument("--n_heads", type=int, default=2)
    ap.add_argument("--n_layers", type=int, default=1, help="group model: self-attention layers over the group tokens")
    ap.add_argument("--hidden", nargs="+", type=int, default=[96, 48, 24, 12, 6], help="mlp only")
    ap.add_argument("--mlp_norm", choices=["bn", "ln"], default="bn", help="mlp: BatchNorm (train.MLP) or LayerNorm")
    ap.add_argument("--subtypes", nargs="+", default=["Ki67"])
    ap.add_argument("--stain_input", action="store_true", help="one-hot stain input (pooled model over several stains); mlp only")
    ap.add_argument("--stain_mode", choices=["first", "every", "heads"], default="first",
                    help="with --stain_input: stain into the first layer only (default), into every hidden layer, "
                         "or a separate output layer per stain")
    ap.add_argument("--stain_emb", action="store_true", help="attention models: learned stain vector added to every token")
    ap.add_argument("--stain_norm", action="store_true", help="z-score each stain with its own training statistics")
    ap.add_argument("--stain_balance", action="store_true", help="sample the stains equally often in training")
    ap.add_argument("--emb", nargs="+", default=[], help="embedding .npz file(s) (nuc2vec/embed.py, extract_lemon.py)")
    ap.add_argument("--input", choices=["qupath", "emb", "fusion"], default="qupath",
                    help="with --emb: embeddings alone (mlp only) or with the QuPath features (fusion; image tokens "
                         "for pairwise/hier)")
    ap.add_argument("--source", choices=["qupath", "geojson"], default="qupath")
    ap.add_argument("--qp_root", nargs="+", default=None, help="training project folder(s); default qp_loader.TRAIN_ROOT")
    ap.add_argument("--ref_root", nargs="+", default=None, help="reference project folder(s); default qp_loader.REF_ROOT")
    ap.add_argument("--all_detections", action="store_true",
                    help="also score every detection of the reference projects (the other classifier's labels); "
                         "slow the first time per stain, then cached")
    ap.add_argument("--classes", nargs="+", default=["Tumor", "Non Tumor"])
    ap.add_argument("--feature_set", default="all_derived", choices=sorted(D.FEATURE_SETS))
    ap.add_argument("--extra_features", nargs="+", default=[],
                    help="add every measurement whose name starts with these prefixes, e.g. 'Delaunay'")
    ap.add_argument("--centre", choices=["none", "all"], default="none")
    ap.add_argument("--head", choices=["orig", "mlp"], default="orig", help="attention models: classification head")
    ap.add_argument("--pool", choices=["mean", "attn"], default="mean", help="attention models: token pooling")
    ap.add_argument("--skip_raw", action="store_true", help="attention models: also feed the raw features to the head")
    ap.add_argument("--skip_norm", choices=["ln", "none"], default="ln", help="normalisation on the --skip_raw path")
    ap.add_argument("--token_norm", choices=["ln", "none"], default="ln", help="group model: LayerNorm on the group tokens")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--reweight_power", type=float, default=0.5)
    ap.add_argument("--border_weight", type=float, default=0.0, help="alpha: extra sampling weight near another class")
    ap.add_argument("--border_sigma", type=float, default=20.0, help="decay distance (um) of the border weight")
    ap.add_argument("--cv_folds", type=int, default=0, help="hold out 1/k of the training slides (by patient)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--best_epoch", action="store_true", help="with --cv_folds: restore the best holdout epoch")
    ap.add_argument("--eval_every", type=int, default=10, help="holdout evaluation interval (epochs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="")
    ap.add_argument("--cache_dir", default=P.CACHE_DIR)
    ap.add_argument("--out", default=None, help="save the trained model (.pt)")
    ap.add_argument("--load", default=None, help="evaluate a model saved with --out instead of training")
    ap.add_argument("--save_probs", default=None, help="save per-nucleus tumour probabilities (.npz) for ensemble.py")
    a = ap.parse_args()
    attn = a.model in ("pairwise", "hier", "group")
    if a.stain_emb and (not attn or a.emb):
        raise SystemExit("--stain_emb is for attention models on QuPath features (the mlp uses --stain_input)")
    if a.stain_input and a.model != "mlp":
        raise SystemExit("--stain_input needs --model mlp (attention models: --stain_emb)")
    if a.stain_mode != "first" and not a.stain_input:
        raise SystemExit("--stain_mode needs --stain_input")
    if (a.input != "qupath") != bool(a.emb):
        raise SystemExit("--input emb/fusion and --emb go together")
    if a.input == "emb" and a.model != "mlp":
        raise SystemExit("--input emb needs --model mlp")
    if a.model == "group" and a.emb:
        raise SystemExit("--model group does not take embeddings")
    if a.mlp_norm != "bn" and (a.model != "mlp" or a.stain_mode != "first"):
        raise SystemExit("--mlp_norm ln is for --model mlp with the default --stain_mode first")
    if a.best_epoch and not a.cv_folds:
        raise SystemExit("--best_epoch needs --cv_folds (a holdout to choose the epoch on)")
    if not attn and (a.head != "orig" or a.pool != "mean" or a.skip_raw):
        raise SystemExit("--head / --pool / --skip_raw are for the attention models")

    ckpt = None
    if a.load:                                       # the checkpoint must match this run's model flags
        ckpt = torch.load(a.load, map_location="cpu", weights_only=False)
        saved = ckpt.get("args", {})
        bad = [f"{k}: saved {saved.get(k, dflt)!r} vs now {getattr(a, k)!r}" for k, dflt in MODEL_ARGS.items()
               if saved.get(k, dflt) != getattr(a, k)]
        if bad:
            raise SystemExit("--load: flags differ from the saved run:\n  " + "\n  ".join(bad))

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    classes = list(a.classes); c2i = {c: i for i, c in enumerate(classes)}
    print(f"model={a.model} subtypes={a.subtypes} source={a.source} centre={a.centre} seed={a.seed} device={dev}"
          + (f" | loading {a.load}" if a.load else ""))

    # ---------------------------------------------------------------- nuclei and features
    tr, te, tl = load_nuclei(a, classes)
    hold = PS.holdout_mask(tr, a.cv_folds, a.fold) if a.cv_folds else np.zeros(len(tr), bool)
    va, tr = tr[hold].reset_index(drop=True), tr[~hold].reset_index(drop=True)
    print(f"training {len(tr)} nuclei / {tr['slide_uid'].nunique()} slides | holdout {len(va)} | reference {len(te)}"
          f" | all-detections {len(tl)}")
    sets = {"tr": tr, "va": va, "te": te, "tl": tl}
    E = embeddings(a, sets) if a.emb else None
    tr = sets["tr"]
    Z, cols = features(a, sets)
    AM.READOUT.update(head=a.head, pool=a.pool, skip_raw=a.skip_raw, skip_norm=a.skip_norm, n_stain=0, token_norm=a.token_norm)
    if a.stain_emb:
        Z = add_stain_columns(a, sets, Z)
        AM.READOUT["n_stain"] = len(a.subtypes)
    emb_dim = 0
    if E is not None:
        emb_dim = E["tr"].shape[1]
        ns = len(a.subtypes) if a.stain_input else 0            # keep the stain one-hot as the last columns
        feat = {k: (Z[k][:, :Z[k].shape[1] - ns] if a.input == "fusion" else Z[k][:, :0]) for k in Z}
        Z = {k: np.concatenate([feat[k], E[k], Z[k][:, Z[k].shape[1] - ns:]], 1) for k in Z}
        if a.model == "mlp":
            base = cols[:len(cols) - ns] if a.input == "fusion" else []
            cols = base + [f"emb{i}" for i in range(emb_dim)] + cols[len(cols) - ns:]
        print(f"  {a.input}: {emb_dim}-d embeddings -> {Z['tr'].shape[1]} model inputs")

    # ---------------------------------------------------------------- model
    if a.model == "mlp":
        model = ((MLP if a.mlp_norm == "bn" else LNMLP)(Z["tr"].shape[1], len(classes), a.hidden, a.dropout)
                 if a.stain_mode == "first" else
                 StainMLP(Z["tr"].shape[1], len(classes), a.hidden, a.dropout, len(a.subtypes), a.stain_mode))
    elif a.model == "pairwise":
        model = AM.Pairwise(cols, len(classes), a.pairs, a.d_token, a.n_heads, a.dropout, a.within, emb_dim)
    elif a.model == "hier":
        model = AM.Hier(cols, len(classes), a.d_token, a.n_heads, a.dropout, a.within, emb_dim)
    else:
        model = AM.Group(cols, len(classes), a.d_token, a.n_heads, a.dropout, a.n_layers)
    if ckpt is not None:
        if ckpt.get("model_cols") is not None and list(ckpt["model_cols"]) != list(cols):
            raise SystemExit("--load: the saved model was trained on different feature columns")
        model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(("  " + model.describe() + "\n" if hasattr(model, "describe") else "") + f"  {a.model}: {n_params:,} parameters")

    def predict(Xn):
        model.eval()
        with torch.no_grad():
            Xt = torch.from_numpy(np.ascontiguousarray(Xn))
            return torch.cat([model(Xt[i:i + 50000].to(dev)).cpu() for i in range(0, len(Xt), 50000)])

    # ---------------------------------------------------------------- train (as train.py)
    best = None                                      # (holdout acc, epoch, weights)
    if ckpt is None:
        Xtr = torch.from_numpy(Z["tr"]).to(dev)
        ytr = torch.as_tensor(tr["_label"].map(c2i).to_numpy(), device=dev)
        cnt = Counter(ytr.tolist())
        wn = np.array([1.0 / cnt[int(t)] ** a.reweight_power for t in ytr.tolist()])
        if a.border_weight > 0:
            yb = ytr.cpu().numpy()
            assert len(yb) == len(tr), "border weights: train rows and labels differ in length"
            wn = wn * border_weights(tr.reset_index(drop=True), yb, a.border_sigma, a.border_weight)
        if a.stain_balance:                          # every stain gets the same total sampling weight
            stn = tr["subtype"].to_numpy()
            for st in set(stn):
                wn[stn == st] /= wn[stn == st].sum()
        w = torch.as_tensor(wn, dtype=torch.double, device=dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        crit = nn.CrossEntropyLoss()

        for ep in range(1, a.epochs + 1):
            model.train()
            for _ in range(max(1, len(ytr) // a.batch_size)):
                i = torch.multinomial(w, a.batch_size, replacement=True)
                opt.zero_grad()
                loss = crit(model(Xtr[i]), ytr[i])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            log = ep == 1 or ep % 20 == 0 or ep == a.epochs
            if log:
                acc = (predict(Z["tr"]).argmax(1).numpy() == ytr.cpu().numpy()).mean()
                print(f"  epoch {ep:03d}  last_batch_loss={loss.item():.4f}  train_acc={acc:.4f}", end="")
            if len(sets["va"]) and (ep % a.eval_every == 0 or ep == a.epochs or ep == 1):
                hv = holdout_acc(sets, Z, predict, c2i)
                print(("  " if log else f"  epoch {ep:03d}  ") + f"holdout_slide_acc={hv:.4f}", end="")
                if a.best_epoch and (best is None or hv > best[0]):
                    best = (hv, ep, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
                    print(" *", end="")
                print()
            elif log:
                print()
        if best is not None:
            model.load_state_dict(best[2])
            print(f"  restored best epoch {best[1]} (holdout slide-mean acc {best[0]:.4f})")

    # ---------------------------------------------------------------- evaluate
    res = {}
    for k, title in (("va", "CV HOLDOUT"), ("te", "EXTERNAL TEST"), ("tl", "EXTERNAL TEST (labelled-binary)")):
        d = sets[k]
        res[k] = report(title, d["_label"].map(c2i).to_numpy(), predict(Z[k]).argmax(1).numpy(), classes,
                        d["subtype"].to_numpy(), d["slide_uid"].to_numpy()) if len(d) else ({}, {})
    if a.save_probs:
        save_probs(a.save_probs, sets, Z, predict, classes)
    if a.out and ckpt is None:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "args": {k: v for k, v in vars(a).items() if k != "_norm"},
                    "classes": classes, "model_cols": cols, "norm": a._norm, "n_params": n_params,
                    "best_epoch": best[1] if best else None}, a.out)
        print(f"  saved model -> {a.out}")
    print("RESULT " + json.dumps({
        "model": a.model, "pairs": a.pairs if a.model == "pairwise" else None, "within": a.within,
        "d_token": a.d_token, "n_heads": a.n_heads, "n_layers": a.n_layers if a.model == "group" else None,
        "dropout": a.dropout, "batch_size": a.batch_size,
        "head": a.head, "pool": a.pool, "skip_raw": a.skip_raw, "skip_norm": a.skip_norm, "token_norm": a.token_norm, "mlp_norm": a.mlp_norm, "stain_emb": a.stain_emb,
        "input": a.input, "emb": a.emb, "subtypes": a.subtypes, "stain_input": a.stain_input, "stain_mode": a.stain_mode,
        "stain_norm": a.stain_norm, "stain_balance": a.stain_balance, "source": a.source, "qp_root": a.qp_root,
        "ref_root": a.ref_root, "all_detections": a.all_detections, "feature_set": a.feature_set,
        "extra_features": a.extra_features, "centre": a.centre, "seed": a.seed,
        "border_weight": a.border_weight, "border_sigma": a.border_sigma,
        "cv_folds": a.cv_folds, "fold": a.fold, "best_epoch": best[1] if best else None, "loaded": a.load,
        "n_train_slides": int(tr["slide_uid"].nunique()), "n_params": n_params,
        "holdout_slide_mean": res["va"][0], "holdout_per_slide": res["va"][1],
        "slide_mean": res["te"][0], "per_slide": res["te"][1],
        "slide_mean_labelled": res["tl"][0], "per_slide_labelled": res["tl"][1]}))


if __name__ == "__main__":
    main()