"""Self-supervised pretraining of the attention models by masked feature reconstruction (no labels).

Data: a random sample of every detection (annotated or not) in each TRAINING slide's QuPath export, found the same
way as slide_stats.py. Reference slides are excluded (also by case id). Same preprocessing as train_attn.py:
median fill, global z-score clipped at +-20, minus each slide's whole-slide mean (from slide_stats' cache).

Task: hide features and predict their values from the rest.
    for each nucleus, with probability --p_group hide one whole group (e.g. all intensity tokens, so they must be
    inferred from shape, texture and the neighbourhood through the cross-attention); otherwise hide a random
    --mask_frac of the features. Loss = mean squared error on the hidden features only.
    Reference line printed every epoch: the error of predicting 0, i.e. the slide's own mean. The model has to beat it.

The sampled detections are cached under <cache_dir>/pretrain_sample/ (float32, --per_slide rows per slide,
about 9 MB per slide at 20,000), so later runs skip the slow geojson read.

Run from LEMON/:
    python3 attention_layers/pretrain_attn.py --model hier --out runs/attn/pre_hier.pt
    python3 attention_layers/train_attn.py --model hier --init runs/attn/pre_hier.pt --seed 42
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lemon_data as D          # noqa: E402
import lemon_paths as P         # noqa: E402
import slide_stats as SS        # noqa: E402
import attn_models as AM        # noqa: E402


def sample_file(path, cols, n, seed, cache_dir, use_cache=True):
    """random sample of up to n detections (n <= 0: every detection) from one QuPath export, as float32
    (rows, cols); NaN kept"""
    st_ = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st_.st_size}|{st_.st_mtime}|{n}|{seed}|{len(cols)}".encode()).hexdigest()[:16]
    cp = os.path.join(cache_dir, "pretrain_sample", key + ".npy")
    if use_cache and os.path.exists(cp):
        return np.load(cp)
    import nuclei_io as NI
    import pandas as pd
    feats = NI.load_geojson_detections(path)
    rng = np.random.RandomState(seed)
    pick = rng.choice(len(feats), n, replace=False) if 0 < n < len(feats) else np.arange(len(feats))
    rows = [feats[i]["properties"].get("measurements") or {} for i in pick]
    del feats
    df = pd.DataFrame(rows)
    D.add_aspect_ratio(df)
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f"{path} lacks {len(miss)} feature(s), e.g. {miss[:3]}")
    X = df[cols].to_numpy(np.float32)
    del df
    if use_cache:
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        np.save(cp, X)
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["pairwise", "hier"], required=True)
    ap.add_argument("--pairs", default="local")
    ap.add_argument("--within", action="store_true")
    ap.add_argument("--d_token", type=int, default=16)
    ap.add_argument("--n_heads", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--subtypes", nargs="+", default=["Ki67"])
    ap.add_argument("--feature_set", default="all_derived", choices=sorted(D.FEATURE_SETS))
    ap.add_argument("--per_slide", type=int, default=20000, help="detections sampled per training slide; 0 = every detection")
    ap.add_argument("--no_cache", action="store_true", help="do not save the sampled detections to disk (re-read the exports each run)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimiser steps in total (0 = --epochs full passes)")
    ap.add_argument("--mask_frac", type=float, default=0.3)
    ap.add_argument("--p_group", type=float, default=0.5, help="share of nuclei that get a whole group hidden")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--cache_dir", default=P.CACHE_DIR)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cols = list(D.FEATURE_SETS[a.feature_set])

    # ---------------------------------------------------------------- training slides only
    files = SS._sources(a.subtypes)
    ref_cases = {SS._case_id(nm) for (st, nm), (_, tag) in files.items() if tag == "reference"}
    train = sorted((nm, path) for (st, nm), (path, tag) in files.items()
                   if tag == "train" and SS._case_id(nm) not in ref_cases)
    dropped = [nm for (st, nm), (_, tag) in files.items() if tag == "train" and SS._case_id(nm) in ref_cases]
    print(f"pretraining slides: {len(train)} training slides ({a.subtypes}); excluded {len(dropped)} sharing a "
          f"case id with a reference slide: {dropped[:5]}")
    if not train:
        raise SystemExit("no training slides found")

    Xs = []
    for k, (nm, path) in enumerate(train):
        X = sample_file(path, cols, a.per_slide, a.seed, a.cache_dir, not a.no_cache)
        Xs.append(X)
        print(f"  [{k + 1}/{len(train)}] {nm}: {len(X):,} detections")
    n_all = sum(len(x) for x in Xs)

    # ---------------------------------------------------------------- preprocessing (as train_attn.py)
    # median / mean / sd from a random subsample of at most 2M rows (exact for the default sample size);
    # every slide is then transformed in place in float32, so memory stays at about 4 bytes x 108 per detection
    rng = np.random.RandomState(a.seed)
    take = min(1.0, 2_000_000 / n_all)
    S = np.concatenate([x[rng.rand(len(x)) < take] if take < 1 else x for x in Xs]).astype(np.float64)
    med = np.nanmedian(S, 0)
    S = np.where(np.isfinite(S), S, med)
    mu, sd = S.mean(0), S.std(0); sd[sd == 0] = 1
    del S
    sc = os.path.join(a.cache_dir, "slide_stats")
    for k, (nm, path) in enumerate(train):
        s = SS._one_file(path, sc)                                  # exact whole-slide mean, as in fine-tuning
        ix = {c: i for i, c in enumerate(s["cols"])}
        m = s["mean"][[ix[c] for c in cols]]
        m = np.where(np.isfinite(m), (m - mu) / sd, (med - mu) / sd)
        x = Xs[k]
        np.copyto(x, med.astype(np.float32), where=~np.isfinite(x))
        x -= mu.astype(np.float32); x /= sd.astype(np.float32)
        np.clip(x, -20, 20, out=x)
        x -= m.astype(np.float32)
        np.clip(x, -20, 20, out=x)
    Z = np.concatenate(Xs)
    del Xs
    print(f"  {n_all:,} detections in memory ({Z.nbytes / 1e9:.1f} GB)")

    # hold out 5% of the rows (stratified by slide) to monitor reconstruction
    val = rng.rand(len(Z)) < min(0.05, 200_000 / len(Z))          # at most about 200k validation rows
    Ztr, Zva = torch.from_numpy(Z[~val]), torch.from_numpy(Z[val])
    del Z
    print(f"  {len(Ztr):,} training rows, {len(Zva):,} validation rows, {len(cols)} features")

    # ---------------------------------------------------------------- model + reconstruction head
    if a.model == "pairwise":
        model = AM.Pairwise(cols, 2, a.pairs, a.d_token, a.n_heads, a.dropout, a.within)
    else:
        model = AM.Hier(cols, 2, a.d_token, a.n_heads, a.dropout, a.within)
    print("  " + model.describe())
    U = nn.Parameter(torch.randn(len(cols), a.d_token) / a.d_token ** 0.5)    # per-feature read-out of its state
    c = nn.Parameter(torch.zeros(len(cols)))
    model.to(dev); U.data = U.data.to(dev); c.data = c.data.to(dev)
    gid = torch.tensor([AM.GROUPS.index(AM.group_of(cn)) for cn in cols], device=dev)
    present = sorted(set(gid.tolist()))
    params = [p for n, p in model.named_parameters() if not n.startswith("head.")] + [U, c]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    steps = max(1, len(Ztr) // a.batch_size)
    if a.max_steps:
        a.epochs = max(1, -(-a.max_steps // steps))
        steps = min(steps, a.max_steps)
    print(f"  {a.epochs} epoch(s) x {steps:,} steps")
    total = a.epochs * steps
    warm = max(1, int(0.05 * total))                              # 5% linear warm-up, then cosine to 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(t, total) / total)))

    def make_mask(n, g):
        m = torch.rand(n, len(cols), device=dev, generator=g) < a.mask_frac
        whole = torch.rand(n, device=dev, generator=g) < a.p_group
        pick = torch.tensor(present, device=dev)[torch.randint(len(present), (n,), device=dev, generator=g)]
        m[whole] = gid[None, :] == pick[whole, None]
        return m

    def loss_on(zb, m):
        pred = (model.encode(zb, m) * U).sum(-1) + c
        return ((pred - zb) ** 2)[m].mean(), (zb ** 2)[m].mean()

    def evaluate():
        model.eval()
        g = torch.Generator(device=dev).manual_seed(123)                 # fixed masks: epochs are comparable
        tot = base = 0.0; nb = 0
        with torch.no_grad():
            for i in range(0, len(Zva), 4096):
                zb = Zva[i:i + 4096].to(dev)
                l, b0 = loss_on(zb, make_mask(len(zb), g))
                tot += l.item(); base += b0.item(); nb += 1
        return tot / nb, base / nb

    g = torch.Generator(device=dev).manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Ztr))
        run = 0.0
        for s in range(steps):
            zb = Ztr[perm[s * a.batch_size:(s + 1) * a.batch_size]].to(dev)
            l, _ = loss_on(zb, make_mask(len(zb), g))
            opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step(); sched.step()
            run += l.item()
        v, b0 = evaluate()
        print(f"  epoch {ep:03d}  train_mse={run / steps:.4f}  val_mse={v:.4f}  slide-mean baseline={b0:.4f}  "
              f"explained={1 - v / b0:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"model_state": {k: v for k, v in model.state_dict().items() if not k.startswith("head.")},
                "args": vars(a), "cols": cols, "med": med, "mu": mu, "sd": sd,
                "slides": [nm for nm, _ in train], "final_val_mse": v, "baseline_mse": b0}, a.out)
    print(f"saved pretrained encoder -> {a.out}  (val mse {v:.4f} vs slide-mean baseline {b0:.4f})")


if __name__ == "__main__":
    main()