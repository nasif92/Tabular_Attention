"""Equal-weight ensemble of models saved with train_attn.py --save_probs.

    python3 attention_layers/ensemble.py probs/mlp_border10_s42.npz probs/hier_stainemb_s42.npz [more.npz ...]
    python3 attention_layers/ensemble.py A.npz B.npz --weights 0.5 0.5 --out runs/attn/ensemble.csv

Each .npz holds one row per test nucleus: set (te = annotated, tl = all detections), subtype, wsi_name,
det_index, label, y (tumour label, if present), p (tumour probability). Nuclei are matched on (set, subtype, wsi_name, det_index).
P_ensemble = sum_i w_i * P_i (default: equal weights). Prediction: tumour if P > 0.5.
Reports slide-mean accuracy per stain (as in train_attn's RESULT) and per-nucleus accuracy, for every single model
(a check against its own RESULT line) and for the ensemble. Weights are fixed: do not tune them on these test slides.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]          # attention_layers/ and LEMON/ (config.py)

KEY = ["set", "subtype", "wsi_name", "det_index"]
SETS = [("te", "annotated"), ("tl", "all det.")]


def load(path):
    d = np.load(path)
    df = pd.DataFrame({k: d[k] for k in d.files})
    missing = set(KEY + ["label", "p"]) - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing {sorted(missing)}")
    return df


def score(m, p):
    """slide-mean and per-nucleus accuracy (%) per set and stain"""
    ok = pd.Series((p > 0.5) == m["y"].to_numpy(), index=m.index)
    out = {}
    for s, _ in SETS:
        sel = m["set"] == s
        if not sel.any():
            continue
        per_slide = ok[sel].groupby([m.loc[sel, "subtype"], m.loc[sel, "wsi_name"]]).mean()
        out[s] = {"slide": per_slide.groupby(level=0).mean() * 100,
                  "nucleus": ok[sel].groupby(m.loc[sel, "subtype"]).mean() * 100,
                  "per_slide": per_slide * 100}
    return out


def line(name, r):
    parts = []
    for s, title in SETS:
        if s in r:
            g = r[s]["slide"]
            parts.append(f"{title}: " + " ".join(f"{k} {v:.2f}" for k, v in g.items()) + f" | mean {g.mean():.2f}")
    return f"{name:12s} " + "   ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probs", nargs="+", help="two or more .npz files from --save_probs")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="fixed weights (default: equal)")
    ap.add_argument("--out", default=None, help="per-slide csv")
    a = ap.parse_args()
    if len(a.probs) < 2:
        raise SystemExit("give at least two .npz files")
    names = a.names or [os.path.splitext(os.path.basename(p))[0] for p in a.probs]
    w = np.array(a.weights if a.weights else [1.0] * len(a.probs), float)
    if len(w) != len(a.probs) or len(names) != len(a.probs):
        raise SystemExit("--names / --weights need one value per file")
    w = w / w.sum()

    m = None
    for i, p in enumerate(a.probs):
        d = load(p)
        n0 = len(d)
        d = d.drop_duplicates(KEY)
        if len(d) != n0:
            print(f"  {names[i]}: dropped {n0 - len(d):,} duplicate keys")
        d = d.rename(columns={"p": f"p{i}"})
        cols = KEY + [f"p{i}"] + ([c for c in ("label", "y") if c in d.columns] if m is None else [])
        m = d[cols] if m is None else m.merge(d[cols], on=KEY, how="inner")
        print(f"  {names[i]}: {n0:,} nuclei; matched so far {len(m):,}")

    if "y" in m.columns:                           # train_attn --save_probs stores the training label directly
        m["y"] = m["y"].astype(bool)
    else:
        import config
        lab = m["label"].map(config.collapse_label)
        if lab.isna().any():
            print(f"  warning: {lab.isna().sum():,} labels collapse to None (counted as non-tumour)")
        m["y"] = lab.to_numpy() == "Tumor"

    print()
    res = {}
    for i, n in enumerate(names):
        res[n] = score(m, m[f"p{i}"].to_numpy())
        print(line(n, res[n]))
    pe = sum(w[i] * m[f"p{i}"].to_numpy() for i in range(len(names)))
    res["ensemble"] = score(m, pe)
    print(line("ensemble", res["ensemble"]))
    print("  weights: " + ", ".join(f"{n} {wi:.2f}" for n, wi in zip(names, w)))

    print("\nper-nucleus accuracy, all detections")
    for n, r in res.items():
        if "tl" in r:
            g = r["tl"]["nucleus"]
            print(f"  {n:12s} " + " ".join(f"{k} {v:.2f}" for k, v in g.items()) + f" | mean {g.mean():.2f}")

    if a.out:
        rows = []
        for n, r in res.items():
            for s, _ in SETS:
                if s in r:
                    for (st, wsi), v in r[s]["per_slide"].items():
                        rows.append({"model": n, "set": s, "subtype": st, "wsi_name": wsi, "acc": round(v, 2)})
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"\nper-slide accuracies -> {a.out}")


if __name__ == "__main__":
    main()