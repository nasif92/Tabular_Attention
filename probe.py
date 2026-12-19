"""LEMON's evaluation: logistic regression on frozen embeddings, trained on the training nuclei, scored on the
annotated reference nuclei (slide-mean accuracy per stain, as train_attn.py reports).

    python3 vit_mirror/probe.py --emb embeddings/vitm_a.npz embeddings/lemon_v2_10.npz
    python3 vit_mirror/probe.py --emb embeddings/vitm_a.npz --emb_extra embeddings/vitm_a_alldet.npz \
        --manifest data/nuclei_manifest_qp_alldet.csv --test_split labelled     # all-detections test

Nuclei and labels come from data/nuclei_manifest_qp.csv (make_qp_manifest.py). One model per stain; features
z-scored on that stain's training nuclei; sklearn LogisticRegression (lbfgs, C=1, max_iter 2000: LEMON gives no
settings).
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", nargs="+", required=True, help="each file is probed on its own")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data", "nuclei_manifest_qp.csv"))
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--test_split", default="reference", help="'labelled' = every reference detection (other classifier's labels)")
    ap.add_argument("--emb_extra", nargs="*", default=[], help="more embedding files joined to every --emb file (e.g. the test nuclei)")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    m = pd.read_csv(a.manifest, dtype={"key": str})
    m = m[m["split"].isin(["train", a.test_split])].reset_index(drop=True)
    extra = [np.load(f) for f in a.emb_extra]
    for f in a.emb:
        z = np.load(f)
        keys = np.concatenate([z["key"].astype(str)] + [e["key"].astype(str) for e in extra])
        feats = np.concatenate([z["features"]] + [e["features"] for e in extra])
        pos = pd.Index(keys).get_indexer(m["key"])
        d = m[pos >= 0].reset_index(drop=True); E = feats[pos[pos >= 0]].astype(np.float64)
        miss = int((pos < 0).sum())
        res = {}
        for st, g in d.groupby("subtype"):
            ix = g.index.to_numpy()
            tr, te = (g["split"] == "train").to_numpy(), (g["split"] == a.test_split).to_numpy()
            if g["label"][tr].nunique() < 2:
                print(f"  {st}: one class only in training - skipped"); continue
            X = E[ix]; mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1; X = (X - mu) / sd
            clf = LogisticRegression(C=a.C, max_iter=2000).fit(X[tr], g["label"].to_numpy()[tr])
            ok = clf.predict(X[te]) == g["label"].to_numpy()[te]
            res[st] = 100 * pd.Series(ok).groupby(g["wsi_name"].to_numpy()[te]).mean().mean()
        print(f"{os.path.basename(f):32} [{a.test_split}] " + "  ".join(f"{st} {v:.2f}" for st, v in sorted(res.items()))
              + (f"   ({miss:,} nuclei without embedding skipped)" if miss else ""))


if __name__ == "__main__":
    main()