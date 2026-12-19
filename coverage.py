"""What the cached QuPath data holds, per stain: slides, nuclei, labels, projects, features. Cache only (no paquo).

    python3 attention_layers/coverage.py                       # Ki67 ER PR, training + reference
    python3 attention_layers/coverage.py --slides               # also one line per slide
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lemon_data as D          # noqa: E402
import lemon_paths as P         # noqa: E402
import qp_loader as QL          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subtypes", nargs="+", default=["Ki67", "ER", "PR"])
    ap.add_argument("--slides", action="store_true", help="one line per slide")
    ap.add_argument("--cache_dir", default=P.CACHE_DIR)
    a = ap.parse_args()
    feats = list(D.FEATURE_SETS["all_derived"])
    for kind in ("train", "reference"):
        for st in a.subtypes:
            try:
                raw = QL.load_cached(kind, [st], a.cache_dir)
            except SystemExit as e:
                print(f"\n== {kind} {st}: {e}")
                continue
            d = D.label_and_filter(raw, ["Tumor", "Non Tumor"], f"{kind} {st}")
            per = d.groupby("wsi_name").agg(nuclei=("_label", "size"), tumor=("_label", lambda s: (s == "Tumor").mean()),
                                            project=("ann_source_dir", "first"))
            print(f"\n== {kind} {st}: {len(d):,} nuclei on {len(per)} slides (raw {len(raw):,}; "
                  f"tumor {100 * (d['_label'] == 'Tumor').mean():.1f}%)")
            print(f"   nuclei per slide: median {per['nuclei'].median():,.0f}, min {per['nuclei'].min():,} "
                  f"({per['nuclei'].idxmin()}), max {per['nuclei'].max():,} ({per['nuclei'].idxmax()})")
            for proj, g in per.groupby("project"):
                print(f"   {os.path.basename(proj):<45} {len(g):>3} slides {g['nuclei'].sum():>9,} nuclei")
            print("   raw labels: " + ", ".join(f"{k} {v:,}" for k, v in raw["label"].value_counts().items()))
            missing = [c for c in feats if c not in d.columns and c != "Derived: Aspect ratio"]
            extra = sorted(c for c in d.columns if c.startswith("Delaunay"))
            nan = {c: d[c].isna().mean() for c in [*feats, *extra] if c in d.columns and d[c].isna().any()}
            print(f"   features: {len(feats) - len(missing)} of all_derived present"
                  + (f", MISSING {missing}" if missing else "") + f"; Delaunay {len(extra)}"
                  + (f"; with NaNs: " + ", ".join(f"{c} {100 * v:.1f}%" for c, v in sorted(nan.items(), key=lambda x: -x[1])[:5])
                     if nan else "; no NaNs"))
            if a.slides:
                print(per.assign(tumor=lambda x: (100 * x["tumor"]).round(1),
                                 project=lambda x: x["project"].map(os.path.basename)).to_string())


if __name__ == "__main__":
    main()