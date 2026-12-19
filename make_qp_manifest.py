"""Nucleus list for embedding (nuc2vec/embed.py, extract_lemon.py): the same nuclei train_attn.py uses.

    python3 attention_layers/make_qp_manifest.py                       # Ki67 ER PR -> data/nuclei_manifest_qp.csv
    python3 attention_layers/make_qp_manifest.py --all_detections      # + every reference detection (slow to embed)

Rows: training nuclei (split=train) and annotated reference nuclei (split=reference) from the ghost-filtered QuPath
projects (qp_loader, cached), with --all_detections also every reference detection (split=labelled). Keys are
train_attn.py's keys. Columns: key, subtype, wsi_name, wsi_path, x, y, label, split. WSI file paths are taken from
the existing data/nuclei_manifest.csv (--paths_from).
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lemon_data as D          # noqa: E402
import lemon_paths as P         # noqa: E402
import qp_loader as QL          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subtypes", nargs="+", default=["Ki67", "ER", "PR"])
    ap.add_argument("--classes", nargs="+", default=["Tumor", "Non Tumor"])
    ap.add_argument("--all_detections", action="store_true")
    ap.add_argument("--paths_from", default=P.MANIFEST_CSV, help="manifest that has wsi_name -> wsi_path")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data", "nuclei_manifest_qp.csv"))
    ap.add_argument("--cache_dir", default=P.CACHE_DIR)
    a = ap.parse_args()
    paths = pd.read_csv(a.paths_from, usecols=["wsi_name", "wsi_path"]).drop_duplicates("wsi_name").set_index("wsi_name")["wsi_path"]
    parts = [("train", "train"), ("reference", "reference")] + ([("alldet", "labelled")] if a.all_detections else [])
    rows = []
    for kind, split in parts:
        d = D.label_and_filter(QL.load(kind, a.subtypes, a.cache_dir), a.classes, f"{kind} (qupath)")
        miss = sorted(set(d["wsi_name"]) - set(paths.index))
        if miss:
            raise SystemExit(f"no WSI path in {a.paths_from} for {len(miss)} slide(s), e.g. {miss[:5]}")
        rows.append(pd.DataFrame({"key": D.nucleus_keys(d).to_numpy(), "subtype": d["subtype"].to_numpy(),
                                  "wsi_name": d["wsi_name"].to_numpy(), "wsi_path": d["wsi_name"].map(paths).to_numpy(),
                                  "x": d["cx_wsi"].to_numpy(), "y": d["cy_wsi"].to_numpy(),
                                  "label": d["_label"].to_numpy(), "split": split}))
    out = pd.concat(rows, ignore_index=True)
    if out["key"].duplicated().any():
        raise SystemExit("duplicate keys in the manifest")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out):,} nuclei -> {a.out}")
    print(out.groupby(["split", "subtype"]).size().to_string())


if __name__ == "__main__":
    main()