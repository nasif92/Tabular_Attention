"""Labelled nuclei straight from QuPath projects (paquo). No geojson.

    TRAIN_ROOT  ghost-filtered phase 1-3 projects        (training nuclei)
    REF_ROOT    ghost-filtered reference-slide projects  (annotated test nuclei)

Every project.qpproj under a root is read, in path order; the first project that has a slide wins. For each image,
a detection takes the class of the smallest labelled annotation containing its centroid (none: left out), and its
QuPath measurements are its features. Detections classed ghost-* (ghost-area, ghost-dab_hem) are skipped; nuclei in
GHOST annotations are dropped later by lemon_data.label_and_filter. det_index = position in the QuPath hierarchy.

load("alldet", ...) reads every non-ghost classified detection of the reference slides, labelled by its own class
(the other classifier's calls): the all-detections test set.

Reading is slow (one Java call per detection), so each (set, stain) is cached in cache_dir once; a cache is rebuilt
only when a slide's data file changes (not when a project is just opened). load_cached() reads the cache and never touches paquo.
"""
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nuclei_io as NI          # noqa: E402

TRAIN_ROOT = "/mnt/NAS/QuPath_Projects_AA/cellpose-dino-cls/phases_1_to_3-ghosts_filtered"
REF_ROOT = "/mnt/NAS/QuPath_Projects_AA/cellpose-dino-cls/qp-6_reference_slides-ghosts_filtered"
# cache prefix, key src, key tag; 'alldet' = every detection of the reference slides, labelled by its own class
SETS = {"train": ("qp", "qp", ()), "reference": ("qprefann", "qpref", ("refann",)), "alldet": ("qprefall", "lab", ("refall",)),
        "stats_train": ("qpstats", "", ("stats", "train")), "stats_reference": ("qpstats", "", ("stats", "reference")),
        "points_train": ("qppoints", "", ("points", "train"))}
STATS_N = 50000          # detections sampled per slide for the whole-slide means used in centring


def find_projects(roots):
    """folders holding a project.qpproj at or below each root (up to 3 levels), sorted by path"""
    hits = []
    for root in ([roots] if isinstance(roots, str) else roots):
        for depth in range(4):
            hits += glob.glob(os.path.join(root, *(["*"] * depth), "project.qpproj"))
    projects = sorted({os.path.dirname(os.path.abspath(h)) for h in hits})
    if not projects:
        raise SystemExit(f"no project.qpproj found under {roots}")
    return projects


def _stem(image_name):
    base = os.path.basename(str(image_name))
    for ext in (".ome.tiff", ".ome.tif", ".svs", ".ndpi", ".tiff", ".tif", ".mrxs", ".scn"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def _label_fn(annotations):
    """point -> class of the smallest containing annotation (None outside all of them)"""
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    geoms, names = [g for g, _ in annotations], [n for _, n in annotations]
    area, tree = np.array([g.area for g in geoms]), STRtree(geoms)

    def label(x, y):
        p = Point(x, y)
        hits = [int(i) for i in np.atleast_1d(tree.query(p)) if geoms[int(i)].covers(p)]
        return names[min(hits, key=lambda i: area[i])] if hits else None
    return label


def _read_image(h, name, st, proj):
    anns = [(a.roi if a.roi.is_valid else a.roi.buffer(0), a.path_class.name) for a in h.annotations
            if a.path_class is not None and a.roi is not None and not a.roi.is_empty]
    if not anns:
        print(f"  {name}: no labelled annotations - skipping")
        return None
    x0, y0, x1, y1 = np.array([g.bounds for g, _ in anns]).T
    x0, y0, x1, y1 = x0.min(), y0.min(), x1.max(), y1.max()
    label_of = _label_fn(anns)
    rows, meas, n_ghost = [], [], 0
    for i, d in enumerate(h.detections):
        r = d.roi
        if r is None or r.is_empty:
            continue
        c = r.centroid
        if not (x0 <= c.x <= x1 and y0 <= c.y <= y1):
            continue
        lab = label_of(c.x, c.y)
        if lab is None:
            continue
        pc = d.path_class                                  # checked last: one more Java call per nucleus
        if pc is not None and "ghost" in pc.name.lower():
            n_ghost += 1
            continue
        rows.append((i, c.x, c.y, lab))
        meas.append(dict(d.measurements))
    if not rows:
        return None
    det, cx, cy, lab = map(list, zip(*rows))
    df = pd.DataFrame({"wsi_name": name, "nucleus_id": np.arange(len(rows)), "det_index": np.array(det, np.int64),
                       "cx_wsi": cx, "cy_wsi": cy, "label": lab, "is_ground_truth": True})
    df = pd.concat([df, pd.DataFrame(meas).astype(np.float64)], axis=1)
    print(f"  {st} (qupath): {name} - {len(df)} nuclei ({n_ghost} ghost skipped)")
    return df.assign(subtype=st, slide_uid=st + ":" + name, ann_source_dir=proj)


def _read_alldet(h, name, st, proj):
    """every non-ghost classified detection, labelled by its own class. Asks Java for each detection's whole
    measurement array in one call (paquo's dict reads them one by one); falls back to paquo if that fails."""
    rows, vals, names, n_ghost, fast = [], [], None, 0, True
    for i, d in enumerate(h.detections):
        try:
            if not fast:
                raise AttributeError
            j = d.java_object
            pc = j.getPathClass()
            cls = None if pc is None else str(pc.toString())
            if cls is None or "ghost" in cls.lower():
                n_ghost += cls is not None
                continue
            r = j.getROI()
            ml = j.getMeasurementList()
            if names is None or int(ml.size()) != len(names):
                names = [str(x) for x in ml.getMeasurementNames()]
            v = np.array(ml.values(), np.float64)
            rows.append((i, float(r.getCentroidX()), float(r.getCentroidY()), cls))
            vals.append(dict(zip(names, v)))
        except Exception:                                    # no Java access in this paquo: the slow way
            fast = False
            pc = d.path_class
            if pc is None or "ghost" in pc.name.lower():
                n_ghost += pc is not None
                continue
            c = d.roi.centroid
            rows.append((i, c.x, c.y, pc.name))
            vals.append(dict(d.measurements))
    if not rows:
        return None
    det, cx, cy, lab = map(list, zip(*rows))
    df = pd.DataFrame({"wsi_name": name, "nucleus_id": np.arange(len(rows)), "det_index": np.array(det, np.int64),
                       "cx_wsi": cx, "cy_wsi": cy, "label": lab, "is_ground_truth": False})
    df = pd.concat([df, pd.DataFrame(vals).astype(np.float64)], axis=1)
    print(f"  {st} (qupath, all detections{'' if fast else ', slow path'}): {name} - {len(df)} nuclei ({n_ghost} ghost skipped)")
    return df.assign(subtype=st, slide_uid=st + ":" + name, ann_source_dir=proj)


def _cache_path(kind, st, projects, cache_dir):
    prefix, _, tag = SETS[kind]
    # slide data files only: project.qpproj is rewritten whenever a project is merely opened (QuPath, paquo),
    # which would otherwise throw away every cache built from that root
    mtime = lambda p: max([os.path.getmtime(f) for f in glob.glob(os.path.join(p, "data", "*", "data.qpdata"))] or [0])  # noqa: E731
    key = hashlib.md5(repr((*tag, "noghost", "data-mtime", [st], [(p, mtime(p)) for p in projects])).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{prefix}_{key}.pkl")


def _mark(df, kind):
    if kind == "alldet":         # PR classes are intensity-scored ("Tumor: 2+") -> "Tumor"
        df["label"] = df["label"].astype(str).str.split(":").str[0].str.strip()
    df["src"] = SETS[kind][1]        # key prefix: det_index counts QuPath objects, never mix with geojson keys
    return df


def load_cached(kind, subtypes, cache_dir, roots=None):
    """kind 'train', 'reference' or 'alldet': the cached nuclei only (no paquo); SystemExit if a stain is not cached yet"""
    projects = find_projects(roots or (TRAIN_ROOT if kind == "train" else REF_ROOT))
    out = []
    for st in subtypes:
        cp = _cache_path(kind, st, projects, cache_dir)
        if not os.path.exists(cp):
            raise SystemExit(f"{kind} {st}: not cached ({cp}); run load() once to read it from the projects")
        out.append(pd.read_pickle(cp))
    return _mark(pd.concat(out, ignore_index=True), kind)


def load(kind, subtypes, cache_dir, roots=None):
    """kind 'train', 'reference' or 'alldet': labelled nuclei of these stains, from cache or read once with paquo"""
    projects = find_projects(roots or (TRAIN_ROOT if kind == "train" else REF_ROOT))
    out = []
    for st in subtypes:
        cp = _cache_path(kind, st, projects, cache_dir)
        if os.path.exists(cp):
            print(f"  ({kind}, qupath) {st} from cache: {cp}")
            out.append(pd.read_pickle(cp))
            continue
        from paquo.projects import QuPathProject
        print(f"{kind} {st}: reading QuPath projects (first match wins):\n  " + "\n  ".join(projects))
        frames, done = [], set()
        for p in projects:
            with QuPathProject(p, mode="r") as qp:
                for img in qp.images:
                    name = _stem(img.image_name)
                    if name in done or NI.infer_subtype_from_name(name, [st]) is None:
                        continue
                    df = (_read_alldet if kind == "alldet" else _read_image)(img.hierarchy, name, st, p)
                    if df is not None:
                        frames.append(df); done.add(name)
        if not frames:
            raise SystemExit(f"no labelled {st} nuclei found under {projects}")
        df = pd.concat(frames, ignore_index=True)
        os.makedirs(cache_dir, exist_ok=True)
        df.to_pickle(cp)
        print(f"  ({kind}, qupath) {st} cached -> {cp}")
        out.append(df)
    return _mark(pd.concat(out, ignore_index=True), kind)


def _slide_sample(h, rng):
    """raw measurements of up to STATS_N random non-ghost detections of one slide (whole slide, labels ignored).
    Uses QuPath's Java objects so only the sampled detections are read; falls back to walking paquo's list."""
    try:
        arr = h.java_object.getDetectionObjects().toArray()
        n = len(arr)
        pick = (arr[int(i)] for i in np.sort(rng.choice(n, min(n, STATS_N), replace=False)))
        names, out = None, []
        for o in pick:
            pc = o.getPathClass()
            if pc is not None and "ghost" in str(pc.toString()).lower():
                continue
            ml = o.getMeasurementList()
            if names is None or int(ml.size()) != len(names):
                names = [str(x) for x in ml.getMeasurementNames()]
            out.append(dict(zip(names, np.array(ml.values(), np.float64))))
        return n, out
    except Exception:
        dets = list(h.detections)
        n = len(dets)
        out = [dict(dets[int(i)].measurements) for i in np.sort(rng.choice(n, min(n, STATS_N), replace=False))
               if dets[int(i)].path_class is None or "ghost" not in dets[int(i)].path_class.name.lower()]
        return n, out


def slide_stats(kind, subtypes, cache_dir, roots=None):
    """kind 'train' or 'reference': {wsi_name: (column names, mean, sd, n detections)} over a random sample of each
    slide's non-ghost detections, raw units (Derived: Aspect ratio added). Read once per stain, then cached."""
    import lemon_data as D
    from paquo.projects import QuPathProject
    projects = find_projects(roots or (TRAIN_ROOT if kind == "train" else REF_ROOT))
    out = {}
    for st in subtypes:
        cp = _cache_path("stats_" + kind, st, projects, cache_dir)
        if os.path.exists(cp):
            out.update(pd.read_pickle(cp))
            continue
        print(f"slide means ({kind} {st}): sampling up to {STATS_N:,} non-ghost detections per slide")
        res, rng = {}, np.random.RandomState(0)
        for p in projects:
            with QuPathProject(p, mode="r") as qp:
                for img in qp.images:
                    name = _stem(img.image_name)
                    if name in res or NI.infer_subtype_from_name(name, [st]) is None:
                        continue
                    n, rows = _slide_sample(img.hierarchy, rng)
                    if not rows:
                        continue
                    df = pd.DataFrame(rows).astype(np.float64)
                    D.add_aspect_ratio(df)
                    res[name] = (list(df.columns), df.mean().to_numpy(), df.std().to_numpy(), n)
                    print(f"  {st} {name}: {n:,} detections, {len(df):,} sampled (non-ghost)")
        pd.to_pickle(res, cp)
        out.update(res)
    return out


def sample_points(subtypes, cache_dir, per_slide=6000, roots=None, seed=0):
    """centroids (level-0 px) of up to per_slide random non-ghost detections per training slide, labels ignored
    (pretraining data). DataFrame wsi_name, subtype, x, y. Cached per stain."""
    from paquo.projects import QuPathProject
    projects = find_projects(roots or TRAIN_ROOT)
    out = []
    for st in subtypes:
        cp = _cache_path("points_train", st, projects, cache_dir).replace(".pkl", f"_n{per_slide}_s{seed}.pkl")
        if os.path.exists(cp):
            out.append(pd.read_pickle(cp))
            continue
        rng, frames, done = np.random.RandomState(seed), [], set()
        for p in projects:
            with QuPathProject(p, mode="r") as qp:
                for img in qp.images:
                    name = _stem(img.image_name)
                    if name in done or NI.infer_subtype_from_name(name, [st]) is None:
                        continue
                    h, xy = img.hierarchy, []
                    try:
                        arr = h.java_object.getDetectionObjects().toArray()
                        for i in rng.permutation(len(arr)):
                            o = arr[int(i)]
                            pc = o.getPathClass()
                            if pc is not None and "ghost" in str(pc.toString()).lower():
                                continue
                            r = o.getROI()
                            xy.append((float(r.getCentroidX()), float(r.getCentroidY())))
                            if len(xy) >= per_slide:
                                break
                    except Exception:
                        dets = list(h.detections)
                        for i in rng.permutation(len(dets)):
                            d = dets[int(i)]
                            if d.path_class is not None and "ghost" in d.path_class.name.lower():
                                continue
                            c = d.roi.centroid
                            xy.append((c.x, c.y))
                            if len(xy) >= per_slide:
                                break
                    if xy:
                        done.add(name)
                        frames.append(pd.DataFrame(xy, columns=["x", "y"]).assign(wsi_name=name, subtype=st))
                        print(f"  {st} {name}: {len(xy):,} points")
        if not frames:
            print(f"  no {st} training slides found - skipping")
            continue
        df = pd.concat(frames, ignore_index=True)
        df.to_pickle(cp)
        out.append(df)
    if not out:
        raise SystemExit(f"no training slides for {subtypes}")
    return pd.concat(out, ignore_index=True)