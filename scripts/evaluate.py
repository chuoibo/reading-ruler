#!/usr/bin/env python3
"""Score prediction files (no GPU, no model).

  python scripts/evaluate.py PRED.jsonl                       box IoU (points), share right (IoU >= 0.5), by size bin
  python scripts/evaluate.py PRED.jsonl --ref REF.jsonl       + paired difference PRED - REF, 95% bootstrap interval
  python scripts/evaluate.py PRED.jsonl --read expectation    rescore a ruler file at the mean of each recorded
                                                              distribution (--read trunc20: mean within +-20 ticks of
                                                              the median; --read mode: argmax of the recorded
                                                              distribution); compared with the file's own read
  python scripts/evaluate.py PRED.jsonl --mask-iou            + mask IoU against the official test masks
                                                              ($DATA_DIR/vizwiz/gt; test split only)

Box IoU is averaged over images; an image without a box scores 0. Size bins use the reference box share of the image
(< 5% small, 5 to 20% medium, > 20% large). Intervals: 2,000 paired bootstrap resamples over images, seed 0.
The recorded distributions are those of a median decode, so the alternative reads are computed on the median prefix
(as in the paper's expectation numbers).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruler_grounding.metrics import iou, size_of_box, mask_tables, mask_iou, load_mask  # noqa: E402
from ruler_grounding.paths import vizwiz_dir  # noqa: E402

SIZES = ("small", "medium", "large")


def load(p):
    return {r["image_id"]: r for r in map(json.loads, open(p))}


def boot(d, B=2000, seed=0):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)


def dist(x):
    p = np.zeros(1001)
    for a, b in x["top"]:
        p[a] = b
    return p / p.sum()


def reread(r, how):
    """IoU of the box read from the recorded distributions of row r with rule `how` (None if not recorded)."""
    dl = r.get("dist")
    if not (isinstance(dl, list) and len(dl) >= 4 and all("top" in x for x in dl[:4])):
        return None
    k = []
    for x in dl[:4]:
        p = dist(x)
        if how == "expectation":
            k.append(float(x["mean"]))
        elif how == "mode":
            k.append(int(p.argmax()))
        else:   # trunc20
            c = int((np.cumsum(p) >= .5).nonzero()[0][0]); w = np.zeros(1001); lo, hi = max(0, c - 20), min(1000, c + 20)
            w[lo:hi + 1] = p[lo:hi + 1]; k.append(float((np.arange(1001) * w).sum() / w.sum()))
    W, H = float(r["W"]), float(r["H"])
    k = [min(k[0], k[2]), min(k[1], k[3]), max(k[0], k[2]), max(k[1], k[3])]
    return iou([k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H], r["gt"])


def summary(name, scores, rows, ids):
    v = np.array([scores[i] for i in ids]); sz = np.array([size_of_box(rows[i]["gt"], rows[i]["W"], rows[i]["H"]) for i in ids])
    parts = " ".join(f"{s} {100 * v[sz == s].mean():.2f} (n={int((sz == s).sum())})" for s in SIZES if (sz == s).any())
    print(f"{name}: n={len(ids)} IoU {100 * v.mean():.2f} | right {100 * (v >= .5).mean():.1f}% | {parts}")


def paired(name, a, b, rows, ids):
    d = np.array([a[i] - b[i] for i in ids]); m, lo, hi = boot(d)
    sz = np.array([size_of_box(rows[i]["gt"], rows[i]["W"], rows[i]["H"]) for i in ids])
    by = " ".join(f"{s} {boot(d[sz == s])[0]:+.2f}" for s in SIZES if (sz == s).any())
    print(f"{name}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {by}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--ref", type=Path, help="second prediction file on the same images (paired difference pred - ref)")
    ap.add_argument("--read", choices=["expectation", "trunc20", "mode"], help="rescore the recorded distributions")
    ap.add_argument("--mask-iou", action="store_true", help="also score boxes as masks against the test masks")
    a = ap.parse_args()
    P = load(a.pred); ids = sorted(P)
    sc = {i: float(P[i].get("iou") or 0.0) for i in ids}
    summary(a.pred.name, sc, P, ids)
    if a.read:
        alt = {i: reread(P[i], a.read) for i in ids}
        alt = {i: (0.0 if v is None else v) for i, v in alt.items()}
        summary(f"{a.pred.name} read at {a.read}", alt, P, ids)
        paired(f"{a.read} - file read", alt, sc, P, ids)
    if a.ref:
        R = load(a.ref); common = sorted(set(P) & set(R))
        if len(common) != len(ids) or len(common) != len(R):
            print(f"note: {len(common)} common images ({len(P)} in pred, {len(R)} in ref)")
        rs = {i: float(R[i].get("iou") or 0.0) for i in common}
        summary(a.ref.name, rs, R, common)
        paired(f"{a.pred.name} - {a.ref.name}", sc, rs, P, common)
    if a.mask_iou:
        gt_dir = vizwiz_dir() / "gt"; mi, mr = [], []
        for i in ids:
            m = load_mask(gt_dir / i.replace(".jpg", ".png")); cs, area = mask_tables(m)
            mi.append(mask_iou(P[i].get("b"), cs, area, m.shape[1], m.shape[0]))
            mr.append(mask_iou(P[i]["gt"], cs, area, m.shape[1], m.shape[0]))
        print(f"mask IoU: boxes {100 * np.mean(mi):.2f} | reference boxes {100 * np.mean(mr):.2f}")


if __name__ == "__main__":
    main()
