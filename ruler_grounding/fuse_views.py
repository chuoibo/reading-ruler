#!/usr/bin/env python3
"""Fuse the test-time views of one model offline (no GPU).

  python -m ruler_grounding.fuse_views Dual --dir outputs/preds/full/views --splits dev test
  python -m ruler_grounding.fuse_views Asoft2 --sep "" --dir outputs/preds/full/views --splits dev test   # digit model
  python -m ruler_grounding.fuse_views sDual2 --dir outputs/preds/screen                                   # dev + dev2

Inputs per split: <arm><sep>_<split>.jsonl (original view) and <arm><sep>~<view>_<split>.jsonl for the three views
(scale1.15, scale0.85, bright1.15), all written by ruler_grounding.infer (ruler models with --decode median, so each
record has b_1000 and dist, the four box coordinates' block-restricted distributions, top values with p > 1e-4).
Box coordinates are normalised per axis, so every view is already in the same frame. Writes, in infer's schema:
  <arm>@tta4mix_<split>.jsonl  mixture: per coordinate, equal-weight mixture of the views' distributions (each
                               renormalised over its recorded values), median read; coordinates are fused
                               independently, then sorted so that x1 <= x2, y1 <= y2. Ruler models only.
  <arm>@tta4med_<split>.jsonl  box median: coordinate-wise median of the views' boxes.
A view without a parsed box (or without a distribution, for the mixture) is left out of that image's fusion; an image
with no usable view gets no box (IoU 0). Records keep the original view's answer plus every view's answer."""
import argparse, json
from pathlib import Path
import numpy as np
from .common import iou
from .paths import pred_dir

VIEW_NAMES = ["scale1.15", "scale0.85", "bright1.15"]


def load(p: Path):
    return {r["image_id"]: r for r in map(json.loads, open(p))}


def mixture_median(dists):
    """dists: list of [[value, p], ...] -> median value of the equal-weight mixture (each view renormalised)."""
    acc = np.zeros(1001)
    for top in dists:
        v = np.zeros(1001); b = np.array([t[0] for t in top]); q = np.array([t[1] for t in top], float)
        v[b] = q; acc += v / v.sum()
    acc /= acc.sum()
    return int(np.searchsorted(np.cumsum(acc), 0.5))


def fuse_split(arm, views, split, d, tag="tta4", sep="@median"):
    base = load(d / f"{arm}{sep}_{split}.jsonl")
    V = [base] + [load(d / f"{arm}{sep}~{v}_{split}.jsonl") for v in views]
    has_dist = any(isinstance(r.get("dist"), list) for r in base.values())   # digit models record no distribution
    ids = sorted(base)
    for k, vv in enumerate(V[1:]):
        assert set(vv) == set(ids), f"view {views[k]} {split}: {len(vv)} of {len(ids)} images"
    out = {"mix": [], "med": []}
    for i in ids:
        rs = [vv[i] for vv in V]; r0 = rs[0]; W, H = float(r0["W"]), float(r0["H"])
        boxes = [r["b_1000"] for r in rs if r.get("b_1000")]
        dists = [r["dist"] for r in rs if r.get("b_1000") and isinstance(r.get("dist"), list) and len(r["dist"]) == 4
                 and all("top" in s for s in r["dist"])]
        common = {"image_id": i, "W": r0["W"], "H": r0["H"], "size_class": r0.get("size_class"), "gt": r0["gt"],
                  "ans": r0.get("ans"), "ans_views": [r.get("ans") for r in rs], "n_views": len(boxes)}
        for rule in ("mix", "med"):
            k = None
            if rule == "med" and boxes:
                k = [float(np.median([b[j] for b in boxes])) for j in range(4)]
            if rule == "mix" and dists:
                k = [float(mixture_median([dd[j]["top"] for dd in dists])) for j in range(4)]
            if k is not None:
                x1, x2 = sorted((k[0], k[2])); y1, y2 = sorted((k[1], k[3])); k = [x1, y1, x2, y2]
                b = [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]
            else:
                b = None
            gt = [float(g) for g in (json.loads(r0["gt"]) if isinstance(r0["gt"], str) else r0["gt"])]
            out[rule].append({**common, "b_1000": k, "b": b, "iou": iou(b, gt), "split": split})
    for rule, name in (("mix", f"{tag}mix"), ("med", f"{tag}med")):
        if rule == "mix" and not has_dist:
            continue
        with open(d / f"{arm}@{name}_{split}.jsonl", "w") as f:
            for r in out[rule]:
                f.write(json.dumps(r) + "\n")
    m = lambda rows: 100 * np.mean([r["iou"] for r in rows])
    print(f"{arm} {split} n={len(ids)}: one view {100 * np.mean([float(base[i]['iou']) for i in ids]):.2f} | "
          f"mixture {(m(out['mix']) if has_dist else float('nan')):.2f} | box median {m(out['med']):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm"); ap.add_argument("--views", nargs="+", default=VIEW_NAMES)
    ap.add_argument("--dir", type=Path, default=pred_dir() / "screen")
    ap.add_argument("--sep", default="@median", help="file-name part between arm and split: @median for ruler models, '' for digits")
    ap.add_argument("--tag", default="tta4", help="output name: <arm>@<tag>mix / <arm>@<tag>med")
    ap.add_argument("--splits", nargs="+", default=["dev", "dev2"], help="full-data models: --splits dev test")
    a = ap.parse_args()
    for split in a.splits:
        fuse_split(a.arm, a.views, split, a.dir, a.tag, a.sep)


if __name__ == "__main__":
    main()
