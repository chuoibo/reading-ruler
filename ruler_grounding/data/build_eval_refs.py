#!/usr/bin/env python3
"""Evaluation references: $DATA_DIR/eval/{test,dev,dev2}.json, one row per image
{image_id, question, width, height, gt (reference box, pixels, x1 y1 x2 y2), size_class}.

  test  all 2,373 images of test_grounding.json; gt = tight box of the official answer mask (vizwiz/gt/<id>.png,
        pixels > 0, [xmin, ymin, xmax + 1, ymax + 1]); size class from the mask's share of the frame.
  dev   the 1,000 held-out train/val images of splits/dev_ids.txt; gt = tight box of the official polygon
        (answer_grounding of {train,val}_grounding.json, the larger of the two annotators' regions), not clipped.
  dev2  the 2,000 images of splits/dev2_ids.txt (train/val images that no screen configuration sees in any form and
        that are not in dev); gt = the same polygon box clipped to the frame.
Size classes (analysis only): share of the frame < 0.05 small, < 0.20 medium, else large; the polygon share uses the
shoelace area. Table 1 recomputes the size of every image from its gt box (paper/scripts/t1_full.py).

  python -m ruler_grounding.data.build_eval_refs
"""
from __future__ import annotations
import json
import numpy as np
from ..paths import REPO, data_dir, vizwiz_dir

SPLITS = REPO / "splits"


def size_class(share: float) -> str:
    return "small" if share < 0.05 else ("medium" if share < 0.20 else "large")


def shoelace(poly) -> float:
    x = np.array([q["x"] for q in poly]); y = np.array([q["y"] for q in poly])
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def poly_box(poly):
    return [min(q["x"] for q in poly), min(q["y"] for q in poly), max(q["x"] for q in poly), max(q["y"] for q in poly)]


def test_rows():
    from PIL import Image
    V = vizwiz_dir(); meta = json.loads((V / "test_grounding.json").read_text()); rows = []
    for iid in sorted(meta):
        m = np.array(Image.open(V / "gt" / iid.replace(".jpg", ".png")))
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.nonzero(m > 0)
        gt = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        rows.append({"image_id": iid, "question": meta[iid]["question"], "width": int(meta[iid]["width"]),
                     "height": int(meta[iid]["height"]), "gt": gt, "size_class": size_class(float((m > 0).sum()) / m.size)})
    return rows


def trainval_rows(ids, clip: bool):
    V = vizwiz_dir(); ann = {}
    for s in ("train", "val"):
        ann.update(json.loads((V / f"{s}_grounding.json").read_text()))
    rows = []
    for iid in ids:
        a = ann[iid]; W, H = int(a["width"]), int(a["height"]); p = a["answer_grounding"]; gt = poly_box(p)
        if clip:
            gt = [min(max(gt[0], 0), W), min(max(gt[1], 0), H), min(max(gt[2], 0), W), min(max(gt[3], 0), H)]
        rows.append({"image_id": iid, "question": a["question"], "width": W, "height": H, "gt": gt,
                     "size_class": size_class(shoelace(p) / (W * H))})
    return rows


def read_ids(name):
    return [l.strip() for l in (SPLITS / name).read_text().splitlines() if l.strip()]


def main():
    out = data_dir() / "eval"; out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("dev", trainval_rows(read_ids("dev_ids.txt"), clip=False)),
                        ("dev2", trainval_rows(read_ids("dev2_ids.txt"), clip=True)),
                        ("test", test_rows())):
        (out / f"{split}.json").write_text(json.dumps({"split": split, "rows": rows}))
        sizes = {s: sum(r["size_class"] == s for r in rows) for s in ("small", "medium", "large")}
        print(f"{split}: {len(rows)} images {sizes} -> {out / (split + '.json')}")


if __name__ == "__main__":
    main()
