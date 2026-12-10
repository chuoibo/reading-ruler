#!/usr/bin/env python3
"""Second set of the paper: the VizWiz images of VQA-AnswerTherapy (Chen et al., ICCV 2023) that are in no split of the
grounding benchmark. Nothing is trained or chosen on it. -> $DATA_DIR/eval/at.json (1,499 images).

Inputs (see the README):
  $DATA_DIR/answertherapy/VizWiz_train.json, VizWiz_val.json   VQA-AnswerTherapy annotations, VizWiz part
  $DATA_DIR/vizwiz/vqa_train.json, vqa_val.json                VizWiz-VQA annotations (ten answers per question)
  $DATA_DIR/vizwiz/{train,val,test}_grounding.json             the grounding benchmark (its images are excluded)
  the images in $DATA_DIR/vizwiz/{train,val}/
Rule: AnswerTherapy train and val only (its test overlaps the benchmark test); the reference is the tight box of the
AnswerTherapy polygon of the VizWiz-VQA majority answer (answers lower-cased, spaces collapsed); questions whose
majority answer has no AnswerTherapy polygon are dropped. "single_grounding": AnswerTherapy's label that every answer
refers to the same region (1,199 images; 300 have several regions). Size class from the polygon's share of the image.
The kept ids must equal splits/at_ids.txt.

  python -m ruler_grounding.data.answertherapy
"""
from __future__ import annotations
import collections, json, re
import numpy as np
from ..paths import REPO, data_dir, vizwiz_dir
from .build_eval_refs import size_class

norm = lambda s: re.sub(r"\s+", " ", (s or "").lower().strip())


def poly_box(pts, W, H):
    a = np.array([[p["x"], p["y"]] for p in pts], float)
    if len(a) < 3:
        return None, 0.0
    x0, y0 = np.clip(a.min(0), 0, [W, H]); x1, y1 = np.clip(a.max(0), 0, [W, H])
    area = abs(np.dot(a[:, 0], np.roll(a[:, 1], -1)) - np.dot(a[:, 1], np.roll(a[:, 0], -1))) / 2
    return (None if x1 <= x0 or y1 <= y0 else [float(x0), float(y0), float(x1), float(y1)]), float(area)


def main():
    X, V = data_dir() / "answertherapy", vizwiz_dir()
    vq = {r["image"]: r for f in ("vqa_train.json", "vqa_val.json") for r in json.loads((V / f).read_text()) if r.get("answers")}
    seen = set()
    for s in ("train", "val", "test"):
        seen |= set(json.loads((V / f"{s}_grounding.json").read_text()))
    n = collections.Counter(); rows = []
    for fn in ("VizWiz_train.json", "VizWiz_val.json"):
        for r in json.loads((X / fn).read_text()):
            iid = r["image_id"]; n["all"] += 1
            if iid in seen or "_test_" in iid:
                n["in the benchmark"] += 1; continue
            v = vq.get(iid)
            if not v:
                n["no VizWiz-VQA answers"] += 1; continue
            maj = collections.Counter(norm(x["answer"]) for x in v["answers"]).most_common(1)[0][0]
            ans = [norm(x) for x in r["answers"]]
            if maj not in ans:
                n["majority answer without a polygon"] += 1; continue
            W, H = r["width"], r["height"]
            gt, area = poly_box(r["grounding_labels"][ans.index(maj)], W, H)
            if gt is None:
                n["bad polygon"] += 1; continue
            rows.append({"image_id": iid, "question": r["question"], "width": W, "height": H, "gt": gt,
                         "size_class": size_class(area / (W * H)), "majority_answer": maj,
                         "single_grounding": r["binary_label"] == "single"})
            n["kept"] += 1
    want = [l.strip() for l in (REPO / "splits/at_ids.txt").read_text().splitlines() if l.strip()]
    assert [r["image_id"] for r in rows] == want, "the kept images differ from splits/at_ids.txt"
    out = data_dir() / "eval"; out.mkdir(parents=True, exist_ok=True)
    (out / "at.json").write_text(json.dumps({"split": "at", "rows": rows}))
    print(dict(n), f"single grounding {sum(r['single_grounding'] for r in rows)}", "->", out / "at.json")


if __name__ == "__main__":
    main()
