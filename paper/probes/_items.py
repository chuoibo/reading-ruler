"""Probe items: the shipped lists in splits/probes/ hold image ids, groups and (answer probes) the index of the forced
answer among the image's crowd answers; everything else comes from the evaluation references (dev + dev2) and the
official annotations. -> [{image_id, W, H, gt, question, group[, answer]}]"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from ruler_grounding.infer import load_ref  # noqa: E402
from ruler_grounding.paths import vizwiz_dir  # noqa: E402


def load_items(path):
    ref = {r["image_id"]: r for sp in ("dev", "dev2") for r in load_ref(sp)}
    ann = {}
    for s in ("train", "val"):
        ann.update(json.loads((vizwiz_dir() / f"{s}_grounding.json").read_text()))
    out = []
    for it in json.loads(Path(path).read_text()):
        r = ref[it["image_id"]]; q = r["question"]
        if it.get("question_stripped"):
            q = q.strip()
        row = {"image_id": it["image_id"], "W": r["width"], "H": r["height"], "gt": r["gt"], "question": q, "group": it["group"]}
        if "answer_index" in it:
            a = ann[it["image_id"]]["answers"][it["answer_index"]]
            row["answer"] = a["answer"] if isinstance(a, dict) else a
        elif it.get("answer") == "most_common_answer":
            row["answer"] = ann[it["image_id"]]["most_common_answer"]
        out.append(row)
    return out
