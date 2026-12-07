#!/usr/bin/env python3
"""Screen configuration sPL2, step 2: pseudo-labelled records from the teacher file (pl_teacher.py).
Keep parseable answers, rank by teacher confidence (mean over the four box coordinates of the mass within +-5 values of
the emitted value), keep the top N; answer := human majority answer (VizWiz-VQA, >= 3 of 10 workers); box and
points := the teacher's. Each kept image gives a token record and a digit record (same instruction strings as
screen_dual). Pseudo records are shown uncropped (--aug restores random crops, scale 0.55-0.95). Rows re-decoded with
the human answer forced (--teacher-forced) replace their originals.
Output = the labelled digit-copy screen set (4,700) + the pseudo set, trained ONE epoch.
  python -m ruler_grounding.data.pl_data --teacher $DATA_DIR/pl/sDual2_teacher.jsonl \
      --teacher-forced $DATA_DIR/pl/sDual2_teacher_forced.jsonl --n 2350"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from .aug_view import DATA, REPO, parse, emit, augment

from ..common import DIGIT_CUE as CUE


def confidence(dist):
    out = []
    for d in dist[:4]:
        c = d["c"]; out.append(sum(p for b, p in d["top"] if abs(b - c) <= 5))
    return sum(out) / len(out) if len(out) == 4 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True); ap.add_argument("--n", type=int, default=2350)
    ap.add_argument("--src", default="screen_dual.json"); ap.add_argument("--dst", default="screen_dualpl.json")
    ap.add_argument("--seed", type=int, default=20261207); ap.add_argument("--img-dir", default="derived/pl_views")
    ap.add_argument("--aug", action="store_true", help="random crops on the pseudo records (off in the paper's sPL2)")
    ap.add_argument("--no-aug", action="store_true", help="kept for old command lines; crops are off unless --aug")
    ap.add_argument("--teacher-forced", type=Path, default=None,
                    help="rows re-decoded with the human answer forced (pl_teacher --redo-from); they replace the same image_id")
    a = ap.parse_args()
    forced = {}
    if a.teacher_forced:
        forced = {json.loads(l)["image_id"]: json.loads(l) for l in a.teacher_forced.open()}
        print(f"forced-answer rows: {len(forced)}")
    src = json.loads((DATA / a.src).read_text())
    tok_ins = next(r["instruction"] for r in src if "<coord_" in r["output"])
    dig_ins = next(r["instruction"] for r in src if "<coord_" not in r["output"])
    assert dig_ins == tok_ins + CUE
    cand = []
    n_sub = 0
    for l in a.teacher.open():
        r = json.loads(l)
        if r["image_id"] in forced:
            r = forced[r["image_id"]]; n_sub += 1
        try:
            obj, tok = parse(r["raw"].strip())
        except Exception:
            continue
        bb = obj.get("bbox_1000")
        if not tok or not bb or len(bb) != 4 or not (bb[2] > bb[0] and bb[3] > bb[1]) or len(r.get("dist") or []) < 4:
            continue
        if not obj.get("positive_points_1000") or "negative_points_1000" not in obj:
            continue
        obj["answer"] = r["answer"]
        cand.append((confidence(r["dist"]), r, obj))
    cand.sort(key=lambda t: -t[0])
    if forced:
        nf = sum(1 for _, r, _ in cand if r.get("forced_answer"))
        print(f"substituted {n_sub} rows by their forced-answer re-decode; parseable candidates {len(cand)} (forced {nf})")
    keep = cand[: a.n]
    print(f"teacher rows parsed {len(cand)}; keep {len(keep)}; confidence kept min {keep[-1][0]:.3f}, dropped max {cand[a.n][0] if len(cand) > a.n else float('nan'):.3f}")
    img_dir = REPO / a.img_dir; img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed); pl, rep = [], 0
    for i, (c, r, obj) in enumerate(keep):
        img = f"vizwiz/{r['split']}/{r['image_id']}"
        for fmt, ins in (("tok", tok_ins), ("dig", dig_ins)):
            rec = {"instruction": ins, "input": f"Question: {r['question']}", "output": emit(obj, fmt == "tok"), "images": [img]}
            if a.aug and not a.no_aug:
                rec, s = augment(rec, rng, 0.55, 0.95, img_dir, f"pl{i:05d}{fmt}"); rep += s is None
            pl.append(rec)
    out = src + pl
    tmp = DATA / (a.dst + ".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False)); tmp.rename(DATA / a.dst)
    print(f"labelled {len(src)} + pseudo {len(pl)} (not cropped: {rep}) = {len(out)} -> {a.dst}")


if __name__ == "__main__":
    main()
