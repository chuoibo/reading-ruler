#!/usr/bin/env python3
"""LlamaFactory training sets under $DATA_DIR/lf/ and their dataset_info.json.

Input: the training records (alpaca format, 9,402 records: 6,625 train+val images outside the dev holdout + 2,777
crops; coordinates written as ruler tokens; one fixed instruction). Their targets carry the answer (the crowd's most
common answer), the box in ticks of the upright frame (or of the crop) and two short point sets from an earlier output
format. See the README (Data preparation) for where to get the file and its sha256.

Written (record order is kept everywhere; image paths are rewritten to be relative to $DATA_DIR):
  full_tokens.json      the records as they are                                      (Ruler rows of Table 1)
  full_digits.json      every <coord_k> written as the integer k, nothing else changed (Digits rows)
  full_dual.json        full_tokens + full_digits with one extra instruction line (DIGIT_CUE)   (digit-copy recipe)
  screen_tokens.json    the screen quarter: records sorted(random.Random(0).sample(range(9402), 2350))
  screen_digits.json    the same records from full_digits
  screen_dual.json      screen_tokens + screen_digits with the cue line
  screen_dualdup.json   screen_dual twice (the second run of the digit-copy recipe: one pass over a doubled file)
  dataset_info.json     every name above plus screen_dualaug / screen_dualpl / screen_dualansx (built by aug_view.py,
                        pl_data.py, ansx_view.py)

  python -m ruler_grounding.data.build_train_sets --records <train_records_v1.json>
"""
from __future__ import annotations
import argparse, hashlib, json, random, re
from ..common import INSTRUCTION_SHA12, DIGIT_CUE
from ..paths import REPO, lf_dir

COORD = re.compile(r"<coord_(\d+)>")
RECORDS_SHA256 = "d4b6dcec7d6df895fe852f8679d832ce656453f1a6d5dce5df368c09346359b3"   # released training records
N_RECORDS, N_SCREEN, SCREEN_SEED = 9402, 2350, 0
NAMES = ["full_tokens", "full_digits", "full_dual", "screen_tokens", "screen_digits", "screen_dual", "screen_dualdup",
         "screen_dualaug", "screen_dualpl", "screen_dualansx"]
# image path prefixes of the source records -> paths relative to $DATA_DIR
PREFIXES = (("data/train/", "vizwiz/train/"), ("data/val/", "vizwiz/val/"),
            ("outputs/vizwiz_upright_images/", "derived/upright/"),
            ("outputs/vizwiz_multiscale_crops/images/", "derived/crops/"))


def rewrite_path(p: str) -> str:
    for a, b in PREFIXES:
        if p.startswith(a):
            return b + p[len(a):]
    if p.startswith(("vizwiz/", "derived/")):
        return p
    raise ValueError(f"unexpected image path {p!r}")


def to_digits(r):
    out = COORD.sub(lambda m: m.group(1), r["output"])
    assert "<coord_" not in out
    j = json.loads(out)  # the digit target carries the same values in the same order
    vals = list(j["bbox_1000"]) + [v for k in ("positive_points_1000", "negative_points_1000")
                                   for p in j.get(k, []) for v in p]
    assert vals == [int(x) for x in COORD.findall(r["output"])], r["output"]
    return {**r, "output": out}


def screen_indices():
    idx = sorted(random.Random(SCREEN_SEED).sample(range(N_RECORDS), N_SCREEN))
    shipped = [int(l) for l in (REPO / "splits/screen_record_indices.txt").read_text().split()]
    assert idx == shipped, "screen indices differ from splits/screen_record_indices.txt"
    return idx


def entry(name):
    return {"file_name": f"{name}.json", "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "images": "images"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, help="training records (token format, 9,402 rows)")
    a = ap.parse_args()
    raw = open(a.records, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != RECORDS_SHA256:
        print(f"warning: sha256 of {a.records} is {sha}, the released file has {RECORDS_SHA256}")
    rows = json.loads(raw)
    assert len(rows) == N_RECORDS, len(rows)
    ins = {r["instruction"] for r in rows}
    assert len(ins) == 1 and hashlib.sha256(ins.pop().encode()).hexdigest()[:12] == INSTRUCTION_SHA12
    tok = [{**r, "images": [rewrite_path(p) for p in r["images"]]} for r in rows]
    dig = [to_digits(r) for r in tok]
    cue = lambda rs: [{**r, "instruction": r["instruction"] + DIGIT_CUE} for r in rs]
    idx = screen_indices()
    s_tok, s_dig = [tok[i] for i in idx], [dig[i] for i in idx]
    s_dual = [dict(r) for r in s_tok] + cue(s_dig)
    sets = {"full_tokens": tok, "full_digits": dig, "full_dual": [dict(r) for r in tok] + cue(dig),
            "screen_tokens": s_tok, "screen_digits": s_dig, "screen_dual": s_dual, "screen_dualdup": s_dual + s_dual}
    out = lf_dir(); out.mkdir(parents=True, exist_ok=True)
    for name, rs in sets.items():
        (out / f"{name}.json").write_text(json.dumps(rs, ensure_ascii=False))
        print(f"{name}: {len(rs)} records")
    info_p = out / "dataset_info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    info.update({n: entry(n) for n in NAMES})
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print("registered", len(NAMES), "datasets in", info_p)


if __name__ == "__main__":
    main()
