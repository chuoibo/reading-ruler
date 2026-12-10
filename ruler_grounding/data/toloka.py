#!/usr/bin/env python3
"""Second benchmark of the paper: Toloka VQA (Ustalov et al., WSDM Cup 2023). COCO photographs, a question, and one box
around the object that answers it; no answer text. Nothing is chosen on it.

Inputs: $DATA_DIR/toloka/train.csv and test_public.csv (columns image, width, height, left, top, right, bottom,
question; image = URL of the photograph) and the photographs in $DATA_DIR/toloka/images/<file name>. With --download
the script fetches only the photographs it needs (7,000 training rows and the 1,705 public test rows) from the URLs
in the CSV files. test_private.csv is not used.
Split: train.csv shuffled with random.Random(0); the first 6,000 valid rows are the training questions, the next 1,000
the dev questions (a row is valid when its box lies inside the image with positive area and its question is not
empty); test = all 1,705 rows of test_public.csv. The ids must equal splits/toloka_{train,dev}_ids.txt.
Coordinates: round(pixel / side * 1000), as in the VizWiz records. Writes
  $DATA_DIR/lf/toloka_digits.json   6,000 records, plain integers (configs/toloka/tA.yaml)
  $DATA_DIR/lf/toloka_dual.json     12,000 records: every question once with ruler tokens and once with plain integers
                                    plus the digit cue line (configs/toloka/tDual.yaml)
  $DATA_DIR/eval/toloka_dev.json, toloka_test.json   references (size class: box share of the image, 5% and 20%)
and registers the two training sets in $DATA_DIR/lf/dataset_info.json.

  python -m ruler_grounding.data.toloka [--download]
"""
from __future__ import annotations
import argparse, csv, json, random, urllib.request
from ..common import TOLOKA_INSTRUCTION, DIGIT_CUE
from ..paths import REPO, data_dir, lf_dir
from .build_eval_refs import size_class

N_TRAIN, N_DEV = 6000, 1000


def rows(name):
    R = []
    for r in csv.DictReader((data_dir() / "toloka" / name).open()):
        R.append({"image_id": r["image"].rsplit("/", 1)[1], "url": r["image"], "W": int(r["width"]), "H": int(r["height"]),
                  "question": r["question"].strip(),
                  "gt": [float(r["left"]), float(r["top"]), float(r["right"]), float(r["bottom"])]})
    return R


def img(r):
    return data_dir() / "toloka" / "images" / r["image_id"]


def fetch(r):
    p = img(r)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(r["url"], timeout=60) as resp:
            p.write_bytes(resp.read())


def valid(r):
    from PIL import Image, ImageOps
    with Image.open(img(r)) as im:
        assert ImageOps.exif_transpose(im).size == (r["W"], r["H"]), r["image_id"]
    x1, y1, x2, y2 = r["gt"]
    return 0 <= x1 < x2 <= r["W"] and 0 <= y1 < y2 <= r["H"] and len(r["question"]) > 0


def ticks(r):
    x1, y1, x2, y2 = r["gt"]; W, H = r["W"], r["H"]
    return [min(1000, max(0, int(round(v)))) for v in (x1 / W * 1000, y1 / H * 1000, x2 / W * 1000, y2 / H * 1000)]


def record(r, tokens: bool):
    out = '{"bbox_1000": [' + ", ".join(f"<coord_{v}>" if tokens else str(v) for v in ticks(r)) + "]}"
    return {"instruction": TOLOKA_INSTRUCTION, "input": f"Question: {r['question']}", "output": out,
            "images": [f"toloka/images/{r['image_id']}"]}


def ref(r):
    g = r["gt"]; share = (g[2] - g[0]) * (g[3] - g[1]) / (r["W"] * r["H"])
    return {"image_id": r["image_id"], "question": r["question"], "width": r["W"], "height": r["H"], "gt": g,
            "size_class": size_class(share), "image": f"toloka/images/{r['image_id']}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the needed photographs from the URLs in the CSV files")
    a = ap.parse_args()
    tr, te = rows("train.csv"), rows("test_public.csv")
    random.Random(0).shuffle(tr)
    keep = []
    for r in tr:
        if len(keep) == N_TRAIN + N_DEV:
            break
        if a.download:
            fetch(r)
        if valid(r):
            keep.append(r)
    for r in te:
        if a.download:
            fetch(r)
        assert valid(r), r["image_id"]   # the public test split is used whole
    train, dev = keep[:N_TRAIN], keep[N_TRAIN:]
    for name, R in (("train", train), ("dev", dev)):
        want = [l.strip() for l in (REPO / f"splits/toloka_{name}_ids.txt").read_text().splitlines() if l.strip()]
        assert [r["image_id"] for r in R] == want, f"the {name} questions differ from splits/toloka_{name}_ids.txt"
    lf = lf_dir(); lf.mkdir(parents=True, exist_ok=True)
    dual = []
    for r in train:
        d = record(r, False); d["instruction"] = TOLOKA_INSTRUCTION + DIGIT_CUE
        dual += [record(r, True), d]
    sets = {"toloka_digits": [record(r, False) for r in train], "toloka_dual": dual}
    for name, rs in sets.items():
        (lf / f"{name}.json").write_text(json.dumps(rs, ensure_ascii=False))
        print(f"{name}: {len(rs)} records")
    info_p = lf / "dataset_info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    info.update({n: {"file_name": f"{n}.json", "formatting": "alpaca",
                     "columns": {"prompt": "instruction", "query": "input", "response": "output", "images": "images"}} for n in sets})
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    out = data_dir() / "eval"; out.mkdir(parents=True, exist_ok=True)
    for split, R in (("toloka_dev", dev), ("toloka_test", te)):
        (out / f"{split}.json").write_text(json.dumps({"split": split, "rows": [ref(r) for r in R]}))
        print(f"{split}: {len(R)} questions -> {out / (split + '.json')}")


if __name__ == "__main__":
    main()
