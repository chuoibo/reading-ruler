#!/usr/bin/env python3
"""Screen configuration sAug2 ("digit copy replaced by crops"): the second pass over the digit-copy screen set shows
random crops instead of repeats. For every record of the source dataset (token and digit formats, originals and multi-scale crops) write one random crop
that contains the whole bbox and every positive point: crop scale s ~ U(SMIN, SMAX) of the frame (aspect kept), random
placement; coordinates re-normalised to the crop (same arithmetic as the multi-scale crops); negative
points outside the crop dropped; a record that keeps none of its negatives is re-drawn (20 tries), else repeated as is.
Output = source records + augmented records, trained for ONE epoch (= sDual2's steps, same LR schedule). Crop images
go to $DATA_DIR/derived/aug_views.
  python -m ruler_grounding.data.aug_view [--src screen_dual.json --dst screen_dualaug.json]"""
from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from PIL import Image

from ..paths import data_dir, lf_dir

REPO = data_dir()   # image paths in the records are relative to $DATA_DIR
DATA = lf_dir()
COORD = re.compile(r"<coord_(\d+)>")
KEYS = ("bbox_1000", "positive_points_1000", "negative_points_1000")


def parse(out: str):
    tok = "<coord_" in out
    obj = json.loads(COORD.sub(lambda m: m.group(1), out))
    return obj, tok


def emit(obj, tok: bool) -> str:
    c = (lambda v: f"<coord_{v}>") if tok else (lambda v: str(v))
    pts = lambda ps: "[" + ", ".join(f"[{c(x)}, {c(y)}]" for x, y in ps) + "]"
    return ('{"answer": ' + json.dumps(obj["answer"], ensure_ascii=False) + ', "bbox_1000": [' + ", ".join(c(v) for v in obj["bbox_1000"])
            + "]" + ', "positive_points_1000": ' + pts(obj["positive_points_1000"]) + ', "negative_points_1000": ' + pts(obj["negative_points_1000"])
            + (', "polygon_1000": ' + pts(obj["polygon_1000"]) if obj.get("polygon_1000") else "") + "}")


def to_crop(k, span, origin, cspan):
    return int(round((k / 1000.0 * span - origin) / cspan * 1000.0))


def augment(rec, rng, smin, smax, img_dir, tag):
    p = REPO / rec["images"][0]
    im = Image.open(p)
    W, H = im.size
    obj, tok = parse(rec["output"])
    bb = obj["bbox_1000"]
    xs = [bb[0], bb[2]] + [x for x, _ in obj["positive_points_1000"]]
    ys = [bb[1], bb[3]] + [y for _, y in obj["positive_points_1000"]]
    lo_x, hi_x = min(xs) / 1000 * W, max(xs) / 1000 * W
    lo_y, hi_y = min(ys) / 1000 * H, max(ys) / 1000 * H
    for _ in range(20):
        s = rng.uniform(smin, smax)
        wc, hc = s * W, s * H
        if wc < (hi_x - lo_x) * 1.05 or hc < (hi_y - lo_y) * 1.05:
            continue
        x0 = rng.uniform(max(0.0, hi_x - wc), min(lo_x, W - wc)) if min(lo_x, W - wc) >= max(0.0, hi_x - wc) else None
        y0 = rng.uniform(max(0.0, hi_y - hc), min(lo_y, H - hc)) if min(lo_y, H - hc) >= max(0.0, hi_y - hc) else None
        if x0 is None or y0 is None:
            continue
        x0, y0, wc, hc = int(x0), int(y0), int(round(wc)), int(round(hc))
        wc, hc = min(wc, W - x0), min(hc, H - y0)
        nb = [to_crop(bb[0], W, x0, wc), to_crop(bb[1], H, y0, hc), to_crop(bb[2], W, x0, wc), to_crop(bb[3], H, y0, hc)]
        npos = [[to_crop(x, W, x0, wc), to_crop(y, H, y0, hc)] for x, y in obj["positive_points_1000"]]
        nneg = [[to_crop(x, W, x0, wc), to_crop(y, H, y0, hc)] for x, y in obj["negative_points_1000"]]
        nneg = [q for q in nneg if 0 <= q[0] <= 1000 and 0 <= q[1] <= 1000]
        if not all(0 <= v <= 1000 for v in nb) or not all(0 <= v <= 1000 for q in npos for v in q):
            continue
        if not (nb[2] > nb[0] and nb[3] > nb[1]):
            continue
        if obj["negative_points_1000"] and not nneg:
            continue
        name = f"{Path(rec['images'][0]).stem}_{tag}.jpg"
        im.convert("RGB").crop((x0, y0, x0 + wc, y0 + hc)).save(img_dir / name, quality=95)
        new = dict(rec)
        extra = {}
        if obj.get("polygon_1000"):  # polygon target (inside the box, so inside the crop); clamp rounding spill
            extra["polygon_1000"] = [[min(max(to_crop(x, W, x0, wc), 0), 1000), min(max(to_crop(y, H, y0, hc), 0), 1000)] for x, y in obj["polygon_1000"]]
        new["output"] = emit({**obj, "bbox_1000": nb, "positive_points_1000": npos, "negative_points_1000": nneg, **extra}, tok)
        new["images"] = [str((img_dir / name).relative_to(REPO))]
        return new, s
    return dict(rec), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="screen_dual.json"); ap.add_argument("--dst", default="screen_dualaug.json")
    ap.add_argument("--smin", type=float, default=0.55); ap.add_argument("--smax", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261206); ap.add_argument("--img-dir", default="derived/aug_views")
    ap.add_argument("--keep-source", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N records only (smoke test; output not for training)")
    a = ap.parse_args()
    src = json.loads((DATA / a.src).read_text())
    if a.limit:
        src = src[: a.limit]
    img_dir = REPO / a.img_dir; img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    aug, scales, rep = [], [], 0
    for i, r in enumerate(src):
        new, s = augment(r, rng, a.smin, a.smax, img_dir, f"aug{i:05d}")
        aug.append(new); rep += s is None
        if s is not None: scales.append(s)
    out = (src if a.keep_source else []) + aug
    tmp = DATA / (a.dst + ".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False)); tmp.rename(DATA / a.dst)
    print(f"src {len(src)} -> out {len(out)}; augmented {len(src) - rep}, repeated {rep}; mean scale {sum(scales) / max(len(scales), 1):.3f}")


if __name__ == "__main__":
    main()
