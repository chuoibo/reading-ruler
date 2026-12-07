#!/usr/bin/env python3
"""Sidecar for the annotator-scaled target (`coord_annot_file` of the Ann and sDualAnn configurations).

For every training record (token format) it stores, per box edge, the signed gap in ticks of the record's own frame
(original image or crop) between the annotator whose polygon was NOT selected as the official region and the official
one, plus the IoU of the two annotators' boxes. The loss looks a sample up by the tuple of all coordinate values of its
target (box + points). Records without two annotator polygons, whose official box matches neither annotator within
2 px, whose image is an upright copy, or whose key collides with another record get no entry (plain target).

  python -m ruler_grounding.data.annot_sidecar full_tokens.json annot_full.json       (files in $DATA_DIR/lf)
  python -m ruler_grounding.data.annot_sidecar screen_tokens.json annot_screen.json
"""
import collections, json, re, sys
from pathlib import Path
from ..paths import REPO, lf_dir, vizwiz_dir


def bbox(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def build(D, crops, meta, gts):
    side, stats = {}, dict(n=0, ok=0, collide=0, nometa=0, gt_mismatch=0, agree=0, maxdiff=[])
    for r in D:
        stats["n"] += 1
        outp = r["output"]
        bins = [int(x) for x in re.findall(r"<coord_(\d+)>", outp)]
        img = Path(r["images"][0]).name
        if img in crops:
            m = crops[img]; parent = Path(m["parent_image"]); cx, cy, cw, ch = m["crop_xywh"]
        else:
            parent = Path(r["images"][0]); cx = cy = 0; cw = ch = None
        split = parent.parent.name; pid = parent.name   # vizwiz/<train|val>/<id>; derived/upright/<id> has no entry
        if split not in meta or pid not in meta[split] or pid not in gts[split]:
            stats["nometa"] += 1; continue
        g = gts[split][pid]; W, H = g["width"], g["height"]
        if cw is None:
            cw, ch = W, H
        off = bbox([(p["x"], p["y"]) for p in g["answer_grounding"]])
        wb = []
        for k in (1, 2):
            poly = meta[split][pid].get(f"results_worker{k}", {}).get("Answer_grounding") or []
            if len(poly) < 3:
                wb.append(None); continue
            wb.append(bbox([(p["x"] * W / 400, p["y"] * H / 500) for p in poly]))
        if wb[0] is None or wb[1] is None:
            stats["nometa"] += 1; continue
        d = [max(abs(a - b) for a, b in zip(w, off)) for w in wb]
        win = int(d[1] < d[0]); other = wb[1 - win]
        if d[win] > 2.0:
            stats["gt_mismatch"] += 1; continue

        def to_frame(b):  # float ticks in the record's frame, not clipped
            return [(b[0] - cx) / cw * 1000, (b[1] - cy) / ch * 1000, (b[2] - cx) / cw * 1000, (b[3] - cy) / ch * 1000]

        of, gf = to_frame(other), to_frame(off)
        # signed gap "other annotator - official" per edge, in ticks; the loss adds it to the label's own values, so the
        # 1-2 tick difference between this conversion and the one that produced the labels cancels out
        dlt = [int(round(a - b)) for a, b in zip(of, gf)]
        stats["maxdiff"].append(max(abs(int(round(a)) - b) for a, b in zip(gf, bins[:4])))
        key = ",".join(map(str, bins))
        if key in side:
            stats["collide"] += 1; side[key] = None; continue
        ag = iou(wb[0], wb[1])
        side[key] = {"d": dlt, "iou": round(ag, 4)}
        stats["ok"] += 1; stats["agree"] += ag >= 0.5
    side = {k: v for k, v in side.items() if v is not None}
    md = stats.pop("maxdiff")
    stats["official_vs_label_maxdiff_hist"] = dict(sorted(collections.Counter(min(x, 6) for x in md).items()))
    return side, stats


def main():
    src, out = lf_dir() / sys.argv[1], lf_dir() / sys.argv[2]
    D = json.loads(src.read_text())
    crops = {m["crop_image"]: m for m in json.loads((REPO / "splits/crop_windows.json").read_text())}
    meta, gts = {}, {}
    for split in ("train", "val"):
        meta[split] = json.loads((vizwiz_dir() / f"{split}_metadata.json").read_text())
        gts[split] = json.loads((vizwiz_dir() / f"{split}_grounding.json").read_text())
    side, stats = build(D, crops, meta, gts)
    out.write_text(json.dumps(side))
    print(json.dumps(stats), "| written", len(side), "->", out)


if __name__ == "__main__":
    main()
