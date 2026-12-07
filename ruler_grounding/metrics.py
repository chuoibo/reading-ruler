"""Scoring helpers: box IoU, size bins, error categories, question types, annotator agreement and mask IoU.

  box IoU      area of intersection / area of union of two pixel boxes (x1, y1, x2, y2); no box scores 0.
  size bins    reference box share of the frame: < 0.05 small, < 0.20 medium, else large.
  categories   right (IoU >= 0.5); too_big (contains >= 90% of the reference); too_small (>= 90% of it lies inside the
               reference); elsewhere (no overlap); partial (the rest); none (no box).
  agreement    the official region is one annotator's polygon (its box within 2 px of the official box); the image is
               "agree" if the other annotator's box has IoU >= 0.5 with the official box, "disagree" otherwise, and
               "excl" without two polygons or without a matching annotator.
  mask IoU     a box filled as a mask (edges rounded to pixels) against the official test answer mask.
"""
from __future__ import annotations
import re
import numpy as np


def ar(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    if not a or not b:
        return 0.0
    i = inter(a, b); u = ar(a) + ar(b) - i
    return i / u if u > 0 else 0.0


def cat(p, g):
    if not p:
        return "none"
    if iou(p, g) >= .5:
        return "right"
    it = inter(p, g)
    if it == 0:
        return "elsewhere"
    if it >= .9 * ar(g):
        return "too_big"
    if it >= .9 * ar(p):
        return "too_small"
    return "partial"


def bbox(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def qtype(q):
    q = q.lower()
    if re.search(r"\b(colou?r)\b", q):
        return "color"
    if re.search(r"(say|read|written|writing|text|words?|title|name of|brand|flavor|flavour|kind of|type of|what is the name)", q):
        return "text/name"
    if re.search(r"(expir|date|time|temperature|number|how much|how many|price|cost|calories|amount|dosage|setting|degrees|percent|code|weight|size)", q):
        return "number/date"
    if re.search(r"^(what is this|what'?s this|what is it|what is that|what'?s that|what am i holding|what is in|what'?s in)", q.strip()):
        return "what-is-this"
    return "other"


def size_of_box(gt, W, H):
    s = (gt[2] - gt[0]) * (gt[3] - gt[1]) / (float(W) * float(H))
    return "small" if s < .05 else ("medium" if s < .20 else "large")


def agreement(gt, W, H, meta_entry):
    """-> (agree | disagree | excl, the other annotator's box or None). meta_entry = {train,val}_metadata.json[image]."""
    wb = []
    for k in (1, 2):
        poly = (meta_entry or {}).get(f"results_worker{k}", {}).get("Answer_grounding") or []
        wb.append(bbox([(q["x"] * W / 400, q["y"] * H / 500) for q in poly]) if len(poly) >= 3 else None)
    if not all(wb):
        return "excl", None
    d = [max(abs(u - v) for u, v in zip(w, gt)) for w in wb]; win = int(d[1] < d[0]); oth = wb[1 - win]
    if d[win] > 2.0:
        return "excl", None
    return ("agree" if iou(oth, gt) >= .5 else "disagree"), oth


def mask_tables(mask):
    """mask: bool array [H, W] -> (summed-area table, mask area) for mask_iou."""
    cs = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int64); cs[1:, 1:] = mask.cumsum(0).cumsum(1)
    return cs, int(mask.sum())


def mask_iou(b, cs, a, Wm, Hm):
    """IoU between box b (pixels, filled, edges rounded) and the mask behind (cs, a); Wm, Hm = mask width, height."""
    if not b:
        return 0.0
    x1, y1 = max(0, int(np.rint(b[0]))), max(0, int(np.rint(b[1]))); x2, y2 = min(Wm, int(np.rint(b[2]))), min(Hm, int(np.rint(b[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter_ = cs[y2, x2] - cs[y1, x2] - cs[y2, x1] + cs[y1, x1]; u = (x2 - x1) * (y2 - y1) + a - inter_
    return float(inter_ / u) if u else 1.0


def load_mask(path):
    from PIL import Image
    return np.array(Image.open(path).convert("L")) > 127
