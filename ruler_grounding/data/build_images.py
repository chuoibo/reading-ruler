#!/usr/bin/env python3
"""Derived training images under $DATA_DIR/derived/ (the training records point to them).

  upright/  486 train/val images whose JPEG carries a non-trivial EXIF orientation (splits/upright_images.txt).
            LlamaFactory opens training images with a plain Image.open and never applies the EXIF orientation, while
            the box labels are in the upright frame; these copies bake the orientation into the pixels
            (ImageOps.exif_transpose, RGB, JPEG quality 95, no EXIF), and the records point to them.
  crops/    2,777 crops around small and medium regions (splits/crop_windows.json: parent image, crop window
            x0 y0 w h in pixels). A crop enlarges the region 2, 2.5 or 3.5 times (file suffix _ms20, _ms25, _ms35),
            keeps the image's aspect ratio and the region's relative position; the record's box is already written in
            crop coordinates. The window rule is `crop_window` below (kept for reference; the shipped windows are
            used as they are). Crops are cut from the image as LlamaFactory sees it (upright copy where one exists),
            RGB, JPEG quality 95.

  python -m ruler_grounding.data.build_images [--workers 8]
"""
from __future__ import annotations
import argparse, json, math
from concurrent.futures import ThreadPoolExecutor
from ..paths import REPO, data_dir, vizwiz_dir

SPLITS = REPO / "splits"
# crop-window rule of the multi-scale crops: E = crop side / box side (geometric mean); small regions get E = 2.0 and
# 3.5, medium ones E = 2.5, large ones none
PLANS = {"small": [2.0, 3.5], "medium": [2.5], "large": []}
CONTAIN_PAD, MIN_SIDE_PX, MAX_AREA_FRAC = 1.15, 320, 0.8


def crop_window(W, H, bx1, by1, bx2, by2, E):
    """Return (x0, y0, w_c, h_c) in pixels, or None when the crop is pointless (s >= 1 or s^2 > 0.8)."""
    bw, bh = bx2 - bx1, by2 - by1
    s = max(E * math.sqrt((bw * bh) / (W * H)), CONTAIN_PAD * bw / W, CONTAIN_PAD * bh / H, MIN_SIDE_PX / min(W, H))
    if s >= 1.0 or s * s > MAX_AREA_FRAC:
        return None
    w_c, h_c = s * W, s * H
    cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2

    def place(c, b1, b2, span, side):
        u = c / span
        x0 = u * (span - side)
        m = min(0.02 * side, (side - (b2 - b1)) / 2 * 0.9)
        lo, hi = max(0.0, b2 + m - side), min(span - side, b1 - m)
        if hi < lo:  # box hugs an edge: relax the margin
            lo, hi = max(0.0, b2 - side), min(span - side, b1)
        if hi >= lo:
            x0 = min(max(x0, lo), hi)
        return min(max(x0, 0.0), span - side)  # image bounds always win

    x0, y0 = place(cx, bx1, bx2, W, w_c), place(cy, by1, by2, H, h_c)
    x0, y0 = int(round(x0)), int(round(y0))
    w_c, h_c = max(int(round(w_c)), 2), max(int(round(h_c)), 2)
    w_c, h_c = min(w_c, W - x0), min(h_c, H - y0)
    return x0, y0, w_c, h_c


def split_of(iid: str) -> str:
    return "val" if "_val_" in iid else "train"


def make_upright(iid: str):
    from PIL import Image, ImageOps
    dst = data_dir() / "derived/upright" / iid
    if dst.exists():
        return
    with Image.open(vizwiz_dir() / split_of(iid) / iid) as im:
        up = ImageOps.exif_transpose(im).convert("RGB")
    up.save(dst, format="JPEG", quality=95)


def make_crop(c):
    from PIL import Image
    dst = data_dir() / "derived/crops" / c["crop_image"]
    if dst.exists():
        return
    x0, y0, w, h = c["crop_xywh"]
    with Image.open(data_dir() / c["parent_image"]) as im:
        if c["parent_image"].startswith("vizwiz/") and im.getexif().get(274, 1) != 1:
            raise RuntimeError(f"unexpected EXIF orientation on {c['parent_image']}")
        im.convert("RGB").crop((x0, y0, x0 + w, y0 + h)).save(dst, quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for sub in ("upright", "crops"):
        (data_dir() / "derived" / sub).mkdir(parents=True, exist_ok=True)
    up = [l.strip() for l in (SPLITS / "upright_images.txt").read_text().splitlines() if l.strip()]
    crops = json.loads((SPLITS / "crop_windows.json").read_text())
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(make_upright, up))          # upright copies first: some crops are cut from them
        list(ex.map(make_crop, crops))
    print(f"upright copies: {len(up)}, crops: {len(crops)} -> {data_dir() / 'derived'}")


if __name__ == "__main__":
    main()
