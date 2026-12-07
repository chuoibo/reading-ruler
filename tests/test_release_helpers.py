"""CPU checks of the release helpers: reads, view fusion, scoring, the instruction and the data path mapping."""
import hashlib

import numpy as np
import pytest
import torch

from ruler_grounding.common import INSTRUCTION, INSTRUCTION_SHA12, load_instruction, parse_response, user_content
from ruler_grounding.data.build_train_sets import rewrite_path
from ruler_grounding.fuse_views import mixture_median
from ruler_grounding.metrics import agreement, cat, iou, mask_iou, mask_tables, size_of_box
from ruler_grounding.reads import VIEWS, parse_digits, pick


def test_instruction_hash():
    assert hashlib.sha256(INSTRUCTION.encode()).hexdigest()[:12] == INSTRUCTION_SHA12 == "c1bebe7fa62e"
    assert user_content(load_instruction(), "What is this?").endswith("\nQuestion: What is this?")


def test_pick_rules():
    p = torch.zeros(1001)
    p[100], p[500], p[510] = 0.4, 0.3, 0.3          # mode 100, median 500, heaviest 21-wide window around 500..510
    assert pick(p, "argmax") == 100
    assert pick(p, "median") == 500
    assert pick(p, "win:10") in (500, 510)
    assert pick(p, "winmean:10") == 505
    with pytest.raises(ValueError):
        pick(p, "mean")


def test_mixture_median():
    # views are renormalised before mixing: three views at 200, 300, 400 -> mixture median 300
    assert mixture_median([[[200, 0.5]], [[300, 0.2]], [[400, 0.9]]]) == 300
    # the median is the smallest value with cumulative mass >= 1/2
    assert mixture_median([[[200, 0.5]], [[300, 0.2], [400, 0.2]]]) == 200
    assert mixture_median([[[10, 1.0]]] * 4) == 10


def test_views_fixed():
    assert VIEWS == ["scale:1.15", "scale:0.85", "bright:1.15"]


def test_box_scoring():
    g = [0, 0, 100, 100]
    assert iou([0, 0, 100, 100], g) == 1.0
    assert iou(None, g) == 0.0
    assert abs(iou([0, 0, 50, 100], g) - 0.5) < 1e-9
    assert cat([0, 0, 50, 100], g) == "right"
    assert cat([-50, -50, 150, 150], g) == "too_big"
    assert cat([10, 10, 30, 30], g) == "too_small"
    assert cat([200, 200, 300, 300], g) == "elsewhere"
    assert cat(None, g) == "none"
    assert size_of_box([0, 0, 10, 10], 100, 100) == "small"
    assert size_of_box([0, 0, 40, 40], 100, 100) == "medium"
    assert size_of_box([0, 0, 50, 50], 100, 100) == "large"


def test_agreement():
    W, H = 400, 500   # annotator polygons are stored on a 400 x 500 canvas
    sq = lambda a, b: [{"x": a, "y": a}, {"x": b, "y": a}, {"x": b, "y": b}, {"x": a, "y": b}]
    meta = {"results_worker1": {"Answer_grounding": sq(0, 100)}, "results_worker2": {"Answer_grounding": sq(0, 90)}}
    assert agreement([0, 0, 100, 100], W, H, meta)[0] == "agree"
    meta["results_worker2"]["Answer_grounding"] = sq(200, 300)
    assert agreement([0, 0, 100, 100], W, H, meta)[0] == "disagree"
    assert agreement([0, 0, 50, 50], W, H, meta)[0] == "excl"
    assert agreement([0, 0, 100, 100], W, H, {})[0] == "excl"


def test_mask_iou():
    m = np.zeros((100, 100), bool); m[0:50, 0:50] = True
    cs, a = mask_tables(m)
    assert mask_iou([0, 0, 50, 50], cs, a, 100, 100) == 1.0
    assert abs(mask_iou([0, 0, 100, 50], cs, a, 100, 100) - 0.5) < 1e-9
    assert mask_iou(None, cs, a, 100, 100) == 0.0


def test_parse_outputs():
    ans, k, b = parse_digits('{"answer": "milk", "bbox_1000": [100, 200, 50, 400], "positive_points_1000": [[1, 2]]}', 1000, 500)
    assert ans == "milk" and k == [50, 200, 100, 400] and b == [50.0, 100.0, 100.0, 200.0]
    ans, k, b = parse_response('{"answer": "milk", "bbox_1000": [<coord_100>, <coord_200>, <coord_300>, <coord_400>]}', 1000, 500)
    assert ans == "milk" and k is not None and len(k) == 4


def test_rewrite_path():
    assert rewrite_path("data/train/VizWiz_train_00000001.jpg") == "vizwiz/train/VizWiz_train_00000001.jpg"
    assert rewrite_path("data/val/VizWiz_val_00000001.jpg") == "vizwiz/val/VizWiz_val_00000001.jpg"
    assert rewrite_path("outputs/vizwiz_upright_images/x.jpg") == "derived/upright/x.jpg"
    assert rewrite_path("outputs/vizwiz_multiscale_crops/images/c.jpg") == "derived/crops/c.jpg"
    with pytest.raises(ValueError):
        rewrite_path("/elsewhere/x.jpg")
