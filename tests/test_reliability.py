"""CPU checks of the reliability reads and scores, the second box and the input floor (no model, no GPU)."""
import numpy as np
import pytest

from ruler_grounding import reliability as R
from ruler_grounding.reads import apply_view, digit_conf_summary
from ruler_grounding.second_box import alt_mode, candidates


def row(tops, c=None, W=1000, H=1000, gt=(100, 100, 300, 300), iou=0.9):
    return {"b_1000": [1, 2, 3, 4], "W": W, "H": H, "gt": list(gt), "iou": iou,
            "dist": [{"top": t, "c": (c or [0] * 4)[j]} for j, t in enumerate(tops)]}


def test_quantiles_and_width():
    top = [[v, 0.01] for v in range(100)]                      # uniform on 0..99
    assert R.quantiles(top, (0.05, 0.5, 0.95)) == [4, 49, 94]
    assert R.quantiles([[7, 1.0]], (0.05, 0.95)) == [7, 7]
    r = row([top, [[7, 1.0]], top, [[7, 1.0]]])
    assert R.interval(r) == [[4, 94], [7, 7], [4, 94], [7, 7]]
    assert R.width(r) == pytest.approx((90 + 0 + 90 + 0) / 4)
    assert np.isnan(R.width({"b_1000": None, "dist": None}))


def test_auroc_matches_pair_counting():
    rng = np.random.default_rng(1); s = rng.integers(0, 6, 200).astype(float); y = rng.random(200) < 0.3
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert R.auroc(s, y) == pytest.approx(brute)
    assert R.auroc([1, 2, 3], [False, False, True]) == 1.0
    assert np.isnan(R.auroc([1, 2], [True, True]))


def test_fill_missing_and_kept_shares():
    v = R.fill_missing([1.0, np.nan, 3.0]); assert v[1] == 4.0
    sig = np.arange(10.0); wrong = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], float)
    assert R.wrong_kept(sig, wrong, 0.5) == 0.0 and R.confident_half(sig, wrong) == 0.0
    assert R.use_threshold(sig, wrong, 6.0) == (70.0, pytest.approx(100 * 2 / 7))


def test_sgr_threshold_holds_target_and_is_stricter_than_empirical():
    rng = np.random.default_rng(0); n = 1000; sig = rng.random(n); wrong = (rng.random(n) < 0.3 * sig).astype(float)
    t_emp, t_sgr = R.threshold_empirical(sig, wrong, 10.0), R.threshold_sgr(sig, wrong, 10.0)
    assert t_sgr <= t_emp and R.use_threshold(sig, wrong, t_sgr)[1] <= 10.0
    assert R.threshold_sgr(sig, np.ones(n), 10.0) == -np.inf        # every box wrong: no threshold


def test_digit_signals():
    sure = [1.0] + [0.0] * 9; flat = [0.1] * 10
    c = {"lp": [-0.1, -0.2, -0.3, -0.4], "dig": [[sure, sure, sure], [sure], [flat, sure], [sure, flat]]}
    a, b, sp = R.digit_signals(c)
    assert a == pytest.approx(1.0)
    assert b == pytest.approx(np.log(10) * 10 + np.log(10) * 1, rel=1e-6)   # place values: tens of "x?" then units of "?x"
    assert R.digit_signal({"conf": c}) == pytest.approx(b) and np.isnan(R.digit_signal({"conf": None}))


def test_digit_conf_summary_splits_numbers():
    toks = ['{"', 'bbox_1000', '":', ' [', '12', ',', ' 3', '4', ',', ' 5', ',', ' 6', ']}']
    pd = [0.0] * 10
    pieces = [(t, -0.5, pd if any(ch.isdigit() for ch in t) and t != "bbox_1000" else None) for t in toks]
    s = digit_conf_summary(pieces)
    assert s["lp"] == [-0.5, -1.0, -0.5, -0.5] and [len(x) for x in s["dig"]] == [1, 2, 1, 1]


def test_coverage_and_calibration_error():
    top = [[v, 0.01] for v in range(100, 200)]
    r = row([top] * 4, gt=(150, 150, 150, 150))                # edge at the centre: inside every central interval
    C = R.coverage_levels(r); assert C.all()
    assert R.calibration_error(C[None]) == pytest.approx(100 * np.mean(1 - R.LEVELS))


def test_error_type_names():
    g = [10, 10, 20, 20]
    assert R.error_type([10, 10, 20, 20], g) == "right" and R.error_type([0, 0, 100, 100], g) == "too_large"
    assert R.error_type([12, 12, 14, 14], g) == "too_small" and R.error_type([50, 50, 60, 60], g) == "elsewhere"
    assert R.error_type(None, g) == "none"


def test_alt_mode_and_candidates():
    top = [[300, 0.85], [600, 0.10], [610, 0.05]]
    alt, far, win = alt_mode(top, 300)
    assert alt == 600 and far == pytest.approx(0.15) and win == pytest.approx(0.15)
    assert alt_mode([[300, 0.95], [600, 0.05]], 300) is None             # far probability below 8%
    assert alt_mode([[300, 0.85], [340, 0.15]], 300) is None             # within 50 ticks: not far
    d = [{"top": [[100, 1.0]], "c": 100}, {"top": top, "c": 300}, {"top": [[5, 0.7], [900, 0.3]], "c": 5}, {"top": [[1, 1.0]], "c": 1}]
    c = candidates(d)
    assert [x[1] for x in c] == [2, 1] and c[0][2] == 900                 # largest far probability first


def test_floor_view():
    from PIL import Image
    small, big = Image.new("RGB", (640, 480)), Image.new("RGB", (2000, 1500))
    w, h = apply_view(small, "minpix:2.0").size
    assert abs(w * h - 2e6) < 5e3 and abs(w / h - 640 / 480) < 0.01
    assert apply_view(big, "minpix:2.0").size == (2000, 1500)
    assert apply_view(small, "minpix:2.0+scale:0.5").size == (round(w * 0.5), round(h * 0.5))
