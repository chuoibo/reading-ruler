"""Reliability of a box from the pass that wrote it: the ruler's quantile reads, the digit strings' token confidence,
and how they are scored (Sect. 4 and 5 of the paper). CPU only; every function works on prediction rows of
ruler_grounding.infer.

Ruler (rows with "dist", the four recorded coordinate distributions):
  quantiles(top, qs)    Q(q) of one coordinate distribution: the smallest value whose cumulative probability reaches q
  interval(row)         the four 90% intervals [Q(0.05), Q(0.95)] in ticks
  width(row)            W = mean width of the four 90% intervals (ticks); NaN if the row has no distribution
Digit strings (rows with "conf", from infer --digit-conf):
  digit_signals(conf)   (a) -sum log p of the box's digit tokens, (b) place-aware digit entropy: sum over numbers and
                        digit positions of the entropy of the ten-digit distribution times the place value (100, 10, 1),
                        (c) place-aware spread (ticks); the paper's digit signal is (b)
  digit_signal(row)     (b), NaN if the row has no confidence
Scoring (target: a wrong box, IoU < 0.5; a larger signal means less confident):
  auroc, fill_missing (a box without a signal counts as the least confident), wrong_kept (share of wrong boxes among
  the most confident share c), threshold_sgr (selection with guaranteed risk, Geifman and El-Yaniv 2017, fixed on dev),
  threshold_empirical, use_threshold, coverage_levels / calibration_error (central intervals on right boxes),
  error_type (right, too_large, too_small, partial, elsewhere), boot_idx (image bootstrap indices, seed 0).
"""
from __future__ import annotations
import math
import numpy as np

LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)   # nominal levels of the calibration error
DELTA = 0.10                                     # SGR: the threshold holds the target with probability 1 - DELTA


# ----------------------------------------------------------------------------------------------- ruler reads
def has_dist(r) -> bool:
    d = r.get("dist") or []
    return bool(r.get("b_1000")) and len(d) >= 4 and all("top" in x for x in d[:4])


def quantiles(top, qs):
    """top = [[value, p], ...] (the recorded bins), qs ascending -> [Q(q) for q in qs]."""
    tb = sorted((int(b), float(p)) for b, p in top); tot = sum(p for _, p in tb); out = []; acc = 0.0; j = 0
    for q in qs:
        while j < len(tb) - 1 and acc + tb[j][1] / tot < q:
            acc += tb[j][1] / tot; j += 1
        out.append(tb[j][0])
    return out


def interval(r, level: float = 0.90):
    """[[Q(lo), Q(hi)] for the four box coordinates], central interval at `level`; None without distributions."""
    if not has_dist(r):
        return None
    a = (1 - level) / 2
    return [quantiles(x["top"], (a, 1 - a)) for x in r["dist"][:4]]


def width(r) -> float:
    """W: mean width of the four 90% intervals, in ticks of the 0..1000 ruler."""
    iv = interval(r)
    return float(np.mean([hi - lo for lo, hi in iv])) if iv is not None else float("nan")


# ----------------------------------------------------------------------------------------------- digit strings
def digit_signals(c):
    """conf = {"lp": [4 floats], "dig": [4 lists of ten-digit vectors]} -> (a, b, c), see the module docstring."""
    a = -float(sum(c["lp"])); b = 0.0; sp = []
    for num in c["dig"]:
        n = len(num); var = 0.0
        for k, pd in enumerate(num):
            p = np.array(pd, float); p = p / max(p.sum(), 1e-9); place = 10 ** (n - 1 - k)
            b += float(-(p * np.log(p + 1e-12)).sum()) * place
            m = float((p * np.arange(10)).sum()); var += place ** 2 * float((p * (np.arange(10) - m) ** 2).sum())
        sp.append(math.sqrt(var))
    return a, b, float(np.mean(sp)) if sp else 0.0


def digit_signal(r) -> float:
    c = r.get("conf")
    ok = isinstance(c, dict) and len(c.get("lp", [])) == 4 and len(c.get("dig", [])) == 4
    return digit_signals(c)[1] if ok else float("nan")


def signal(r) -> float:
    """The one-pass signal of the model that wrote the row: W for the ruler, the place-aware digit entropy for digits."""
    return width(r) if r.get("dist") else digit_signal(r)


# ----------------------------------------------------------------------------------------------- scoring
def fill_missing(v):
    v = np.asarray(v, float)
    return np.where(np.isnan(v), np.nanmax(v) + 1.0, v) if np.isnan(v).any() else v


def auroc(score, y) -> float:
    """Area under the ROC curve of `score` for the positive class y (ties get the average rank)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    o = np.argsort(score, kind="mergesort"); s = score[o]; r = np.arange(1, len(s) + 1, dtype=float); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2; i = j + 1
    rk = np.empty(len(s)); rk[o] = r
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def boot_idx(n: int, B: int = 2000, seed: int = 0):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def wrong_kept(sig, wrong, coverage: float) -> float:
    """Share of wrong boxes among the `coverage` most confident boxes (smallest signal first)."""
    sig, wrong = np.asarray(sig, float), np.asarray(wrong, float)
    o = np.argsort(sig, kind="mergesort")[: int(round(coverage * len(sig)))]
    return float(wrong[o].mean())


def confident_half(sig, wrong) -> float:
    """Wrong boxes (%) in the more confident half (Table 1, last column)."""
    sig, wrong = np.asarray(sig, float), np.asarray(wrong, float)
    return 100 * float(wrong[np.argsort(sig, kind="mergesort")[: len(wrong) // 2]].mean())


def threshold_empirical(sig, wrong, target_pct: float, min_keep: float = 0.05) -> float:
    """Largest threshold whose kept share (at least min_keep) has at most target_pct % wrong boxes; -inf if none."""
    sig, wrong = np.asarray(sig, float), np.asarray(wrong, float)
    o = np.argsort(sig, kind="mergesort"); share = np.cumsum(wrong[o]) / np.arange(1, len(wrong) + 1)
    ok = np.where(share <= target_pct / 100)[0]; ok = ok[ok >= int(min_keep * len(wrong)) - 1]
    return float(sig[o][ok.max()]) if len(ok) else -np.inf


def threshold_sgr(sig, wrong, target_pct: float, delta: float = DELTA) -> float:
    """SGR, selection with guaranteed risk (Geifman and El-Yaniv 2017, Algorithm 1), on the dev boxes: binary search
    over the number of kept boxes; a candidate passes when the exact binomial (Clopper-Pearson) upper bound of its share
    of wrong boxes, at confidence 1 - delta / ceil(log2 n), is below the target. With probability >= 1 - delta over
    dev samples, the returned threshold keeps a true share of wrong boxes below the target. -inf: no threshold."""
    from scipy.stats import beta
    sig, wrong = np.asarray(sig, float), np.asarray(wrong, float)
    o = np.argsort(sig, kind="mergesort"); cw = np.cumsum(wrong[o]); n = len(wrong)
    steps = int(np.ceil(np.log2(n))); d = delta / steps
    zmin, zmax, best = 0, n - 1, -np.inf
    for _ in range(steps):
        z = int(np.ceil((zmin + zmax) / 2)); k = z + 1; x = cw[z]
        ub = 1.0 if x >= k else float(beta.ppf(1 - d, x + 1, k - x))
        if ub < target_pct / 100:
            best = max(best, float(sig[o][z])); zmin = z
        else:
            zmax = z
    return best


def use_threshold(sig, wrong, t: float):
    """-> (kept %, wrong among the kept %) for the rule 'keep the box if its signal <= t'."""
    sig, wrong = np.asarray(sig, float), np.asarray(wrong, float); k = sig <= t
    return 100 * float(k.mean()), (100 * float(wrong[k].mean()) if k.any() else 0.0)


def ref_ticks(r):
    """Reference box in ticks of the 0..1000 ruler (x by W, y by H)."""
    g, W, H = r["gt"], r["W"], r["H"]
    return [g[0] / W * 1000, g[1] / H * 1000, g[2] / W * 1000, g[3] / H * 1000]


def coverage_levels(r, levels=LEVELS):
    """[4 edges x len(levels)] booleans: the annotated edge lies inside the central interval (0.5-tick tolerance)."""
    g = ref_ticks(r); out = np.zeros((4, len(levels)), bool)
    for j, x in enumerate(r["dist"][:4]):
        for k, lv in enumerate(levels):
            lo, hi = quantiles(x["top"], ((1 - lv) / 2, 1 - (1 - lv) / 2))
            out[j, k] = lo - 0.5 <= g[j] <= hi + 0.5
    return out


def calibration_error(C) -> float:
    """C = [images x 4 x levels] coverage booleans -> mean |empirical coverage - nominal level| over 10..90%, in points."""
    return float(np.abs(np.asarray(C).mean((0, 1)) - LEVELS).mean()) * 100


# ----------------------------------------------------------------------------------------------- error types
def error_type(pred, gt) -> str:
    """metrics.cat with the paper's names: right (IoU >= 0.5); else too_large (contains >= 90% of the reference),
    too_small (>= 90% of it inside the reference), partial (other overlap), elsewhere (no overlap); none without a box.
    too_large and too_small are the level errors of the paper."""
    from .metrics import cat
    c = cat(pred, gt)
    return "too_large" if c == "too_big" else c
