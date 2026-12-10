#!/usr/bin/env python3
"""Score the confidence of a ruler read against a digit-string read, each model on its own boxes (no GPU, no model).

  python scripts/reliability.py RULER.jsonl DIGITS.jsonl [--dev RULER_DEV.jsonl DIGITS_DEV.jsonl] [--targets 8 10]

RULER.jsonl: a median read with the recorded distributions (infer --format tokens --decode median); DIGITS.jsonl: a
greedy read with the token confidence (infer --format digits --digit-conf). The paper uses the 2 MP floor for both.
Signals: the ruler's W (mean width of the four 90% intervals) and the digit strings' place-aware digit entropy; a box
without a signal counts as the least confident one. With --digit-tree, DIGITS.jsonl is a digit-tree read
(infer.sh <digits config> digit-tree) and its signal is the W of the enumerated value distributions (the paper compares
it at native size: 2.7 times the decoding time). Target: a wrong box (IoU < 0.5).

Prints
  AUROC of each signal with a 95% interval and the paired difference (2,000 image resamples, seed 0)
  wrong boxes among the kept at coverages 90, 80, 70, 50% (the last = the more confident half of Table 1)
  AUROC by error type (each type of wrong box against the right boxes)
  with --dev: thresholds fixed on dev by SGR (Geifman and El-Yaniv 2017, confidence 0.9) for each target share of wrong
  boxes, applied once to these files: kept share and wrong share among the kept, or "no threshold"
  ruler calibration on its right boxes: coverage of the annotated edge by the 90% interval, calibration error over the
  central 10..90% intervals (for Table 1 the population is the test boxes right in all four rulers: --common FILE ...)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruler_grounding import reliability as R  # noqa: E402


def load(p):
    return {r["image_id"]: r for r in map(json.loads, open(p))}


def signals(Ru, Di, tree=False):
    ids = sorted(set(Ru) & set(Di))
    W = R.fill_missing([R.width(Ru[i]) for i in ids])
    D = R.fill_missing([R.width(Di[i]) if tree else R.digit_signal(Di[i]) for i in ids])
    wr = np.array([float(Ru[i]["iou"]) < .5 for i in ids]); wd = np.array([float(Di[i]["iou"]) < .5 for i in ids])
    return ids, W, D, wr, wd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ruler", type=Path); ap.add_argument("digits", type=Path)
    ap.add_argument("--dev", nargs=2, type=Path, metavar=("RULER_DEV", "DIGITS_DEV"))
    ap.add_argument("--targets", nargs="+", type=float, default=[5.0, 8.0, 10.0])
    ap.add_argument("--digit-tree", action="store_true", help="DIGITS.jsonl is a digit-tree read; its signal is its W")
    ap.add_argument("--common", nargs="+", type=Path, default=None,
                    help="other ruler reads of the same split: calibration only on images right in all of them")
    a = ap.parse_args()
    Ru, Di = load(a.ruler), load(a.digits)
    ids, W, D, wr, wd = signals(Ru, Di, a.digit_tree); n = len(ids); bi = R.boot_idx(n)
    q = lambda v: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
    print(f"n = {n}; ruler: mean IoU {100 * np.mean([Ru[i]['iou'] for i in ids]):.2f}, wrong {100 * wr.mean():.1f}%; "
          f"digits: mean IoU {100 * np.mean([Di[i]['iou'] for i in ids]):.2f}, wrong {100 * wd.mean():.1f}%")
    bs = np.array([(R.auroc(W[s], wr[s]), R.auroc(D[s], wd[s])) for s in bi])
    aw, ad = R.auroc(W, wr), R.auroc(D, wd)
    print(f"AUROC for a wrong box: ruler W {aw:.3f} {q(bs[:, 0])} | digit signal {ad:.3f} {q(bs[:, 1])} | "
          f"difference {aw - ad:+.3f} [{np.percentile(bs[:, 0] - bs[:, 1], 2.5):+.3f}, {np.percentile(bs[:, 0] - bs[:, 1], 97.5):+.3f}]")
    for c in (0.9, 0.8, 0.7, 0.5):
        r_, d_ = R.wrong_kept(W, wr, c), R.wrong_kept(D, wd, c)
        dd = np.array([R.wrong_kept(W[s], wr[s], c) - R.wrong_kept(D[s], wd[s], c) for s in bi])
        print(f"  coverage {int(100 * c)}%: wrong among the kept, ruler {100 * r_:.1f}% | digits {100 * d_:.1f}% | "
              f"ruler - digits {100 * (r_ - d_):+.1f} [{100 * np.percentile(dd, 2.5):+.1f}, {100 * np.percentile(dd, 97.5):+.1f}] points")
    cr = np.array([R.error_type(Ru[i].get("b"), Ru[i]["gt"]) for i in ids]); cd = np.array([R.error_type(Di[i].get("b"), Di[i]["gt"]) for i in ids])
    print("AUROC by error type (that type against the right boxes), ruler / digits:")
    for t in ("too_large", "too_small", "partial", "elsewhere"):
        kr, kd = (cr == t) | (cr == "right"), (cd == t) | (cd == "right")
        print(f"  {t:10s} n {int((cr == t).sum()):4d} / {int((cd == t).sum()):4d}: {R.auroc(W[kr], cr[kr] == t):.3f} / {R.auroc(D[kd], cd[kd] == t):.3f}")
    if a.dev:
        _, Wd, Dd, wrd, wdd = signals(load(a.dev[0]), load(a.dev[1]), a.digit_tree)
        print("thresholds fixed on dev by SGR (confidence 0.9), applied once:")
        for t in a.targets:
            tr_, td_ = R.threshold_sgr(Wd, wrd, t), R.threshold_sgr(Dd, wdd, t)
            fr = "no threshold" if tr_ == -np.inf else "keeps {:.1f}% with {:.1f}% wrong".format(*R.use_threshold(W, wr, tr_))
            fd = "no threshold" if td_ == -np.inf else "keeps {:.1f}% with {:.1f}% wrong".format(*R.use_threshold(D, wd, td_))
            print(f"  target {t:4.1f}% wrong | ruler: {fr} | digits: {fd}")
    others = [load(p) for p in (a.common or [])]
    ok = lambda r: R.has_dist(r) and float(r["iou"]) >= .5
    cal = [i for i in sorted(Ru) if ok(Ru[i]) and all(i in o and ok(o[i]) for o in others)]
    C = np.array([R.coverage_levels(Ru[i]) for i in cal])
    print(f"ruler calibration on {len(cal)} right boxes: 90% interval covers {100 * C[:, :, -1].mean():.1f}% of the annotated edges; "
          f"calibration error {R.calibration_error(C):.1f} points; median W {np.median([R.width(Ru[i]) for i in cal]):.1f} ticks")


if __name__ == "__main__":
    main()
