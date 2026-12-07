"""Checks on saved predictions -> paper/results/r2_checks.json.
 a) median - mode for every ruler row on test, mode proxy = argmax of each recorded distribution (median prefix)
 b) coordinates with median != mode: share where the median is closer to the reference edge, split vs not split
 c) gain by far-mass quartile (far mass = 1 - mass within +-5 ticks of the mode, max over the 4 coordinates)
 d) alias test: for split coordinates, is the far peak a digit-string alias of the mode?
 e) truncated expectation (+-20 ticks around the median) vs median
 f) 90% intervals for the Gaussian rulers vs digits with cross-entropy
 g) mask IoU: median vs mode (B, test)
 h) screen sDual2: mean of boxes vs box median vs mixture
  python paper/scripts/r2_checks.py"""
import json
import numpy as np
from collections import Counter
from pathlib import Path
from PIL import Image
from _paths import O, S3 as S, RESULTS, GT
OUT = {}
rng = np.random.default_rng(0)
def rows(*fs):
    d = {}
    for f in fs:
        d.update({r["image_id"]: r for r in map(json.loads, open(f))})
    return d
def ci(v, q=(2.5, 97.5)):
    v = np.asarray(v, float); m = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return [round(100 * v.mean(), 2)] + [round(100 * np.percentile(m, x), 2) for x in q] + [len(v)]
def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1]))
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
    return ix / u if u > 0 else 0.0
def dist(x):
    p = np.zeros(1001)
    for a, b in x["top"]:
        p[a] = b
    return p / p.sum()
def box(k, W, H):
    k = [min(k[0], k[2]), min(k[1], k[3]), max(k[0], k[2]), max(k[1], k[3])]
    return [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]
def med(p): return int((np.cumsum(p) >= 0.5).nonzero()[0][0])
def ok(r): return r.get("dist") and len(r["dist"]) >= 4 and all("top" in x for x in r["dist"][:4])
# a) + e)
for name, f in (("B CE", "B_test@median"), ("Ann", "Ann_test@median"), ("Dual", "Dual_test@median")):
    d = rows(O / f"{f}.jsonl"); gm, ge = [], []
    for r in d.values():
        if not ok(r):
            gm.append(0.0); ge.append(0.0); continue
        P = [dist(x) for x in r["dist"][:4]]; W, H = r["W"], r["H"]
        mode = [int(p.argmax()) for p in P]
        te = []
        for p in P:
            c = med(p); w = np.zeros(1001); lo, hi = max(0, c - 20), min(1000, c + 20); w[lo:hi + 1] = p[lo:hi + 1]
            te.append(float((np.arange(1001) * w).sum() / w.sum()))
        gm.append(r["iou"] - iou(box(mode, W, H), r["gt"])); ge.append(iou(box(te, W, H), r["gt"]) - r["iou"])
    OUT[f"a median-mode proxy test {name}"] = ci(gm); OUT[f"e truncated expectation - median test {name}"] = ci(ge)
# b) c) d) on B test
m0, d = rows(O / "B_test.jsonl"), rows(O / "B_test@median.jsonl")
def alias(a, b):
    ca, cb = Counter(str(a)), Counter(str(b))
    na, nb = sum(ca.values()), sum(cb.values())
    return a != b and all(abs(ca[k] / na - cb[k] / nb) < 1e-9 for k in set(ca) | set(cb))
closer = {True: [0, 0], False: [0, 0]}; far, gain = [], []; al = [0, 0, 0]
for i, r in d.items():
    if not ok(r) or i not in m0:
        continue
    W, H = r["W"], r["H"]; g1000 = [r["gt"][0] / W * 1000, r["gt"][1] / H * 1000, r["gt"][2] / W * 1000, r["gt"][3] / H * 1000]
    fm = 0
    for j, x in enumerate(r["dist"][:4]):
        p = dist(x); k = int(p.argmax()); c = med(p); w = np.convolve(p, np.ones(11), "same")
        f_ = 1 - w[k]; fm = max(fm, f_)
        idx = np.abs(np.arange(1001) - k) >= 20
        sp = bool(w[k] < 0.7 and (w * idx).max() >= 0.15)
        if c != k:
            closer[sp][0] += int(abs(c - g1000[j]) < abs(k - g1000[j])); closer[sp][1] += 1
        if sp:
            q = int(np.where(idx, p, 0).argmax()); al[0] += 1; al[1] += int(alias(k, q))
            q2 = int(rng.integers(0, 1001)); al[2] += int(alias(k, q2))
    far.append(fm); gain.append(r["iou"] - m0[i]["iou"])
OUT["b median closer to reference when median != mode (split, not split)"] = {str(k): [v[0], v[1], round(100 * v[0] / max(v[1], 1), 1)] for k, v in closer.items()}
far, gain = np.array(far), np.array(gain); qs = np.quantile(far, [0, .25, .5, .75, 1])
OUT["c gain by far-mass quartile"] = [[round(float(qs[b]), 3), round(float(qs[b + 1]), 3), ci(gain[(far >= qs[b]) & ((far < qs[b + 1]) | (b == 3) & (far <= qs[b + 1]))])] for b in range(4)]
OUT["d far peak is a digit alias of the mode (split coords, alias, random-value alias)"] = al
# f) 90% intervals
A = rows(O / "A_test.jsonl")
for name, f in (("Dual", "Dual_test@median"), ("Ann", "Ann_test@median"), ("B median", "B_test@median")):
    X = rows(O / f"{f}.jsonl"); ids = sorted(set(X) & set(A))
    OUT[f"f 90% interval vs digits CE, {name}"] = ci([X[i]["iou"] - A[i]["iou"] for i in ids], (5, 95))
# g) mask IoU median vs mode
def mask_iou(b, cs, a, Wm, Hm):
    if not b: return 0.0
    x1, y1 = max(0, int(np.rint(b[0]))), max(0, int(np.rint(b[1]))); x2, y2 = min(Wm, int(np.rint(b[2]))), min(Hm, int(np.rint(b[3])))
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = cs[y2, x2] - cs[y1, x2] - cs[y2, x1] + cs[y1, x1]; u = (x2 - x1) * (y2 - y1) + a - inter
    return float(inter / u) if u else 1.0
dm = []
for i in sorted(d):
    m = np.array(Image.open(GT / i.replace(".jpg", ".png")).convert("L")) > 127
    cs = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64); cs[1:, 1:] = m.cumsum(0).cumsum(1); a = int(m.sum())
    dm.append(mask_iou(d[i].get("b"), cs, a, m.shape[1], m.shape[0]) - mask_iou(m0[i].get("b"), cs, a, m.shape[1], m.shape[0]))
OUT["g mask IoU median - mode test B"] = ci(dm)
# h) screen fusions
V = [rows(S / f"sDual2@median{v}_dev.jsonl", S / f"sDual2@median{v}_dev2.jsonl") for v in ("", "~scale1.15", "~scale0.85", "~bright1.15")]
mix = rows(S / "sDual2@tta4mix_dev.jsonl", S / "sDual2@tta4mix_dev2.jsonl"); medb = rows(S / "sDual2@tta4med_dev.jsonl", S / "sDual2@tta4med_dev2.jsonl")
mean_g, ids = [], sorted(mix)
for i in ids:
    bs = [x[i]["b"] for x in V if x[i].get("b")]
    mean_g.append(iou(list(np.mean(bs, 0)), V[0][i]["gt"]) if bs else 0.0)
one = np.array([V[0][i]["iou"] for i in ids]); mm = np.array(mean_g)
OUT["h screen mean of boxes - one view"] = ci(mm - one); OUT["h screen mixture - mean of boxes"] = ci(np.array([mix[i]["iou"] for i in ids]) - mm)
OUT["h screen box median - one view"] = ci(np.array([medb[i]["iou"] for i in ids]) - one)
json.dump(OUT, open(RESULTS / "r2_checks.json", "w"), indent=1)
for k, v in OUT.items():
    print(k, v)
