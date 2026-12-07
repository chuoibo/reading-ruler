"""Checks on saved predictions -> paper/results/r1_checks.json.
 a) where the median read gains: images with a coordinate whose recorded distribution is split between two distant
    values (mass within +-5 ticks of the mode < A and some 11-tick window >= 20 ticks away holds >= Bm), test + dev,
    ruler with cross-entropy (B), with a threshold sweep
 b) Holm adjustment over the test comparisons of Table 1 + the median and expectation reads (paired t on n = 2,373)
 c) mixture corner-sorting rate (screen sDual2, recomputed from the four recorded views)
 d) dev median - mode (B)
  python paper/scripts/r1_checks.py"""
import json, math
import numpy as np
from pathlib import Path
from _paths import O, S3 as S, RESULTS
OUT = {}
rng = np.random.default_rng(0)
def rows(*fs):
    d = {}
    for f in fs:
        d.update({r["image_id"]: r for r in map(json.loads, open(f))})
    return d
def ci(v):
    v = np.asarray(v); m = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return [round(100 * v.mean(), 2), round(100 * np.percentile(m, 2.5), 2), round(100 * np.percentile(m, 97.5), 2), len(v)]
def split(x, A, Bm):
    p = np.zeros(1001)
    for a, b in x["top"]:
        p[a] = b
    k = int(p.argmax()); w = np.convolve(p, np.ones(11), "same"); far = np.abs(np.arange(1001) - k) >= 20
    return bool(w[k] < A and (w * far).max() >= Bm)
for sp in ("test", "dev"):
    m, d = rows(O / f"B_{sp}.jsonl"), rows(O / f"B_{sp}@median.jsonl")
    ids = sorted(set(m) & set(d))
    OUT[f"d median-mode {sp}"] = ci([d[i]["iou"] - m[i]["iou"] for i in ids])
    for A, Bm in ((0.7, 0.15), (0.6, 0.2), (0.8, 0.1), (0.9, 0.05)):
        S1, S0, nc, ns = [], [], 0, 0
        for i in ids:
            fl = [split(x, A, Bm) for x in (d[i].get("dist") or [])[:4] if "top" in x]
            nc += len(fl); ns += sum(fl)
            (S1 if any(fl) else S0).append(d[i]["iou"] - m[i]["iou"])
        OUT[f"a split {sp} A={A} B={Bm}"] = {"coords": [ns, nc, round(100 * ns / nc, 1)], "split": ci(S1), "rest": ci(S0),
                                            "share": round(sum(S1) / (sum(S1) + sum(S0)), 2)}
# b) Holm over test comparisons
T = lambda s: rows(O / f"{s}.jsonl")
comp = [("median - mode (CE ruler)", "B_test@median", "B_test"), ("ruler CE greedy - digits CE", "B_test", "A_test"),
        ("ruler CE median - digits CE", "B_test@median", "A_test"), ("digits Gaussian - digits CE", "Asoft2_test", "A_test"),
        ("ruler annotator-scaled - digits CE", "Ann_test@median", "A_test"), ("ruler sigma2+digit copy - digits CE", "Dual_test@median", "A_test")]
ps = []
for lab, x, a in comp:
    X, Y = T(x), T(a); ids = sorted(set(X) & set(Y)); v = np.array([X[i]["iou"] - Y[i]["iou"] for i in ids])
    z = v.mean() / (v.std(ddof=1) / math.sqrt(len(v))); p = math.erfc(abs(z) / math.sqrt(2)); ps.append((lab, round(100 * v.mean(), 2), p))
# expectation vs median (from read_checks, recorded means; recomputed here for the p-value)
d = T("B_test@median"); v = []
for i, r in d.items():
    ds = r.get("dist") or []
    if len(ds) < 4 or any("top" not in x for x in ds[:4]):
        continue
    W, H = r["W"], r["H"]; e = []
    for x in ds[:4]:
        t = np.array(x["top"], float); e.append((t[:, 0] * t[:, 1]).sum() / t[:, 1].sum())
    k = [min(e[0], e[2]), min(e[1], e[3]), max(e[0], e[2]), max(e[1], e[3])]
    b = [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]; g = r["gt"]
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1]))
    u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
    v.append(ix / u - r["iou"] if u > 0 else -r["iou"])
v = np.array(v); z = v.mean() / (v.std(ddof=1) / math.sqrt(len(v))); ps.append(("expectation - median", round(100 * v.mean(), 2), math.erfc(abs(z) / math.sqrt(2))))
order = sorted(range(len(ps)), key=lambda j: ps[j][2]); adj = [0] * len(ps); run = 0
for r_, j in enumerate(order):
    run = max(run, min(1, (len(ps) - r_) * ps[j][2])); adj[j] = run
OUT["b holm test"] = [[l, e, float(f"{p:.2g}"), float(f"{q:.2g}")] for (l, e, p), q in zip(ps, adj)]
# c) mixture sorting rate (screen sDual2)
V = [rows(S / f"sDual2@median{v}_dev.jsonl", S / f"sDual2@median{v}_dev2.jsonl") for v in ("", "~scale1.15", "~scale0.85", "~bright1.15")]
ns = nt = 0
for i in V[0]:
    if not all(i in x and x[i].get("dist") and len(x[i]["dist"]) >= 4 and all("top" in y for y in x[i]["dist"][:4]) for x in V):
        continue
    c = []
    for j in range(4):
        p = np.zeros(1001)
        for x in V:
            t = np.zeros(1001)
            for a, b in x[i]["dist"][j]["top"]:
                t[a] = b
            p += t / t.sum()
        c.append(int((np.cumsum(p / p.sum()) >= 0.5).nonzero()[0][0]))
    nt += 1; ns += int(c[0] > c[2] or c[1] > c[3])
OUT["c mixture sorted"] = [ns, nt, round(100 * ns / max(nt, 1), 2)]
json.dump(OUT, open(RESULTS / "r1_checks.json", "w"), indent=1)
for k, v in OUT.items():
    print(k, v)
