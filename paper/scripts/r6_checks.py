"""Statistics of the test comparisons (Sect. 5) -> paper/results/r6_checks.json. One bootstrap (paired, 2,000
resamples, seed 0) for every test number the text cites.
 noise: the registered run SD (pooled over sB, sSoft2 seeds 42/43/44 and the two digit-copy runs; d122_noise.py) is
   primary; the seed-only SD is a sensitivity value. Two-run threshold = t_df * SD * sqrt(2).
 widened interval for a comparison between two trained models: se_w = sqrt(se_boot^2 + 2 SD^2), Welch-Satterthwaite df
   (bootstrap term taken as infinite df), t quantile; widened p from the same t.
 main family (Holm): every test comparison the text reports with an interval. Between-model comparisons enter with their
   widened p, reads of the same weights with their bootstrap p.
 exploratory family (unadjusted, labelled in the text): size subgroups.
  python paper/scripts/r6_checks.py   (after d122_noise.py)"""
import json, ast
import numpy as np
from pathlib import Path
from scipy import stats
from PIL import Image
from _paths import O, F, S3, RESULTS, GT
OUT = {}
L = lambda f: {r["image_id"]: r for r in map(json.loads, open(f))} if Path(f).exists() else None
def boot(d, lv=95):
    d = np.asarray(d, float); m = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1); a = (100 - lv) / 2
    p = 2 * min((m <= 0).mean(), (m >= 0).mean()); p = max(p, 1 / 2000) if d.mean() != 0 else 1.0
    return dict(d=round(100 * d.mean(), 2), lo=round(100 * np.percentile(m, a), 2), hi=round(100 * np.percentile(m, 100 - a), 2),
                se=float(100 * m.std()), p=float(p), n=len(d))
N = json.load(open(RESULTS / "d122_noise.json")); SD, DF = N["pooled_sd"], N["pooled_df"]
R = N["per_recipe"]; ss = sum((np.array(R[k]["runs"]) - R[k]["mean"]) @ (np.array(R[k]["runs"]) - R[k]["mean"]) for k in ("sB", "sSoft2"))
sd_seed = float(np.sqrt(ss / 4))
OUT["noise"] = dict(registered_sd=SD, df=DF, sd_of_difference=round(SD * 2 ** .5, 2),
                    threshold95=round(stats.t.ppf(.975, DF) * SD * 2 ** .5, 2), threshold90=round(stats.t.ppf(.95, DF) * SD * 2 ** .5, 2),
                    gaussian_effect_screen=N["gaussian_effect_ruler"], seed_only_sd=round(sd_seed, 2), seed_only_df=4,
                    seed_only_threshold95=round(stats.t.ppf(.975, 4) * sd_seed * 2 ** .5, 2))
def widen(r, lv=95):
    v_run = 2 * SD ** 2; sw = np.sqrt(r["se"] ** 2 + v_run); dfe = sw ** 4 / (v_run ** 2 / DF)
    q = stats.t.ppf(1 - (100 - lv) / 200, dfe); r = dict(r)
    r.update(w_lo=round(r["d"] - q * sw, 2), w_hi=round(r["d"] + q * sw, 2), w_df=round(float(dfe), 1),
             w_p=float(2 * stats.t.sf(abs(r["d"]) / sw, dfe)))
    return r
# screen comparisons between trained models
def scr(a):
    d = {}
    for sp in ("dev", "dev2"):
        for l in open(S3 / f"{a}_{sp}.jsonl"): r = json.loads(l); d[r["image_id"]] = r.get("iou") or 0.0
    return d
for child, par in (("sSoft2N3@median", "sSoft2@median"), ("sFourOut2@median", "sSoft2@median"), ("sNTLs3@median", "sB@median")):
    c, p = scr(child), scr(par); ids_s = sorted(p); OUT[f"screen {child} - {par}"] = widen(boot([c[i] - p[i] for i in ids_s]))
# test files
T = {k: L(O / f) for k, f in dict(A="A_test.jsonl", Asoft2="Asoft2_test.jsonl", Bg="B_test.jsonl", Bm="B_test@median.jsonl",
     Ann="Ann_test@median.jsonl", Dual="Dual_test@median.jsonl", Dualg="Dual_test.jsonl", Soft2="Soft2_test@median.jsonl",
     Adm="A_test@digitmedian.jsonl", Asdm="Asoft2_test@digitmedian.jsonl", Anng="Ann_test.jsonl").items()}
T.update({k: L(F / f) for k, f in dict(Dmix="Dual@tta4mix_test.jsonl", Dmed="Dual@tta4med_test.jsonl", Dsync="Dual@sync4_test.jsonl",
          Dsamp="Dual@samp4_test.jsonl", A3med="Asoft2@tta4med_test.jsonl", A3one="Asoft2_test.jsonl", Async="Asoft2@sync4_test.jsonl").items()})
ids = sorted(T["A"])
full = lambda k: T[k] is not None and len(T[k]) == len(ids)
g = lambda k: np.array([(T[k][i].get("iou") or 0.0) for i in ids]) if full(k) else None
def size(r):
    W, H = float(r["W"]), float(r["H"]); b = r["gt"]; s = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
    return "small" if s < .05 else ("medium" if s < .20 else "large")
SZ = np.array([size(T["A"][i]) for i in ids])
OUT["size counts"] = {s: int((SZ == s).sum()) for s in ("small", "medium", "large")}
MAIN, EXP, PEND = [], [], []
def add(name, a, b, between=False, lv=95, fam=MAIN, mask=None):
    if a is None or b is None: PEND.append(name); return
    d = a - b if mask is None else (a - b)[mask]
    r = boot(d, lv); r = widen(r, lv) if between else r; r["between"] = between; fam.append((name, r))
# between trained models (widened)
for k, nm in (("Asoft2", "digits Gaussian - digits CE"), ("Bg", "ruler CE greedy - digits CE"), ("Bm", "ruler CE median - digits CE"),
              ("Soft2", "ruler Gaussian median - digits CE"), ("Ann", "ruler annotator-scaled median - digits CE"),
              ("Dual", "ruler digit copy median - digits CE")):
    add(nm, g(k), g("A"), between=True)
for k, nm in (("Soft2", "ruler Gaussian - digits Gaussian (90)"), ("Ann", "ruler annotator-scaled - digits Gaussian (90)"),
              ("Dual", "ruler digit copy - digits Gaussian (90)")):
    add(nm, g(k), g("Asoft2"), between=True, lv=90)
add("ruler Gaussian - ruler CE (both median)", g("Soft2"), g("Bm"), between=True)
# reads of the same weights
add("median - mode, ruler CE", g("Bm"), g("Bg")); add("median - mode, ruler digit copy", g("Dual"), g("Dualg"))
add("median - mode, ruler annotator-scaled", g("Ann"), g("Anng"))
def dist(x):
    p = np.zeros(1001)
    for a, b in x["top"]: p[a] = b
    return p / p.sum()
def bx(k, W, H):
    k = [min(k[0], k[2]), min(k[1], k[3]), max(k[0], k[2]), max(k[1], k[3])]; return [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]
def iou(b, q):
    ix = max(0, min(b[2], q[2]) - max(b[0], q[0])) * max(0, min(b[3], q[3]) - max(b[1], q[1]))
    u = (b[2] - b[0]) * (b[3] - b[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix; return ix / u if u > 0 else 0.0
ex, te = [], []
for i in ids:
    r = T["Bm"][i]; dl = r["dist"] if isinstance(r["dist"], list) else ast.literal_eval(r["dist"])
    if not (dl and len(dl) >= 4 and all("top" in x for x in dl[:4])): ex.append(0.0); te.append(0.0); continue
    W, H = float(r["W"]), float(r["H"]); ex.append(iou(bx([x["mean"] for x in dl[:4]], W, H), r["gt"]))
    t4 = []
    for x in dl[:4]:
        p = dist(x); c = int((np.cumsum(p) >= .5).nonzero()[0][0]); w = np.zeros(1001); lo, hi = max(0, c - 20), min(1000, c + 20)
        w[lo:hi + 1] = p[lo:hi + 1]; t4.append(float((np.arange(1001) * w).sum() / w.sum()))
    te.append(iou(bx(t4, W, H), r["gt"]))
add("expectation - median, ruler CE", np.array(ex), g("Bm")); add("truncated expectation - median, ruler CE", np.array(te), g("Bm"))
def mask_iou(b, cs, a, Wm, Hm):
    if not b: return 0.0
    x1, y1 = max(0, int(np.rint(b[0]))), max(0, int(np.rint(b[1]))); x2, y2 = min(Wm, int(np.rint(b[2]))), min(Hm, int(np.rint(b[3])))
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = cs[y2, x2] - cs[y1, x2] - cs[y2, x1] + cs[y1, x1]; u = (x2 - x1) * (y2 - y1) + a - inter
    return float(inter / u) if u else 1.0
mm, mg = [], []
for i in ids:
    m = np.array(Image.open(GT / i.replace(".jpg", ".png")).convert("L")) > 127
    cs = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64); cs[1:, 1:] = m.cumsum(0).cumsum(1); a = int(m.sum())
    mm.append(mask_iou(T["Bm"][i].get("b"), cs, a, m.shape[1], m.shape[0])); mg.append(mask_iou(T["Bg"][i].get("b"), cs, a, m.shape[1], m.shape[0]))
add("mask IoU median - mode, ruler CE", np.array(mm), np.array(mg))
add("digit-tree median - greedy, digits CE", g("Adm"), g("A")); add("digit-tree median - greedy, digits Gaussian", g("Asdm"), g("Asoft2"))
add("ruler median gain - digit-tree median gain (CE)", g("Bm") - g("Bg"), g("Adm") - g("A"))
add("mixture - one view (digit copy)", g("Dmix"), g("Dual")); add("box median - one view (digit copy)", g("Dmed"), g("Dual"))
add("mixture - box median (digit copy)", g("Dmix"), g("Dmed")); add("lockstep - one view (digit copy)", g("Dsync"), g("Dual"))
add("mixture - lockstep (digit copy)", g("Dmix"), g("Dsync")); add("4 sampled, box median - one view (digit copy)", g("Dsamp"), g("Dual"))
add("box median - one view (digits Gaussian, both 3090)", g("A3med"), g("A3one")); add("lockstep - one view (digits Gaussian)", g("Async"), g("Asoft2"))
add("view gain ruler mixture - view gain digits box median", g("Dmix") - g("Dual"), g("A3med") - g("A3one"))
def holm(fam):
    ps = np.array([r["w_p"] if r["between"] else r["p"] for _, r in fam]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order): run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
    return [dict(name=n, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, p_holm=round(float(a), 4)) for (n, r), a in zip(fam, adj)]
OUT["main family m"] = len(MAIN); OUT["main family (Holm)"] = holm(MAIN); OUT["pending"] = PEND
# exploratory (unadjusted)
for s in ("small", "medium", "large"):
    add(f"median - mode, ruler CE, {s}", g("Bm"), g("Bg"), fam=EXP, mask=SZ == s)
    add(f"ruler median gain - digit-tree gain, {s}", g("Bm") - g("Bg"), g("Adm") - g("A"), fam=EXP, mask=SZ == s)
    add(f"digit-tree median - greedy, digits CE, {s}", g("Adm"), g("A"), fam=EXP, mask=SZ == s)
    add(f"mixture - one view (digit copy), {s}", g("Dmix"), g("Dual"), fam=EXP, mask=SZ == s)
OUT["exploratory (unadjusted)"] = [dict(name=n, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}) for n, r in EXP]
(RESULTS / "r6_checks.json").write_text(json.dumps(OUT, indent=1))
print(json.dumps(OUT["noise"])); print("m", len(MAIN), "pending", PEND)
for x in OUT["main family (Holm)"]:
    print(f"{x['name'][:58]:58s} {x['d']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] " + (f"W[{x['w_lo']:+.2f}, {x['w_hi']:+.2f}] df{x['w_df']} " if x['between'] else "") + f"p {x['p']:.4f} holm {x['p_holm']}")
for x in OUT["exploratory (unadjusted)"]: print(f"  EXP {x['name'][:56]:56s} {x['d']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] n{x['n']}")
for k, v in OUT.items():
    if k.startswith("screen"): print(k, v["d"], v["lo"], v["hi"], v["w_lo"], v["w_hi"])
