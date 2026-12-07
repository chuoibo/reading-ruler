"""Test-time decoding controls on the test split (n 2,373, paired bootstrap 2,000, seed 0) -> paper/results/r4_checks.json.
 a) lockstep (shared prefix) vs independent-view mixture vs one view, ruler (Dual) and digits (Asoft2)
 b) equal compute without augmentation: 4 sampled decodes of the original view (Dual), box median and MBR-IoU
 c) digit-tree median read (Asoft2): vs greedy; tree coverage
  python paper/scripts/r4_checks.py"""
import json
import numpy as np
from pathlib import Path
from _paths import O, F, RESULTS
OUT = {}
L = lambda f: {r["image_id"]: r for r in map(json.loads, open(f))}
def ci(v):
    v = np.asarray(v, float); m = v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))].mean(1)
    return [round(100 * v.mean(), 2), round(100 * np.percentile(m, 2.5), 2), round(100 * np.percentile(m, 97.5), 2), len(v)]
def size(r):
    g = r["gt"]; s = (g[2] - g[0]) * (g[3] - g[1]) / (float(r["W"]) * float(r["H"])); return "small" if s < .05 else "medium" if s < .2 else "large"
def cmp(name, a, b, key_a="iou", key_b="iou"):
    ids = sorted(b); d = np.array([(a[i].get(key_a) or 0) - (b[i].get(key_b) or 0) for i in ids])
    OUT[name] = ci(d)
    for s in ("small", "large"):
        q = [k for k, i in enumerate(ids) if size(b[i]) == s]; OUT[name + f" [{s}]"] = ci(d[q])
D1 = L(O / "Dual_test@median.jsonl"); Dsync = L(F / "Dual@sync4_test.jsonl"); Dmix = L(F / "Dual@tta4mix_test.jsonl")
Dmed = L(F / "Dual@tta4med_test.jsonl"); Dsamp = L(F / "Dual@samp4_test.jsonl")
A1 = L(F / "Asoft2_test.jsonl"); A1loc = L(O / "Asoft2_test.jsonl"); Async = L(F / "Asoft2@sync4_test.jsonl"); Amed = L(F / "Asoft2@tta4med_test.jsonl")
Adm = L(O / "Asoft2_test@digitmedian.jsonl")
OUT["means"] = {k: round(100 * np.mean([r["iou"] or 0 for r in v.values()]), 2) for k, v in
                (("Dual one", D1), ("Dual lockstep", Dsync), ("Dual mixture", Dmix), ("Dual box median", Dmed),
                 ("Dual 4 samples box median", Dsamp), ("Asoft2 one (local)", A1loc), ("Asoft2 lockstep (local)", Async),
                 ("Asoft2 box median (3090)", Amed), ("Asoft2 digit-tree median (local)", Adm))}
OUT["means"]["Dual 4 samples MBR"] = round(100 * np.mean([r.get("mbr_iou") or 0 for r in Dsamp.values()]), 2)
cmp("a Dual lockstep - one view", Dsync, D1); cmp("a Dual mixture - lockstep", Dmix, Dsync)
cmp("a Asoft2 lockstep - one view (local)", Async, A1loc)
cmp("a DiD lockstep: (Dual lockstep - one) - (Asoft2 lockstep - one)", {i: {"iou": (Dsync[i]["iou"] or 0) - (D1[i]["iou"] or 0) - (Async[i]["iou"] or 0) + (A1loc[i]["iou"] or 0), "gt": D1[i]["gt"], "W": D1[i]["W"], "H": D1[i]["H"]} for i in D1}, {i: {"iou": 0, "gt": D1[i]["gt"], "W": D1[i]["W"], "H": D1[i]["H"]} for i in D1})
cmp("b Dual 4 samples box median - one view", Dsamp, D1); cmp("b Dual 4 samples MBR - one view", Dsamp, D1, "mbr_iou", "iou")
cmp("b Dual mixture - 4 samples box median", Dmix, Dsamp)
cmp("c Asoft2 digit-tree median - greedy (local)", Adm, A1loc)
cov = [x["cover"] for r in Adm.values() if r.get("dist") for x in r["dist"] if isinstance(x, dict) and "cover" in x]
OUT["c tree coverage (mean, median, share < 0.9, n coords)"] = [round(float(np.mean(cov)), 4), round(float(np.median(cov)), 4), round(float(np.mean(np.array(cov) < 0.9)), 4), len(cov)]
ch = [r for r in Adm.values() if r.get("greedy_b_1000") and r.get("b_1000") and r["greedy_b_1000"] != r["b_1000"]]
OUT["c images whose box changes under the digit-tree median"] = len(ch)
(RESULTS / "r4_checks.json").write_text(json.dumps(OUT, indent=1)); print(json.dumps(OUT, indent=1))
