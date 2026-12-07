#!/usr/bin/env python3
"""Run-to-run spread on the screen (dev 1,000 + dev2 2,000 = 3,000 images, median read), registered before the
replicates were trained. Runs: sB and sSoft2 with seeds 42, 43, 44; the two runs of the digit-copy recipe sDual2 and
sDualDup. Estimands: (1) pooled run SD, df = 2 + 2 + 1 = 5; (2) Gaussian effect for the ruler = mean(sSoft2 runs) -
mean(sB runs) with a t-interval from the pooled SD (df 5). Also each seed's paired bootstrap interval and the
right/wrong churn between runs.
  python paper/scripts/d122_noise.py   ->  paper/results/d122_noise.json"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from _paths import S3, RESULTS
RUNS = {"sB": ["sB@median", "sB_s43@median", "sB_s44@median"],
        "sSoft2": ["sSoft2@median", "sSoft2_s43@median", "sSoft2_s44@median"],
        "dual": ["sDual2@median", "sDualDup@median"]}


def load(arm):
    d = {}
    for sp in ("dev", "dev2"):
        f = S3 / f"{arm}_{sp}.jsonl"
        if not f.exists():
            return None
        for l in open(f):
            r = json.loads(l); d[r["image_id"]] = r["iou"]
    return d if len(d) == 3000 else None


def boot(df):
    bs = df[np.random.default_rng(0).integers(0, len(df), (2000, len(df)))].mean(1)
    return [round(100 * df.mean(), 2), round(100 * np.percentile(bs, 2.5), 2), round(100 * np.percentile(bs, 97.5), 2)]


def main():
    L = {a: load(a) for v in RUNS.values() for a in v}
    miss = [a for a, d in L.items() if d is None]
    ids = sorted(next(d for d in L.values() if d is not None))
    score = {a: round(100 * np.mean([d[i] for i in ids]), 2) for a, d in L.items() if d is not None}
    out = {"scores": score, "missing": miss}
    print("scores (3,000 screen images):", score); print("missing:", miss)
    ss, df_tot, per = 0.0, 0, {}
    for rec, arms in RUNS.items():
        v = [score[a] for a in arms if a in score]
        if len(v) >= 2:
            s = float(np.std(v, ddof=1)); per[rec] = {"runs": v, "mean": round(float(np.mean(v)), 2), "sd": round(s, 2),
                                                      "range": round(max(v) - min(v), 2), "df": len(v) - 1}
            ss += s ** 2 * (len(v) - 1); df_tot += len(v) - 1
    out["per_recipe"] = per; print("per recipe:", per)
    if df_tot:
        sp = float(np.sqrt(ss / df_tot)); out["pooled_sd"] = round(sp, 2); out["pooled_df"] = df_tot
        print(f"pooled run SD {sp:.2f} (df {df_tot}); registered prediction [0.5, 1.2]")
        if "sB" in per and "sSoft2" in per:
            nb, ns = len(per["sB"]["runs"]), len(per["sSoft2"]["runs"])
            eff = per["sSoft2"]["mean"] - per["sB"]["mean"]; se = sp * np.sqrt(1 / nb + 1 / ns)
            t = stats.t.ppf(0.975, df_tot)
            out["gaussian_effect_ruler"] = {"mean": round(eff, 2), "se": round(float(se), 2),
                                            "t95": [round(eff - t * se, 2), round(eff + t * se, 2)], "t_crit": round(float(t), 3)}
            print(f"Gaussian effect for the ruler: {eff:+.2f}, t-interval (df {df_tot}) [{eff - t * se:+.2f}, {eff + t * se:+.2f}];"
                  f" registered prediction >= +0.7; claim kept only if the interval excludes 0")
    # per-seed paired comparisons and churn
    pairs = [("sSoft2@median", "sB@median"), ("sSoft2_s43@median", "sB_s43@median"), ("sSoft2_s44@median", "sB_s44@median")]
    out["per_seed"] = {}
    for x, a in pairs:
        if L.get(x) and L.get(a):
            d = np.array([L[x][i] - L[a][i] for i in ids]); out["per_seed"][f"{x} - {a}"] = boot(d)
            print(f"  {x} - {a}: {boot(d)}")
    out["churn"] = {}
    for rec, arms in RUNS.items():
        av = [a for a in arms if L.get(a)]
        for j in range(len(av)):
            for k in range(j + 1, len(av)):
                ra = np.array([L[av[j]][i] >= .5 for i in ids]); rb = np.array([L[av[k]][i] >= .5 for i in ids])
                out["churn"][f"{av[j]} vs {av[k]}"] = round(100 * float(np.mean(ra != rb)), 1)
    print("right/wrong churn (%):", out["churn"])
    (RESULTS / "d122_noise.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
