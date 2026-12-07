#!/usr/bin/env python3
"""Screen results (Fig. 2, left panel): every screen configuration on the same 3,000 images (dev 1,000 + dev2 2,000),
box IoU of its read, paired image-bootstrap 95% interval against digits with cross-entropy (sA) and against the
digit-copy recipe (sDual2@median), and the agreed / disagreement split scored against both annotators (official box,
other annotator's box). Configurations missing any of the 3,000 rows are skipped and listed.
  python paper/scripts/t2_screen.py   ->  paper/results/t2_screen.json (+ printed table)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import RESULTS  # noqa: E402
from paper_numbers import load, group, iou   # noqa: E402

ROWS = [  # (arm file prefix, what it is) -- the order of the table
    ("sA", "digits + CE"), ("sAsoft2", "digits + sigma2 (digit tree)"),
    ("sB@median", "tokens + CE"), ("sSoft2@median", "tokens + sigma2"), ("sDual2@median", "tokens sigma2 + digit view (ours)"),
    ("sDualAnn@median", "sibling: annotator-aware sigma"), ("sDualS2@median", "sigma2 on both views"),
    ("sOrd@median", "ordinal head"), ("sNTLs3@median", "tokens + NTL"), ("sSoft2N3@median", "sigma2 + NTL"),
    ("sFour2@median", "Fourier input"), ("sFourOut2@median", "Fourier output head"), ("sNest2@median", "nested head"),
    ("sRD2@median", "ruler-digits read"), ("sRD2E@median", "ruler-digits + E"), ("sSoft2E@median", "sigma2 + E"),
    ("sSoft2T@median", "sigma2, tied"), ("sSoft2ep2@median", "sigma2, 2 epochs"), ("sR11RPS@median", "RPS loss"),
    ("sR12MTP@median", "multi-token prediction"), ("sAug2@median", "crop views"), ("sPL2@median", "pseudo labels"),
    ("sAnsX2@median", "answer exposure"), ("sDualDup@median", "ordering control"),
]


def ci(d, rng):
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return [round(100 * d.mean(), 2), round(100 * np.percentile(bs, 2.5), 2), round(100 * np.percentile(bs, 97.5), 2)]


def main():
    ref = load("sDual2@median"); dig = load("sA"); ids = sorted(ref)
    G = {i: group(ref[i]) for i in ids}
    out, missing = {}, []
    for arm, what in ROWS:
        d = load(arm)
        if d is None or set(d) != set(ids):
            missing.append(arm); continue
        rng = np.random.default_rng(0)
        v = np.array([d[i]["iou"] for i in ids])
        row = {"what": what, "pooled": round(100 * v.mean(), 2),
               "dev": round(100 * np.mean([d[i]["iou"] for i in ids if d[i]["split"] == "dev"]), 2),
               "dev2": round(100 * np.mean([d[i]["iou"] for i in ids if d[i]["split"] == "dev2"]), 2),
               "d_vs_sA": ci(v - np.array([dig[i]["iou"] for i in ids]), rng),
               "d_vs_sDual2": ci(v - np.array([ref[i]["iou"] for i in ids]), rng)}
        for g in ("agree", "disagree"):
            q = [i for i in ids if G[i][0] == g]
            row[f"{g}_official"] = round(100 * np.mean([d[i]["iou"] for i in q]), 2)
            row[f"{g}_other"] = round(100 * np.mean([iou(d[i].get("b"), G[i][1]) for i in q]), 2)
        out[arm] = row
    res = {"n": len(ids), "n_agree": sum(G[i][0] == "agree" for i in ids), "n_disagree": sum(G[i][0] == "disagree" for i in ids),
           "rows": out, "missing": missing}
    (RESULTS / "t2_screen.json").write_text(json.dumps(res, indent=1))
    print(f"n {res['n']} (agree {res['n_agree']}, disagree {res['n_disagree']}); missing: {', '.join(missing)}")
    print(f"{'arm':22s} {'pooled':>6s} {'dev':>6s} {'dev2':>6s} {'vs sA [95% CI]':>22s} {'vs sDual2 [95% CI]':>22s} {'agr off/oth':>12s} {'dis off/oth':>12s}")
    for a, r in out.items():
        f = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"
        print(f"{a:22s} {r['pooled']:6.2f} {r['dev']:6.2f} {r['dev2']:6.2f} {f(r['d_vs_sA']):>22s} {f(r['d_vs_sDual2']):>22s} "
              f"{r['agree_official']:5.1f}/{r['agree_other']:5.1f} {r['disagree_official']:5.1f}/{r['disagree_other']:5.1f}")


if __name__ == "__main__":
    main()
