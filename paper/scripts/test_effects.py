#!/usr/bin/env python3
"""Paired effects on the full-data rows that the text quotes (not against digits + CE like t1_full.py):
the Gaussian target for each vocabulary (Asoft2 - A, Soft2 - B@median), ruler vs digits under the Gaussian
(Soft2 - Asoft2), and the four test-time views against the one-view read of the same weights.
Paired over images, 2,000 bootstrap resamples (seed 0, as t1_full.py); also by reference size (< 5%, < 20%, rest).
Missing files are listed, not guessed.
  python paper/scripts/test_effects.py   ->  paper/results/test_effects.json"""
import json
from pathlib import Path
import numpy as np
from _paths import O, RESULTS
PAIRS = [  # (label, configuration file stem, reference file stem); {sp} = dev | test
    ("Gaussian, digits: Asoft2 - A", "Asoft2_{sp}", "A_{sp}"),
    ("Gaussian, ruler: Soft2 - B@median", "Soft2_{sp}@median", "B_{sp}@median"),
    ("ruler - digits under the Gaussian: Soft2 - Asoft2", "Soft2_{sp}@median", "Asoft2_{sp}"),
    ("ruler - digits under CE: B@median - A", "B_{sp}@median", "A_{sp}"),
    ("median read: B@median - B greedy", "B_{sp}@median", "B_{sp}"),
    ("views, Dual: mixture - one view", "views/Dual@tta4mix_{sp}", "Dual_{sp}@median"),
    ("views, Dual: median of boxes - one view", "views/Dual@tta4med_{sp}", "Dual_{sp}@median"),
    ("views, Dual: mixture - median of boxes", "views/Dual@tta4mix_{sp}", "views/Dual@tta4med_{sp}"),
    # Asoft2's original + 3 views were all decoded on one GPU (RTX 3090; views/Asoft2_<sp>.jsonl = its original view)
    ("views, Asoft2: median of boxes - one view", "views/Asoft2@tta4med_{sp}", "views/Asoft2_{sp}"),
    ("hardware check: Asoft2 one view, 3090 - local", "views/Asoft2_{sp}", "Asoft2_{sp}"),
    ("different runs: Dual mixture - Asoft2 median of boxes", "views/Dual@tta4mix_{sp}", "views/Asoft2@tta4med_{sp}"),
]
# Framing rule, registered before any full-data view output, read on TEST.
#  C1  Dual mixture - Dual one view: 95% lower bound > 0                (same weights, no run variation)
#  C2  [Dual mixture - Dual one view] - [Asoft2 median of boxes - Asoft2 one view (3090)]: 95% lower bound > 0
#      (each read gain within its own weights; the cross-run difference above is reported, never decisive)
#  C3  Dual mixture - Dual median of boxes: 95% lower bound > 0 (wording only: "mixing distributions beats fusing boxes")
#  C1 and C2 -> the paper leads with "the ruler pays off at reading time"; otherwise the current framing stays.
DID = ("views/Dual@tta4mix_{sp}", "Dual_{sp}@median", "views/Asoft2@tta4med_{sp}", "views/Asoft2_{sp}")


def load(stem):
    p = O / f"{stem}.jsonl"
    return {json.loads(l)["image_id"]: json.loads(l) for l in open(p)} if p.exists() else None


def size(r):
    g = r["gt"]; s = (g[2] - g[0]) * (g[3] - g[1]) / (float(r["W"]) * float(r["H"]))
    return "small" if s < .05 else ("medium" if s < .20 else "large")


def boot(df):
    bs = df[np.random.default_rng(0).integers(0, len(df), (2000, len(df)))].mean(1)
    return [round(100 * df.mean(), 2), round(100 * np.percentile(bs, 2.5), 2), round(100 * np.percentile(bs, 97.5), 2)]


def main():
    res, missing = {}, []
    for sp, n in (("dev", 1000), ("test", 2373)):
        for lab, x, a in PAIRS:
            X, A = load(x.format(sp=sp)), load(a.format(sp=sp))
            if X is None or A is None or len(X) != n or set(X) != set(A):
                missing.append(f"{sp}: {lab}"); continue
            ids = sorted(A); d = np.array([X[i]["iou"] - A[i]["iou"] for i in ids])
            row = {"n": n, "x": round(100 * np.mean([X[i]["iou"] for i in ids]), 2),
                   "ref": round(100 * np.mean([A[i]["iou"] for i in ids]), 2), "d": boot(d)}
            for s in ("small", "medium", "large"):
                m = np.array([size(A[i]) == s for i in ids]); row[s] = boot(d[m]) + [int(m.sum())]
            res.setdefault(sp, {})[lab] = row
    for sp, n in (("dev", 1000), ("test", 2373)):   # C2: difference in differences, paired over images
        F = [load(x.format(sp=sp)) for x in DID]
        if any(f is None or len(f) != n for f in F) or len({frozenset(f) for f in F}) != 1:
            missing.append(f"{sp}: C2 difference in differences"); continue
        ids = sorted(F[0]); d = np.array([(F[0][i]["iou"] - F[1][i]["iou"]) - (F[2][i]["iou"] - F[3][i]["iou"]) for i in ids])
        res.setdefault(sp, {})["C2: ruler read gain - digit read gain"] = {"n": n, "x": float("nan"), "ref": float("nan"), "d": boot(d),
            **{s: boot(d[np.array([size(F[1][i]) == s for i in ids])]) + [int(sum(size(F[1][i]) == s for i in ids))] for s in ("small", "medium", "large")}}
    t = res.get("test", {}); lb = lambda k: t[k]["d"][1] if k in t else None
    c1, c2, c3 = lb("views, Dual: mixture - one view"), lb("C2: ruler read gain - digit read gain"), lb("views, Dual: mixture - median of boxes")
    dec = None if c1 is None or c2 is None else ("lead with reading" if c1 > 0 and c2 > 0 else "keep current framing")
    res["framing_rule"] = {"C1_lower": c1, "C2_lower": c2, "C3_lower": c3, "decision": dec}
    print(f"framing rule (test): C1 lower {c1}, C2 lower {c2}, C3 lower {c3} -> {dec or 'waiting for files'}")
    (RESULTS / "test_effects.json").write_text(json.dumps({"rows": res, "missing": missing}, indent=1))
    for sp, rows in res.items():
        if sp == "framing_rule":
            continue
        print(f"== {sp}")
        for k, r in rows.items():
            print(f"  {k:48s} {r['x']:6.2f} vs {r['ref']:6.2f}: {r['d'][0]:+.2f} [{r['d'][1]:+.2f}, {r['d'][2]:+.2f}]"
                  f"  small {r['small'][0]:+.2f} [{r['small'][1]:+.2f}, {r['small'][2]:+.2f}]  large {r['large'][0]:+.2f}")
    print("missing:", "; ".join(missing))


if __name__ == "__main__":
    main()
