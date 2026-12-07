#!/usr/bin/env python3
"""Numbers that each feed one sentence, caption or panel of the paper.

  python paper/scripts/review_numbers.py  ->  paper/results/review_numbers.json

(a) budget   Error budget of the first run of the screen recipe (sDual2, median read) on the 3,000 screen images:
             pooled points lost (100 - IoU, summed, / 3,000) by agreement group (ruler_grounding.metrics, as
             paper_numbers.py) and by box category (ruler_grounding.metrics.cat).
(b) paste    Geometry-only control for the forced-prefix probe: the first m reference coordinates (in ticks, as
             paper/probes/force_prefix_probe.py forces them) pasted into the ORIGINAL box, the rest unchanged, against
             the re-decoded boxes of the probe. Reads sDual2_force_probe.jsonl (+ sDual2_force_probe2.jsonl, the 41
             images of the second probe list, when present).
(c) noise    Bootstrap SE (2,000 image resamples, seed 0) of the pooled paired difference and the right/wrong flip
             share, over every pair of screen configurations scored on all 3,000 images with one read each.
(d) vsbase   Paired difference of each right-panel configuration of Fig. 2 to the configuration it extends, with a
             95% percentile interval (2,000 image resamples, seed 0).
(e) mask     Official-metric context: every full-data test file's boxes filled as masks and
             scored in mask IoU against the official test masks (vizwiz/gt/*.png, same frame as the boxes; checked
             per image), plus the reference boxes filled as masks (the ceiling of any box)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
from _paths import O, RESULTS, GT, SPLITS  # noqa: E402
import paper_numbers as P  # noqa: E402  (same loaders, agreement rule and categories as the analysis section)

S3 = P.S3
BOOT = 2000
CATS = ("right", "too_big", "too_small", "partial", "elsewhere", "none")
RIGHT_PANEL = {"sNTLs3@median": "sB@median", "sOrd@median": "sB@median",
               **{a: "sSoft2@median" for a in ("sSoft2N3@median", "sFour2@median", "sFourOut2@median", "sNest2@median",
                                               "sR11RPS@median", "sSoft2E@median", "sSoft2T@median", "sRD2@median",
                                               "sRD2E@median")}}
EXTRA = ["sDualDup@median", "sDualS2@median", "sAug2@median", "sPL2@median", "sAnsX2@median"]


def boot_idx(n, seed=0):
    return np.random.default_rng(seed).integers(0, n, (BOOT, n))


def main():
    N = {}
    ref = P.load("sDual2@median"); ids = sorted(ref); n = len(ids)
    G = {i: P.group(ref[i]) for i in ids}
    cat = {i: P.cat(ref[i].get("b"), ref[i]["gt"]) for i in ids}
    loss = lambda sub: round(100 * sum(1 - ref[i]["iou"] for i in sub) / n, 2)
    # (a) budget
    N["a_total_loss_pts"] = round(100 - 100 * np.mean([ref[i]["iou"] for i in ids]), 2)
    N["a_budget"] = {}
    for g in ("agree", "disagree", "excl"):
        sub = [i for i in ids if G[i][0] == g]
        N["a_budget"][g] = {"n": len(sub), "pts": loss(sub),
                            **{c: {"n": sum(cat[i] == c for i in sub), "pts": loss([i for i in sub if cat[i] == c])} for c in CATS}}
    # (b) paste baseline on the probe images
    grp = {r["image_id"]: r["group"] for f in ("force_probe_ids.json", "force_probe_ids2.json") if (SPLITS / "probes" / f).exists()
           for r in json.load(open(SPLITS / "probes" / f))}
    rows = [json.loads(l) for f in ("sDual2_force_probe.jsonl", "sDual2_force_probe2.jsonl") if (S3 / f).exists() for l in open(S3 / f)]
    N["b_probe_n"] = {g: sum(1 for r in rows if r["m"] == 0 and grp.get(r["image_id"]) == g) for g in ("err_too_big", "err_too_small", "ctrl_right")}
    N["b_paste_vs_redecode"] = {}
    for g in ("err_too_big", "err_too_small", "ctrl_right"):
        out = {}
        for m in range(4):
            dec = [r for r in rows if r["m"] == m and grp.get(r["image_id"]) == g]
            pas = []
            for r in dec:
                i = r["image_id"]; o = ref[i]; W, H = o["W"], o["H"]; b, gt = o.get("b"), o["gt"]
                if not b:
                    pas.append(0.0); continue
                t = [min(max(round(gt[k] / (W if k % 2 == 0 else H) * 1000), 0), 1000) for k in range(4)]
                box = [t[k] / 1000 * (W if k % 2 == 0 else H) if k < m else b[k] for k in range(4)]
                pas.append(P.iou(box, gt) if box[2] > box[0] and box[3] > box[1] else 0.0)
            out[f"m{m}"] = {"n": len(dec), "redecode_right": round(100 * np.mean([r["iou"] >= .5 for r in dec]), 1),
                            "paste_right": round(100 * np.mean([p >= .5 for p in pas]), 1),
                            "redecode_miou": round(100 * np.mean([r["iou"] for r in dec]), 1),
                            "paste_miou": round(100 * np.mean(pas), 1)}
        N["b_paste_vs_redecode"][g] = out
    # (c) noise over every screen configuration with all 3,000 images and one read
    arms = [a for a in P.ARMS + EXTRA if P.load(a) is not None]
    A = {a: P.load(a) for a in arms}; arms = [a for a in arms if all(i in A[a] for i in ids)]
    X = np.array([[A[a][i]["iou"] for i in ids] for a in arms])
    R = np.array([[P.cat(A[a][i].get("b"), A[a][i]["gt"]) == "right" for i in ids] for a in arms])
    B = boot_idx(n); ses, flips = [], []
    for u in range(len(arms)):
        for v in range(u + 1, len(arms)):
            d = X[u] - X[v]; ses.append(100 * d[B].mean(1).std())
            if {arms[u], arms[v]} != {"sDual2@median", "sDualDup@median"}:   # flips between different configurations only
                flips.append(100 * np.mean(R[u] != R[v]))
    N["c_configs"] = arms; N["c_pairs"] = len(ses); N["c_flip_pairs"] = len(flips)
    N["c_se_range"] = [round(min(ses), 2), round(max(ses), 2)]; N["c_flip_range"] = [round(min(flips), 1), round(max(flips), 1)]
    j = arms.index("sDual2@median"), arms.index("sDualDup@median")
    N["c_runpair_flip"] = round(100 * np.mean(R[j[0]] != R[j[1]]), 1)
    # (d) right panel of Fig. 2 against the configuration each row extends
    N["d_vs_base"] = {}
    for a, base in RIGHT_PANEL.items():
        if a not in A or base not in A:
            continue
        d = np.array([A[a][i]["iou"] - A[base][i]["iou"] for i in ids]); bs = d[B].mean(1)
        N["d_vs_base"][a] = {"base": base, "diff": round(100 * d.mean(), 2),
                             "lo": round(100 * np.percentile(bs, 2.5), 2), "hi": round(100 * np.percentile(bs, 97.5), 2)}
    # (e) boxes as masks on the test split
    files = {"A digits + CE": "A_test.jsonl", "B ruler + CE (greedy)": "B_test.jsonl", "B ruler + CE (median)": "B_test@median.jsonl",
             "Ann ruler + annotator sigma": "Ann_test@median.jsonl", "Asoft2 digits + sigma2": "Asoft2_test.jsonl",
             "Soft2 ruler + sigma2": "Soft2_test@median.jsonl", "Dual ruler sigma2 + digit view": "Dual_test@median.jsonl",
             "Dual views: mixture": "views/Dual@tta4mix_test.jsonl", "Dual views: median of boxes": "views/Dual@tta4med_test.jsonl",
             "Asoft2 views: median of boxes": "views/Asoft2@tta4med_test.jsonl"}
    T = {k: {json.loads(l)["image_id"]: json.loads(l) for l in open(O / f)} for k, f in files.items() if (O / f).exists()}
    T = {k: v for k, v in T.items() if len(v) >= 2373}
    some = next(iter(T.values())); tids = sorted(some)
    acc = {k: [] for k in T}; acc["reference boxes"] = []; frame_bad = empty = 0

    def box_iou(cs, b, W, H, area_gt):
        if not b:
            return 0.0 if area_gt else 1.0
        x1, y1 = max(0, int(np.rint(b[0]))), max(0, int(np.rint(b[1])))   # pixel k covers [k, k+1): round each edge
        x2, y2 = min(W, int(np.rint(b[2]))), min(H, int(np.rint(b[3])))
        if x2 <= x1 or y2 <= y1:
            return 0.0 if area_gt else 1.0
        inter = cs[y2, x2] - cs[y1, x2] - cs[y2, x1] + cs[y1, x1]
        uni = (x2 - x1) * (y2 - y1) + area_gt - inter
        return float(inter / uni) if uni else 1.0

    for i in tids:
        r0 = some[i]; W, H = r0["W"], r0["H"]
        m = np.array(Image.open(GT / i.replace(".jpg", ".png")).convert("L")) > 127
        if m.shape != (H, W):
            frame_bad += 1
        cs = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64); cs[1:, 1:] = m.cumsum(0).cumsum(1)
        a = int(m.sum()); empty += a == 0
        Hm, Wm = m.shape
        acc["reference boxes"].append(box_iou(cs, r0["gt"], Wm, Hm, a))
        for k, d in T.items():
            acc[k].append(box_iou(cs, d[i].get("b"), Wm, Hm, a))
    N["e_mask_n"] = len(tids); N["e_mask_frame_mismatch"] = frame_bad; N["e_mask_empty_gt"] = int(empty)
    N["e_mask_iou"] = {k: round(100 * float(np.mean(v)), 2) for k, v in acc.items()}
    N["e_box_iou_same_files"] = {k: round(100 * float(np.mean([d[i]["iou"] for i in tids])), 2) for k, d in T.items()}
    out = RESULTS / "review_numbers.json"; out.write_text(json.dumps(N, indent=1))
    print(json.dumps(N, indent=1)[:6000]); print("->", out)


if __name__ == "__main__":
    main()
