#!/usr/bin/env python3
"""Every number of the analysis section (Sect. 6) from ONE script and ONE agreement rule.
Agreement rule (ruler_grounding.metrics.agreement): the official GT box is one worker's polygon box (within 2 px per edge); the other worker's box
has IoU >= .5 with it -> "agree", < .5 -> "disagree"; images without two polygons or with no matching worker -> "excl".
Sets: the screen images, dev (1,000) + dev2 (2,000) = 3,000 images unseen by every screen configuration. Probe files
(written by paper/probes/*.py) are read from $PRED_DIR/screen. Section (d) needs predictions on 600 seen training images
that this release does not build; it is skipped when they are missing.
  python paper/scripts/paper_numbers.py   ->  paper/results/numbers.json"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import O, S3, RESULTS, VIZWIZ, SPLITS  # noqa: E402
from ruler_grounding.metrics import cat, iou, bbox, qtype  # noqa: E402

ARMS = ["sA", "sAsoft2", "sB@median", "sSoft2@median", "sDual2@median", "sDualAnn@median", "sOrd@median", "sNTLs3@median",
        "sFour2@median", "sFourOut2@median", "sNest2@median", "sRD2@median", "sRD2E@median", "sSoft2E@median", "sSoft2T@median",
        "sSoft2ep2@median", "sSoft2N3@median", "sR11RPS@median", "sR12MTP@median"]   # every screen arm with all 3,000 images (one read each)
meta, ann = {}, {}
for s in ("train", "val"):
    meta.update(json.load(open(VIZWIZ / f"{s}_metadata.json"))); ann.update(json.load(open(VIZWIZ / f"{s}_grounding.json")))


def load(arm, splits=("dev", "dev2")):
    d = {}
    for sp in splits:
        f = S3 / f"{arm}_{sp}.jsonl"
        if not f.exists():
            return None
        for l in open(f):
            r = json.loads(l); r["split"] = sp; d[r["image_id"]] = r
    return d


def group(r):
    """-> (agree | disagree | excl, other worker's box or None) for one prediction row (gt, W, H in pixels)."""
    g, W, H = r["gt"], r["W"], r["H"]; m = meta.get(r["image_id"], {}); wb = []
    for k in (1, 2):
        poly = m.get(f"results_worker{k}", {}).get("Answer_grounding") or []
        wb.append(bbox([(q["x"] * W / 400, q["y"] * H / 500) for q in poly]) if len(poly) >= 3 else None)
    if not all(wb):
        return "excl", None
    d = [max(abs(u - v) for u, v in zip(w, g)) for w in wb]; win = int(d[1] < d[0]); oth = wb[1 - win]
    if d[win] > 2.0:
        return "excl", None
    return ("agree" if iou(oth, g) >= .5 else "disagree"), oth


def norm(a):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(a).lower())).strip()


def main():
    N = {}
    ref = load("sDual2@median"); dig = load("sA"); ids = sorted(ref)
    G = {i: group(ref[i]) for i in ids}
    agree = [i for i in ids if G[i][0] == "agree"]
    N["n_pool"] = len(ids); N["n_agree"] = len(agree); N["n_disagree"] = sum(G[i][0] == "disagree" for i in ids)
    # (b) level vs precision, ruler model (sDual2) on agreed images
    cats = {i: cat(ref[i].get("b"), ref[i]["gt"]) for i in agree}
    wrong = [i for i in agree if cats[i] != "right"]
    N["b_wrong_agree"] = len(wrong); N["b_wrong_kinds"] = {k: sum(cats[i] == k for i in wrong) for k in ("too_big", "too_small", "partial", "elsewhere")}
    N["b_cost_wrong_pts"] = round(100 * sum(1 - ref[i]["iou"] for i in wrong) / len(ids), 2)
    lev = [i for i in wrong if cats[i] in ("too_big", "too_small")]
    N["b_cost_level_pts"] = round(100 * sum(1 - ref[i]["iou"] for i in lev) / len(ids), 2); N["b_level_n"] = len(lev)
    both = [i for i in agree if cats[i] == "right" and cat(dig[i].get("b"), dig[i]["gt"]) == "right"]
    sec = [iou(G[i][1], ref[i]["gt"]) for i in both]
    N["b_bothright_n"] = len(both)
    N["b_bothright_iou"] = {"sDual2": round(100 * np.mean([ref[i]["iou"] for i in both]), 2), "sA": round(100 * np.mean([dig[i]["iou"] for i in both]), 2),
                            "second_annotator": round(100 * np.mean(sec), 2)}
    N["b_precision_headroom_pts"] = round((N["b_bothright_iou"]["second_annotator"] - N["b_bothright_iou"]["sDual2"]) * len(both) / len(ids), 2)
    A = {a: load(a) for a in ARMS}; A = {a: d for a, d in A.items() if d is not None}
    allr = [i for i in ids if all(cat(d[i].get("b"), d[i]["gt"]) == "right" for d in A.values())]
    rng = {a: round(100 * np.mean([d[i]["iou"] for i in allr]), 2) for a, d in A.items()}
    N["b_allright_arms"] = len(A); N["b_allright_n"] = len(allr); N["b_allright_iou_range"] = [min(rng.values()), max(rng.values())]; N["b_allright_iou"] = rng
    # (d) generalisation gap: seen train25 originals vs unseen dev2, same rule
    for arm, key in (("sDual2@median", "sDual2"), ("sA", "sA")):
        seen = load(arm, ("train25",))
        if seen is None:   # predictions on seen training images are not part of this release
            continue
        un = {i: r for i, r in load(arm).items() if r["split"] == "dev2"}
        N[f"d_{key}_seen_n"] = len(seen); N[f"d_{key}_seen_miou"] = round(100 * np.mean([r["iou"] for r in seen.values()]), 2)
        N[f"d_{key}_dev2_miou"] = round(100 * np.mean([r["iou"] for r in un.values()]), 2)
        for nm, D in (("seen", seen), ("dev2", un)):
            sm = [r for r in D.values() if r["size_class"] == "small" and group(r)[0] == "agree"]
            N[f"d_{key}_{nm}_small_agree_n"] = len(sm)
            N[f"d_{key}_{nm}_small_agree_wrong"] = round(100 * np.mean([cat(r.get("b"), r["gt"]) != "right" for r in sm]), 1)
    # (c) third-annotator floor, conditioned on annotator-free cells: the model's own predicted size (box share of the
    # frame, same thresholds as the size classes: < .05 small, < .20 medium) x question type. Two annotators drawn
    # independently from the image's level distribution: P(third disagrees | pair agreed) = (D/2)/(1-D), D = cell
    # disagreement rate. Model rate = non-right share on the cell's agreed images.
    def psize(r):
        b = r.get("b")
        if not b:
            return "none"
        sh = max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / (r["W"] * r["H"])
        return "small" if sh < .05 else ("medium" if sh < .20 else "large")
    cells = {}
    for i in ids:
        gi = G[i][0]
        if gi == "excl":
            continue
        for key in (("size", psize(ref[i])), ("qtype", qtype(ann[i]["question"])), ("size x qtype", (psize(ref[i]), qtype(ann[i]["question"])))):
            c = cells.setdefault(key, {"agree": 0, "disagree": 0, "wrong_agree": 0})
            c[gi] += 1; c["wrong_agree"] += gi == "agree" and cat(ref[i].get("b"), ref[i]["gt"]) != "right"
    def floor_row(c):
        D = c["disagree"] / max(1, c["agree"] + c["disagree"]); fl = (D / 2) / (1 - D) if D < 1 else float("nan")
        mr = c["wrong_agree"] / max(1, c["agree"])
        return {"n_agree": c["agree"], "D": round(100 * D, 1), "floor": round(100 * fl, 1), "model": round(100 * mr, 1), "excess_images": round((mr - fl) * c["agree"], 1)}
    N["c_floor_by_size"] = {k[1]: floor_row(v) for k, v in cells.items() if k[0] == "size"}
    N["c_floor_by_qtype"] = {k[1]: floor_row(v) for k, v in cells.items() if k[0] == "qtype"}
    exc = [floor_row(v)["excess_images"] for k, v in cells.items() if k[0] == "size x qtype"]
    N["c_excess_images_cells"] = round(sum(e for e in exc if e > 0), 1); N["c_excess_images_net"] = round(sum(exc), 1)
    # (f3) the same net excess with the forced-crowd-answer boxes on the 420 wrong-answer images (answer probe)
    import copy
    orc = copy.deepcopy(ref)
    for l in open(S3 / "answer_probe_sDual2.jsonl"):
        q = json.loads(l)
        if q["group"] == "wrong_answer":
            orc[q["image_id"]]["b"] = q["b"]; orc[q["image_id"]]["iou"] = q["iou"]
    cells2 = {}
    for i in ids:
        gi = G[i][0]
        if gi == "excl":
            continue
        c = cells2.setdefault((psize(orc[i]), qtype(ann[i]["question"])), {"agree": 0, "disagree": 0, "wrong_agree": 0})
        c[gi] += 1; c["wrong_agree"] += gi == "agree" and cat(orc[i].get("b"), orc[i]["gt"]) != "right"
    N["f3_excess_net_with_forced_answers"] = round(sum(floor_row(v)["excess_images"] for v in cells2.values()), 1)
    # (f) answer link, sDual2
    acc, own = [], {}
    for i in ids:
        A10 = [norm(v["answer"] if isinstance(v, dict) else v) for v in ann[i]["answers"]]
        m = sum(v == norm(ref[i].get("ans") or "") for v in A10); acc.append(min(1, m / 3)); own[i] = m
    N["f_vqa_acc"] = round(100 * np.mean(acc), 2)
    for nm, sel in (("wrong", lambda m: m == 0), ("right", lambda m: m >= 3)):
        s = [i for i in ids if sel(own[i])]
        N[f"f_own_{nm}_n"] = len(s); N[f"f_own_{nm}_boxright"] = round(100 * np.mean([cat(ref[i].get("b"), ref[i]["gt"]) == "right" for i in s]), 1)
    P = [json.loads(l) for l in open(S3 / "answer_probe_sDual2.jsonl")]
    for gname in ("wrong_answer", "right_answer"):
        rows = [p for p in P if p["group"] == gname]
        cb = [cat(ref[p["image_id"]].get("b"), ref[p["image_id"]]["gt"]) for p in rows]; ca = [cat(p.get("b"), ref[p["image_id"]]["gt"]) for p in rows]
        N[f"f_probe_{gname}"] = {"n": len(rows), "rescued": sum(b != "right" and a == "right" for b, a in zip(cb, ca)),
                                 "broken": sum(b == "right" and a != "right" for b, a in zip(cb, ca)),
                                 "pooled_pts": round(100 * sum(p["iou"] - ref[p["image_id"]]["iou"] for p in rows) / len(ids), 2)}
        ag = [p for p in rows if G[p["image_id"]][0] == "agree"]
        N[f"f_probe_{gname}"]["agree_pts_official"] = round(100 * sum(p["iou"] - ref[p["image_id"]]["iou"] for p in ag) / len(ids), 2)
        N[f"f_probe_{gname}"]["agree_pts_other"] = round(100 * sum(iou(p["b"], G[p["image_id"]][1]) - iou(ref[p["image_id"]]["b"], G[p["image_id"]][1])
                                                               for p in ag if p.get("b") and ref[p["image_id"]].get("b")) / len(ids), 2)
    # (f2) answer accuracy does not grow with 4x the training answers: dev (1,000), full-data arms vs 25% arms
    full = {"full A": "A_dev.jsonl", "full B@median": "B_dev@median.jsonl", "full Asoft2": "Asoft2_dev.jsonl"}
    vq = {}
    for nm, f in list(full.items()) + [("25% sA", None), ("25% sDual2@median", None), ("25% sSoft2@median", None)]:
        d = {json.loads(l)["image_id"]: json.loads(l) for l in open(O / f)} if f else \
            {i: r for i, r in load(nm.split(" ")[1]).items() if r["split"] == "dev"}
        a10 = lambda i: [norm(v["answer"] if isinstance(v, dict) else v) for v in ann[i]["answers"]]
        vq[nm] = round(100 * np.mean([min(1, sum(v == norm(d[i].get("ans") or "") for v in a10(i)) / 3) for i in d]), 2)
    N["f2_dev_vqa_acc"] = vq
    # (f4) partial readings (own answer strictly inside a crowd answer) on the wrong-answer images: box categories
    #      with the own answer vs with the crowd majority answer forced
    probe = {json.loads(l)["image_id"]: json.loads(l) for l in open(S3 / "answer_probe_sDual2.jsonl")}
    part = []
    for i, q in probe.items():
        if q["group"] != "wrong_answer":
            continue
        a = norm(ref[i].get("ans") or ""); C = [c for c in (norm(v["answer"] if isinstance(v, dict) else v) for v in ann[i]["answers"]) if c]
        if a in ("unanswerable", "unsuitable", "") or norm(ann[i]["most_common_answer"]) in ("unanswerable", "unsuitable"):
            continue
        if any(a in c and a != c for c in C):
            part.append((cat(ref[i].get("b"), ref[i]["gt"]), cat(q.get("b"), ref[i]["gt"])))
    N["f4_partial_readings"] = {"n": len(part), "too_small_own": sum(x == "too_small" for x, _ in part),
                                "too_small_forced": sum(y == "too_small" for _, y in part),
                                "right_own": sum(x == "right" for x, _ in part), "right_forced": sum(y == "right" for _, y in part)}
    # (f5) the answer link at full data: dev 1,000, box-right rate on own-wrong vs own-right answers
    f5 = {}
    for nm, f in (("full A", "A_dev.jsonl"), ("full Asoft2", "Asoft2_dev.jsonl"), ("full B@median", "B_dev@median.jsonl"), ("full Ann@median", "Ann_dev@median.jsonl")):
        d = [json.loads(l) for l in open(O / f)]
        mm = lambda r: sum(norm(v["answer"] if isinstance(v, dict) else v) == norm(r.get("ans") or "") for v in ann[r["image_id"]]["answers"])
        w = [r for r in d if mm(r) == 0]; rt = [r for r in d if mm(r) >= 3]
        br = lambda X: round(100 * np.mean([cat(r.get("b"), r["gt"]) == "right" for r in X]), 1)
        f5[nm] = {"own_wrong_share": round(100 * len(w) / len(d), 1), "box_right_wrong": br(w), "box_right_right": br(rt)}
    N["f5_full_data_answer_link_dev"] = f5
    # (f6) reverse probe: ANOTHER crowd answer forced on 300 right-answer images: share of boxes moved (IoU < .5 with
    #      the own box) and right boxes broken, overall and on text/name questions
    alt = [json.loads(l) for l in open(S3 / "alt_probe_sDual2.jsonl")]
    mv = lambda q: (iou(q.get("b"), ref[q["image_id"]].get("b")) < .5) if q.get("b") and ref[q["image_id"]].get("b") else True
    rt0 = lambda q: cat(ref[q["image_id"]].get("b"), ref[q["image_id"]]["gt"]) == "right"
    rt1 = lambda q: cat(q.get("b"), ref[q["image_id"]]["gt"]) == "right"
    tn = [q for q in alt if qtype(ann[q["image_id"]]["question"]) == "text/name"]
    N["f6_alt_answer_probe"] = {"n": len(alt), "moved_pct": round(100 * np.mean([mv(q) for q in alt]), 1),
                                "right_before": sum(rt0(q) for q in alt), "broken": sum(rt0(q) and not rt1(q) for q in alt),
                                "rescued": sum(rt1(q) and not rt0(q) for q in alt),
                                "textname_n": len(tn), "textname_moved_pct": round(100 * np.mean([mv(q) for q in tn]), 1),
                                "textname_broken": sum(rt0(q) and not rt1(q) for q in tn),
                                "colour_moved_pct": round(100 * np.mean([mv(q) for q in alt if qtype(ann[q["image_id"]]["question"]) == "color"]), 1)}
    # (a) screen resolution: every pair of the ARMS on the same 3,000 images: bootstrap SE of the pooled paired delta
    # (4,000 image resamples, seed 0) and the share of images whose right/wrong category flips.
    arms = list(A); X = np.array([[A[a][i]["iou"] for i in ids] for a in arms]); Rt = np.array([[cat(A[a][i].get("b"), A[a][i]["gt"]) == "right" for i in ids] for a in arms])
    B = np.random.default_rng(0).integers(0, len(ids), (4000, len(ids))); ses, flips = [], []
    for u in range(len(arms)):
        for v in range(u + 1, len(arms)):
            d = X[u] - X[v]; ses.append(100 * d[B].mean(1).std()); flips.append(100 * np.mean(Rt[u] != Rt[v]))
    N["a_pairs"] = len(ses); N["a_se_range"] = [round(min(ses), 2), round(max(ses), 2)]; N["a_se_median"] = round(float(np.median(ses)), 2)
    N["a_flip_range"] = [round(min(flips), 1), round(max(flips), 1)]; N["a_flip_median"] = round(float(np.median(flips)), 1)
    N["a_mde_run_noise_0_to_0.3"] = [round(2.8 * float(np.median(ses)), 2), round(2.8 * float(np.sqrt(np.median(ses) ** 2 + 0.3 ** 2)), 2)]
    # (e) forcing the first m box coordinates to the reference ticks (forced-prefix probe, sDual2)
    # probe 1 (258 ids) + probe 2 (the 41 ids it missed): together exactly the 166 too-large and 73 too-small
    # boxes on agreed images under the agreement rule
    grp = {r["image_id"]: r["group"] for f in ("force_probe_ids.json", "force_probe_ids2.json")
           if (SPLITS / "probes" / f).exists() for r in json.load(open(SPLITS / "probes" / f))}
    fr = [json.loads(l) for f in ("sDual2_force_probe.jsonl", "sDual2_force_probe2.jsonl") if (S3 / f).exists() for l in open(S3 / f)]
    for g in ("err_too_big", "err_too_small", "ctrl_right"):
        N[f"e_{g}"] = {f"m{m}": {"right": round(100 * np.mean([r["iou"] >= .5 for r in fr if grp.get(r["image_id"]) == g and r["m"] == m]), 0),
                                  "miou": round(100 * np.mean([r["iou"] for r in fr if grp.get(r["image_id"]) == g and r["m"] == m]), 1)} for m in range(4)}
        N[f"e_{g}"]["n"] = sum(1 for r in fr if grp.get(r["image_id"]) == g and r["m"] == 0)
    out = RESULTS / "numbers.json"; out.write_text(json.dumps(N, indent=1))
    for k, v in N.items():
        if k != "b_allright_iou":
            print(f"{k}: {v}")
    print("->", out)


if __name__ == "__main__":
    main()
