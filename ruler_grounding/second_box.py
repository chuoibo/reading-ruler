#!/usr/bin/env python3
"""The second box (Sect. 6 of the paper): one more decode from the far mode of a stored ruler read.

Far mode: a box coordinate holds at least 8% of its probability more than 50 ticks from the value written. For the
coordinate with the most far probability (up to --max-alts coordinates, largest far probability first) the model
decodes once more: the coordinates before it are kept at their written values, this coordinate is set to the median
of its densest 51-tick far window, and the coordinates after it follow the median read. Only images with a far mode are
decoded. --check N re-decodes the base path of the first N such images and counts boxes that differ from the stored
read (expected 0 on the GPU model that wrote the read).

  decode:  python -m ruler_grounding.second_box decode --model <merged ruler> --base <median read.jsonl> \
               --split test --floor 2.0 --out <alt.jsonl>
  score:   python -m ruler_grounding.second_box score --base <median read.jsonl> --alt <alt.jsonl> [--w-threshold 40]

Output row of decode: image_id, W, H, size_class, gt, base {b_1000, b, iou}, alts [{j, bin, far_mass, win_mass,
b_1000, b, iou, dist}]. score prints the share of images with a far mode, the share of images whose written box or
first alternative is right (paired interval against the written box alone), the same on the boxes that the width rule
W > threshold rejects, the wrong boxes repaired by the first alternative by error type, the control of a box of twice
the size, and the oracle (the better of the two boxes, mean IoU)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

FAR, HALF, MIN_MASS = 50, 25, 0.08


def alt_mode(top, chosen: int, far: int = FAR, half: int = HALF, min_mass: float = MIN_MASS):
    """top [[value, p], ...], written value -> (alternative value, probability farther than `far` from it, probability
    of the densest window of 2*half+1 values among the far ones), or None when the far probability is below min_mass.
    The alternative value is the median of the probability inside that window."""
    q = np.zeros(1001)
    for k, v in top:
        q[int(k)] = v
    q[max(0, chosen - far): chosen + far + 1] = 0.0
    m = float(q.sum())
    if m < min_mass:
        return None
    c = np.concatenate([[0.0], np.cumsum(q)]); idx = np.arange(1001)
    mass = c[np.minimum(idx + half, 1000) + 1] - c[np.maximum(idx - half, 0)]
    k0 = int(mass.argmax()); a, b = max(k0 - half, 0), min(k0 + half, 1000)
    cs = np.cumsum(q[a: b + 1])
    return a + int(np.searchsorted(cs, cs[-1] / 2.0)), m, float(mass[k0])


def candidates(dist, far: int = FAR, min_mass: float = MIN_MASS, max_alts: int = 2):
    """-> [(far probability, coordinate j, alternative value, window probability)], largest far probability first."""
    if not dist or len(dist) < 4 or any("err" in x or "top" not in x for x in dist[:4]):
        return []
    cand = []
    for j in range(4):
        m = alt_mode(dist[j]["top"], dist[j]["c"], far, HALF, min_mass)
        if m is not None:
            cand.append((m[1], j, m[0], m[2]))
    return sorted(cand, reverse=True)[:max_alts]


def decode(a):
    from .common import load_instruction, user_content, load_image, image_path, parse_response, iou, chat_model, generate
    from .infer import load_ref
    from .reads import make_recorder, apply_view
    ref = {r["image_id"]: r for r in load_ref(a.split)}
    base = [json.loads(l) for l in a.base.open()]
    assert len({r["image_id"] for r in base}) == len(base) and all(r["image_id"] in ref for r in base), "base read does not match the split"
    todo = [(r, candidates(r.get("dist"), a.far, a.min_mass, a.max_alts)) for r in sorted(base, key=lambda r: r["image_id"])]
    todo = [(r, c) for r, c in todo if c][: a.limit or None]
    print(f"{a.base.name}: {len(base)} boxes, {len(todo)} with a far mode ({100 * len(todo) / len(base):.1f}%), "
          f"{sum(len(c) for _, c in todo)} forced decodes", flush=True)
    if a.dry:
        return
    ins = load_instruction(a.split)
    view = "+".join(v for v in (f"minpix:{a.floor}" if a.floor > 0 else "", a.view) if v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["image_id"] for l in a.out.open()} if a.out.exists() else set()
    cm = chat_model(a.model); tok = cm.engine.tokenizer
    t0, n, chk, bad = time.time(), 0, 0, 0
    with a.out.open("a") as f:
        for r, cand in todo:
            iid = r["image_id"]
            if iid in done:
                continue
            W, H, gt, d = r["W"], r["H"], r["gt"], r["dist"]
            img = load_image(image_path(iid, ref[iid].get("image"))); assert img.size == (W, H), iid
            img = apply_view(img, view); uc = user_content(ins, ref[iid]["question"])

            def run(force):
                rec, lp = make_recorder(tok, "median", force)
                raw = generate(cm, uc, img, logits_processor=lp)
                _, k, b = parse_response(raw, W, H)
                return {"b_1000": k, "b": b, "iou": iou(b, gt), "dist": rec.rows}

            if chk < a.check:  # the base path must reproduce the stored box
                chk += 1
                if run({})["b_1000"] != r["b_1000"]:
                    bad += 1
                if chk == a.check:
                    print(f"[check] base path re-decoded on {chk} images: {bad} differ from the stored read", flush=True)
            alts = []
            for far_mass, j, b_alt, win in cand:
                out = run({**{i: d[i]["c"] for i in range(j)}, j: b_alt})
                alts.append({"j": j, "bin": b_alt, "far_mass": round(far_mass, 4), "win_mass": round(win, 4), **out})
            f.write(json.dumps({"image_id": iid, "W": W, "H": H, "size_class": r["size_class"], "gt": gt,
                                "base": {k: r[k] for k in ("b_1000", "b", "iou")}, "alts": alts}) + "\n"); f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(todo) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    if 0 < chk < a.check:
        print(f"[check] base path re-decoded on {chk} images: {bad} differ from the stored read", flush=True)
    print("done", n, flush=True)


def score(a):
    from .common import iou
    from .reliability import width, fill_missing, boot_idx, error_type
    B = {r["image_id"]: r for r in map(json.loads, a.base.open())}
    A = {r["image_id"]: r for r in map(json.loads, a.alt.open())}
    ids = sorted(B); n = len(ids); assert set(A) <= set(ids)
    ok = lambda x: x.get("b") is not None and x.get("iou") is not None
    alts = [[x for x in A[i]["alts"] if ok(x)] if i in A else [] for i in ids]
    base = np.array([float(B[i]["iou"]) for i in ids]); r1 = base >= .5; wr = ~r1
    has = np.array([bool(x) for x in alts]); a1 = np.array([x[0]["iou"] if x else -1.0 for x in alts]); g1 = a1 >= .5
    rej = fill_missing([width(B[i]) for i in ids]) > a.w_threshold
    either = r1 | g1; bi = boot_idx(n)
    ci = lambda f: "[{:+.1f}, {:+.1f}]".format(*(100 * np.percentile([f(s) for s in bi], (2.5, 97.5))))
    P = lambda m: 100 * float(np.mean(m))
    print(f"n = {n}; mean IoU of the written box {100 * base.mean():.2f}; images with a far mode {int(has.sum())} ({P(has):.1f}%)")
    print(f"right box written {P(r1):.1f}%; written box or first alternative right {P(either):.1f}% "
          f"({P(either) - P(r1):+.1f} {ci(lambda s: either[s].mean() - r1[s].mean())})")
    print(f"boxes that the width rejects (W > {a.w_threshold:g}): {int(rej.sum())} ({P(rej):.1f}%); right box written {P(r1[rej]):.1f}%, "
          f"or first alternative {P(either[rej]):.1f}%")
    ct = np.array([error_type(B[i].get("b"), B[i]["gt"]) for i in ids])
    print(f"wrong boxes {int(wr.sum())}: the first alternative is right for {int((wr & g1).sum())} ({100 * (wr & g1).sum() / max(wr.sum(), 1):.1f}%); by error type: "
          + ", ".join(f"{c} {int((g1 & (ct == c)).sum())} of {int((ct == c).sum())}" for c in ("too_large", "too_small", "partial", "elsewhere")))

    def double(r):
        x1, y1, x2, y2 = r["b"]; cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, 2 * (x2 - x1), 2 * (y2 - y1)
        return [max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(float(r["W"]), cx + w / 2), min(float(r["H"]), cy + h / 2)]
    dbl = np.array([bool(B[i].get("b")) and iou(double(B[i]), B[i]["gt"]) >= .5 for i in ids])
    print(f"control, a box of twice the size on every image: written or double-size box right {P(r1 | dbl):.1f}% ({P(r1 | dbl) - P(r1):+.1f})")
    best = np.maximum(base, np.where(has, a1, base))
    print(f"oracle, the better of the written box and the first alternative: mean IoU {100 * base.mean():.2f} -> {100 * best.mean():.2f} "
          f"({100 * (best - base).mean():+.2f} {ci(lambda s: (best[s] - base[s]).mean())} points)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--model", required=True)
    d.add_argument("--base", type=Path, required=True, help="median read of the same model, split, view and GPU model")
    d.add_argument("--split", required=True)
    d.add_argument("--floor", type=float, default=0.0)
    d.add_argument("--view", default="")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--far", type=int, default=FAR)
    d.add_argument("--min-mass", type=float, default=MIN_MASS)
    d.add_argument("--max-alts", type=int, default=2)
    d.add_argument("--check", type=int, default=20)
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--dry", action="store_true", help="no model: count the images and decodes the run would need")
    s = sub.add_parser("score")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--alt", type=Path, required=True)
    s.add_argument("--w-threshold", type=float, default=40.0, help="width rule for the rejected boxes (ticks)")
    a = ap.parse_args()
    decode(a) if a.cmd == "decode" else score(a)


if __name__ == "__main__":
    main()
