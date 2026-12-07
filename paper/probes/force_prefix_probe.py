#!/usr/bin/env python3
"""Forced-prefix probe (Sect. 6, "Later coordinates follow the first ones"). For each listed screen image, decode the
box of a ruler model with the median read, but FORCE the first m box coordinates to the reference ticks (m = 1: x1;
m = 2: x1, y1; m = 3: x1, y1, x2) and let the model complete the rest from its own decisions.
  python paper/probes/force_prefix_probe.py --model <merged sDual2> --ids splits/probes/force_probe_ids.json \
      --out $PRED_DIR/screen/sDual2_force_probe.jsonl --ms 0,1,2,3
  (and the same with force_probe_ids2.json -> sDual2_force_probe2.jsonl)"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from _items import load_items
from ruler_grounding.common import (load_instruction, user_content, load_image, image_path, parse_response, iou,
                                    chat_model, generate)
from ruler_grounding.reads import pick


def forcing_recorder(tok, forced, decode="median"):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")

    class Rec(LogitsProcessor):
        def __init__(self):
            self.rows, self.n0 = [], None

        def __call__(self, input_ids, scores):
            if self.n0 is None:
                self.n0 = input_ids.shape[1]
            j = int(scores[0].argmax())
            if lo <= j <= hi:
                gen = tok.decode(input_ids[0, self.n0:])
                at = gen.find("bbox_1000")
                if at >= 0 and len(self.rows) < 4 and gen.count("<coord_", at) == len(self.rows):
                    p = torch.softmax(scores[0, lo:hi + 1].float(), -1)
                    i = len(self.rows)
                    c = forced[i] if i in forced else pick(p, decode)
                    self.rows.append({"i": i, "c": c, "forced": i in forced, "p_c": round(float(p[c]), 5),
                                      "med": int((p.cumsum(0) >= 0.5).nonzero()[0])})
                    scores = torch.full_like(scores, float("-inf")); scores[0, lo + c] = 0.0
            return scores

    r = Rec()
    return r, LogitsProcessorList([r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--ms", default="0,1,2,3")
    a = ap.parse_args()
    ins = load_instruction()
    items = load_items(a.ids)  # [{image_id, W, H, gt, question, group}]
    ms = [int(m) for m in a.ms.split(",")]
    done = set()
    if a.out.exists():
        for l in a.out.open():
            r = json.loads(l); done.add((r["image_id"], r["m"]))
    cm = chat_model(a.model); tok = cm.engine.tokenizer
    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for it in items:
            iid, W, H, gt = it["image_id"], it["W"], it["H"], it["gt"]
            tick = [round(gt[0] / W * 1000), round(gt[1] / H * 1000), round(gt[2] / W * 1000), round(gt[3] / H * 1000)]
            tick = [min(max(t, 0), 1000) for t in tick]
            img = None
            for m in ms:
                if (iid, m) in done:
                    continue
                img = img or load_image(image_path(iid)); assert img.size == (W, H), iid
                rec, lp = forcing_recorder(tok, {i: tick[i] for i in range(m)})
                raw = generate(cm, user_content(ins, it["question"]), img, logits_processor=lp)
                ans, k, b = parse_response(raw, W, H)
                f.write(json.dumps({"image_id": iid, "m": m, "gt_tick": tick, "b_1000": k, "b": b, "ans": ans,
                                    "iou": iou(b, gt), "rows": rec.rows}) + "\n"); f.flush()
                n += 1
            if n and n % 60 == 0:
                print(f"{n} decodes {(time.time() - t0) / n:.2f}s each", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
