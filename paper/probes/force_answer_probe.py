#!/usr/bin/env python3
"""Answer probe (Sect. 6, "The level depends on the answer"). For each listed screen image, decode the box with the
median read while FORCING the generated prefix to '{"answer": "<answer>", "bbox_1000": [' (then the model writes the box
itself). answer_probe_ids.json: the crowd's majority answer on images whose own answer was wrong (group wrong_answer)
and, as a control, on images whose own answer was right; alt_probe_ids.json: another crowd answer on right-answer images.
  python paper/probes/force_answer_probe.py --model <merged sDual2> --ids splits/probes/answer_probe_ids.json \
      --out $PRED_DIR/screen/answer_probe_sDual2.jsonl
  python paper/probes/force_answer_probe.py --model <merged sDual2> --ids splits/probes/alt_probe_ids.json \
      --out $PRED_DIR/screen/alt_probe_sDual2.jsonl"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from _items import load_items
from ruler_grounding.common import (load_instruction, user_content, load_image, image_path, parse_response, iou,
                                    chat_model, generate)
from ruler_grounding.reads import pick


def forcing_processor(tok, prefix_ids, decode="median"):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")

    class Proc(LogitsProcessor):
        def __init__(self):
            self.n0, self.rows = None, []

        def __call__(self, input_ids, scores):
            if self.n0 is None:
                self.n0 = input_ids.shape[1]
            step = input_ids.shape[1] - self.n0
            if step < len(prefix_ids):                       # force the answer prefix token by token
                s = torch.full_like(scores, float("-inf")); s[0, prefix_ids[step]] = 0.0
                return s
            j = int(scores[0].argmax())
            if lo <= j <= hi and len(self.rows) < 4:          # the four box coordinates: median read, as ruler_grounding.infer
                p = torch.softmax(scores[0, lo:hi + 1].float(), -1)
                c = pick(p, decode); self.rows.append(c)
                scores = torch.full_like(scores, float("-inf")); scores[0, lo + c] = 0.0
            return scores

    r = Proc()
    return r, LogitsProcessorList([r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ins = load_instruction()
    items = load_items(a.ids)  # [{image_id, W, H, gt, question, answer, group}]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["image_id"] for l in a.out.open()}
    cm = chat_model(a.model); tok = cm.engine.tokenizer
    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for it in items:
            if it["image_id"] in done:
                continue
            img = load_image(image_path(it["image_id"])); assert img.size == (it["W"], it["H"]), it["image_id"]
            prefix = '{"answer": ' + json.dumps(it["answer"], ensure_ascii=False) + ', "bbox_1000": ['
            pids = tok(prefix, add_special_tokens=False)["input_ids"]
            proc, lp = forcing_processor(tok, pids)
            raw = generate(cm, user_content(ins, it["question"]), img, logits_processor=lp)
            ans, k, b = parse_response(raw, it["W"], it["H"])
            f.write(json.dumps({"image_id": it["image_id"], "group": it["group"], "forced": it["answer"], "ans": ans,
                                "b_1000": k, "b": b, "iou": iou(b, it["gt"]), "raw": raw[:300]}) + "\n"); f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} decodes {(time.time() - t0) / n:.2f}s each", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
