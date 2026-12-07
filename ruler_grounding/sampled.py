"""Sampled control (equal compute without augmentation): four decodes of the ORIGINAL view, each
coordinate SAMPLED from the renormalised ruler-block distribution (temperature 1), each sample on its own prefix.
Fused two ways, both recorded: coordinate-wise median of the four boxes (corners sorted), and MBR-IoU (the sample with
the highest mean IoU to the other three). The answer and the text before the box come from --pred (as in lockstep.py).
Ruler models only. Rows: b_1000/b/iou = box median; mbr_b/mbr_iou = MBR pick; samples = the four sampled boxes.
  python -m ruler_grounding.sampled --model M --pred outputs/preds/Dual_test@median.jsonl \
      --out outputs/preds/Dual@samp4_test.jsonl [--split test] [--limit N]"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import numpy as np
from .common import load_instruction, user_content, load_image, image_path, iou, chat_model, prompt_inputs
from .infer import load_ref

BOX_T = re.compile(r'"bbox_1000"\s*:\s*\[\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*\]')
NS = 4


def srt(v):
    return [min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", choices=["test", "dev", "dev2"], default="test", help="split of --pred (questions)")
    a = ap.parse_args()
    ins = load_instruction()
    qs = {r["image_id"]: r["question"] for r in load_ref(a.split)}
    pred = sorted((json.loads(l) for l in open(a.pred)), key=lambda r: r["image_id"])[: a.limit or None]
    done = {json.loads(l)["image_id"] for l in open(a.out)} if a.out.exists() else set()
    cm = chat_model(a.model)
    model, tok = cm.engine.model, cm.engine.tokenizer
    dev = model.device
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), 248044]
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")
    gen = torch.Generator(device=dev); gen.manual_seed(0)

    def gen1(ids, mmtype, cache=None, mm=None):
        t = torch.tensor([ids], device=dev)
        kw = {} if mm is None else {k: v for k, v in mm.items() if k != "mm_token_type_ids"}
        o = model.generate(input_ids=t, attention_mask=torch.ones_like(t), mm_token_type_ids=mmtype[:, : len(ids)], **kw,
                           past_key_values=cache, max_new_tokens=1, do_sample=False, output_logits=True,
                           return_dict_in_generate=True, pad_token_id=tok.pad_token_id or eos[0], eos_token_id=eos)
        return torch.softmax(o.logits[0][0].float(), -1), o.past_key_values

    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for r in pred:
            iid = r["image_id"]
            if iid in done:
                continue
            m = BOX_T.search(r["raw"] or "")
            if m is None:
                f.write(json.dumps({**r, "dist": None, "no_box": True, "samp": True}) + "\n"); f.flush(); continue
            raw = r["raw"]; W, H = r["W"], r["H"]
            seps = [raw[m.end(i): m.start(i + 1)] for i in range(1, 4)]
            pre_txt = raw[: m.start(1)]
            img = load_image(image_path(iid)); assert img.size == (W, H)
            content = user_content(ins, qs[iid])
            boxes = []
            with torch.no_grad():
                p_ids, mm = prompt_inputs(cm, content, img)
                ids0 = p_ids + tok.encode(pre_txt, add_special_tokens=False)
                mmtype = torch.zeros(1, len(ids0) + 96, dtype=torch.long, device=dev)
                mmtype[0, : len(p_ids)] = (torch.tensor(p_ids, device=dev) == model.config.image_token_id).long()
                for s in range(NS):
                    ids = list(ids0); probs, cache = gen1(ids, mmtype, None, mm); vals = []
                    for j in range(4):
                        p = probs[lo: hi + 1]; p = p / p.sum()
                        c = int(torch.multinomial(p, 1, generator=gen)); vals.append(c)
                        if j < 3:
                            new = [lo + c] + tok.encode(seps[j], add_special_tokens=False)
                            ids = ids + new; probs, cache = gen1(ids, mmtype, cache)
                    boxes.append(srt(vals))
            k = [int(np.median([b[i] for b in boxes])) for i in range(4)]
            # np.median of 4 values averages the middle two; round down to a tick
            k = srt(k)
            px = lambda v: [v[0] / 1000 * W, v[1] / 1000 * H, v[2] / 1000 * W, v[3] / 1000 * H]
            mb = max(range(NS), key=lambda i: sum(iou(px(boxes[i]), px(boxes[j])) for j in range(NS) if j != i))
            f.write(json.dumps({"image_id": iid, "W": W, "H": H, "size_class": r["size_class"], "gt": r["gt"], "raw": raw,
                                "ans": r["ans"], "b_1000": k, "b": px(k), "iou": iou(px(k), r["gt"]),
                                "mbr_b": px(boxes[mb]), "mbr_iou": iou(px(boxes[mb]), r["gt"]), "orig_iou": r["iou"],
                                "samples": boxes, "samp": True}) + "\n"); f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n}/{len(pred) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
