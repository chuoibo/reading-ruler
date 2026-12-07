"""Lockstep test-time views: the four views decode the box IN LOCKSTEP on one shared
prefix, the way token-level test-time augmentation aggregates next-token distributions (Kaya et al.), for both formats.

Per image: the answer and the text before the box come from the original view's own output (--pred, as in the
independent-view mixture of fuse_views.py). Each view (original, scale 1.15, scale 0.85, brightness 1.15) is prefilled
with that prefix. Then, step by step, the next-token distributions of the four views are averaged and ONE token is
chosen and fed to every view:
  --format tokens : at each coordinate, the four distributions restricted to the ruler block are renormalised, averaged
                    and read at the median (the paper's read), so every view conditions on the same fused corners;
  --format digits : at each digit step, the four full-vocabulary distributions are averaged and the most probable token
                    is taken; a non-digit ends the number (synchronised greedy, at most 4 digits).
The separators between coordinates are copied from the original output. Corners are sorted. Rows match infer.py.
  python -m ruler_grounding.lockstep --model M --format tokens --pred outputs/preds/full/Dual_test@median.jsonl \
      --out outputs/preds/Dual@sync4_test.jsonl [--split test] [--limit N]"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
from .common import load_instruction, user_content, load_image, image_path, iou, chat_model, prompt_inputs
from .infer import load_ref
from .reads import apply_view, VIEWS as _EXTRA

VIEWS = [""] + _EXTRA   # original, scale 1.15, scale 0.85, brightness 1.15
BOX_D = re.compile(r'"bbox_1000"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')
BOX_T = re.compile(r'"bbox_1000"\s*:\s*\[\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*,\s*(<coord_\d+>)\s*\]')


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", choices=["tokens", "digits"], required=True)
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
    dig = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    dig_t = torch.tensor(dig, device=dev)
    lo, hi = (tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")) if a.format == "tokens" else (None, None)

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
            m = (BOX_T if a.format == "tokens" else BOX_D).search(r["raw"] or "")
            if m is None:
                f.write(json.dumps({**r, "dist": None, "no_box": True, "sync": True}) + "\n"); f.flush(); continue
            raw = r["raw"]; W, H = r["W"], r["H"]
            seps = [raw[m.end(i): m.start(i + 1)] for i in range(1, 4)]
            pre_txt = raw[: m.start(1)]
            img0 = load_image(image_path(iid)); assert img0.size == (W, H)
            content = user_content(ins, qs[iid])
            st = []  # per view: [ids, mmtype, cache, probs]
            with torch.no_grad():
                for v in VIEWS:
                    img = apply_view(img0, v)
                    p_ids, mm = prompt_inputs(cm, content, img)
                    ids = p_ids + tok.encode(pre_txt, add_special_tokens=False)
                    mmtype = torch.zeros(1, len(ids) + 96, dtype=torch.long, device=dev)
                    mmtype[0, : len(p_ids)] = (torch.tensor(p_ids, device=dev) == model.config.image_token_id).long()
                    probs, cache = gen1(ids, mmtype, None, mm)
                    st.append([ids, mmtype, cache, probs])

                def feed(new):
                    for s in st:
                        s[0] = s[0] + new
                        s[3], s[2] = gen1(s[0], s[1], s[2])

                vals, rows = [], []
                for j in range(4):
                    if a.format == "tokens":
                        ps = [s[3][lo: hi + 1] / s[3][lo: hi + 1].sum() for s in st]
                        pbar = torch.stack(ps).mean(0)
                        c = int((pbar.cumsum(0) >= 0.5).nonzero()[0])
                        v = [int((p.cumsum(0) >= 0.5).nonzero()[0]) for p in ps]
                        rows.append({"c": c, "view_medians": v, "fused_mode": int(pbar.argmax())})
                        vals.append(c)
                        new = [lo + c]
                        if j < 3:
                            feed(new + tok.encode(seps[j], add_special_tokens=False))
                    else:
                        s_val = ""
                        while True:
                            pbar = torch.stack([s[3] for s in st]).mean(0)
                            k = int(pbar.argmax())
                            if k in dig and len(s_val) < 4 and not (s_val == "0"):
                                s_val += str(dig.index(k)); feed([k])
                            else:
                                break
                        if not s_val:  # the fused distribution prefers a non-digit at the slot: take the best digit
                            s_val = str(int(pbar[dig_t].argmax())); feed([dig[int(s_val)]])
                        c = min(int(s_val), 1000); vals.append(c); rows.append({"c": c})
                        if j < 3:
                            feed(tok.encode(seps[j], add_special_tokens=False))
            k = [min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])]
            b = [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]
            f.write(json.dumps({"image_id": iid, "W": W, "H": H, "size_class": r["size_class"], "gt": r["gt"], "raw": raw,
                                "ans": r["ans"], "b_1000": k, "b": b, "iou": iou(b, r["gt"]), "orig_iou": r["iou"],
                                "sorted": k != vals, "dist": rows, "sync": True}) + "\n"); f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n}/{len(pred) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
