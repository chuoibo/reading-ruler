"""Value distribution of a DIGIT-STRING coordinate, read like the ruler (the digit-tree median read).

For a digits model, the probability of a value k is spread over a tree of digit tokens: P(k) = P(digits of k) * P(the
number ends after them). We enumerate that tree under the model, one coordinate at a time:
  - the answer and everything before the box are the model's own greedy output (read from --pred, the greedy run);
  - at coordinate j the prefix is that text plus the values already read (median, fed back like the ruler's median read);
  - every digit string s whose probability is >= --tau is expanded with one cached forward step; the number "ends" after
    s with the probability of any non-digit token; strings with a leading zero other than "0" and values > 1000 get no mass;
  - the distribution is renormalised over the enumerated values (the uncovered mass is recorded as "cover").
Reads recorded per coordinate: greedy value (from --pred), mode, median and mean of the enumerated distribution; the box
is written with the median read. Output rows match ruler_grounding.infer (image_id, W, H, size_class, gt, raw, ans, b_1000, b, iou,
dist) plus "greedy_b_1000" and per-coordinate "cover".
  python -m ruler_grounding.digit_tree --model <merged digits model> --pred outputs/preds/A_test.jsonl \
      --out outputs/preds/A_test@digitmedian.jsonl [--split test] [--limit N] [--tau 0.002]"""
from __future__ import annotations
import argparse, copy, json, re, time
from pathlib import Path
from .common import load_instruction, user_content, load_image, image_path, iou, chat_model, prompt_inputs
from .infer import load_ref

BOX = re.compile(r'"bbox_1000"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pred", type=Path, required=True, help="greedy digits predictions (ruler_grounding.infer output)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.002)
    ap.add_argument("--split", choices=["test", "dev", "dev2"], default="test", help="split of --pred (questions)")
    a = ap.parse_args()
    ins = load_instruction()
    qs = {r["image_id"]: r["question"] for r in load_ref(a.split)}
    pred = [json.loads(l) for l in open(a.pred)]
    pred = sorted(pred, key=lambda r: r["image_id"])[: a.limit or None]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["image_id"] for l in open(a.out)}
    cm = chat_model(a.model)
    model, tok = cm.engine.model, cm.engine.tokenizer
    dig = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert all(tok.decode([i]) == str(d) for d, i in enumerate(dig)), "digits are not single tokens"
    dig_t = torch.tensor(dig, device=model.device)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), 248044]

    def step(ids, mmtype, cache):
        """Feed the uncached tail of ids (cache holds the rest) -> (probs over the vocab for the next token, cache)."""
        t = torch.tensor([ids], device=model.device)
        o = model.generate(input_ids=t, attention_mask=torch.ones_like(t), mm_token_type_ids=mmtype[:, : len(ids)],
                           past_key_values=cache, max_new_tokens=1, do_sample=False, output_logits=True,
                           return_dict_in_generate=True, pad_token_id=tok.pad_token_id or eos[0], eos_token_id=eos)
        return torch.softmax(o.logits[0][0].float(), -1), o.past_key_values

    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for r in pred:
            iid = r["image_id"]
            if iid in done:
                continue
            m = BOX.search(r["raw"] or "")
            if m is None:  # no parsable box: keep the greedy row
                f.write(json.dumps({**r, "greedy_b_1000": r.get("b_1000"), "dist": None, "no_box": True}) + "\n"); f.flush()
                continue
            img = load_image(image_path(iid)); W, H = r["W"], r["H"]; assert img.size == (W, H)
            p_ids, mm = prompt_inputs(cm, user_content(ins, qs[iid]), img)
            raw = r["raw"]; greedy = [int(m.group(i)) for i in range(1, 5)]
            seps = [raw[m.end(i): m.start(i + 1)] for i in range(1, 4)]           # text between the numbers, e.g. ", "
            pre_ids = p_ids + tok.encode(raw[: m.start(1)], add_special_tokens=False)
            L_max = len(pre_ids) + 64
            mmtype = torch.zeros(1, L_max, dtype=torch.long, device=model.device)
            mmtype[0, : len(p_ids)] = (torch.tensor(p_ids, device=model.device) == model.config.image_token_id).long()
            with torch.no_grad():
                t = torch.tensor([pre_ids], device=model.device)
                o = model.generate(input_ids=t, attention_mask=torch.ones_like(t), **{k: v for k, v in mm.items() if k != "mm_token_type_ids"},
                                   mm_token_type_ids=mmtype[:, : len(pre_ids)], max_new_tokens=1, do_sample=False,
                                   output_logits=True, return_dict_in_generate=True,
                                   pad_token_id=tok.pad_token_id or eos[0], eos_token_id=eos)
                probs, cache = torch.softmax(o.logits[0][0].float(), -1), o.past_key_values
                ids = list(pre_ids); rows, chosen = [], []
                for j in range(4):
                    # enumerate the digit tree below the current prefix (ids / cache / probs)
                    pv = {}                                            # value -> probability
                    root = probs[dig_t]; root = root / root.sum()       # the box slot always holds a number
                    frontier = [(str(d), float(root[d]), None) for d in range(10) if float(root[d]) >= a.tau]
                    low = sum(float(root[d]) for d in range(10) if float(root[d]) < a.tau)
                    while frontier:
                        s, ps, _ = frontier.pop()
                        c = copy.deepcopy(cache)
                        pr, _ = step(ids + [dig[int(ch)] for ch in s], mmtype, c)
                        pd = pr[dig_t]; pend = max(0.0, 1.0 - float(pd.sum()))
                        if int(s) <= 1000:
                            pv[int(s)] = pv.get(int(s), 0.0) + ps * pend
                        if s == "0" or len(s) >= 4:
                            continue                                  # no leading zeros; 4 digits is the longest value
                        for d in range(10):
                            q = ps * float(pd[d])
                            if q >= a.tau and int(s + str(d)) <= 1000:
                                frontier.append((s + str(d), q, None))
                            else:
                                low += q
                    tot = sum(pv.values())
                    ks = sorted(pv); cum, med = 0.0, ks[0]
                    for k in ks:
                        cum += pv[k] / tot
                        if cum >= 0.5:
                            med = k; break
                    mode = max(pv, key=pv.get); mean = sum(k * v for k, v in pv.items()) / tot
                    top = sorted(pv.items(), key=lambda kv: -kv[1])[:256]
                    rows.append({"k": greedy[j], "mode": mode, "c": med, "med": med, "mean": round(mean, 2),
                                 "cover": round(tot, 5), "top": [[k, round(v / tot, 5)] for k, v in top if v / tot > 1e-4]})
                    chosen.append(med)
                    if j < 3:  # feed the median and the greedy separator back, as the ruler's median read does
                        new = [dig[int(ch)] for ch in str(med)] + tok.encode(seps[j], add_special_tokens=False)
                        if len(ids) + len(new) + 8 > mmtype.shape[1]:
                            mmtype = torch.cat([mmtype, torch.zeros(1, 64, dtype=torch.long, device=model.device)], 1)
                        ids = ids + new
                        probs, cache = step(ids, mmtype, cache)
            k = chosen
            b = [k[0] / 1000 * W, k[1] / 1000 * H, k[2] / 1000 * W, k[3] / 1000 * H]
            f.write(json.dumps({"image_id": iid, "W": W, "H": H, "size_class": r["size_class"], "gt": r["gt"], "raw": raw,
                                "ans": r["ans"], "b_1000": k, "b": b, "iou": iou(b, r["gt"]), "greedy_b_1000": greedy,
                                "greedy_iou": r["iou"], "dist": rows}) + "\n"); f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n}/{len(pred) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
