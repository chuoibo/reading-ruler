#!/usr/bin/env python3
"""Screen configuration sPL2 ("pseudo-labelled VQA images"), step 1: teacher pseudo-labels on unlabelled in-domain
images. Pool = VizWiz-VQA train/val images that are answerable, not yes/no, with a majority answer given by >= 3 of 10
workers, and in no grounding split (train/val/test), so neither dev/dev2 nor test is touched. The teacher (the merged
sDual2 model, median read, distributions recorded) writes its full answer for each image; step 2 (pl_data.py) keeps the
most confident ones and swaps in the human majority answer.
  python -m ruler_grounding.data.pl_teacher --model MERGED --n 3300 --out $DATA_DIR/pl/sDual2_teacher.jsonl
--redo-from <teacher.jsonl> re-decodes only the rows whose own answer is wrong (matches < 3 of the 10 crowd answers)
with the generation prefix forced to the human majority answer, so every pseudo box grounds the answer that the student
is trained to write (the sPL2 data used both files):
  ... --redo-from $DATA_DIR/pl/sDual2_teacher.jsonl --out $DATA_DIR/pl/sDual2_teacher_forced.jsonl
Needs the VizWiz-VQA annotations as $DATA_DIR/vizwiz/vqa_{train,val}.json and the VQA images in vizwiz/{train,val}/."""
from __future__ import annotations
import argparse, collections, json, random, time
from pathlib import Path
from PIL import Image
from ..common import load_instruction, user_content, parse_response, chat_model, generate
from ..paths import vizwiz_dir
from ..reads import make_recorder


def pool(seed=20261206):
    g = set()
    for s in ("train", "val", "test"):
        g |= set(json.loads((vizwiz_dir() / f"{s}_grounding.json").read_text()).keys())
    out = []
    for src in ("train", "val"):
        vq = vizwiz_dir() / f"vqa_{src}.json"
        for r in json.loads(vq.read_text()):
            iid = r["image"]
            if iid in g or not r.get("answerable", 1) or r.get("answer_type") in ("unanswerable", "yes/no"):
                continue
            if not (vizwiz_dir() / src / iid).exists():
                continue
            ans = collections.Counter(a["answer"].strip().lower() for a in r["answers"] if a.get("answer"))
            maj, cnt = ans.most_common(1)[0]
            if maj in ("unanswerable", "unsuitable", "") or cnt < 3:
                continue
            out.append({"image_id": iid, "split": src, "question": r["question"].strip(), "answer": maj, "n_agree": cnt})
    random.Random(seed).shuffle(out)
    return out


def crowd_answers():
    out = {}
    for src in ("train", "val"):
        vq = vizwiz_dir() / f"vqa_{src}.json"
        for r in json.loads(vq.read_text()):
            out[r["image"]] = [a["answer"] for a in r["answers"] if a.get("answer")]
    return out


def _norm(a):
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(a).lower())).strip()


def answer_right(pred, answers):
    p = _norm(pred)
    return sum(_norm(a) == p for a in answers) >= 3


def prefix_forcer(prefix_ids):
    import torch
    from transformers import LogitsProcessor

    class Force(LogitsProcessor):
        def __init__(self):
            self.n0 = None

        def __call__(self, input_ids, scores):
            if self.n0 is None:
                self.n0 = input_ids.shape[1]
            step = input_ids.shape[1] - self.n0
            if step < len(prefix_ids):
                s = torch.full_like(scores, float("-inf")); s[0, prefix_ids[step]] = 0.0
                return s
            return scores

    return Force()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=3300)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--redo-from", type=Path, default=None, help="re-decode the wrong-answer rows of this teacher file with the human answer forced")
    a = ap.parse_args()
    ins = load_instruction()
    items = pool()[: a.n]
    if a.redo_from:
        ca = crowd_answers(); prev = [json.loads(l) for l in a.redo_from.open()]
        bad = {r["image_id"] for r in prev if not answer_right(r.get("ans") or "", ca.get(r["image_id"], []))}
        items = [it for it in pool() if it["image_id"] in bad]
        print(f"redo: {len(prev)} teacher rows, own answer wrong on {len(bad)}, items {len(items)}", flush=True)
    print("pool items", len(items), flush=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["image_id"] for l in a.out.open()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cm = chat_model(a.model); tok = cm.engine.tokenizer
    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for it in items:
            if it["image_id"] in done:
                continue
            with Image.open(vizwiz_dir() / it["split"] / it["image_id"]) as im:   # plain PIL, as LlamaFactory feeds training images
                img = im.convert("RGB")
            W, H = img.size
            rec, lp = make_recorder(tok, "median")
            if a.redo_from:
                from transformers import LogitsProcessorList
                pids = tok('{"answer": ' + json.dumps(it["answer"], ensure_ascii=False) + ', "bbox_1000": [', add_special_tokens=False)["input_ids"]
                lp = LogitsProcessorList([prefix_forcer(pids)] + list(lp))
            raw = generate(cm, user_content(ins, it["question"]), img, logits_processor=lp)
            ans, k, b = parse_response(raw, W, H)
            f.write(json.dumps({**it, "W": W, "H": H, "raw": raw, "ans": ans, "b_1000": k, "forced_answer": bool(a.redo_from),
                                "dist": [{kk: d[kk] for kk in ("k", "c", "med", "mean")} | {"top": d["top"][:40]} for d in rec.rows if "k" in d]}) + "\n")
            f.flush(); n += 1
            if n % 100 == 0:
                print(f"{n}/{len(items) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
