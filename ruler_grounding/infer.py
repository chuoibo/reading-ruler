#!/usr/bin/env python3
"""Box predictions of one merged model on one evaluation split, with one read (resumable).

  python -m ruler_grounding.infer --model <merged dir> --format tokens --split test --decode median --floor 2.0 \
      --out outputs/preds/full/Dual@median~minpix2.0_test.jsonl

--format digits   digit strings, greedy (the reference); --digit-conf also records the token confidence of the box
                  (field "conf"; it changes no output)
--format tokens   ruler tokens; --decode argmax (greedy, the mode) | median (the paper's read) | win:R | winmean:R
--floor MP        the input floor: images below MP megapixels are enlarged to MP (the paper uses 2.0); the same as
                  --view minpix:MP, and it composes with --view
Splits: test (2,373), dev (1,000 held-out train/val images), dev2 (2,000 screen-only images), at (second set: 1,499
VizWiz images of VQA-AnswerTherapy outside the benchmark), toloka_dev (1,000) and toloka_test (1,705) (second
benchmark); references from $DATA_DIR/eval/<split>.json (ruler_grounding.data.build_eval_refs, .answertherapy, .toloka).
Every output row: image_id, W, H, size_class, gt (reference box, pixels), raw (model text), ans, b_1000, b (pixels),
iou, dist (ruler models: the recorded distributions of the four box coordinates; null for digits), conf (digits with
--digit-conf).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

from .common import load_instruction, user_content, load_image, image_path, parse_response, iou, chat_model, generate
from .paths import eval_ref
from .reads import (make_recorder, ruler_digits, coord_grammar, parse_digits, apply_view, completed_ids,
                    digit_confidence)

N_EXPECTED = {"test": 2373, "dev": 1000, "dev2": 2000, "at": 1499, "toloka_dev": 1000, "toloka_test": 1705}


def load_ref(split: str):
    p = eval_ref(split)
    if not p.exists():
        raise SystemExit(f"{p} missing: run scripts/prepare_data.sh first (second set / benchmark: see the README)")
    return json.loads(p.read_text())["rows"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged model directory")
    ap.add_argument("--format", choices=["tokens", "digits"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=sorted(N_EXPECTED), default="test")
    ap.add_argument("--limit", type=int, default=0, help="first N images by image_id (smoke test); 0 = all")
    ap.add_argument("--decode", default="argmax", help="ruler read: argmax | median | win:R | winmean:R")
    ap.add_argument("--view", default="", help="test-time view: scale:<f> | bright:<f> | minpix:<MP> ('' = original image)")
    ap.add_argument("--floor", type=float, default=0.0, help="input floor in megapixels (paper: 2.0); 0 = native size")
    ap.add_argument("--digit-conf", action="store_true", help="digits: record the token confidence of the box")
    ap.add_argument("--ruler-digits", action="store_true",
                    help="models trained with coord_read_digits: choose each value on the ruler, write its digits")
    ap.add_argument("--coord-grammar", action="store_true",
                    help="models trained with coord_text_mask: ruler tokens allowed only in coordinate slots")
    ap.add_argument("--coord-reader", type=Path, default=None,
                    help="models trained with coord_fourier_reader: coord_reader.pt saved next to the adapter")
    ap.add_argument("--coord-out-head", type=Path, default=None,
                    help="models trained with coord_fourier_out_head: coord_out_head.pt saved next to the adapter")
    ap.add_argument("--coord-nested-head", type=Path, default=None,
                    help="models trained with coord_nested_head: coord_nested_head.pt saved next to the adapter")
    a = ap.parse_args()
    ins = load_instruction(a.split)
    view = "+".join(v for v in (f"minpix:{a.floor}" if a.floor > 0 else "", a.view) if v)
    assert not (a.digit_conf and a.format != "digits"), "--digit-conf is for digit-string models"
    ref = sorted(load_ref(a.split), key=lambda r: r["image_id"])[: a.limit or None]
    assert a.limit or len(ref) == N_EXPECTED[a.split], len(ref)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(a.out)
    parse = parse_response if a.format == "tokens" and not a.ruler_digits else parse_digits
    cm = chat_model(a.model)
    tok = cm.engine.tokenizer
    if a.coord_reader is not None:
        from llamafactory.train.coord_reader import load_reader
        assert a.format == "tokens"
        rd = load_reader(cm.engine.model, str(a.coord_reader))
        assert (rd.lo, rd.hi) == (tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>"))
    if a.coord_out_head is not None:
        from llamafactory.train.coord_reader import load_reader, CoordFourierOutHead
        assert a.format == "tokens"
        oh = load_reader(cm.engine.model, str(a.coord_out_head), cls=CoordFourierOutHead)
        assert (oh.lo, oh.hi) == (tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>"))
    if a.coord_nested_head is not None:
        from llamafactory.train.coord_reader import load_nested_head
        assert a.format == "tokens"
        nh = load_nested_head(cm.engine.model, str(a.coord_nested_head))
        assert (nh.lo, nh.hi) == (tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>"))
    t0, n = time.time(), 0
    with a.out.open("a") as f:
        for r in ref:
            iid = r["image_id"]
            if iid in done:
                continue
            W, H = r["width"], r["height"]
            img = load_image(image_path(iid, r.get("image"))); assert img.size == (W, H), iid
            gt = [float(v) for v in r["gt"]]
            img = apply_view(img, view)
            rec, lp = make_recorder(tok, a.decode) if a.format == "tokens" else (None, None)
            conf = None
            if a.digit_conf:
                conf, lp = digit_confidence(tok)
            if a.ruler_digits:
                rec, lp = ruler_digits(tok, a.decode)
            if a.coord_grammar:
                from transformers import LogitsProcessorList
                lp = LogitsProcessorList([coord_grammar(tok)] + (list(lp) if lp is not None else []))
            raw = generate(cm, user_content(ins, r["question"]), img, logits_processor=lp)
            ans, k, b = parse(raw, W, H)
            f.write(json.dumps({"image_id": iid, "W": W, "H": H, "size_class": r["size_class"], "gt": gt, "raw": raw,
                                "ans": ans, "b_1000": k, "b": b, "iou": iou(b, gt),
                                "dist": rec.rows if rec is not None else None,
                                **({"conf": conf.summary()} if conf is not None else {})}) + "\n"); f.flush()
            n += 1
            if n % 100 == 0:
                print(f"{n}/{len(ref) - len(done)} {(time.time() - t0) / n:.2f}s/img", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
