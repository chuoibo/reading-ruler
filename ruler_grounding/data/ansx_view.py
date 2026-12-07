#!/usr/bin/env python3
"""Screen configuration sAnsX2 ("records with other crowd answers"). The model writes the answer before the box, and at
test time the box follows the model's own answer, while teacher forcing never shows the box decoder a wrong answer.
This view is a second copy of screen_dual in which a token record, with probability P, gets one of the OTHER crowd
answers of its image (VizWiz: 10 workers; VQA-normalised, not the majority, not a non-answer) in place of the majority
answer. The swapped answer is wrapped in U+2063 marks: the modified supervised processor (third_party/LlamaFactory,
data/processor/supervised.py) removes the marks and masks the span's loss, so the model is never taught a wrong answer;
the box and points stay the reference. Digit records and all first-copy records are unchanged. Trained ONE epoch over
the 9,400 records.
  python -m ruler_grounding.data.ansx_view [--p 0.5]"""
from __future__ import annotations
import argparse, collections, json, random, re
from ..paths import lf_dir, vizwiz_dir

DATA = lf_dir()

MARK = "⁣"
NON_ANSWERS = {"", "unanswerable", "unsuitable", "unsuitable image", "unknown", "i dont know", "idk", "not sure", "none",
               "nothing", "no idea", "cant tell", "can not tell", "cannot tell", "dont know"}


def norm(a: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(a).lower())).strip()


def source_id(img: str) -> str:
    n = img.split("/")[-1]
    return re.sub(r"_ms\d+(\.jpg)$", r"\1", n)


def swap_answer(out: str, alt: str) -> str:
    head = '{"answer": '
    assert out.startswith(head), out[:40]
    s, end = json.JSONDecoder().raw_decode(out[len(head):])
    new = '"' + MARK + json.dumps(alt, ensure_ascii=False)[1:-1] + MARK + '"'
    return head + new + out[len(head) + end:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="screen_dual.json"); ap.add_argument("--dst", default="screen_dualansx.json")
    ap.add_argument("--p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    ann = {}
    for s in ("train", "val"):
        ann.update(json.loads((vizwiz_dir() / f"{s}_grounding.json").read_text()))
    src = json.loads((DATA / a.src).read_text())
    assert not any(MARK in (r["output"] + r["input"] + r["instruction"]) for r in src)
    rng = random.Random(a.seed); second, n_tok, n_alt, n_swap, kinds = [], 0, 0, 0, collections.Counter()
    for r in src:
        rec = dict(r)
        if "<coord_" in r["output"]:
            n_tok += 1
            g = ann[source_id(r["images"][0])]; maj = norm(g["most_common_answer"])
            cur = json.JSONDecoder().raw_decode(r["output"][len('{"answer": '):])[0]
            assert norm(cur) == maj, (cur, maj)
            forms = collections.defaultdict(collections.Counter)   # norm key -> surface forms (lower-case, trailing punctuation off)
            for x in g["answers"]:
                t = re.sub(r"\s+", " ", str(x["answer"] if isinstance(x, dict) else x).lower()).strip().rstrip(".!?,;").strip()
                forms[norm(t)][t] += 1
            alts = sorted(set(forms) - {maj} - NON_ANSWERS)
            n_alt += bool(alts)
            if alts and rng.random() < a.p:
                k = rng.choice(alts); alt = forms[k].most_common(1)[0][0]   # shown as written (e.g. "7:44", "$3.99"), like the majority answers
                rec["output"] = swap_answer(r["output"], alt); n_swap += 1; alt = k
                kinds["substring" if (alt in maj or maj in alt) else "word-overlap" if set(alt.split()) & set(maj.split()) else "different"] += 1
        second.append(rec)
    out = src + second
    tmp = DATA / (a.dst + ".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False)); tmp.rename(DATA / a.dst)
    print(f"token records {n_tok}, with an alternative answer {n_alt}, swapped {n_swap} ({dict(kinds)}); "
          f"labelled {len(src)} + second copy {len(second)} = {len(out)} -> {a.dst}")
    ex = next(r for r in second if MARK in r["output"]); print("example:", ex["input"][:60], "|", ex["output"][:90].replace(MARK, "|"))


if __name__ == "__main__":
    main()
