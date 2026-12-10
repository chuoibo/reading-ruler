"""Reads of the coordinate distributions at decoding time (Hugging Face logits processors).

Ruler models write each coordinate as one of 1,001 tokens <coord_0> ... <coord_1000>. At every step whose greedy token
is a ruler token after the "bbox_1000" key, the softmax restricted to the block is a distribution p over the values
0..1000. `make_recorder` records it for the four box coordinates (mode, median, mean and the bins with p > 1e-4 among
the top 256) and, for a read other than the mode, emits the chosen value instead and feeds it back, so that later
coordinates condition on the value actually written. With `force`, given box coordinates are set to fixed values (the
second box, ruler_grounding.second_box).

Digit-string models: `digit_confidence` records, without changing the output, the log-probability of every greedy token
and the probabilities of the ten digit tokens at digit steps; `digit_conf_summary` turns them into the per-number token
confidence that ruler_grounding.reliability scores (the place-aware digit entropy of the paper).

`apply_view` also holds the input floor of the paper: `minpix:2.0` enlarges an image below 2 MP to 2 MP (aspect kept).
"""
from __future__ import annotations
import json, re

INT = re.compile(r"-?\d+")


def pick(p, rule):
    """Decision rule on one block-restricted coordinate distribution p [1001] -> value.
    argmax        highest single value (greedy, the mode)
    median        smallest k with cumulative probability >= 1/2 (Bayes decision under absolute loss)
    win:R         heaviest window of 2R+1 values, then the mode inside that window
    winmean:R     same window, then the rounded mean of the mass inside it"""
    import torch
    if rule == "argmax":
        return int(p.argmax())
    if rule == "median":
        return int((p.cumsum(0) >= 0.5).nonzero()[0])
    if rule.startswith(("win:", "winmean:")):
        mean_inside = rule.startswith("winmean:")
        R = int(rule.split(":")[1])
        c = torch.nn.functional.pad(p.cumsum(0), (R + 1, R), mode="constant", value=0.0)
        c[-R:] = float(p.sum()) if R > 0 else c[-R:]
        mass = c[2 * R + 1:] - c[: p.numel()]  # mass[k] = sum p[k-R .. k+R]
        k = int(mass.argmax())
        a, b = max(k - R, 0), min(k + R, p.numel() - 1)
        if mean_inside:
            w = p[a: b + 1].double()
            return int(torch.round((w * torch.arange(a, b + 1, dtype=torch.float64, device=p.device)).sum() / w.sum()))
        return a + int(p[a: b + 1].argmax())
    raise ValueError(rule)


def make_recorder(tok, decode="argmax", force=None):
    """LogitsProcessor for ruler models: records the block-restricted softmax of the first 4 coordinate tokens (= the
    box) and, when decode != argmax, forces the value chosen by `pick` at every coordinate step. force = {i: value}
    sets box coordinate i (0..3 = x1, y1, x2, y2) to value instead of the read (the second box decodes with the
    coordinates before the branch kept and the branch coordinate moved to the far mode)."""
    force = force or {}
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")

    class Rec(LogitsProcessor):
        """One instance per sample. Only coordinate steps after the "bbox_1000" key count: a model can emit a stray
        coordinate token inside the answer string, which is not a box coordinate."""

        def __init__(self):
            self.rows = []
            self.n0 = None

        def __call__(self, input_ids, scores):
            try:
                if self.n0 is None:
                    self.n0 = input_ids.shape[1]  # first call: input_ids is the prompt
                j = int(scores[0].argmax())
                if lo <= j <= hi:
                    gen = tok.decode(input_ids[0, self.n0:])
                    at = gen.find("bbox_1000")
                    if at >= 0:
                        p = torch.softmax(scores[0, lo:hi + 1].float(), -1)
                        i_box = gen.count("<coord_", at)  # index of the coordinate being decided (0..3 = the box)
                        c = force[i_box] if i_box in force else pick(p, decode)
                        if len(self.rows) < 4 and i_box == len(self.rows):
                            med = int((p.cumsum(0) >= 0.5).nonzero()[0])
                            mean = float((p * torch.arange(p.numel(), device=p.device)).sum())
                            v, i = p.topk(256)
                            self.rows.append({"k": j - lo, "c": c, "med": med, "mean": round(mean, 2),
                                              "top": [[int(a), round(float(b), 5)] for a, b in zip(i, v) if b > 1e-4]})
                        if c != j - lo:
                            scores = torch.full_like(scores, float("-inf"))
                            scores[0, lo + c] = 0.0
            except Exception as e:  # never let the recorder break an evaluation
                self.rows.append({"err": str(e)[:80]})
            return scores

    rec = Rec()
    return rec, LogitsProcessorList([rec])


def ruler_digits(tok, decode="median"):
    """LogitsProcessor for models trained with coord_read_digits ("value fed back as digits"): in a coordinate slot, if
    the top token is a ruler token, the value is chosen on the block with `pick(decode)` and its digits are written, one
    per step; the distributions of the first 4 slots are recorded like make_recorder. Outside slots the block is
    removed. -> (recorder with .rows, processor list)"""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")
    did = {str(d): tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}

    class RD(LogitsProcessor):
        def __init__(self):
            self.n0, self.seen, self.plan, self.rows = None, False, [], []

        def __call__(self, input_ids, scores):
            if self.n0 is None:
                self.n0 = input_ids.shape[1]
            if self.plan:
                d = self.plan.pop(0)
                out = torch.full_like(scores, float("-inf")); out[0, did[d]] = 0.0
                return out
            if not self.seen:
                self.seen = "_1000" in tok.decode(input_ids[0, self.n0:])
            slot = self.seen and tok.decode(input_ids[0, max(self.n0, input_ids.shape[1] - 6):]).rstrip().endswith(("[", ","))
            j = int(scores[0].argmax())
            if slot and lo <= j <= hi:
                p = torch.softmax(scores[0, lo:hi + 1].float(), -1)
                c = pick(p, decode)
                if len(self.rows) < 4:
                    med = int((p.cumsum(0) >= 0.5).nonzero()[0])
                    mean = float((p * torch.arange(p.numel(), device=p.device)).sum())
                    v, i = p.topk(256)
                    self.rows.append({"k": j - lo, "c": c, "med": med, "mean": round(mean, 2),
                                      "top": [[int(a), round(float(b), 5)] for a, b in zip(i, v) if b > 1e-4]})
                st = str(c); self.plan = list(st[1:])
                out = torch.full_like(scores, float("-inf")); out[0, did[st[0]]] = 0.0
                return out
            scores = scores.clone(); scores[0, lo:hi + 1] = float("-inf")
            return scores

    rd = RD()
    return rd, LogitsProcessorList([rd])


def coord_grammar(tok):
    """LogitsProcessor: ruler tokens are allowed only in a coordinate slot (a "..._1000" key written and the text so far
    ending with "[" or ","). Needed by models trained with coord_text_mask ("no ruler tokens in text")."""
    import torch
    from transformers import LogitsProcessor
    lo, hi = tok.convert_tokens_to_ids("<coord_0>"), tok.convert_tokens_to_ids("<coord_1000>")

    class Grammar(LogitsProcessor):
        def __init__(self):
            self.n0, self.seen = None, False

        def __call__(self, input_ids, scores):
            if self.n0 is None:
                self.n0 = input_ids.shape[1]
            if not self.seen:
                self.seen = "_1000" in tok.decode(input_ids[0, self.n0:])
            ok = self.seen and tok.decode(input_ids[0, max(self.n0, input_ids.shape[1] - 6):]).rstrip().endswith(("[", ","))
            if not ok:
                scores = scores.clone()
                scores[0, lo:hi + 1] = float("-inf")
            return scores

    return Grammar()


def digit_answer(txt: str):
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', txt)
    return m.group(1) if m else None


def project_digit_box(ks, W: int, H: int):
    x1, y1, x2, y2 = (max(0, min(1000, v)) for v in ks)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [x1, y1, x2, y2], [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]


def parse_digits(txt: str, W: int, H: int):
    """Digit-string output -> (answer or None, bbox_1000 or None, bbox in pixels or None)."""
    ans = digit_answer(txt)
    j = txt.find('"bbox_1000"')
    if j < 0:
        return ans, None, None
    seg = txt[j + len('"bbox_1000"'):]
    k = seg.find("]")
    ks = [int(x) for x in INT.findall(seg[: k if k >= 0 else len(seg)])][:4]
    if len(ks) < 4:
        return ans, None, None
    return ans, *project_digit_box(ks, W, H)


FLOOR_MP = 2.0   # the input floor of the paper, fixed on dev


def apply_view(img, view: str):
    """Test-time views: '' = the original image; scale:<f> = bicubic resize by f; bright:<f> = PIL brightness by f;
    minpix:<MP> = the input floor: an image with fewer than MP megapixels is enlarged (bicubic, aspect kept) to MP
    megapixels, larger images are left as they are; area:<MP> = every image resized to MP megapixels. Views compose
    left to right with '+', e.g. minpix:2.0+scale:1.15. Box coordinates are normalised per axis, so a view needs no
    coordinate mapping."""
    if not view:
        return img
    if "+" in view:
        for v in view.split("+"):
            img = apply_view(img, v)
        return img
    kind, f = view.split(":"); f = float(f)
    if kind in ("minpix", "area"):
        from PIL import Image
        s = (f * 1e6 / (img.width * img.height)) ** 0.5
        if kind == "minpix" and s <= 1.0:
            return img
        return img.resize((max(32, round(img.width * s)), max(32, round(img.height * s))), Image.BICUBIC)
    if kind == "scale":
        from PIL import Image
        return img.resize((max(28, round(img.width * f)), max(28, round(img.height * f))), Image.BICUBIC)
    if kind == "bright":
        from PIL import ImageEnhance
        return ImageEnhance.Brightness(img).enhance(f)
    raise ValueError(f"unknown view {view!r}")


def digit_confidence(tok):
    """LogitsProcessor for DIGIT-STRING models that changes nothing: it records, for every greedy token, its
    log-probability and, when the token is a digit, the probabilities of the ten digit tokens at that step. After the
    decode, `rec.summary()` gives the token confidence of the written box (digit_conf_summary). One instance per sample."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    dig = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(x) == 1 for x in dig), "digits are not single tokens in this tokenizer"
    dig = [x[0] for x in dig]; digset = set(dig)

    class Conf(LogitsProcessor):
        def __init__(self):
            self.steps = []  # (token id, log p of the greedy token, probabilities of the ten digits or None)

        def __call__(self, input_ids, scores):
            try:
                lsm = torch.log_softmax(scores[0].float(), -1)
                j = int(lsm.argmax())
                pd = [round(float(v), 4) for v in lsm[dig].exp()] if j in digset else None
                self.steps.append((j, float(lsm[j]), pd))
            except Exception:  # never let the recorder break an evaluation
                self.steps.append((-1, 0.0, None))
            return scores

        def summary(self):
            return digit_conf_summary([(tok.decode([j]) if j >= 0 else "", lp, pd) for j, lp, pd in self.steps])

    rec = Conf()
    return rec, LogitsProcessorList([rec])


def digit_conf_summary(pieces):
    """pieces = [(text of one generated token, its log p, ten digit probabilities or None)]. Returns, for the first
    "bbox_1000": [...] list, {"lp": [sum of log p of the digit tokens of each number], "dig": [for each number, the
    ten-digit probability vector of each of its digit positions, most significant first], "n_tok": tokens inside the
    brackets}, or None when the list is not found."""
    try:
        txt = ""; spans = []
        for piece in pieces:
            t, lp = piece[0], piece[1]; pd = piece[2] if len(piece) > 2 else None
            spans.append((len(txt), len(txt) + len(t), lp, pd)); txt += t
        at = txt.find('"bbox_1000"')
        lb = txt.find("[", at) if at >= 0 else -1
        rb = txt.find("]", lb) if lb >= 0 else -1
        if rb < 0:
            return None
        lps = []; digs = []; pos = lb + 1
        for part in txt[lb + 1:rb].split(","):
            s0, e0 = pos, pos + len(part); pos = e0 + 1
            mine = [(u, v, lp, pd) for u, v, lp, pd in spans
                    if u < e0 and v > s0 and any(ch.isdigit() for ch in txt[max(u, s0):min(v, e0)])]
            lps.append(round(sum(x[2] for x in mine), 5)); digs.append([x[3] for x in mine if x[3] is not None])
        return {"lp": lps, "dig": digs, "n_tok": sum(1 for u, v, _, _ in spans if u < rb and v > lb + 1)}
    except Exception as e:
        return {"err": str(e)[:80]}


VIEWS = ["scale:1.15", "scale:0.85", "bright:1.15"]   # the three views besides the original, fixed before any scoring


def completed_ids(path):
    done = set()
    if path.exists():
        with path.open() as saved:
            for line in saved:
                done.add(json.loads(line)["image_id"])
    return done
