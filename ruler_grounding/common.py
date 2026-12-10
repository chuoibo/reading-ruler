"""Prompt, image loading, response parsing, box IoU and the Hugging Face decoding path shared by every read.

The decoding path calls model.generate directly. LlamaFactory's HF chat path does not pass mm_token_type_ids, so
Qwen3.5 M-RoPE would treat image tokens as text positions; `generate` builds the prompt exactly as the training
template does (mm_plugin + encode_oneturn) and adds mm_token_type_ids. Decoding is greedy, at most 384 new tokens.
"""
from __future__ import annotations
import hashlib, os, re, sys
from pathlib import Path

from .paths import REPO, data_dir, vizwiz_dir

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
_LF_SRC = REPO / "third_party" / "LlamaFactory" / "src"
if _LF_SRC.is_dir() and str(_LF_SRC) not in sys.path:
    sys.path.insert(0, str(_LF_SRC))

COORD = re.compile(r"<coord_(\d+)>")
IMAGE_PLACEHOLDER = "<image>"

# The training instruction of every configuration (no size tag, format-neutral). Its sha256 prefix is checked so that
# evaluation prompts stay byte-identical to the training records.
INSTRUCTION = (
    "<image>\nYou are a visual grounding assistant. Given an image and a visual question, answer the question and "
    "identify the smallest visible image region that supports the answer.\n\nResponse format:\n"
    '{"answer": str, "bbox_1000": [x1, y1, x2, y2], "positive_points_1000": [[x, y], [x, y]], '
    '"negative_points_1000": [[x, y]]}\n\nCoordinate rules:\n'
    "- Coordinates are normalized integers from 0 to 1000. Origin is top-left. bbox is [x1,y1,x2,y2].\n"
    "- positive_points_1000 are clicks inside the evidence region; negative_points_1000 are near distractors/background.\n"
    "- The bbox must tightly enclose the evidence region and contain all positive points."
)
INSTRUCTION_SHA12 = "c1bebe7fa62e"
# One extra instruction line marks the digit copy of a record (digit-copy recipe); evaluation never uses it.
DIGIT_CUE = "\n- Write every coordinate as a plain integer."


# Second benchmark (Toloka VQA, WSDM Cup 2023): one box per question and no answer text, so the response holds the box
# only. Training records (ruler_grounding.data.toloka) and evaluation use this instruction.
TOLOKA_INSTRUCTION = (
    "<image>\nYou are a visual grounding assistant. Given an image and a visual question, identify the image region that "
    "answers the question.\n\nResponse format:\n{\"bbox_1000\": [x1, y1, x2, y2]}\n\nCoordinate rules:\n"
    "- Coordinates are normalized integers from 0 to 1000. Origin is top-left. bbox is [x1,y1,x2,y2].\n"
    "- The bbox must tightly enclose the region."
)


def load_instruction(split: str = "test") -> str:
    """Instruction of the evaluation split: the VizWiz instruction (test, dev, dev2 and the second set `at`), or the
    box-only instruction of the second benchmark (toloka_dev, toloka_test)."""
    if split.startswith("toloka"):
        return TOLOKA_INSTRUCTION
    assert hashlib.sha256(INSTRUCTION.encode()).hexdigest()[:12] == INSTRUCTION_SHA12
    return INSTRUCTION


def user_content(instruction: str, question: str) -> str:
    return f"{instruction}\nQuestion: {question}"


def load_image(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def image_path(iid: str, rel: str | None = None) -> Path:
    """VizWiz images by id (train, val and test folders); other images by their path relative to $DATA_DIR (the
    `image` field of an evaluation reference, e.g. toloka/images/<id>)."""
    if rel:
        return data_dir() / rel
    split = "val" if "_val_" in iid else ("test" if "_test_" in iid else "train")
    return vizwiz_dir() / split / iid


def parse_response(txt: str, W: int, H: int):
    """Ruler output -> (answer or None, bbox_1000 [4 ints] or None, bbox in pixels or None)."""
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', txt)
    ans = m.group(1) if m else None
    j = txt.find("bbox_1000")
    ks = [int(k) for k in COORD.findall(txt[j:])][:4] if j >= 0 else []
    if len(ks) < 4:
        return ans, None, None
    x1, y1, x2, y2 = (max(0, min(1000, k)) for k in ks)
    x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
    return ans, [x1, y1, x2, y2], [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def chat_model(merged: str):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from llamafactory.chat import ChatModel
    return ChatModel({"model_name_or_path": merged, "template": "qwen3_5_nothink", "infer_backend": "huggingface",
                      "trust_remote_code": True, "image_max_pixels": 6553600, "cutoff_len": 6144,
                      "do_sample": False, "max_new_tokens": 384, "skip_special_tokens": False})


def prompt_inputs(cm, content: str, image):
    """Prompt ids and multimodal inputs, built like the training template. -> (prompt ids, mm inputs on the device)."""
    import torch
    eng = cm.engine
    model, tok, proc, tmpl = eng.model, eng.tokenizer, eng.processor, eng.template
    if IMAGE_PLACEHOLDER not in content:
        content = IMAGE_PLACEHOLDER + content
    msgs = tmpl.mm_plugin.process_messages([{"role": "user", "content": content}], [image], [], [], proc)
    p_ids, _ = tmpl.encode_oneturn(tok, msgs + [{"role": "assistant", "content": ""}], None, None)
    p_ids, _ = tmpl.mm_plugin.process_token_ids(p_ids, None, [image], [], [], tok, proc)
    mm = tmpl.mm_plugin.get_mm_inputs(images=[image], videos=[], audios=[], imglens=[1], vidlens=[0], audlens=[0],
                                      batch_ids=[p_ids], processor=proc)
    mm = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in mm.items()}
    return p_ids, mm


def generate(cm, content: str, image, max_new_tokens: int = 384, logits_processor=None) -> str:
    """Greedy generation with the training prompt and mm_token_type_ids; returns the text before <|im_end|>."""
    import torch
    model, tok = cm.engine.model, cm.engine.tokenizer
    p_ids, mm = prompt_inputs(cm, content, image)
    t = torch.tensor([p_ids], device=model.device)
    if "image_grid_thw" in mm and "mm_token_type_ids" not in mm:
        mm["mm_token_type_ids"] = (t == model.config.image_token_id).int()
    assert int(mm["mm_token_type_ids"].sum()) > 0
    with torch.no_grad():
        out = model.generate(input_ids=t, attention_mask=torch.ones_like(t), **mm, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), 248044],
                             **({"logits_processor": logits_processor} if logits_processor is not None else {}))
    txt = tok.decode(out[0, len(p_ids):], skip_special_tokens=False)
    return txt.split("<|im_end|>")[0]
