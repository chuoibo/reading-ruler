"""Optional single-image SFT losses for the paired decimal/ruler grounding screen."""

import copy
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..extras import logging


logger = logging.get_logger(__name__)
DIGIT_CUE = "\n- Write every coordinate as a plain integer."
BINS = 1001


class BoxGrammar:
    """Match the supervised bbox field. Clicks, prompt examples and digits in the answer do not enter either loss."""

    def __init__(self, tokenizer, lo):
        self.tok = tokenizer
        self.lo = lo
        self.key = tokenizer.encode('bbox_1000": [', add_special_tokens=False)
        self.sep = tokenizer.encode(", ", add_special_tokens=False)
        comma = tokenizer.encode(",", add_special_tokens=False)
        digits = [tokenizer.encode(str(d), add_special_tokens=False) for d in range(10)]
        if len(comma) != 1 or self.sep[:1] != comma or any(len(ids) != 1 for ids in digits):
            raise ValueError("Round 12 needs single-token native decimal digits and a single comma terminator.")
        self.digits = [ids[0] for ids in digits]
        self.comma = comma[0]

    def box(self, labels, ruler):
        """Absolute unshifted x1 target index and four values, or None for another format or a partial box."""
        digit = {v: i for i, v in enumerate(self.digits)}
        for i, symbol in enumerate(labels):
            if symbol != self.key[0] or labels[i : i + len(self.key)] != self.key:
                continue
            start = pos = i + len(self.key)
            values = []
            for edge in range(4):
                if edge:
                    if labels[pos : pos + len(self.sep)] != self.sep:
                        break
                    pos += len(self.sep)
                if ruler:
                    if pos >= len(labels) or not self.lo <= labels[pos] < self.lo + BINS:
                        break
                    values.append(labels[pos] - self.lo)
                    pos += 1
                else:
                    end = pos
                    while end < len(labels) and labels[end] in digit:
                        end += 1
                    if not 1 <= end - pos <= 4:
                        break
                    spelling = "".join(str(digit[t]) for t in labels[pos:end])
                    value = int(spelling)
                    if value >= BINS or str(value) != spelling:
                        break
                    values.append(value)
                    pos = end
            if len(values) == 4 and pos < len(labels) and labels[pos] >= 0:
                if self.tok.decode([labels[pos]]).startswith("]"):
                    return start, values
        return None


class ViewCollator:
    def __init__(self, collator, grammar, paired_dataset=None):
        self.inner = collator
        self.grammar = grammar
        self.dataset = paired_dataset

    def __call__(self, features):
        if len(features) != 1:
            raise ValueError("Round 12's single-image screen uses per_device_train_batch_size=1.")
        row = dict(features[0])
        index = row.pop("round12_row", None)
        # The multimodal collator pops image metadata. Give it a separate dictionary.
        batch = self.inner([dict(row)])
        box = self.grammar.box(batch["labels"][0].tolist(), ruler=True)
        if box is None:
            if self.dataset is not None and index is not None and index < len(self.dataset) // 2:
                if self.grammar.box(row["labels"], ruler=False) is not None:
                    raise ValueError("The paired training data must place ruler records before their digit siblings.")
            return batch
        batch["round12_box"] = box
        if self.dataset is None or index is None:
            return batch
        half = len(self.dataset) // 2
        if index >= half:
            raise ValueError("A ruler row was found in the decimal half of the paired training data.")
        peer = self.dataset[index + half]
        digit_box = self.grammar.box(peer["labels"], ruler=False)
        if digit_box is None or box[1] != digit_box[1] or row["images"] != peer["images"]:
            raise ValueError(f"Different image or box in Round 12 training pair {index}.")
        prefix = peer["input_ids"][: digit_box[0]]
        raw_position = self.grammar.box(row["labels"], ruler=True)[0]
        tok = self.grammar.tok

        def decode(ids):
            return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        digit_text = decode(prefix)
        if digit_text.count(DIGIT_CUE) != 1 or digit_text.replace(DIGIT_CUE, "", 1) != decode(
            row["input_ids"][:raw_position]
        ):
            raise ValueError(f"Different answer, question or prompt in Round 12 training pair {index}.")
        # Exact sibling tokens through the opening bracket. Both views use these same collated pixels.
        batch["round12_digit_prefix"] = torch.tensor([prefix], dtype=torch.long)
        return batch


class FutureEdges(nn.Module):
    """Three train-only ruler classifiers on the same pre-x1 state."""

    file_name = "round12_future_edges.pt"

    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, 3 * BINS, bias=False, device="cpu", dtype=torch.float32)

    def loss(self, state, targets, sigma):
        logits = self.proj(state.to(self.proj.weight.dtype)).reshape(3, BINS).float()
        ticks = torch.arange(BINS, dtype=logits.dtype, device=logits.device)
        centers = torch.as_tensor(targets, dtype=logits.dtype, device=logits.device)
        target = (-0.5 * ((ticks[None] - centers[:, None]) / sigma).square()).softmax(-1)
        return -(target * logits.log_softmax(-1)).sum()

    def save(self, output_dir):
        torch.save(self.state_dict(), Path(output_dir) / self.file_name)

    def load_weights(self, path):
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def hundred_kl(ruler_logits, digit_mass):
    """KL(stopgrad native decimal bucket distribution || ruler bucket distribution)."""
    z = ruler_logits.float()
    # Ten equal blocks and the singleton endpoint. logsumexp preserves tiny student masses.
    log_mass = torch.cat((z[:1000].reshape(10, 100).logsumexp(-1), z[1000:1001]))
    return F.kl_div(log_mass.log_softmax(-1), digit_mass.detach().to(z), reduction="sum")


def native_hundreds(root, first, second, after_100):
    """Exact bucket masses under native unpadded 0..1000 grammar with locally normalized transitions.

    root[d]; first[d-1,e or comma]; second[d-1,e,f or comma]; after_100[comma or 0].
    Decimal prefixes that already fix a bucket need no further LM evaluations.
    """
    p1 = root.float().softmax(-1)
    p2 = first.float().softmax(-1)
    p3 = second.float().softmax(-1)
    p4 = after_100.float().softmax(-1)
    pairs = p1[1:, None] * p2[:, :10]
    small = p1[0] + (p1[1:] * p2[:, 10]).sum() + (pairs * p3[:, :, 10]).sum()
    triples = pairs[:, :, None] * p3[:, :, :10]
    mass100 = triples[0, 0, 0]
    # Split prefix 100 into "100," and "1000," without subtracting two nearly equal masses.
    one_hundred = torch.cat((mass100[None] * p4[:1], triples[0].flatten()[1:])).sum()
    return torch.cat((small[None], one_hundred[None], triples[1:].sum((1, 2)), (mass100 * p4[1])[None]))


@contextmanager
def teacher_mode(model):
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def native_teacher(model, inputs, prefix, grammar, check_cache):
    """Qwen3.5, one image prefill plus at most ten incremental paths resident at once."""
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = core.config
    if config.model_type != "qwen3_5" or inputs["image_grid_thw"].shape[0] != 1:
        raise ValueError("The Round 12 native decimal teacher expects one Qwen3.5 image.")
    digits = torch.tensor(grammar.digits, device=prefix.device)
    symbols = torch.cat((digits, digits.new_tensor([grammar.comma])))
    stop_zero = symbols[[10, 0]]
    base_mm = {k: inputs[k] for k in ("pixel_values", "image_grid_thw")}

    def prefill(ids, keep, cache):
        return core(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=ids.eq(config.image_token_id).int(),
            **base_mm,
            logits_to_keep=keep,
            use_cache=cache,
            return_dict=True,
        )

    def step(cache, ids, pos):
        batch = len(ids)
        return core(
            input_ids=ids.reshape(batch, 1),
            position_ids=pos.reshape(1, 1, 1).expand(3, batch, 1),
            past_key_values=cache,
            logits_to_keep=1,
            use_cache=True,
            return_dict=True,
        )

    with teacher_mode(model):
        out = prefill(prefix, 1, True)
        cache0 = out.past_key_values
        position = prefix.size(1) + core.model.rope_deltas.reshape(())
        root = out.logits[0, -1, digits].float()
        del out
        firsts, seconds = [], []
        # Each copy starts at the untouched image/text prefix. One-token steps handle recurrent and full attention.
        for d in range(1, 10):
            one = step(copy.deepcopy(cache0), digits[d : d + 1], position)
            firsts.append(one.logits[0, -1, symbols].float())
            cache = one.past_key_values
            cache.reorder_cache(digits.new_zeros(10))
            del one
            two = step(cache, digits, position + 1)
            seconds.append(two.logits[:, -1, :].index_select(-1, symbols).float())
            if d == 1:
                cache = two.past_key_values
                cache.reorder_cache(digits.new_zeros(1))
                three = step(cache, digits[:1], position + 2)
                hundred = three.logits[0, -1, stop_zero].float()
                del three
            del two, cache
        del cache0
        if check_cache:
            # The native branch uses a hybrid recurrent/KV cache. Replay three prefixes once on the actual device.
            ids = torch.cat((prefix, digits[[1, 0, 0]][None]), 1)
            check = prefill(ids, 3, False).logits[0]
            cached = (firsts[0], seconds[0][0], hundred)
            direct = (check[0, symbols], check[1, symbols], check[2, stop_zero])
            tv = max(float((a.softmax(-1) - b.float().softmax(-1)).abs().sum()) / 2 for a, b in zip(cached, direct))
            if not tv <= 0.03:
                raise ValueError(f"Round 12 decimal cache/full replay total variation {tv:.4f} exceeds 0.03.")
            logger.info_rank0(f"Round 12 decimal cache/full replay TV {tv:.5f}.")
        return native_hundreds(root, torch.stack(firsts), torch.stack(seconds), hundred)


class Round12Training:
    def __init__(self, trainer, tok, lo):
        ft = trainer.finetuning_args
        self.mtp = ft.coord_box_mtp_weight
        self.kl = ft.coord_view_kl_weight
        self.sigma = ft.coord_soft_sigma
        if min(self.mtp, self.kl) < 0 or (self.mtp and self.kl) or self.sigma <= 0:
            raise ValueError("Use one positive Round 12 weight with the dual soft-coordinate recipe.")
        if trainer.args.per_device_train_batch_size != 1:
            raise ValueError("The Round 12 training screen needs one image per microbatch.")
        self.lo = lo
        self.grammar = BoxGrammar(tok, lo)
        self.lm_head = trainer.model.get_output_embeddings()
        self.future = None
        self.peer_checked = False
        if self.mtp:
            # Creating a train-only head must leave the base sampler/dropout random streams intact.
            with torch.random.fork_rng(devices=[]):
                self.future = FutureEdges(trainer.model.config.text_config.hidden_size)
            self.future.to(next(trainer.model.parameters()).device)
            trainer.model.add_module("round12_future_edges", self.future)
        dataset = None
        if self.kl:
            dataset = trainer.train_dataset
            if not len(dataset) or len(dataset) % 2:
                raise ValueError("Round 12 KL requires equally many paired ruler and decimal records.")
            trainer.train_dataset = dataset.add_column("round12_row", list(range(len(dataset))))
        trainer.data_collator = ViewCollator(trainer.data_collator, self.grammar, dataset)

    def compute(self, parent_loss, model, inputs, *args, **kwargs):
        inputs = dict(inputs)
        box = inputs.pop("round12_box", None)
        prefix = inputs.pop("round12_digit_prefix", None)
        if not model.training or box is None:
            return parent_loss(model, inputs, *args, **kwargs)
        if self.kl and prefix is None:
            raise ValueError("A training ruler box is missing its validated decimal sibling prefix.")
        start, values = box
        full_length = inputs["labels"].size(1)
        teacher = None
        if self.kl:
            teacher = native_teacher(model, inputs, prefix, self.grammar, not self.peer_checked)
            self.peer_checked = True

        def x1_position(kept):
            # The LM at absolute target index start-1 predicts x1. Kept tails end at the full sequence end.
            pos = start - 1 - (full_length - kept)
            if not 0 <= pos < kept:
                raise ValueError("The kept logits omit the context immediately before x1.")
            return pos

        future_loss = []

        def capture_state(module, args):
            hidden = args[0]
            h = hidden[0, x1_position(hidden.size(1))]
            future_loss.append(self.future.loss(h, values[1:], self.sigma))

        def attach_sum(module, args, outputs):
            if self.mtp:
                if len(future_loss) != 1:
                    raise RuntimeError("Expected one LM-head pre-x1 state.")
                aux = self.mtp * future_loss[0]
            else:
                logits = outputs["logits"]
                z = logits[0, x1_position(logits.size(1)), self.lo : self.lo + BINS]
                aux = self.kl * hundred_kl(z, teacher)
            outputs["round12_aux_sum"] = aux

        # Hooks last one student forward. The existing CE/NTL function supplies the accumulation denominator.
        with ExitStack() as hooks:
            if self.mtp:
                hooks.enter_context(self.lm_head.register_forward_pre_hook(capture_state))
            hooks.enter_context(model.register_forward_hook(attach_sum))
            return parent_loss(model, inputs, *args, **kwargs)
