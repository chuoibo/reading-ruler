# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Value reader for atomic coordinate tokens (coordinate-token study).

Measured link: a model that writes <coord_k> reads its own written value back much less precisely than a
model that writes digits (ridge probe at layer 6: ~59 vs ~24 ticks), because the input row of <coord_k> carries the
value only coarsely (desc_init makes digit-permutation twins one vector; training moves rows by ~1/3 only).

The reader adds, on the INPUT side only, Fourier features of the value (FoNE-style, Zhou et al. 2025):
    embed(<coord_k>) = row_k + scale * W phi(k),   phi(k) = [k/1000, cos(2 pi k/T), sin(2 pi k/T) for T in PERIODS]
W starts at zero, so the arm starts exactly at its parent; the output rows (logits) are untouched. The reader is a
forward hook on the input embedding module, used in training (attached to the PEFT model) and at inference (attached to
the merged model by ruler_grounding/infer.py --coord-reader <file>).
"""

import math
import os

import torch
from torch import nn


PERIODS = (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
FILE_NAME = "coord_reader.pt"


class CoordFourierReader(nn.Module):
    def __init__(self, hidden: int, lo: int, hi: int, scale: float = 0.01, periods=PERIODS) -> None:
        super().__init__()
        self.lo, self.hi, self.scale, self.periods = int(lo), int(hi), float(scale), tuple(int(t) for t in periods)
        k = torch.arange(self.hi - self.lo + 1, dtype=torch.float32)
        feats = [k / 1000.0]
        for t in self.periods:
            feats += [torch.cos(2 * math.pi * k / t), torch.sin(2 * math.pi * k / t)]
        self.register_buffer("phi", torch.stack(feats, 1), persistent=False)  # [1001, 1 + 2 * len(periods)]
        self.proj = nn.Linear(self.phi.size(1), hidden, bias=False)
        nn.init.zeros_(self.proj.weight)
        self._handle = None

    def table(self) -> "torch.Tensor":
        r"""The added input vector of every coordinate token, [1001, hidden]."""
        return self.scale * self.proj(self.phi.to(self.proj.weight.device))

    def _hook(self, module, args, output):
        ids = args[0] if args else None
        if not torch.is_tensor(ids) or not torch.is_tensor(output) or output.dim() != ids.dim() + 1:
            return output
        mask = (ids >= self.lo) & (ids <= self.hi)
        if not bool(mask.any()):
            return output
        add = self.table().to(output.dtype)[(ids - self.lo).clamp(0, self.hi - self.lo)]
        return output + add * mask.unsqueeze(-1).to(output.dtype)

    def attach(self, model: "nn.Module") -> "CoordFourierReader":
        r"""Hook the input embedding module of `model` (PEFT or plain HF model)."""
        if self._handle is not None:
            self._handle.remove()
        self._handle = model.get_input_embeddings().register_forward_hook(self._hook)
        return self

    file_name = FILE_NAME

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {
                "proj_weight": self.proj.weight.detach().float().cpu(),
                "lo": self.lo,
                "hi": self.hi,
                "scale": self.scale,
                "periods": list(self.periods),
            },
            os.path.join(output_dir, self.file_name),
        )

    def load_weights(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if (sd["lo"], sd["hi"], list(sd["periods"])) != (self.lo, self.hi, list(self.periods)):
            raise ValueError(f"coord reader {path} does not match: {sd['lo']}..{sd['hi']} {sd['periods']}")
        self.scale = float(sd["scale"])
        with torch.no_grad():
            self.proj.weight.copy_(sd["proj_weight"].to(self.proj.weight))


OUT_FILE_NAME = "coord_out_head.pt"


class CoordFourierOutHead(CoordFourierReader):
    r"""Value-structured term on the OUTPUT side of the coordinate tokens (coordinate-token study).

    Measured link: the one-step 1,001-way ruler decision is less precise than a digit-by-digit decision at
    every coordinate, the first one included, and reading the written value as digits (sRD2) does not close the gap.
    Each of the 1,001 output rows is its own class trained from few examples. This head adds a term shared by all
    values:
        logit(<coord_k>) += h . (scale * W phi(k)),   phi as in CoordFourierReader,
    i.e. a Fourier series in k whose coefficients h^T W are predicted from the last hidden state h, trained by every
    coordinate target. W starts at zero (the arm starts exactly at its parent); the input rows are untouched. It is a
    forward hook on the output embedding module (lm_head), so the loss (outputs.logits) and decoding both see it.
    """

    file_name = OUT_FILE_NAME

    def _hook(self, module, args, output):
        h = args[0] if args else None
        if not torch.is_tensor(h) or not torch.is_tensor(output) or output.size(-1) <= self.hi:
            return output
        if h.size(-1) != self.proj.out_features or h.shape[:-1] != output.shape[:-1]:
            return output
        add = h.to(output.dtype) @ self.table().to(output.dtype).t()  # [..., 1001]
        output[..., self.lo : self.hi + 1] += add  # in place on the logits: lm_head's backward does not need them
        return output

    def attach(self, model: "nn.Module") -> "CoordFourierOutHead":
        r"""Hook the output embedding module (lm_head) of `model` (PEFT or plain HF model)."""
        if self._handle is not None:
            self._handle.remove()
        self._handle = model.get_output_embeddings().register_forward_hook(self._hook)
        return self


NESTED_FILE_NAME = "coord_nested_head.pt"


class CoordNestedOutHead(nn.Module):
    r"""Coarse-conditioned residual on the coordinate logits (coordinate-token study).

    The digit chain decides the fine part of a value AFTER the coarse part is fixed; a ruler row decides all 1,001
    values in one linear read of h. This head adds, inside the one step, a fine decision conditioned on the coarse bin:
        k = 10 c + f,   logit(<coord_k>) += scale * w_f . tanh(U rms(h) + E_c)
    (c = 0..100, f = 0..9; k = 1000 is c = 100, f = 0). w starts at zero, so the arm starts exactly at its parent; the
    input rows are untouched. Forward hook on lm_head (loss and decoding both see it). Computed in chunks of positions
    under activation checkpointing while training (lm_head runs over every position of a long multimodal sequence).
    """

    file_name = NESTED_FILE_NAME

    def __init__(self, hidden: int, lo: int, hi: int, rank: int = 128, scale: float = 1.0, chunk: int = 512) -> None:
        super().__init__()
        self.lo, self.hi, self.rank, self.scale, self.chunk = int(lo), int(hi), int(rank), float(scale), int(chunk)
        self.n = self.hi - self.lo + 1
        self.n_coarse = (self.n + 9) // 10
        self.hidden = int(hidden)
        self.U = nn.Linear(hidden, rank, bias=False)
        self.E = nn.Parameter(torch.randn(self.n_coarse, rank))
        self.w = nn.Linear(rank, 10, bias=False)
        nn.init.zeros_(self.w.weight)
        self._handle = None

    def _added(self, h: "torch.Tensor") -> "torch.Tensor":
        hf = h.to(self.U.weight.dtype)
        hn = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
        a = torch.tanh(self.U(hn).unsqueeze(-2) + self.E)  # [..., n_coarse, rank]
        return self.scale * self.w(a).flatten(-2)[..., : self.n]  # [..., 1001]

    def added(self, h: "torch.Tensor") -> "torch.Tensor":
        r"""The term added to the coordinate logits for hidden states h [..., hidden] -> [..., 1001] (float32)."""
        flat = h.reshape(-1, h.size(-1))
        outs = []
        for s in range(0, flat.size(0), self.chunk):
            part = flat[s : s + self.chunk]
            if torch.is_grad_enabled() and self.training:
                outs.append(torch.utils.checkpoint.checkpoint(self._added, part, use_reentrant=False))
            else:
                outs.append(self._added(part))
        return torch.cat(outs, 0).reshape(*h.shape[:-1], self.n)

    def _hook(self, module, args, output):
        h = args[0] if args else None
        if not torch.is_tensor(h) or not torch.is_tensor(output) or output.size(-1) <= self.hi:
            return output
        if h.size(-1) != self.hidden or h.shape[:-1] != output.shape[:-1]:
            return output
        output[..., self.lo : self.hi + 1] += self.added(h).to(output.dtype)
        return output

    def attach(self, model: "nn.Module") -> "CoordNestedOutHead":
        r"""Hook the output embedding module (lm_head) of `model` (PEFT or plain HF model)."""
        if self._handle is not None:
            self._handle.remove()
        self._handle = model.get_output_embeddings().register_forward_hook(self._hook)
        return self

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        sd = {k: v.detach().float().cpu() for k, v in self.state_dict().items()}
        sd.update({"lo": self.lo, "hi": self.hi, "rank": self.rank, "scale": self.scale, "hidden": self.hidden})
        torch.save(sd, os.path.join(output_dir, self.file_name))

    def load_weights(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if (sd["lo"], sd["hi"], sd["rank"], sd["hidden"]) != (self.lo, self.hi, self.rank, self.hidden):
            raise ValueError(f"coord nested head {path} does not match: {sd['lo']}..{sd['hi']} rank {sd['rank']}")
        self.scale = float(sd["scale"])
        with torch.no_grad():
            for k, v in self.state_dict().items():
                v.copy_(sd[k].to(v))


def load_nested_head(model: "nn.Module", path: str) -> "CoordNestedOutHead":
    r"""Inference: build the nested head saved at `path`, attach it to `model` (eval mode, no grad)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    _, device = embed_dim_device(model.get_input_embeddings())
    head = CoordNestedOutHead(sd["hidden"], sd["lo"], sd["hi"], sd["rank"], sd["scale"])
    head.load_weights(path)
    head.to(device).eval().requires_grad_(False)
    return head.attach(model)


def embed_dim_device(emb: "nn.Module"):
    r"""Hidden size and device of an input embedding module (plain nn.Embedding or a PEFT wrapper around it)."""
    w = getattr(emb, "weight", None)
    p = w if torch.is_tensor(w) else next(emb.parameters())
    return p.size(-1), p.device


def load_reader(model: "nn.Module", path: str, cls=CoordFourierReader) -> "CoordFourierReader":
    r"""Inference: build the reader (or, with cls=CoordFourierOutHead, the output head) saved at `path`, attach it to
    `model` (eval mode, no grad)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    hidden, device = embed_dim_device(model.get_input_embeddings())
    reader = cls(hidden, sd["lo"], sd["hi"], sd["scale"], sd["periods"])
    reader.load_weights(path)
    reader.to(device).eval().requires_grad_(False)
    return reader.attach(model)
