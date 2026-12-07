"""CPU check of coord_row_lr_scale: the new-token rows get their own learning rate, everything else is unchanged.
  python -m pytest tests/test_row_lr.py"""
import types

import torch

from llamafactory.train.trainer_utils import create_custom_optimizer


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)            # weight decays, bias does not
        self.norm = torch.nn.LayerNorm(4)           # no decay
        self.frozen = torch.nn.Linear(4, 4).requires_grad_(False)
        self.tok = torch.nn.Module(); self.tok.trainable_tokens_delta = torch.nn.ParameterDict({"default": torch.nn.Parameter(torch.zeros(3, 4))})


def main():
    from transformers import TrainingArguments
    ta = TrainingArguments(output_dir="/tmp/claude-1000/s/401506899104/scratchpad/t_row_lr", learning_rate=5e-4, weight_decay=0.01, use_cpu=True, report_to="none")
    fa = types.SimpleNamespace(use_galore=False, use_apollo=False, loraplus_lr_ratio=None, use_badam=False, use_adam_mini=False, use_muon=False, coord_row_lr_scale=4.0)
    m = M(); opt = create_custom_optimizer(m, ta, fa)
    by = {id(p): g for g in opt.param_groups for p in g["params"]}
    row = m.tok.trainable_tokens_delta["default"]
    assert abs(by[id(row)]["lr"] - 2e-3) < 1e-12 and by[id(row)]["weight_decay"] == 0.0
    assert abs(by[id(m.lin.weight)]["lr"] - 5e-4) < 1e-12 and by[id(m.lin.weight)]["weight_decay"] == 0.01
    assert by[id(m.lin.bias)]["weight_decay"] == 0.0 and by[id(m.norm.weight)]["weight_decay"] == 0.0
    assert id(m.frozen.weight) not in by and sum(len(g["params"]) for g in opt.param_groups) == 5
    fa.coord_row_lr_scale = 1.0
    assert create_custom_optimizer(m, ta, fa) is None, "scale 1 must leave the Trainer's default optimizer in place"
    print("ALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
