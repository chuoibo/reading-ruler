"""CPU check: coarse grid log-score (step 50) is finite, has the right sign, and stacks with annotator-aware targets.
  python -m pytest tests/test_level_grid.py"""
import torch
from llamafactory.train.trainer_utils import ntl_loss_func

torch.manual_seed(0)
V, lo, hi, IGN = 1100, 50, 1050, -100
bins = [120, 200, 400, 600, 250, 300]
labels = torch.tensor([[IGN, IGN, 7] + [lo + b for b in bins] + [9]]); T = labels.size(1)
kw = dict(ntl_weight=0.0, coord_lo=lo, coord_hi=hi)


def loss_for(center, **extra):
    """logits: every coordinate position puts a sharp bump at `center` offset from its target."""
    lg = torch.zeros(1, T, V)
    for t in range(T - 1):
        y = int(labels[0, t + 1])
        if lo <= y <= hi:
            lg[0, t, y + center] = 12.0
        elif y != IGN:
            lg[0, t, y] = 12.0
    return float(ntl_loss_func({"logits": lg}, labels, **kw, **extra))


g = dict(coord_grid_weight=1.0, coord_grid_step=50, coord_grid_box_only=True)
ce = [loss_for(c) for c in (0, 20, 45, 150)]
gr = [loss_for(c, **g) for c in (0, 20, 45, 150)]
extra = [b - a for a, b in zip(ce, gr)]
print("offset 0 / 20 / 45 / 150 bins: plain CE", [round(x, 3) for x in ce], "| added by the step-50 grid term", [round(x, 3) for x in extra])
assert all(x == x and abs(x) < 1e4 for x in gr)
assert extra[0] < extra[1] < extra[2] < extra[3], "coarse term must grow with the distance from the label"
assert extra[1] < 0.5 * extra[3], "a near miss must cost much less than a level error under the coarse term"
key = ",".join(map(str, bins))
both = loss_for(0, coord_annot={key: {"d": [0, 4, -16, 40], "iou": 0.8}}, **g)
assert both == both and both < 1e4
lg = torch.randn(1, T, V, requires_grad=True)
ntl_loss_func({"logits": lg}, labels, coord_annot={key: {"d": [0, 4, -16, 40], "iou": 0.8}}, **kw, **g).backward()
assert torch.isfinite(lg.grad).all()
print("level grid: checks passed")


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
