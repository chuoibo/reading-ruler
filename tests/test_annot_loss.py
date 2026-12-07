"""CPU check of the annotator-aware target branch of ntl_loss_func (tiny tensors).
  python -m pytest tests/test_annot_loss.py
"""
import math, torch
import torch.nn.functional as F
from llamafactory.train.trainer_utils import ntl_loss_func, _ANNOT_STAT

torch.manual_seed(0)
V, lo, hi = 1100, 50, 1050  # 1,001 coord columns at 50..1050
IGN = -100
# one sample: [ignored prompt x3] answer tok, x1 y1 x2 y2, px py, eos
bins = [100, 200, 400, 600, 250, 300]
lab = [IGN, IGN, IGN, 7] + [lo + b for b in bins] + [9]
labels = torch.tensor([lab]); T = labels.size(1)
logits = torch.randn(1, T, V, dtype=torch.float32, requires_grad=True)
key = ",".join(map(str, bins))
kw = dict(ntl_weight=0.0, coord_lo=lo, coord_hi=hi)


def manual(sigmas, beta=None, alt=None):
    sl = labels[0, 1:]; lg = logits[0, :-1]
    tot = 0.0; n = 0
    lp = torch.log_softmax(lg, -1)
    c = 0
    for t in range(sl.numel()):
        y = int(sl[t])
        if y == IGN:
            continue
        n += 1
        if lo <= y <= hi:
            k = torch.arange(1001, dtype=torch.float32)
            def g(cen, s):
                q = torch.exp(-0.5 * ((k - cen) / s) ** 2); return q / q.sum()
            q = g(y - lo, sigmas[c])
            if beta is not None and c < 4:
                q = (1 - beta) * q + beta * g(alt[c], sigmas[c])
            tot = tot - (q * lp[t, lo:hi + 1]).sum(); c += 1
        else:
            tot = tot - lp[t, y]
    return tot / n


# 1) no record, sigma0 -> 0, points -> 0  == plain CE
a = ntl_loss_func({"logits": logits}, labels, coord_annot={}, coord_annot_sigma0=0.0, coord_annot_point_sigma=0.0, **kw)
b = ntl_loss_func({"logits": logits}, labels, **kw)
assert torch.allclose(a, b, atol=1e-5), (a, b)
# 2) agreeing annotators: per-edge sigma from the gap
rec = {key: {"d": [0, 4, -16, 40], "iou": 0.8}}
sg = [min(math.sqrt(4 + (0.75 * abs(d)) ** 2), 12.0) for d in rec[key]["d"]] + [5.0, 5.0]
a = ntl_loss_func({"logits": logits}, labels, coord_annot=rec, **kw)
assert torch.allclose(a, manual(sg), atol=1e-4), (a, manual(sg))
# 3) disagreeing annotators, beta = 0 -> sigma0 on the box, no mixture
rec = {key: {"d": [30, 50, -100, -200], "iou": 0.2}}
a = ntl_loss_func({"logits": logits}, labels, coord_annot=rec, **kw)
assert torch.allclose(a, manual([2, 2, 2, 2, 5, 5]), atol=1e-4)
# 4) disagreeing annotators, beta = 0.2 -> two-mode target at label + gap
a = ntl_loss_func({"logits": logits}, labels, coord_annot=rec, coord_annot_beta=0.2, **kw)
alt = [100 + 30, 200 + 50, 400 - 100, 600 - 200]
m = manual([2, 2, 2, 2, 5, 5], beta=0.2, alt=alt)
assert torch.allclose(a, m, atol=1e-4), (a, m)
a.backward(); assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
# 5) batch of two samples with different keys (second has no record), and the hit / miss counter
bins2 = [10, 20, 30, 40]
lab2 = [IGN, IGN, IGN, IGN, 7] + [lo + b for b in bins2] + [9, IGN]
L2 = torch.tensor([lab, lab2]); lg2 = torch.randn(2, T, V)
h0, m0 = _ANNOT_STAT["hit"], _ANNOT_STAT["miss"]
a = ntl_loss_func({"logits": lg2}, L2, coord_annot=rec, **kw)
assert (_ANNOT_STAT["hit"] - h0, _ANNOT_STAT["miss"] - m0) == (1, 1) and torch.isfinite(a)
print("annot loss: 5 checks passed")


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
