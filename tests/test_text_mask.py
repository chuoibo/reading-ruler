"""CPU check of coord_text_mask: at text positions the coordinate block leaves the softmax (no gradient into it),
coordinate positions are unchanged; works with the soft target branch; no NaN.
  python -m pytest tests/test_text_mask.py"""
import torch
import torch.nn.functional as F

from llamafactory.train.trainer_utils import ntl_loss_func

torch.manual_seed(0)
V, LO, HI, T = 1100, 50, 1050, 9          # coordinate block 50..1050 (1,001 tokens)
labels = torch.tensor([[-100, 3, 7, 60, 400, 9, 1000, 12, -100]])   # text, text, coord, coord, text, coord, text
lab_shift = labels[0, 1:].tolist() + [-100]                          # what position t predicts


def run(mask, sigma=0.0):
    lg = torch.randn(1, T, V, requires_grad=True)
    loss = ntl_loss_func({"logits": lg}, labels, None, ntl_weight=0.0, coord_lo=LO, coord_hi=HI, coord_soft_sigma=sigma,
                         coord_text_mask=mask)
    loss.backward()
    return lg, loss


for sigma in (0.0, 2.0):
    torch.manual_seed(1); lg0, l0 = run(False, sigma)
    torch.manual_seed(1); lg1, l1 = run(True, sigma)
    assert torch.isfinite(l1), l1
    text = [t for t, y in enumerate(lab_shift) if y != -100 and not (LO <= y <= HI)]
    coord = [t for t, y in enumerate(lab_shift) if LO <= y <= HI]
    # no gradient into the block at text positions, some gradient elsewhere
    assert all(float(lg1.grad[0, t, LO:HI + 1].abs().max()) == 0.0 for t in text)
    assert all(float(lg0.grad[0, t, LO:HI + 1].abs().max()) > 0.0 for t in text)
    # coordinate positions: identical gradient with and without the mask
    for t in coord:
        assert torch.allclose(lg0.grad[0, t], lg1.grad[0, t], atol=1e-7), t
    # loss by hand (sigma 0): text CE over the vocabulary minus the block + coordinate CE over everything
    if sigma == 0.0:
        with torch.no_grad():
            x = lg1.detach()[0]; keep = torch.ones(V, dtype=torch.bool); keep[LO:HI + 1] = False
            tot = sum(-F.log_softmax(x[t][keep], -1)[(torch.arange(V)[keep] == lab_shift[t]).nonzero()[0, 0]] for t in text)
            tot = tot + sum(-F.log_softmax(x[t], -1)[lab_shift[t]] for t in coord)
            n = len(text) + len(coord)
            assert abs(float(tot / n) - float(l1)) < 1e-4, (float(tot / n), float(l1))
    print(f"sigma {sigma}: ok | loss without mask {float(l0):.4f}, with mask {float(l1):.4f}")
print("ALL OK")


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
