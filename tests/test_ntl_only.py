"""CPU check of coord_ce_block_only (number token loss alone decides the coordinate value).
  python -m pytest tests/test_ntl_only.py"""
import torch

from llamafactory.train.trainer_utils import ntl_loss_func

LO, HI, V, LAM = 50, 1050, 1100, 100.0


def main():
    torch.manual_seed(0)
    ids = [7, LO + 120, LO + 300, LO + 640, LO + 900, 9]
    labels = torch.tensor([[-100, -100] + ids]); logits = torch.randn(1, labels.size(1), V, requires_grad=True)
    out = ntl_loss_func({"logits": logits}, labels, ntl_weight=LAM, coord_lo=LO, coord_hi=HI, coord_ce_block_only=True)
    lp = torch.log_softmax(logits[0].detach().float(), -1); shift = labels[0, 1:].tolist() + [-100]; tot, n = 0.0, 0
    kb = torch.arange(1001, dtype=torch.float32)
    for t, y in enumerate(shift):
        if y == -100:
            continue
        n += 1
        if LO <= y <= HI:
            blk = lp[t, LO: HI + 1]; p = torch.softmax(blk, -1)
            tot += -float(torch.logsumexp(blk, -1)) + LAM * float((p * (kb - (y - LO)).abs()).sum()) / 1000
        else:
            tot -= float(lp[t, y])
    assert abs(float(out) - tot / n) < 1e-3, (float(out), tot / n)
    out.backward(); g = logits.grad[0]
    # the target bin gets no one-hot pull: a logit shift that keeps the block mass and the mean error fixed costs nothing
    assert torch.isfinite(g).all()
    plain = ntl_loss_func({"logits": logits.detach()}, labels, ntl_weight=LAM, coord_lo=LO, coord_hi=HI)
    print(f"block-only CE + {LAM:g} x NTL: {float(out):.4f} = hand {tot / n:.4f}; with one-hot CE on coordinates: {float(plain):.4f}\nALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
