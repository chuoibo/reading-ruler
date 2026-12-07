"""CPU check of the number token loss in box units (ntl_scale_ref = 1000 -> E|d| / side of the label box, per axis).
  python -m pytest tests/test_ntl_box.py"""
import torch

from llamafactory.train.trainer_utils import ntl_loss_func

LO, HI, V, LAM = 50, 1050, 1100, 3.0


def main():
    torch.manual_seed(0)
    # box x1 200, y1 300, x2 450 (side 250), y2 900 (side 600), then one click point (x 320, y 610)
    vals = [200, 300, 450, 900, 320, 610]
    labels = torch.tensor([[-100, -100, 7] + [LO + v for v in vals] + [9]]); logits = torch.randn(1, labels.size(1), V)
    plain = float(ntl_loss_func({"logits": logits}, labels, ntl_weight=0.0, coord_lo=LO, coord_hi=HI))
    got = float(ntl_loss_func({"logits": logits}, labels, ntl_weight=LAM, coord_lo=LO, coord_hi=HI, ntl_scale_ref=1000.0))
    soft = float(ntl_loss_func({"logits": logits}, labels, ntl_weight=LAM, coord_lo=LO, coord_hi=HI, ntl_scale_ref=1000.0, coord_soft_sigma=2.0))
    soft0 = float(ntl_loss_func({"logits": logits}, labels, ntl_weight=0.0, coord_lo=LO, coord_hi=HI, coord_soft_sigma=2.0))
    shift = labels[0, 1:].tolist() + [-100]; kb = torch.arange(1001, dtype=torch.float32); side = [250.0, 600.0]; tot, n, j = 0.0, 0, 0
    for t, y in enumerate(shift):
        if y == -100:
            continue
        n += 1
        if LO <= y <= HI:
            p = torch.softmax(logits[0, t, LO: HI + 1].float(), -1)
            tot += float((p * (kb - (y - LO)).abs()).sum()) / side[j % 2]; j += 1
    assert abs(got - (plain + LAM * tot / n)) < 1e-4, (got, plain + LAM * tot / n)
    assert abs((soft - soft0) - LAM * tot / n) < 1e-4  # the same term on top of the soft target
    # a tiny box (side 20) is capped at 10 x the journal scale, i.e. E|d| / 100
    lab2 = torch.tensor([[-100, 7] + [LO + v for v in (500, 500, 520, 520)] + [9]]); lg2 = torch.randn(1, lab2.size(1), V)
    a = float(ntl_loss_func({"logits": lg2}, lab2, ntl_weight=1.0, coord_lo=LO, coord_hi=HI, ntl_scale_ref=1000.0))
    b = float(ntl_loss_func({"logits": lg2}, lab2, ntl_weight=10.0, coord_lo=LO, coord_hi=HI))
    assert abs(a - b) < 1e-4, (a, b)
    print(f"CE {plain:.4f} | CE + {LAM:g} x NTL in box units {got:.4f} = hand {plain + LAM * tot / n:.4f} | on the soft target {soft:.4f}\nALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
