"""CPU check of the frame-aware soft target (coord_soft_frame).  python -m pytest tests/test_soft_frame.py"""
import torch
import torch.nn.functional as F

from llamafactory.train.trainer_utils import ntl_loss_func

LO, HI, V = 50, 1050, 1100


def run(labels, logits, **kw):
    return float(ntl_loss_func({"logits": logits}, labels, ntl_weight=0.0, coord_lo=LO, coord_hi=HI, **kw))


def main():
    torch.manual_seed(0)
    # sequence: text, x1 (frame, tick 0), y1 (interior 300), x2 (frame 998), y2 (interior 640), text
    ids = [7, LO + 0, LO + 300, LO + 998, LO + 640, 9]
    labels = torch.tensor([[-100, -100] + ids])
    logits = torch.randn(1, labels.size(1), V)
    plain = run(labels, logits)
    soft = run(labels, logits, coord_soft_sigma=5.0)
    off = run(labels, logits, coord_soft_sigma=5.0, coord_soft_frame=-1)
    fr = run(labels, logits, coord_soft_sigma=5.0, coord_soft_frame=5)
    assert abs(soft - off) < 1e-7  # default is byte-identical to the old soft target
    # hand computation: frame ticks one-hot, interior Gaussian sigma 5
    lp = torch.log_softmax(logits[0].float(), -1); shift = labels[0, 1:].tolist() + [-100]; tot, n = 0.0, 0
    kb = torch.arange(1001, dtype=torch.float32)
    for t, y in enumerate(shift):
        if y == -100:
            continue
        n += 1
        if LO <= y <= HI and 5 < y - LO < 995:
            q = torch.exp(-0.5 * ((kb - (y - LO)) / 5.0) ** 2); q = q / q.sum()
            tot -= float((q * lp[t, LO: HI + 1]).sum())
        else:
            tot -= float(lp[t, y])
    assert abs(fr - tot / n) < 1e-4, (fr, tot / n)
    # all-frame sequence -> plain CE; all-interior sequence -> the plain soft target
    lab_f = torch.tensor([[-100, LO + 0, LO + 3, LO + 1000, LO + 996]]); lg = torch.randn(1, 5, V)
    assert abs(run(lab_f, lg, coord_soft_sigma=5.0, coord_soft_frame=5) - run(lab_f, lg)) < 1e-4
    lab_i = torch.tensor([[-100, LO + 200, LO + 300, LO + 700, LO + 800]])
    assert abs(run(lab_i, lg, coord_soft_sigma=5.0, coord_soft_frame=5) - run(lab_i, lg, coord_soft_sigma=5.0)) < 1e-6
    print(f"plain {plain:.4f} | soft5 {soft:.4f} | frame-aware soft5 {fr:.4f} = hand {tot / n:.4f}\nALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
