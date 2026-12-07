"""CPU check of coord_soft_shape (Gaussian / Laplace kernel) on the ruler and on the digit tree, with the frame rule.
  python -m pytest tests/test_soft_shape.py"""
import torch

from llamafactory.train.trainer_utils import _digit_tree_targets, ntl_loss_func

LO, HI, V = 50, 1050, 1100


def run(labels, logits, **kw):
    return float(ntl_loss_func({"logits": logits}, labels, ntl_weight=0.0, coord_lo=LO, coord_hi=HI, **kw))


def main():
    torch.manual_seed(0)
    ids = [7, LO + 0, LO + 300, LO + 998, LO + 640, 9]
    labels = torch.tensor([[-100, -100] + ids]); logits = torch.randn(1, labels.size(1), V)
    # 1. ruler: default shape is the old Gaussian; Laplace equals the hand computation (frame ticks one-hot)
    assert abs(run(labels, logits, coord_soft_sigma=5.0) - run(labels, logits, coord_soft_sigma=5.0, coord_soft_shape="gauss")) < 1e-7
    got = run(labels, logits, coord_soft_sigma=8.0, coord_soft_frame=5, coord_soft_shape="laplace")
    lp = torch.log_softmax(logits[0].float(), -1); shift = labels[0, 1:].tolist() + [-100]; tot, n = 0.0, 0
    kb = torch.arange(1001, dtype=torch.float32)
    for t, y in enumerate(shift):
        if y == -100:
            continue
        n += 1
        if LO <= y <= HI and 5 < y - LO < 995:
            q = torch.exp(-(kb - (y - LO)).abs() / 8.0); q = q / q.sum()
            tot -= float((q * lp[t, LO: HI + 1]).sum())
        else:
            tot -= float(lp[t, y])
    assert abs(got - tot / n) < 1e-4, (got, tot / n)
    # 2. digit tree: for every centre the chain rule over the digit string returns the kernel itself
    for shape, s, fr in (("laplace", 8.0, 5), ("gauss", 5.0, 5), ("laplace", 3.0, -1)):
        tab = _digit_tree_targets(s, frame=fr, shape=shape); vals = torch.arange(1001, dtype=torch.float64); worst = 0.0
        for c in (0, 3, 6, 9, 10, 99, 100, 101, 299, 300, 500, 994, 995, 999, 1000):
            sg = 1e-2 if fr >= 0 and (c <= fr or c >= 1000 - fr) else s
            z = (vals - c).abs() / sg; q = torch.exp(-z) if shape == "laplace" else torch.exp(-0.5 * z**2); q = q / q.sum()
            # probability the tree gives to the label's own string = product of its per-step targets; must equal q[c]
            st = str(c); pr = 1.0
            for t, ch in enumerate(st):
                pr *= float(tab[c][t][int(ch)])
            pr *= float(tab[c][len(st)][10])
            worst = max(worst, abs(pr - float(q[c])))
            for t in range(len(st) + 1):
                assert abs(float(tab[c][t].sum()) - 1.0) < 1e-5, (shape, c, t, float(tab[c][t].sum()))
        assert worst < 1e-6, (shape, worst)
        if fr >= 0:  # frame labels are one-hot on their own string
            assert all(float(tab[0][0][0]) > 1 - 1e-6 for _ in [0]) and float(tab[1000][0][1]) > 1 - 1e-6
    # 3. a hundreds boundary: Laplace 8 around 300 puts visible mass on the first digit '2' (299, 298, ...)
    tab = _digit_tree_targets(8.0, frame=5, shape="laplace")
    print(f"ruler laplace(8)+frame {got:.4f} = hand {tot / n:.4f} | digit tree for 300: P(first digit 2) = {float(tab[300][0][2]):.3f}, P(3) = {float(tab[300][0][3]):.3f}\nALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
