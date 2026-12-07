"""CPU check of init_special_tokens='file_init': rows of numbered tokens come from a file, addressed by token id.
  python -m pytest tests/test_file_init.py"""
import os, tempfile

import torch

from llamafactory.model.model_utils.embedding import _initialize_embeddings


class Tok:
    """<c_k> for k = 0..5 sit on ids 10..15 (NOT the tail of the matrix); digits 0..9 on ids 0..9."""

    def convert_tokens_to_ids(self, t):
        return 10 + int(t[3:-1]) if t.startswith("<c_") else None

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([[int(ch) for ch in text]])}


def main():
    torch.manual_seed(0)
    W = torch.randn(20, 8); W0 = W.clone(); cfg = {f"<c_{k}>": str(k) for k in range(6)}
    rows = torch.arange(4 * 8, dtype=torch.float32).view(4, 8)  # only values 0..3 are in the file
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "rows.pt"); torch.save(rows, f)
        _initialize_embeddings(W, 6, "file_init", cfg, Tok(), None, init_file=f)
        assert torch.equal(W[10:14], rows), "rows 0..3 must come from the file"
        assert torch.allclose(W[14], W0[4]) and torch.allclose(W[15], W0[5]), "values missing from the file keep desc_init"
        assert torch.equal(W[:10], W0[:10]) and torch.equal(W[16:], W0[16:]), "no other row may change"
        W2 = W0.clone(); torch.save({"rows": rows, "values": [5, 4, 3, 2]}, f)
        _initialize_embeddings(W2, 6, "file_init", cfg, Tok(), None, init_file=f)
        assert torch.equal(W2[15], rows[0]) and torch.equal(W2[12], rows[3]) and torch.allclose(W2[10], W0[0])
        try:
            torch.save(torch.zeros(4, 7), f); _initialize_embeddings(W0.clone(), 6, "file_init", cfg, Tok(), None, init_file=f)
            raise AssertionError("a wrong dimension must be refused")
        except ValueError:
            pass
    print("ALL OK")


if __name__ == "__main__":
    main()


def test_module_checks():
    """The assertions above run when pytest imports this file; this function makes the file count as a test."""
