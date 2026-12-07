"""CPU-only tests of the loss code in the vendored LlamaFactory and of the release helpers (no model, no GPU)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "third_party/LlamaFactory/src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
