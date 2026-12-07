"""Directory layout. Every location comes from an environment variable with a repository-relative default.

  DATA_DIR  prepared data (default <repo>/data):
              vizwiz/{train,val,test}/*.jpg       official VizWiz images
              vizwiz/gt/*.png                     official test answer masks
              vizwiz/{train,val,test}_grounding.json, vizwiz/{train,val}_metadata.json
              derived/upright, derived/crops      images written by prepare_data
              lf/                                 LlamaFactory datasets (dataset_info.json, *.json)
              eval/{test,dev,dev2}.json           evaluation references
  PRED_DIR  predictions (default <repo>/outputs/preds), one jsonl per (configuration, split, read):
              full/          configurations trained on all data (Table 1), e.g. Dual_test@median.jsonl
              full/views/    their test-time views and fused reads, e.g. Dual@median~scale1.15_test.jsonl
              screen/        screen configurations (Fig. 2), e.g. sDual2@median_dev2.jsonl
  Models (adapters, merged weights) go to OUT_DIR (default <repo>/outputs/models), see scripts/train.sh.
"""
from __future__ import annotations
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", REPO / "data")).resolve()


def pred_dir() -> Path:
    return Path(os.environ.get("PRED_DIR", REPO / "outputs" / "preds")).resolve()


def vizwiz_dir() -> Path:
    return data_dir() / "vizwiz"


def lf_dir() -> Path:
    return data_dir() / "lf"


def eval_ref(split: str) -> Path:
    return data_dir() / "eval" / f"{split}.json"
