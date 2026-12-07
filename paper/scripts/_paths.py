"""Locations used by the paper scripts (see ruler_grounding/paths.py for the environment variables).

  O        $PRED_DIR/full          Table 1 configurations (one jsonl per configuration, split and read)
  F        $PRED_DIR/full/views    their test-time views, fused reads, lockstep and sampled decodes
  S3       $PRED_DIR/screen        screen configurations (dev + dev2) and the analysis probes
  RESULTS  paper/results           JSON written by these scripts (reference copies: paper/reference_outputs)
  GT       $DATA_DIR/vizwiz/gt     official test answer masks
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PAPER = HERE.parent; REPO = PAPER.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from ruler_grounding.paths import pred_dir, vizwiz_dir  # noqa: E402

O = pred_dir() / "full"; F = O / "views"; S3 = pred_dir() / "screen"
RESULTS = PAPER / "results"; RESULTS.mkdir(parents=True, exist_ok=True)
TABLES = PAPER / "tables"; TABLES.mkdir(parents=True, exist_ok=True)
GT = vizwiz_dir() / "gt"; VIZWIZ = vizwiz_dir(); SPLITS = REPO / "splits"
