#!/usr/bin/env bash
# Build everything that training and evaluation read, under $DATA_DIR (CPU only).
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/prepare_data.sh <train_records_v1.json> [--screen-extras]

Expects the official VizWiz files under $DATA_DIR/vizwiz (see README, Data preparation) and the
training records file (9,402 records). Steps:
  1. derived images: 486 upright copies and 2,777 crops      -> $DATA_DIR/derived/{upright,crops}
  2. LlamaFactory training sets + dataset_info.json          -> $DATA_DIR/lf/
  3. annotator sidecars (Ann, sDualAnn)                       -> $DATA_DIR/lf/annot_{full,screen}.json
  4. evaluation references (test, dev, dev2)                  -> $DATA_DIR/eval/
  5. answer-exposure view of the screen set (sAnsX2)          -> $DATA_DIR/lf/screen_dualansx.json
With --screen-extras also
  6. random-crop view of the screen set (sAug2)               -> $DATA_DIR/lf/screen_dualaug.json
The pseudo-label set of sPL2 needs a trained teacher; see README (Screen configurations).
The second set and the second benchmark have their own builders (README, Second set and second benchmark):
  python -m ruler_grounding.data.answertherapy      -> $DATA_DIR/eval/at.json
  python -m ruler_grounding.data.toloka [--download] -> $DATA_DIR/lf/toloka_*.json, $DATA_DIR/eval/toloka_{dev,test}.json

Environment: DATA_DIR (default ./data), PYTHON (default python).
USAGE
}

case "${1:-}" in -h|--help) usage; exit 0;; "") usage; exit 1;; esac
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RECORDS=$(realpath "$1"); EXTRAS=${2:-}
export DATA_DIR=$(realpath -m "${DATA_DIR:-$ROOT/data}")
PYTHON=${PYTHON:-python}
V=$DATA_DIR/vizwiz
for f in train_grounding.json val_grounding.json test_grounding.json train_metadata.json val_metadata.json; do
  [ -f "$V/$f" ] || { echo "missing $V/$f (see README, Data preparation)" >&2; exit 1; }
done
for d in train val test gt; do
  [ -d "$V/$d" ] || { echo "missing directory $V/$d" >&2; exit 1; }
done
[ -f "$RECORDS" ] || { echo "missing training records $RECORDS" >&2; exit 1; }

cd "$ROOT"
run() { echo "[prepare] $*"; "$PYTHON" -m "$@"; }
run ruler_grounding.data.build_images
run ruler_grounding.data.build_train_sets --records "$RECORDS"
run ruler_grounding.data.annot_sidecar full_tokens.json annot_full.json
run ruler_grounding.data.annot_sidecar screen_tokens.json annot_screen.json
run ruler_grounding.data.build_eval_refs
run ruler_grounding.data.ansx_view
if [ "$EXTRAS" = "--screen-extras" ]; then
  run ruler_grounding.data.aug_view
fi
echo "[prepare] done: $DATA_DIR"
