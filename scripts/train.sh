#!/usr/bin/env bash
# Train one LoRA configuration with the vendored LlamaFactory.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/train.sh <config.yaml>

Trains the LoRA adapter of one configuration (configs/full/*.yaml, configs/screen/*.yaml or configs/toloka/*.yaml).

Environment:
  BASE_MODEL  base checkpoint, a local directory or the Hugging Face id Qwen/Qwen3.5-2B (required)
  DATA_DIR    prepared data (scripts/prepare_data.sh); default ./data
  OUT_DIR     where adapters are written; default ./outputs/models
  PYTHON      Python interpreter; default python

The placeholders ${BASE_MODEL}, ${DATA_DIR} and ${OUT_DIR} in the config are resolved into
${OUT_DIR}/<config name>/train.yaml; the adapter is written to ${OUT_DIR}/<config name>/lora.
Token (ruler) configurations train only the 1,001 coordinate rows of the shared embedding
(COORD_TRAINABLE_TOKENS=248077,249077); configurations marked '# mode: digits' run plain
cross-entropy through the same loss code (CE_ONLY_NO_COORD_BLOCK=1).
An interrupted run resumes from its last checkpoint; a finished run (all_results.json) is skipped.
USAGE
}

[ $# -eq 1 ] || { usage; exit 1; }
case "$1" in -h|--help) usage; exit 0;; esac

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cfg=$(realpath "$1")
[ -f "$cfg" ] || { echo "no such config: $1" >&2; exit 1; }
: "${BASE_MODEL:?set BASE_MODEL to the base checkpoint (directory or Qwen/Qwen3.5-2B)}"
DATA_DIR=$(realpath -m "${DATA_DIR:-$ROOT/data}")
OUT_DIR=$(realpath -m "${OUT_DIR:-$ROOT/outputs/models}")
PYTHON=${PYTHON:-python}
[ -f "$DATA_DIR/lf/dataset_info.json" ] || { echo "missing $DATA_DIR/lf/dataset_info.json: run scripts/prepare_data.sh first" >&2; exit 1; }

name=$(basename "$cfg" .yaml)
run=$OUT_DIR/$name
if [ -f "$run/lora/all_results.json" ]; then
  echo "[train] $name already finished: $run/lora"; exit 0
fi
mkdir -p "$run"

# escape a value for the replacement side of sed (delimiter |)
esc() { printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'; }
sed -e "s|\${BASE_MODEL}|$(esc "$BASE_MODEL")|g" \
    -e "s|\${DATA_DIR}|$(esc "$DATA_DIR")|g" \
    -e "s|\${OUT_DIR}|$(esc "$OUT_DIR")|g" "$cfg" > "$run/train.yaml"

if grep -q "^# mode: digits" "$cfg"; then
  mode_env=(CE_ONLY_NO_COORD_BLOCK=1); mode=digits
else
  mode_env=(COORD_TRAINABLE_TOKENS=248077,249077); mode=tokens
fi
echo "[train] $name ($mode) -> $run/lora"
cd "$ROOT"
env "${mode_env[@]}" PYTHONPATH="$ROOT/third_party/LlamaFactory/src${PYTHONPATH:+:$PYTHONPATH}" \
  DISABLE_VERSION_CHECK=1 WANDB_DISABLED=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON" third_party/LlamaFactory/src/train.py "$run/train.yaml"
echo "[train] done $name"
