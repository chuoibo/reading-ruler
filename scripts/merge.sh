#!/usr/bin/env bash
# Merge a trained LoRA adapter into the base model (needed by every inference read).
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/merge.sh <config.yaml> [adapter_dir] [export_dir]

Merges the adapter of one configuration into the base model and writes a full Hugging Face
checkpoint. Defaults: adapter_dir = ${OUT_DIR}/<config name>/lora,
export_dir = ${OUT_DIR}/<config name>/merged. For the released adapter, pass configs/full/Dual.yaml
and the unzipped adapter directory.

Environment:
  BASE_MODEL  base checkpoint, a local directory or Qwen/Qwen3.5-2B (required)
  OUT_DIR     default ./outputs/models
  PYTHON      default python

Token (ruler) configurations are merged with the coordinate-token vocabulary
(new_special_tokens_config configs/coord_tokens_desc.yaml, init_special_tokens desc_init,
resize_vocab true); '# mode: digits' configurations without new tokens. The merge runs on the CPU.
USAGE
}

case "${1:-}" in -h|--help|"") usage; [ -n "${1:-}" ] && exit 0 || exit 1;; esac
[ $# -le 3 ] || { usage; exit 1; }

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cfg=$(realpath "$1")
[ -f "$cfg" ] || { echo "no such config: $1" >&2; exit 1; }
: "${BASE_MODEL:?set BASE_MODEL to the base checkpoint (directory or Qwen/Qwen3.5-2B)}"
OUT_DIR=$(realpath -m "${OUT_DIR:-$ROOT/outputs/models}")
PYTHON=${PYTHON:-python}
name=$(basename "$cfg" .yaml)
adapter=$(realpath -m "${2:-$OUT_DIR/$name/lora}")
export_dir=$(realpath -m "${3:-$OUT_DIR/$name/merged}")
[ -f "$adapter/adapter_config.json" ] || { echo "no adapter in $adapter" >&2; exit 1; }
if [ -f "$export_dir/config.json" ]; then
  echo "[merge] already merged: $export_dir"; exit 0
fi
mkdir -p "$export_dir"
m=$export_dir.merge.yaml
{
  printf '%s\n' "model_name_or_path: \"$BASE_MODEL\"" "adapter_name_or_path: \"$adapter\"" "template: qwen3_5_nothink" \
    "finetuning_type: lora" "trust_remote_code: true" "export_dir: \"$export_dir\"" "export_size: 5" "export_device: cpu" \
    "export_legacy_format: false"
  if ! grep -q "^# mode: digits" "$cfg"; then
    printf '%s\n' "new_special_tokens_config: configs/coord_tokens_desc.yaml" "init_special_tokens: desc_init" "resize_vocab: true"
  fi
} > "$m"
echo "[merge] $name: $adapter -> $export_dir"
cd "$ROOT"
PYTHONPATH="$ROOT/third_party/LlamaFactory/src${PYTHONPATH:+:$PYTHONPATH}" DISABLE_VERSION_CHECK=1 \
  "$PYTHON" -c "import sys; sys.argv = ['merge', sys.argv[1]]; from llamafactory.train.tuner import export_model; export_model()" "$m"
echo "[merge] done $name"
