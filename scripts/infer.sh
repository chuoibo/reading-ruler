#!/usr/bin/env bash
# Decode one merged model with one read and write predictions under $PRED_DIR.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/infer.sh <config.yaml> <read> [split ...]

Reads (ruler = coordinate-token configurations, digits = '# mode: digits' configurations):
  greedy      greedy decoding; for the ruler this is the mode of every coordinate distribution
  median      ruler only: every coordinate read at the median of its distribution and fed back
  views       the original image and three views (scale 1.15, scale 0.85, brightness 1.15), each decoded on its
              own (ruler: median read; digits: greedy), then fused offline: mixture of the four distributions
              (ruler) and coordinate-wise median of the four boxes (both)
  digit-tree  digits only: enumerate the digit tree (prefixes with probability >= 0.002) and read the value
              distribution at its median; needs the greedy output of the same split
  lockstep    the four views decoded on one shared prefix (ruler: averaged block distributions read at the median;
              digits: averaged next-token distributions, greedy); needs the one-view output (median / greedy)
  sampled     ruler only: four decodes of the original view with coordinates sampled at temperature 1, fused by the
              coordinate-wise median (control for the four views); needs the median output
  floor       the 2 MP input floor: ruler: median read; digits: greedy with the token confidence (--digit-conf).
              These are the reads of the paper's reliability results (scripts/reliability.py)
  second-box  ruler only: one more decode from the far mode of the floor read (ruler_grounding.second_box);
              needs the floor output of the same split, decoded on the same GPU model
Splits: test, dev, dev2, at (second set), toloka_dev, toloka_test (second benchmark). Defaults: dev test for
configs/full, dev dev2 for configs/screen, toloka_dev toloka_test for configs/toloka.

Environment:
  MODEL        merged model directory; default ${OUT_DIR}/<config name>/merged (scripts/merge.sh)
  ADAPTER_DIR  adapter directory for the extra heads of some screen configurations; default ${OUT_DIR}/<name>/lora
  OUT_DIR      default ./outputs/models
  PRED_DIR     default ./outputs/preds (full/, full/views/, screen/)
  DATA_DIR     default ./data
  PYTHON       default python

Output names (the paper scripts read these):
  full:   <name>_<split>.jsonl (greedy), <name>_<split>@median.jsonl, views/<name>@tta4mix_<split>.jsonl,
          views/<name>@tta4med_<split>.jsonl, <name>_<split>@digitmedian.jsonl, views/<name>@sync4_<split>.jsonl,
          views/<name>@samp4_<split>.jsonl, <name>@median~minpix2.0_<split>.jsonl (ruler, floor),
          <name>~minpix2.0_<split>.jsonl (digits, floor), <name>~minpix2.0_<split>_alt.jsonl (second box)
  toloka: the same names under toloka/ (greedy / median at native size, floor reads, second box)
  screen: <name>_<split>.jsonl (greedy), <name>@median_<split>.jsonl, <name>@median~<view>_<split>.jsonl,
          <name>@tta4mix_<split>.jsonl, <name>@tta4med_<split>.jsonl
USAGE
}

case "${1:-}" in -h|--help) usage; exit 0;; esac
[ $# -ge 2 ] || { usage; exit 1; }
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cfg=$(realpath "$1"); read=$2; shift 2
[ -f "$cfg" ] || { echo "no such config: $cfg" >&2; exit 1; }
name=$(basename "$cfg" .yaml)
OUT_DIR=$(realpath -m "${OUT_DIR:-$ROOT/outputs/models}")
export PRED_DIR=$(realpath -m "${PRED_DIR:-$ROOT/outputs/preds}")
export DATA_DIR=$(realpath -m "${DATA_DIR:-$ROOT/data}")
PYTHON=${PYTHON:-python}
MODEL=${MODEL:-$OUT_DIR/$name/merged}
ADAPTER_DIR=${ADAPTER_DIR:-$OUT_DIR/$name/lora}
export DISABLE_VERSION_CHECK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if grep -q "^# mode: digits" "$cfg"; then fmt=digits; else fmt=tokens; fi
flags=$(grep "^# eval_flags:" "$cfg" | head -1 | cut -d: -f2- | sed -e "s|\${ADAPTER_DIR}|$ADAPTER_DIR|g" || true)
case "$cfg" in
  */screen/*) kind=screen; def_splits="dev dev2";;
  */toloka/*) kind=toloka; def_splits="toloka_dev toloka_test";;
  *) kind=full; def_splits="dev test";;
esac
splits=${*:-$def_splits}
P=$PRED_DIR/$kind; mkdir -p "$P" "$PRED_DIR/full/views"
[ -f "$MODEL/config.json" ] || { echo "no merged model in $MODEL (scripts/merge.sh $1)" >&2; exit 1; }
cd "$ROOT"

decode() {  # decode <out> <extra infer args...>; a partial file is resumed, a finished one is left as is
  local out=$1; shift
  echo "[infer] $name $read -> $out"
  # shellcheck disable=SC2086
  "$PYTHON" -m ruler_grounding.infer --model "$MODEL" --format $fmt $flags "$@" --out "$out"
}
floor_read() {  # path of the 2 MP floor read of a split
  local sp=$1
  [ $fmt = digits ] && echo "$P/${name}~minpix2.0_${sp}.jsonl" || echo "$P/${name}@median~minpix2.0_${sp}.jsonl"
}
one_view() {  # path of the one-view output of a split (greedy for digits, median for the ruler)
  local sp=$1
  if [ $kind != screen ]; then
    [ $fmt = digits ] && echo "$P/${name}_${sp}.jsonl" || echo "$P/${name}_${sp}@median.jsonl"
  else
    [ $fmt = digits ] && echo "$P/${name}_${sp}.jsonl" || echo "$P/${name}@median_${sp}.jsonl"
  fi
}
need_ruler() { [ $fmt = tokens ] || { echo "read '$read' needs a ruler (coordinate-token) configuration" >&2; exit 1; }; }
need_digits() { [ $fmt = digits ] || { echo "read '$read' needs a digit-string configuration" >&2; exit 1; }; }

for sp in $splits; do
  case $read in
    greedy)
      decode "$P/${name}_${sp}.jsonl" --split "$sp" ;;
    median)
      need_ruler
      decode "$(one_view "$sp")" --split "$sp" --decode median ;;
    views)
      if [ $kind = full ]; then D=$PRED_DIR/full/views; else D=$P; fi
      if [ $fmt = tokens ]; then sep="@median"; dec=(--decode median); else sep=""; dec=(); fi
      orig=$(one_view "$sp")
      [ -f "$orig" ] || decode "$orig" --split "$sp" ${dec[@]+"${dec[@]}"}
      [ "$D/${name}${sep}_${sp}.jsonl" = "$orig" ] || cp "$orig" "$D/${name}${sep}_${sp}.jsonl"
      for v in scale:1.15 scale:0.85 bright:1.15; do
        decode "$D/${name}${sep}~${v/:/}_${sp}.jsonl" --split "$sp" ${dec[@]+"${dec[@]}"} --view "$v"
      done
      echo "[infer] fuse views $name $sp"
      "$PYTHON" -m ruler_grounding.fuse_views "$name" --dir "$D" --sep "$sep" --splits "$sp" ;;
    digit-tree)
      need_digits
      [ -f "$P/${name}_${sp}.jsonl" ] || decode "$P/${name}_${sp}.jsonl" --split "$sp"
      echo "[infer] digit tree $name $sp"
      "$PYTHON" -m ruler_grounding.digit_tree --model "$MODEL" --split "$sp" --pred "$P/${name}_${sp}.jsonl" \
        --out "$P/${name}_${sp}@digitmedian.jsonl" ;;
    lockstep)
      orig=$(one_view "$sp")
      [ -f "$orig" ] || { [ $fmt = tokens ] && decode "$orig" --split "$sp" --decode median || decode "$orig" --split "$sp"; }
      echo "[infer] lockstep $name $sp"
      "$PYTHON" -m ruler_grounding.lockstep --model "$MODEL" --format $fmt --split "$sp" --pred "$orig" \
        --out "$PRED_DIR/full/views/${name}@sync4_${sp}.jsonl" ;;
    sampled)
      need_ruler
      orig=$(one_view "$sp")
      [ -f "$orig" ] || decode "$orig" --split "$sp" --decode median
      echo "[infer] sampled control $name $sp"
      "$PYTHON" -m ruler_grounding.sampled --model "$MODEL" --split "$sp" --pred "$orig" \
        --out "$PRED_DIR/full/views/${name}@samp4_${sp}.jsonl" ;;
    floor)
      if [ $fmt = tokens ]; then decode "$(floor_read "$sp")" --split "$sp" --decode median --floor 2.0
      else decode "$(floor_read "$sp")" --split "$sp" --digit-conf --floor 2.0; fi ;;
    second-box)
      need_ruler
      base=$(floor_read "$sp")
      [ -f "$base" ] || decode "$base" --split "$sp" --decode median --floor 2.0
      echo "[infer] second box $name $sp"
      "$PYTHON" -m ruler_grounding.second_box decode --model "$MODEL" --base "$base" --split "$sp" --floor 2.0 \
        --out "$P/${name}~minpix2.0_${sp}_alt.jsonl" ;;
    *) echo "unknown read: $read" >&2; usage; exit 1 ;;
  esac
done
