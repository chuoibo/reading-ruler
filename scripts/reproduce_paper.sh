#!/usr/bin/env bash
# Reproduce Table 1, Fig. 1, Fig. 2 and the statistics of the paper, stage by stage.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/reproduce_paper.sh <stage> [stage ...]

Stages (run in this order; each skips work that is already finished):
  train     train the 6 Table 1 configurations (configs/full) and the 31 screen configurations (configs/screen)
  merge     merge every adapter into the base model (CPU)
  infer     decode every read the paper scripts need (GPU), see the list below
  probes    the two analysis probes of Sect. 6 on the merged sDual2 model (GPU)
  analysis  paper scripts (CPU): paper/results/*.json, paper/tables/t1_full.tex, paper/figures/fig_{reading,screen}.pdf
  all       every stage

Reads decoded by 'infer':
  full    A: greedy (dev, test), digit tree (test)   Asoft2: greedy, views (dev, test), digit tree, lockstep (test)
          B: greedy + median   Soft2: median   Ann: greedy + median   Dual: greedy + median + views (dev, test),
          lockstep and sampled control (test)
  screen  digits (sA, sAsoft2): greedy; every ruler configuration: median (dev, dev2); sB, sSoft1/2/3/5: also greedy
          (dev, Fig. 1b); sDual2: also the views (dev, dev2)

Environment: BASE_MODEL (train, merge), DATA_DIR, OUT_DIR, PRED_DIR, PYTHON; see scripts/train.sh --help.
Partial runs are fine: every analysis script lists the prediction files it is missing instead of guessing.
USAGE
}

case "${1:-}" in -h|--help) usage; exit 0;; "") usage; exit 1;; esac
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python}
export PRED_DIR=$(realpath -m "${PRED_DIR:-$ROOT/outputs/preds}")
OUT_DIR=$(realpath -m "${OUT_DIR:-$ROOT/outputs/models}")
FULL=(A Asoft2 B Soft2 Ann Dual)
SCREEN=$(ls configs/screen/*.yaml | xargs -n1 basename | sed 's/\.yaml$//')
cfg() { if [ -f "configs/full/$1.yaml" ]; then echo "configs/full/$1.yaml"; else echo "configs/screen/$1.yaml"; fi; }

stage_train() {
  for n in "${FULL[@]}" $SCREEN; do scripts/train.sh "$(cfg "$n")"; done
}
stage_merge() {
  for n in "${FULL[@]}" $SCREEN; do scripts/merge.sh "$(cfg "$n")"; done
}
stage_infer() {
  local I=scripts/infer.sh
  $I configs/full/A.yaml greedy dev test;        $I configs/full/A.yaml digit-tree test
  $I configs/full/Asoft2.yaml greedy dev test;   $I configs/full/Asoft2.yaml views dev test
  $I configs/full/Asoft2.yaml digit-tree test;   $I configs/full/Asoft2.yaml lockstep test
  $I configs/full/B.yaml greedy dev test;        $I configs/full/B.yaml median dev test
  $I configs/full/Soft2.yaml median dev test
  $I configs/full/Ann.yaml greedy dev test;      $I configs/full/Ann.yaml median dev test
  $I configs/full/Dual.yaml greedy test;         $I configs/full/Dual.yaml median dev test
  $I configs/full/Dual.yaml views dev test;      $I configs/full/Dual.yaml lockstep test
  $I configs/full/Dual.yaml sampled test
  for n in $SCREEN; do
    if grep -q "^# mode: digits" "configs/screen/$n.yaml"; then $I "configs/screen/$n.yaml" greedy dev dev2
    else $I "configs/screen/$n.yaml" median dev dev2; fi
  done
  for n in sB sSoft1 sSoft2 sSoft3 sSoft5; do $I "configs/screen/$n.yaml" greedy dev; done
  $I configs/screen/sDual2.yaml views dev dev2
}
stage_probes() {
  local M=${OUT_DIR}/sDual2/merged S=$PRED_DIR/screen P="$PYTHON paper/probes"
  $P/force_prefix_probe.py --model "$M" --ids splits/probes/force_probe_ids.json --out "$S/sDual2_force_probe.jsonl" --ms 0,1,2,3
  $P/force_prefix_probe.py --model "$M" --ids splits/probes/force_probe_ids2.json --out "$S/sDual2_force_probe2.jsonl" --ms 0,1,2,3
  $P/force_answer_probe.py --model "$M" --ids splits/probes/answer_probe_ids.json --out "$S/answer_probe_sDual2.jsonl"
  $P/force_answer_probe.py --model "$M" --ids splits/probes/alt_probe_ids.json --out "$S/alt_probe_sDual2.jsonl"
}
stage_analysis() {
  local s
  for s in t1_full test_effects d122_noise t2_screen paper_numbers review_numbers r1_checks r2_checks r4_checks r6_checks; do
    echo "[analysis] $s"; "$PYTHON" "paper/scripts/$s.py"
  done
  echo "[analysis] figures"; "$PYTHON" paper/scripts/gen_figs.py reading screen
  echo "[analysis] compare with paper/reference_outputs/*.json"
}

for st in "$@"; do
  case $st in
    all) stage_train; stage_merge; stage_infer; stage_probes; stage_analysis ;;
    train|merge|infer|probes|analysis) "stage_$st" ;;
    *) echo "unknown stage: $st" >&2; usage; exit 1 ;;
  esac
done
