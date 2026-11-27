#!/usr/bin/env bash
# Experiments 1-3 (Nov 2026): full fine-tuning of lower encoder layers, fixed VI LoRA, and a
# re-run of the v3 recipe with another seed. Every run also writes an average of its 3 best epochs.
# Run from the project folder:  bash pipeline/run_experiments_v4.sh
set -u
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8

run() {  # name, train args...
  name=$1; shift
  mkdir -p "models/$name"
  echo "=== $(date +%H:%M) train $name"
  $PY -u pipeline/train.py --out "models/$name" "$@" > "models/$name/train_console.log" 2>&1 || echo "!!! $name failed"
  for m in "models/$name" "models/${name}_avg3"; do
    [ -f "$m/config.json" ] && $PY pipeline/evaluate.py --model "$m" > "$m.eval.log" 2>&1
  done
  echo "=== $(date +%H:%M) done $name"
}

run v4_fullenc8  --method fullenc --layers 8 --batch 2 --accum 4
run v4_vilora_fixed --method vilora --rho-lr-mult 100
run v4_vilora_seed1 --method vilora --sigma-frac 0 --rho-lr-mult 1 --seed 1

echo "=== $(date +%H:%M) all done"
$PY pipeline/compare.py v3_vilora \
    v4_fullenc8 v4_fullenc8_avg3 \
    v4_vilora_fixed v4_vilora_fixed_avg3 \
    v4_vilora_seed1 v4_vilora_seed1_avg3 > results/compare_v4.txt 2>&1
cat results/compare_v4.txt
