#!/usr/bin/env bash
# Experiment 3: the v3 recipe (VI LoRA, sigma at init -9, rho lr 1x) with another seed,
# to measure how much WER moves between runs only because of randomness.
set -u
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
name=v4_vilora_seed1
mkdir -p "models/$name"
echo "=== $(date +%H:%M) train $name"
$PY -u pipeline/train.py --out "models/$name" --method vilora --sigma-frac 0 --rho-lr-mult 1 --seed 1 \
    > "models/$name/train_console.log" 2>&1 || echo "!!! $name failed"
for m in "models/$name" "models/${name}_avg3"; do
  [ -f "$m/config.json" ] && $PY pipeline/evaluate.py --model "$m" > "$m.eval.log" 2>&1
done
echo "=== $(date +%H:%M) compare"
$PY pipeline/compare.py v3_vilora \
    v4_fullenc8 v4_fullenc8_avg3 \
    v4_vilora_fixed v4_vilora_fixed_avg3 \
    v4_vilora_seed1 v4_vilora_seed1_avg3 > results/compare_v4.txt 2>&1
cat results/compare_v4.txt
