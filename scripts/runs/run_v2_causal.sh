#!/usr/bin/env bash
# Causal vessel-leakage experiment, priority order: the size-matched contrast
# (clean vs h100) at three seeds for both variants first, then the dose-response and
# data-volume control for the early variant.
set -u
cd "$(dirname "$0")"
rm -f logs/v2_causal.done
run() { c=$1; [ -f experiments/results/$c.json ] && return
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_traisformer.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"; }
for seed in 42 43 44; do for var in early voyage; do for arm in clean h100; do run tfc_${var}_${arm}_s${seed}; done; done; done
for seed in 42 43 44; do for arm in h50 reduced h25; do run tfc_early_${arm}_s${seed}; done; done
touch logs/v2_causal.done
