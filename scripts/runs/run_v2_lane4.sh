#!/usr/bin/env bash
# Speculative on the sweep outcome: the small arm won the previous sweep by a wide margin
# and is overwhelmingly likely to win again. If it does not, the affected rows are rerun.
set -u
cd "$(dirname "$0")"
rm -f logs/v2_lane4.done
run() { c=$1; kind=$2
  [ -f experiments/results/$c.json ] && return
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_${kind}.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"; }
for c in tf_mmsi_small_s43 tf_mmsi_small_s44 af_mmsi_small_s43 af_mmsi_small_s44; do run $c traisformer; done
for reg in random time region; do for k in tf af; do for s in "" _s43 _s44; do run ${k}_${reg}${s} traisformer; done; done; done
for arm in plain blur dec; do for s in 42 43 44; do run tfa_${arm}_s$s traisformer; done; done
touch logs/v2_lane4.done
