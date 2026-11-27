#!/usr/bin/env bash
# Remaining large-model sweep arms (TrAISformer lr2; AISFormer lr2, m8). Lowest priority:
# the 57 M / 63 M arms cost about 25 GPU-minutes each and lost to the 7-8 M arm by ~1 km
# of validation greedy error in every run so far. Starts only when the other lanes are done.
set -u
cd "$(dirname "$0")"
until [ -f logs/v2_lane4.done ] && [ -f logs/v2_capacity.done ]; do sleep 60; done
for c in tf_mmsi_lr2 af_mmsi_lr2 af_mmsi_m8; do
  [ -f experiments/results/$c.json ] && continue
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_traisformer.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
done
touch logs/v2_sweep_rest.done
