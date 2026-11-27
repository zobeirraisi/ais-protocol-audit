#!/usr/bin/env bash
# Article-specified MGFormer training arm (graph / no graph), vessel-disjoint, 3 seeds.
set -u
cd "$(dirname "$0")"
rm -f logs/v2_impute.done
for c in mgs_mmsi mgsng_mmsi mgs_mmsi_s43 mgsng_mmsi_s43 mgs_mmsi_s44 mgsng_mmsi_s44; do
  [ -f experiments/results/$c.json ] && continue
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_impute.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
done
touch logs/v2_impute.done
