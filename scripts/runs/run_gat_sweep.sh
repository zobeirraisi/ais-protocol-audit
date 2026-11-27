#!/usr/bin/env bash
# GATransformer validation sweep. Waits are on sentinel FILES, never on pgrep.
set -u
cd "$(dirname "$0")"
for a in gat_mmsi gat_mmsi_l4 gat_mmsi_d256 gat_mmsi_lr3 gat_mmsi_do2 gat_mmsi_gh8; do
  echo "=== START $a $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/$a.yaml || echo "!!! FAILED $a"
  echo "=== END $a $(date +%H:%M) ==="
done
touch logs/gat_sweep.done
echo "=== SWEEP DONE $(date +%H:%M) ==="
