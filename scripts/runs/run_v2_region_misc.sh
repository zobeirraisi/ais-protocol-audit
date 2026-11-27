#!/usr/bin/env bash
# Region-disjoint regime for the systems whose configs do not depend on the
# TrAISformer/AISFormer sweep: GATransformer (6 seeds, as elsewhere), this paper's
# encoder (prediction) and the imputation pair. Waits for the neighbour side-car.
set -u
cd "$(dirname "$0")"
until [ -f data/processed/windows/nbr_tf_region.npz ] && ! pgrep -f neighbors_traisformer >/dev/null; do sleep 20; done
for c in gat_region gat_region_s43 gat_region_s44 gat_region_s45 gat_region_s46 gat_region_s47; do
  [ -f experiments/results/$c.json ] && continue
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
done
for c in ours_tf_region_time_rope ours_tf_region_index_learned; do
  [ -f experiments/results/$c.json ] && continue
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_ours_tf.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
done
for c in mg_region oursimp_region; do
  [ -f experiments/results/$c.json ] && continue
  echo "=== START $c $(date +%H:%M) ==="
  python src/train_impute.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
done
touch logs/v2_region_misc.done
