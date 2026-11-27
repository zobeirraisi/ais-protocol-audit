#!/usr/bin/env bash
# Run the SSI-Prediction ablation, third attempt.
#
# The first attempt was invalid three ways: it returned per-step deltas while
# being scored against offsets from the anchor, it fed speed back on a scale ten
# times the observed context's, and it backpropagated through all 18 chained
# steps including a square root that is not differentiable at zero displacement.
# Roughly half of its updates were non-finite.
#
# The second was killed at epoch 12 because validation error was climbing while
# the training loss fell -- exposure bias from decoding against the true history
# during training but its own rollout at evaluation. The pilot in
# experiments/results/pilot_ssi_{tf,free}.json measured the gap (9.41 vs 4.16 km
# test ADE over 20 epochs) and these configs now set `ssi_teacher: false`.
#
# Waits on the main chain's sentinel so the two never share the GPU.
set -u
cd "$(dirname "$0")"
until [ -f logs/gat_full.done ]; do sleep 30; done
echo "=== SSI re-run starting $(date +%H:%M) ==="
for a in gat_mmsi_do2_ssi gat_mmsi_do2_ssi_s43 gat_mmsi_do2_ssi_s44; do
  echo "=== START $a $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/"$a".yaml || echo "!!! FAILED $a"
  echo "=== END $a $(date +%H:%M) ==="
done
python src/list_diverged.py --report gat_mmsi_do2_ssi gat_mmsi_do2_ssi_s43 gat_mmsi_do2_ssi_s44
python src/make_traisformer_tables.py
touch logs/gat_ssi.done
echo "=== SSI DONE $(date +%H:%M) ==="
