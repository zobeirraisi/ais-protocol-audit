#!/usr/bin/env bash
# Within-family capacity sweep. Sizes 1.1 / 3.2 / 16.5 M at three seeds, 57.4 M at one
# seed (8x the cost of the next size down); the 7.4 M point is tf_mmsi_small / tf_random.
# Starts once the causal contrast has finished, so the GPU is not oversubscribed.
set -u
cd "$(dirname "$0")"
until [ -f logs/v2_causal.done ]; do sleep 30; done
rm -f logs/v2_capacity.done
for seed in 42 43 44; do
  for sz in s1 s3 s16 s57; do
    [ "$sz" = s57 ] && [ "$seed" != 42 ] && continue
    for sp in vessel random; do
      c=tfcap_${sz}_${sp}_s${seed}
      [ -f experiments/results/$c.json ] && continue
      echo "=== START $c $(date +%H:%M) ==="
      python src/train_traisformer.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 || echo "!!! FAILED $c"
    done
  done
done
touch logs/v2_capacity.done
