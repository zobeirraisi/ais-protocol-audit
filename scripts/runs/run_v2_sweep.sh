#!/usr/bin/env bash
# Phase A of the protocol-v2 rerun: the TrAISformer and AISFormer validation
# sweeps under the published loss/decoder. Two lanes share the one GPU.
# Sentinel files (not pgrep) mark completion; see run_gat_full.sh for why.
set -u
cd "$(dirname "$0")"
lane() {  # lane <tag> <config>...
  tag=$1; shift
  for c in "$@"; do
    echo "=== START $c $(date +%H:%M) ==="
    python src/train_traisformer.py --config experiments/configs/$c.yaml > logs/v2_$c.log 2>&1 \
      || echo "!!! FAILED $c"
    echo "=== END $c $(date +%H:%M) ==="
  done
  touch logs/v2_sweep_$tag.done
}
rm -f logs/v2_sweep_*.done
lane tf tf_mmsi_small tf_mmsi tf_mmsi_d3 tf_mmsi_lr2 > logs/v2_lane_tf.log 2>&1 &
lane af af_mmsi_small af_mmsi af_mmsi_d3 af_mmsi_lr2 af_mmsi_m8 > logs/v2_lane_af.log 2>&1 &
wait
