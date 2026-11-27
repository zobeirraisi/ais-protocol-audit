#!/usr/bin/env bash
# Re-run the density control's third seed, which stalled.
#
# Its optimiser froze over the last 23 of 100 epochs, so make_traisformer_tables
# drops it and the density row -- the control the neighbour-provenance comparison
# is read against -- rests on two seeds where every other row rests on three.
# The stall is not a property of the configuration: the sibling seeds trained
# through, and checkpoint selection on this project is not reproducible run to
# run, so a re-run has a fair chance of clearing it. If it stalls again the row
# is no worse off, because the generator drops it either way.
set -u
cd "$(dirname "$0")"
echo "=== density_s44 re-run starting $(date +%H:%M) ==="
python src/train_gat.py --config experiments/configs/gat_mmsi_do2_density_s44.yaml \
  || echo "!!! FAILED gat_mmsi_do2_density_s44"
python src/list_diverged.py --report gat_mmsi_do2_density gat_mmsi_do2_density_s43 \
  gat_mmsi_do2_density_s44
python src/make_traisformer_tables.py
touch logs/density_rerun.done
echo "=== density_s44 DONE $(date +%H:%M) ==="
