#!/usr/bin/env bash
# Everything downstream of the GATransformer validation sweep.
#
# Waits on the sweep's sentinel FILE rather than on a process match: a `pgrep -f
# train...` inside a wait loop matches the loop's own command line and never
# goes false, which has cost this project hours before.
set -u
cd "$(dirname "$0")"

until [ -f logs/gat_sweep.done ]; do sleep 20; done
echo "=== sweep finished $(date +%H:%M) ==="

# Several arms ran before train_gat.py learned to drop non-finite steps, and
# they diverged at very different points: the width-256 arm died at epoch 9 and
# finished on a checkpoint from epoch 4, which says nothing about what width 256
# is worth. Re-run every diverged arm under the guarded trainer, so the winner
# cannot be selected from a dead run and all six arms are scored by identical
# code. Silent and instant when nothing diverged.
for a in $(python src/list_diverged.py); do
  echo "=== START $a (re-run, guarded) $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/"$a".yaml \
    || echo "!!! FAILED $a re-run"
  echo "=== END $a (re-run) $(date +%H:%M) ==="
done

# A re-run can itself diverge if the guard only stalls the optimiser rather than
# rescuing it. Say so loudly rather than letting a dead arm win the sweep.
still=$(python src/list_diverged.py)
[ -n "$still" ] && echo "!!! STILL DIVERGED AFTER RE-RUN: $still"

echo "=== selecting winner $(date +%H:%M) ==="
python src/make_gat_configs.py || { echo "!!! config generation failed"; exit 1; }

n=$(wc -l < logs/gat_run_order.txt); i=0
while read -r a; do
  i=$((i + 1))
  echo "=== START $a ($i/$n) $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/"$a".yaml || echo "!!! FAILED $a"
  echo "=== END $a $(date +%H:%M) ==="
done < logs/gat_run_order.txt

echo "=== regenerating tables $(date +%H:%M) ==="
python src/make_traisformer_tables.py
touch logs/gat_full.done
echo "=== ALL DONE $(date +%H:%M) ==="
