#!/usr/bin/env bash
# GATransformer neighbourhood-sensitivity sweep. Waits on the anomaly sweep
# sentinel FILE (not pgrep: a pgrep on a script name matches this script's own
# wait loop and never goes false).
set -u
cd "$(dirname "$0")"

until [ -f logs/anom_sweep.done ]; do sleep 30; done

while read -r c; do
  [ -z "$c" ] && continue
  python src/train_gat.py --config experiments/configs/${c}.yaml >> logs/gat_nbr.log 2>&1 \
    || echo "FAILED ${c}" >> logs/gat_nbr.log
done < logs/gat_nbr_run_order.txt
echo done > logs/gat_nbr.done
