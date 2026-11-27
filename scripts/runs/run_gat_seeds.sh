#!/usr/bin/env bash
# Extend every GATransformer arm from three seeds to six.
#
# Three seeds left several effects in the ablation table too close to call: the
# spatial encoder at 2.9% against a combined spread of 0.05, and the
# neighbour-provenance null at 1.2% against 0.04, are both claims the paper
# leans on, and both sit inside three times their own noise. The density control
# is worse off still: seed 44 stalls reproducibly, so it reports two contributing
# seeds where every row it is a control for reports three.
#
# Runs only arms with no result on disk, so it is safe to re-enter after an
# interruption and it cannot silently rewrite a number already in the
# manuscript. Ordered by how much each arm is load-bearing rather than by name,
# so an interruption still leaves the weakest claims strengthened: the two
# ambiguous mechanisms first, then the leakage pair, then the baseline every
# other row is relative to, then the arms whose effects are already unambiguous.
# SSI is last because it is 13x slower per seed and already the tightest cell in
# the table.
#
# Waits on nothing: the caller is responsible for the GPU being free.
set -u
cd "$(dirname "$0")"

ARMS="
gat_mmsi_do2_nose_s45 gat_mmsi_do2_nose_s46 gat_mmsi_do2_nose_s47
gat_mmsi_do2_density_s45 gat_mmsi_do2_density_s46 gat_mmsi_do2_density_s47
gat_mmsi_do2_splitnbr_s45 gat_mmsi_do2_splitnbr_s46 gat_mmsi_do2_splitnbr_s47
gat_mmsi_do2_s45 gat_mmsi_do2_s46 gat_mmsi_do2_s47
gat_mmsi_do2_note_s45 gat_mmsi_do2_note_s46 gat_mmsi_do2_note_s47
gat_mmsi_do2_4fs_s45 gat_mmsi_do2_4fs_s46 gat_mmsi_do2_4fs_s47
gat_time_s45 gat_time_s46 gat_time_s47
gat_random_s45 gat_random_s46 gat_random_s47
gat_mmsi_do2_ssi_s45 gat_mmsi_do2_ssi_s46 gat_mmsi_do2_ssi_s47
"

todo=""
for a in $ARMS; do
  [ -f "experiments/results/$a.json" ] || todo="$todo $a"
done
n=$(echo $todo | wc -w)
echo "=== $n arms to run, starting $(date +%H:%M) ==="

i=0
for a in $todo; do
  i=$((i + 1))
  echo "=== START $a ($i/$n) $(date +%H:%M) ==="
  python src/train_gat.py --config experiments/configs/"$a".yaml || echo "!!! FAILED $a"
  echo "=== END $a ($i/$n) $(date +%H:%M) ==="
  # Regenerate after every arm rather than at the end, so an interruption still
  # leaves the tables consistent with whatever finished.
  python src/make_traisformer_tables.py > /dev/null 2>&1 || echo "!!! table regen failed"
done

echo "=== divergence report $(date +%H:%M) ==="
python src/list_diverged.py --report $(ls experiments/results/gat_*.json \
  | xargs -n1 basename | sed 's/.json//' | grep -v selection)
python src/make_traisformer_tables.py
touch logs/gat_seeds.done
echo "=== SIX-SEED RUN DONE $(date +%H:%M) ==="
