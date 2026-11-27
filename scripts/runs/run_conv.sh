#!/usr/bin/env bash
# Convergence control for the capacity ablation.
#
# Every run in the capacity block selected its final epoch (best_epoch == 19 of
# 20) with validation error still falling, so both backbones are truncated while
# still improving. That is harmless for the arm-vs-arm null --- all arms are
# truncated identically --- but it confounds the capacity CONTROL, because a
# larger model normally needs a longer schedule, so a fixed budget penalises it
# more. If the large model's advantage grows materially at 40 epochs, the
# 20-epoch capacity comparison understates it and must be reported with that
# caveat rather than as "10x capacity buys almost nothing".
#
# Runs one arm at both sizes, seed 42 only: this is a check on the experiment's
# validity, not a result, so it does not need three-seed replication.
#
# Waits on a sentinel FILE, never `pgrep` of a script name --- an inline pgrep
# of a runner's own name matches the waiting process itself and never releases.
set -u
cd "$(dirname "$0")"
until [ -f logs/noise.done ]; do sleep 30; done
for c in time_rope_e40 time_rope_big_e40; do
  python src/train.py --config experiments/configs/${c}.yaml >> logs/conv.log 2>&1 \
    || echo "FAILED ${c}" >> logs/conv.log
done
echo done > logs/conv.done
