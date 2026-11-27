"""Name the GATransformer runs whose training went non-finite.

At the source's learning rate and dropout, several sweep arms diverge partway
through training. A diverged arm is not a datum about the hyper-parameter it
was meant to vary: `gat_mmsi_d256` went non-finite at epoch 9 and finished on a
checkpoint from epoch 4, so its error measures how early it died, not what
width 256 is worth. Those arms have to be re-run under the guarded trainer
before any of them is compared against another.

Prints one run name per line, so the runner can loop over it. Silent when every
run is clean, which makes it safe to call unconditionally.

Usage:
    python src/list_diverged.py [name ...]      # defaults to the sweep arms
"""
import json
import math
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results"
SWEEP = ["gat_mmsi", "gat_mmsi_l4", "gat_mmsi_d256", "gat_mmsi_lr3",
         "gat_mmsi_do2", "gat_mmsi_gh8"]


# What makes a run unreportable is not that it dropped updates but that it
# stopped moving. The share of dropped updates is a poor test of that on its
# own: `gat_mmsi_do2_s44` dropped 7% of its steps and still finished at
# 3.883 km, within the seed spread of the two seeds that dropped none, while
# `gat_mmsi_gh8` dropped 17% and finished mid-field. Both recovered. What
# `gat_mmsi_d256` did instead was freeze: its validation error was identical to
# nine decimal places over its last 25 epochs and its best checkpoint came from
# epoch 4 of 100, before it had trained at all. So the test is a frozen tail --
# consecutive final epochs in which validation error does not move -- with a
# dropped-update share above one half kept only as a backstop for a run that
# freezes without ever producing two identical epochs.
STALL_TAIL_FRACTION = 0.10
STALL_SKIP_FRACTION = 0.50


def status(name):
    """(verdict, detail) for one run: 'ok', 'nonfinite' or 'stalled'."""
    p = RESULTS / f"{name}.json"
    if not p.exists():
        return None, "no result"
    r = json.loads(p.read_text())
    if any(not math.isfinite(e["val_ade_km"]) for e in r["history"]):
        return "nonfinite", "validation error went non-finite"

    v = [e["val_ade_km"] for e in r["history"]]
    tail = 0
    for i in range(len(v) - 1, 0, -1):
        if abs(v[i] - v[i - 1]) >= 1e-9:
            break
        tail += 1
    if tail >= STALL_TAIL_FRACTION * len(v):
        return "stalled", (f"validation error frozen over the last {tail} of "
                           f"{len(v)} epochs; best checkpoint from epoch "
                           f"{r['selection']['epoch']}")

    # Runs made before the guard existed have no skip count; for those the
    # frozen-tail test above is all the evidence there is, and they read as ok.
    skipped = r.get("n_skipped_steps")
    if skipped is None:
        return "ok", "unguarded run, finite throughout"
    cfg = r["config"]
    total = max(1, cfg["epochs"] * -(-r["n_train"] // cfg["batch_size"]))
    frac = skipped / total
    if frac > STALL_SKIP_FRACTION:
        return "stalled", f"{skipped:,}/{total:,} steps dropped ({frac:.0%})"
    return "ok", f"{skipped:,}/{total:,} steps dropped ({frac:.1%})"


def main():
    args = [a for a in sys.argv[1:] if a != "--report"]
    names = args or SWEEP
    for n in names:
        verdict, detail = status(n)
        if "--report" in sys.argv:
            print(f"{n:24s} {str(verdict):10s} {detail}")
        elif verdict in ("nonfinite", "stalled"):
            print(n)


if __name__ == "__main__":
    main()
