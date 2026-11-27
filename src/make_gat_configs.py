"""Derive GATransformer's seed, split-regime and ablation configs from the sweep winner.

The comparator is reported at its best vessel-disjoint setting rather than its
default one, so every downstream run has to inherit whichever sweep arm won on
validation. Writing those configs by hand invites them to drift in a
hyper-parameter that is meant to be held fixed; this derives all of them from
the winner, so the only thing that varies across the set is the axis each config
exists to vary.

Emitted, given a winner `W`:

  seeds       W_s43, W_s44                        seeds 43 and 44
  regimes     gat_{time,random}[_s43,_s44]        the two relaxed split regimes
  source      W_{4fs,nose,note,ssi}[_s43,_s44]    the source's own variants:
              its four-feature input, Without-SE, Without-TE, SSI-Prediction
  leakage     W_{density,splitnbr}[_s43,_s44]     neighbour-set arms

Usage:
    python src/make_gat_configs.py
"""
import json
from pathlib import Path

import yaml

from list_diverged import status

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "experiments" / "configs"
RESULTS = REPO_ROOT / "experiments" / "results"
LOGS = REPO_ROOT / "logs"
# Seed replicates beyond the unsuffixed seed-42 run. Must match SEED_SUFFIXES in
# make_traisformer_tables.py. Extended from [43, 44] to six seeds in total
# because several effects in the ablation table sat at two to three times the
# three-seed spread, which is too close to call, and because the density control
# loses seed 44 to a reproducible optimiser stall and would otherwise report a
# thinner cell than the rows it is the control for.
SEEDS = [43, 44, 45, 46, 47]

SWEEP = ["gat_mmsi", "gat_mmsi_l4", "gat_mmsi_d256", "gat_mmsi_lr3",
         "gat_mmsi_do2", "gat_mmsi_gh8"]

HEADER = ("# GATransformer -- {what}\n"
          "# Derived from the sweep winner by src/make_gat_configs.py; do not hand-edit.\n")


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pick_winner():
    """Lowest validation ADE across the sweep."""
    scored = sorted((r["selection"]["val_ade_km"], n)
                    for n in SWEEP for r in [load(n)] if r)
    if not scored:
        raise SystemExit("no GATransformer sweep results yet")
    print("GATransformer sweep, by validation ADE (km):")
    for s, n in scored:
        r = load(n)
        print(f"  {n:16s} val ADE {s:.3f}  params {r['n_params']/1e6:.2f}M  "
              f"test ADE {r['ade_fde']['ade_km']:.3f} FDE {r['ade_fde']['fde_km']:.3f}")
    return scored[0][1], {n: s for s, n in scored}


def emit(name, base, over, what):
    cfg = {**base, **over, "name": name}
    (CONFIGS / f"{name}.yaml").write_text(
        HEADER.format(what=what) + "\n"
        + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))
    return name


def main():
    winner, scores = pick_winner()
    base = yaml.safe_load((CONFIGS / f"{winner}.yaml").read_text())
    print(f"selected: {winner}\n")

    order = []
    for s in SEEDS:
        order.append(emit(f"{winner}_s{s}", base, {"seed": s},
                          f"seed {s} replicate of {winner}"))

    for reg in ("time", "random"):
        over = {"windows": f"windows_tf_{reg}.npz", "neighbors": f"nbr_tf_{reg}.npz"}
        for s in [42] + SEEDS:
            nm = f"gat_{reg}" + ("" if s == 42 else f"_s{s}")
            order.append(emit(nm, base, {**over, "seed": s},
                              f"{reg}-disjoint split regime, seed {s}"))

    for suffix, over, what in [
        ("4fs", {"use_intersections": False},
         "source's 4-Fs input: kinematics only, no waterway distances"),
        ("nose", {"spatial": False}, "source's Without-SE variant"),
        ("note", {"temporal": False}, "source's Without-TE variant"),
        # Trained on its own rollout, not on the true history. The source does
        # not say which it uses, so the choice was made on validation error: a
        # 20-epoch pilot on this split put teacher forcing at 9.41 km test ADE
        # against 4.16 km free-running, and under the teacher validation error
        # rose from epoch 5 onward while the training loss kept falling. That is
        # exposure bias, and it is expected here -- evaluation never has a
        # teacher, so the teacher trains the decoder for a task it is never
        # scored on. See experiments/results/pilot_ssi_{tf,free}.json.
        ("ssi", {"iterative": True, "ssi_teacher": False},
         "source's SSI-Prediction variant, free-running"),
        ("density", {"neighbor_source": "density"},
         "all traffic, thinned to the strict-arm density"),
        ("splitnbr", {"neighbor_source": "split"},
         "neighbours restricted to the window's own split"),
    ]:
        for s in [42] + SEEDS:
            nm = f"{winner}_{suffix}" + ("" if s == 42 else f"_s{s}")
            order.append(emit(nm, base, {**over, "seed": s}, f"{what}, seed {s}"))

    LOGS.mkdir(exist_ok=True)
    (LOGS / "gat_run_order.txt").write_text("\n".join(order) + "\n")
    # Record which arms actually trained. An arm that dropped most of its
    # updates keeps a finite error but stopped learning, and its number is not a
    # measurement of the hyper-parameter it varies; saying so here keeps that
    # out of any table built from this file.
    health = {n: dict(zip(("verdict", "detail"), status(n))) for n in SWEEP}
    (RESULTS / "gat_selection.json").write_text(json.dumps(
        {"selected": winner, "candidates": scores, "health": health}, indent=2))
    for n, h in health.items():
        if h["verdict"] != "ok":
            print(f"  WARNING {n}: {h['verdict']} -- {h['detail']}")
    print(f"{len(order)} configs written; run order -> logs/gat_run_order.txt")


if __name__ == "__main__":
    main()
