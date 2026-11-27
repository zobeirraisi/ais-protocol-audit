"""Emit the large-backbone positional-encoding table (paper/table_capacity.tex).

The encoding null was measured at 0.43 M parameters, which leaves open the
reviewer's objection that a continuous-time encoding might only pay off in a
backbone with enough capacity to exploit fine timing structure. This table runs
the same five arms at roughly ten times the parameters and asks whether the null
survives.

Two things must be reported together, and the second is what makes the first
interpretable:

  1. The capacity control. If the large backbone does not beat the small one on
     the shared arms, the extra parameters are not being used, and "the null
     holds at 10x capacity" would be a statement about a failed scale-up rather
     than about encodings. This is reported as a per-seed paired difference, so
     a scale-up worth less than seed noise is visible as such.

  2. The null itself, in the same decomposition the horizon table uses: spread
     among the four non-field-standard arms against their own seed noise, and
     `index_learned`'s paired deficit. Keeping the decomposition identical is
     deliberate --- if the deficit that grows with horizon also survives scale,
     it is a property of the encoding and not of the small model.

Generated file --- do not hand-edit paper/table_capacity.tex.
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
OUT = REPO_ROOT / "paper" / "table_capacity.tex"

SEEDS = ["", "_s43", "_s44"]
ARMS = [
    ("time_rope", "\\texttt{time\\_rope} (CT rotary)"),
    ("time_linear", "\\texttt{time\\_linear} (CT linear, CTLPE)"),
    ("index_learned", "\\texttt{index\\_learned} (field-standard)"),
    ("index_rope", "\\texttt{index\\_rope}"),
    ("none", "\\texttt{none}"),
]


def per_seed(arm, suffix=""):
    """Per-seed test median error (km) in seed order, or None if incomplete.

    Seed order is preserved so differences can be taken pairwise: the project's
    own replication work established that checkpoint selection moves a run by
    more than the effects under test, so unpaired comparisons here would be
    dominated by noise that pairing removes.
    """
    v = []
    for s in SEEDS:
        p = RESULTS / f"{arm}{suffix}{s}.json"
        if not p.exists():
            return None
        v.append(json.loads(p.read_text())["test"]["median_km"])
    return np.array(v)


def fmt(v):
    return "---" if v is None else f"{v.mean():.3f}\\,$\\pm$\\,{v.std():.3f}"


def paired(a, b):
    """(mean difference, SE of the difference) in metres, a - b, paired by seed."""
    d = (a - b) * 1000.0
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def main():
    small = {arm: per_seed(arm, "") for arm, _ in ARMS}
    big = {arm: per_seed(arm, "_big") for arm, _ in ARMS}

    rows = []
    for arm, label in ARMS:
        s, b = small[arm], big[arm]
        if s is None or b is None:
            delta = "---"
        else:
            dm, se = paired(b, s)
            delta = f"${dm:+.0f}$\\,$\\pm$\\,{se:.0f}"
        rows.append(f"{label} & {fmt(s)} & {fmt(b)} & {delta} \\\\")

    lines = [
        r"\begin{table*}",
        r"\caption{Positional-encoding arms at two backbone sizes, one-hour "
        r"horizon, vessel-disjoint test split. Three-seed mean $\pm$ population "
        r"standard deviation of the median error (km); the last column is the "
        r"large-minus-small difference in metres, paired by seed, with the "
        r"standard error of that difference. Both backbones train on the same "
        r"corpus and split, so the columns are directly "
        r"comparable.}\label{tbl:capacity}",
        r"\begin{tabular*}{\tblwidth}{@{} L R R R@{}}",
        r"\toprule",
        r"Arm & Small (0.43\,M) & Large ($\approx$4.7\,M) & $\Delta$ (m) \\",
        r"\midrule",
        *rows,
        r"\midrule",
    ]

    diag = {}
    OTHERS = [a for a, _ in ARMS if a != "index_learned"]
    cells = {"spread": [], "seedsd": [], "deficit": []}
    for tag, table in (("small", small), ("large", big)):
        if any(table[a] is None for a, _ in ARMS):
            for k in cells:
                cells[k].append("---")
            continue
        mus = {a: table[a].mean() for a in OTHERS}
        sd_max = max(table[a].std() for a in OTHERS)
        spread = max(mus.values()) - min(mus.values())
        best = min(mus, key=mus.get)
        dm, se = paired(table["index_learned"], table[best])
        cells["spread"].append(f"{1000*spread:.0f}")
        cells["seedsd"].append(f"{1000*sd_max:.0f}")
        cells["deficit"].append(f"$+${dm:.0f}\\,$\\pm$\\,{se:.0f}")
        diag[tag] = {"spread_m": 1000 * spread, "seedsd_m": 1000 * sd_max,
                     "best": best, "deficit_m": dm, "se": se, "t": dm / se if se else float("nan")}

    lines += [
        # Row labels are kept shorter than the horizon table's equivalents:
        # this table carries a fourth column that the horizon table does not,
        # so the label column has correspondingly less room.
        r"\textit{Spread, four non-standard arms (m)} & "
        + cells["spread"][0] + " & " + cells["spread"][1] + r" & \\",
        r"\textit{Largest seed sd of those four (m)} & "
        + cells["seedsd"][0] + " & " + cells["seedsd"][1] + r" & \\",
        r"\textit{\texttt{index\_learned} deficit (m)} & "
        + cells["deficit"][0] + " & " + cells["deficit"][1] + r" & \\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}\n")

    # Capacity control, printed rather than tabulated: this is a validity check
    # on the experiment, not a result of it. If the large backbone does not beat
    # the small one by more than seed noise on most arms, the scale-up did not
    # take and the arm comparison above says nothing about capacity.
    print("capacity control (large - small, paired by seed, metres):")
    wins = 0
    n_ok = 0
    for arm, _ in ARMS:
        s, b = small[arm], big[arm]
        if s is None or b is None:
            print(f"  {arm:15s} incomplete")
            continue
        dm, se = paired(b, s)
        n_ok += 1
        better = dm < -se          # improvement beyond one SE of the difference
        wins += better
        print(f"  {arm:15s} {dm:+8.1f} +/- {se:5.1f}   "
              f"{'improved' if better else 'not resolved'}")
    if n_ok:
        print(f"  -> {wins}/{n_ok} arms improved beyond 1 SE at 10x parameters")
        if wins == 0:
            print("  !! scale-up did not take; do NOT report this as "
                  "'the null survives greater capacity'")

    print("\nnull decomposition:")
    for tag, d in diag.items():
        print(f"  {tag:6s} spread4={d['spread_m']:7.1f} m  seedsd={d['seedsd_m']:6.1f} m  "
              f"ratio={d['spread_m']/d['seedsd_m']:4.1f}  "
              f"IL_deficit={d['deficit_m']:+8.1f} +/- {d['se']:.1f} (t={d['t']:+.2f}, "
              f"best={d['best']})")


if __name__ == "__main__":
    main()
