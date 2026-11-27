"""Emit the GATransformer neighborhood-sensitivity table (paper/table_gat_nbr.tex).

Section 5.2 reports that GATransformer's spatial encoder is inert. Because the
source does not fix a neighborhood definition, that null is open to the
objection that our definition (K=8 within 10 km) starved the graph. This table
answers it by varying the definition over a 4.7x range in how full the
neighborhood actually is, and comparing each full model against the
without-spatial-encoder control.

The control never reads the neighbor tensor, so it is neighborhood-independent
and the same six-seed runs serve as the comparison for every row. Differences
are reported as the standard error of the paired per-seed difference, following
the precision discipline the rest of the GATransformer study adopted after
three seeds proved to understate its own spread.

Generated file — do not hand-edit paper/table_gat_nbr.tex.
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
OUT = REPO_ROOT / "paper" / "table_gat_nbr.tex"

SEEDS = ["", "_s43", "_s44", "_s45", "_s46", "_s47"]
BASE = "gat_mmsi_do2"
CONTROL = "gat_mmsi_do2_nose"

# (config suffix, human label). "" is the reported baseline neighborhood.
ARMS = [
    ("_r5k8", "$K{=}8$ within 5\\,km"),
    ("_r10k16", "$K{=}16$ within 10\\,km"),
    ("", "$K{=}8$ within 10\\,km (reported)"),
    ("_r20k8", "$K{=}8$ within 20\\,km"),
]


def runs(stem):
    """Per-seed (ade, fde, test occupancy) for one config, or None if incomplete."""
    ade, fde, occ = [], [], []
    for s in SEEDS:
        p = RESULTS / f"{stem}{s}.json"
        if not p.exists():
            return None
        r = json.loads(p.read_text())
        ade.append(r["ade_fde"]["ade_km"])
        fde.append(r["ade_fde"]["fde_km"])
        occ.append(r.get("neighbor_occupancy", {}).get("test", np.nan))
    return np.array(ade), np.array(fde), float(np.nanmean(occ))


def main():
    ctrl = runs(CONTROL)
    if ctrl is None:
        raise SystemExit(f"control {CONTROL} incomplete")
    c_ade = ctrl[0]

    rows, diag = [], []
    for suf, label in ARMS:
        r = runs(f"{BASE}{suf}")
        if r is None:
            rows.append(f"{label} & --- & --- & --- & --- \\\\")
            continue
        ade, fde, occ = r
        # Paired by seed: both arms share seeds 42-47, so the difference is
        # taken per seed and its SE computed across the six pairs.
        d = ade - c_ade
        se = d.std(ddof=1) / np.sqrt(len(d))
        rows.append(
            f"{label} & {100*occ:.0f}\\% & {ade.mean():.2f}\\,$\\pm$\\,{ade.std(ddof=1):.2f} & "
            f"{fde.mean():.2f}\\,$\\pm$\\,{fde.std(ddof=1):.2f} & "
            f"{d.mean():+.2f}\\,$\\pm$\\,{se:.2f} \\\\")
        diag.append((label, 100*occ, ade.mean(), d.mean(), se, d.mean()/se if se else np.nan))

    lines = [
        r"\begin{table*}",
        r"\caption{GATransformer's spatial encoder against the neighborhood "
        r"definition. Occupancy is the fraction of neighbor slots filled on the "
        r"test split. ADE and FDE are six-seed means with sample standard "
        r"deviations. The last column is each row's ADE minus the "
        r"without-spatial-encoder control ("
        + f"{c_ade.mean():.2f}" +
        r"\,km), paired per seed, with the standard error of the difference; "
        r"positive means the graph attention hurts.}\label{tbl:gatnbr}",
        r"\begin{tabular*}{\tblwidth}{@{} L R R R R@{}}",
        r"\toprule",
        r"Neighborhood & Occupancy & ADE (km) & FDE (km) & $\Delta$ ADE vs.\ no spatial encoder \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    print(f"control {CONTROL}: {c_ade.mean():.3f} +/- {c_ade.std(ddof=1):.3f} km ({len(c_ade)} seeds)\n")
    print(f"{'neighborhood':34s} {'occ%':>6s} {'ADE':>7s} {'dADE':>7s} {'SE':>6s} {'t':>6s}")
    for label, occ, ade, d, se, t in diag:
        clean = label.replace("$K{=}$", "K=").replace("$K{=}", "K=").replace("}", "").replace("\\,", " ")
        print(f"{clean:34s} {occ:6.0f} {ade:7.3f} {d:+7.3f} {se:6.3f} {t:+6.2f}")


if __name__ == "__main__":
    main()
