"""Emit the gap-imputation comparator tables from result JSONs.

The prediction-side audit lives in `make_traisformer_tables.py`; this one covers
the imputation comparator, MGFormer, on the task it was published for.

  Table C  accuracy on the vessel-disjoint split: MGFormer, its no-graph
           ablation, this paper's encoder and linear interpolation on identical
           holes, plus the arm in which the waypoint graph is fitted over every
           window rather than the training split alone.
  Table D  split regime: the same systems under vessel-disjoint, time-disjoint
           and random window assignment, each expressed relative to linear
           interpolation on that regime's own test set so that leakage is not
           confounded with test-set difficulty.

Usage:
    python src/make_impute_tables.py
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
PAPER = REPO_ROOT / "paper"


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def seeded(base, path=("test", "mean_km")):
    """Mean and population sd over seed 42 plus any _s43/_s44 runs."""
    vals = []
    for suffix in ("", "_s43", "_s44"):
        r = load(base + suffix)
        if r is None:
            continue
        v = r
        for k in path:
            v = v[k]
        vals.append(v)
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def fmt(v, sd=None, n=0, prec=3):
    if v is None:
        return "---"
    return f"{v:.{prec}f}" + (f" $\\pm$ {sd:.{prec}f}" if n > 1 else "")


def table_c(out):
    ref = load("mg_mmsi")
    lin = ref["linear_interpolation"] if ref else None
    rows = [
        ("Linear interpolation$^{a}$", None, lin),
        ("MGFormer (256 waypoints, graph on train)", "mg_mmsi", None),
        ("\\quad without the waypoint graph", "mgng_mmsi", None),
        ("This paper's encoder$^{b}$", "oursimp_mmsi", None),
        ("\\multicolumn{5}{@{}l}{\\textit{Graph provenance and resolution}$^{c}$}", None, None),
        ("\\quad 256 waypoints, graph on all windows", "mg_mmsi_graphall", None),
        ("\\quad 1024 waypoints, graph on train", "mgfine_mmsi", None),
        ("\\quad 1024 waypoints, graph on all windows", "mgfine_mmsi_graphall", None),
    ]
    lines = [
        "\\begin{table*}",
        "\\caption{Long-range gap imputation on the vessel-disjoint test split: mean "
        "great-circle error over the missing steps and at the mid-gap step. Every window "
        "loses the same block of 11 of 36 steps (30.6\\% missing, $\\approx$110~min), so "
        "all systems reconstruct identical holes. Errors are also given relative to linear "
        "interpolation on the same holes. Lower is better.}\\label{tbl:impute}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R@{}}",
        "\\toprule",
        "System & Mean (km) & Mid-gap (km) & vs.\\ interpolation & Params \\\\",
        "\\midrule",
    ]
    for label, base, direct in rows:
        if direct is not None:
            lines.append(f"{label} & {direct['mean_km']:.3f} & "
                         f"{direct['midgap_mean_km']:.3f} & --- & --- \\\\")
            continue
        if base is None:                                # section heading row
            lines.append(f"{label} \\\\")
            continue
        r = load(base)
        if r is None:
            lines.append(f"{label} & --- & --- & --- & --- \\\\")
            continue
        m, sd, n = seeded(base)
        mid, midsd, _ = seeded(base, ("test", "midgap_mean_km"))
        rel = (m / lin["mean_km"] - 1) * 100 if lin else None
        # Typeset the sign as a maths minus, not a hyphen.
        rel_s = f"${'-' if rel < 0 else '+'}${abs(rel):.1f}\\%" if rel is not None else "---"
        lines.append(f"{label} & {fmt(m, sd, n)} & {fmt(mid, midsd, n)} & "
                     f"{rel_s} & {r['n_params']/1e6:.2f}\\,M \\\\")
    n_seeds = seeded("mg_mmsi")[2]
    lines += [
        "\\bottomrule",
        "\\end{tabular*}",
        "\\vspace{2pt}",
        "\\begin{minipage}{\\tblwidth}\\footnotesize\\raggedright",
        "$^{a}$~Straight-line fill between the observed reports bracketing the gap. "
        "Uses no training data and therefore cannot introduce training-data leakage.\\par",
        "$^{b}$~The encoder of Section~\\ref{sec:ownencoder} with the masked-reconstruction "
        "head, at matched width and depth. Its masked pretext is this task, so the "
        "in-house reference needs no adaptation.\\par",
        "$^{c}$~Identical model, training and vessel-disjoint split; only the waypoint "
        "graph changes --- the data it is extracted from (training windows against all "
        "windows, so that it encodes the routes of held-out vessels) and its resolution. "
        "A split manifest governs neither.\\par",
        (f"Trained entries are means over {n_seeds} seeds (42/43/44) with population "
         "standard deviations." if n_seeds > 1 else ""),
        "\\end{minipage}",
        "\\end{table*}",
    ]
    out.write_text("\n".join(l for l in lines if l) + "\n")


def table_d(out):
    regimes = [("vessel-disjoint", "mmsi"), ("time-disjoint", "time"),
               ("random windows", "random"), ("region-disjoint", "region")]

    def lin_ref(reg):
        r = load(f"mg_{reg}")
        return r["linear_interpolation"]["mean_km"] if r else None

    lines = [
        "\\begin{table*}",
        "\\caption{Mean gap-imputation error (km) as the split convention is relaxed; "
        "window pool, masking, model and training budget are fixed and only the "
        "train/validation/test assignment changes. Ratios to linear interpolation on each "
        "regime's own test split are in parentheses. Single runs, seed 42.}\\label{tbl:imputeleak}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R R@{}}",
        "\\toprule",
        "System & Vessel-disjoint & Time-disjoint & Random windows & Region-disjoint & Ratio gap \\\\",
        "\\midrule",
    ]
    for label, base in [("MGFormer", "mg"), ("This paper's encoder", "oursimp")]:
        cells, ratios = [], []
        for _, reg in regimes:
            r, c = load(f"{base}_{reg}" if reg != "mmsi" else f"{base}_mmsi"), lin_ref(reg)
            if r is None or c is None:
                cells.append("---")
                ratios.append(None)
                continue
            v = r["test"]["mean_km"]
            ratios.append(v / c)
            cells.append(f"{v:.3f} ({v / c:.3f})")
        d = (ratios[0] - ratios[2]
             if ratios[0] is not None and ratios[2] is not None else None)
        gap = f"${'+' if d >= 0 else '-'}${abs(d):.3f}" if d is not None else "---"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {gap} \\\\")
    lines.append("\\midrule")
    lines.append("Linear interpolation (reference) & "
                 + " & ".join(f"{lin_ref(reg):.3f}" if lin_ref(reg) else "---"
                              for _, reg in regimes) + " & --- \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    out.write_text("\n".join(lines) + "\n")


def main():
    PAPER.mkdir(exist_ok=True)
    table_c(PAPER / "table_impute.tex")
    table_d(PAPER / "table_impute_leakage.tex")
    for base in ("mg_mmsi", "mgng_mmsi", "oursimp_mmsi", "mg_mmsi_graphall"):
        m, sd, n = seeded(base)
        if m is not None:
            print(f"  {base:20s} {m:.3f} km  (sd {sd:.3f} over {n} seed(s))")
    ref = load("mg_mmsi")
    if ref:
        print(f"  {'linear interpolation':20s} "
              f"{ref['linear_interpolation']['mean_km']:.3f} km")
    print("wrote paper/table_impute.tex, paper/table_impute_leakage.tex")


if __name__ == "__main__":
    main()
