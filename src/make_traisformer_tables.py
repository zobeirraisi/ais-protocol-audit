"""Emit the published-baseline comparison tables and figure from result JSONs.

Covers the three published *prediction* comparators, TrAISformer, AISFormer and
GATransformer; the imputation comparator (MGFormer) is a different task and is
tabulated by `make_impute_tables.py`. Everything here is generated so that the
manuscript cannot drift from `experiments/results/`:

  Table A  decoding protocol: what the published best-of-16 number costs when
           the oracle is removed, against the four-hot quantization floor, a
           deterministic motion model, and a noise-perturbed motion model given
           the same best-of-16 oracle.
  Table B  split regime: the same systems trained and tested under
           vessel-disjoint, time-disjoint and random splits.
  Table C  GATransformer against the source's own three variants and its two
           input feature sets, plus the neighbor-set arms that measure how much
           of its accuracy rests on traffic a vessel-disjoint manifest cannot
           hold out.
  Figure   error against the number of sampled rollouts, k = 1..16.

Usage:
    python src/make_traisformer_tables.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from list_diverged import status as diverged_status

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
PAPER = REPO_ROOT / "paper"
HORIZONS = ["1h", "2h", "3h"]

# Seed replicates, as name suffixes; the unsuffixed run is seed 42. Must match
# SEEDS in make_gat_configs.py, or a config gets written and trained and then
# silently left out of the mean it was run for. Suffixes with no result on disk
# are skipped, so the comparators that were only ever run at three seeds are
# unaffected by extending this.
SEED_SUFFIXES = ("", "_s43", "_s44", "_s45", "_s46", "_s47")

# Reported in Table I of the TrAISformer paper, converted from nautical miles.
NMI_KM = 1.852
PUBLISHED = {"1h": 0.48 * NMI_KM, "2h": 0.94 * NMI_KM, "3h": 1.64 * NMI_KM}


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def row(label, vals, bold=False):
    cells = []
    for v in vals:
        s = "---" if v is None else f"{v:.2f}"
        cells.append(f"\\textbf{{{s}}}" if bold and v is not None else s)
    return f"{label} & " + " & ".join(cells) + " \\\\"


# Tuning sweeps, one per published prediction comparator. Each comparator is
# reported at its own best vessel-disjoint setting, never at its default one.
SWEEPS = {
    "TrAISformer": ["tf_mmsi", "tf_mmsi_d3", "tf_mmsi_small", "tf_mmsi_lr2"],
    "AISFormer": ["af_mmsi", "af_mmsi_d3", "af_mmsi_small", "af_mmsi_lr2", "af_mmsi_m8"],
}

# Short key per comparator, used to name split-regime runs (`<key>_<regime>`).
KEYS = {"TrAISformer": "tf", "AISFormer": "af"}


def gat_winner():
    """The selected GATransformer arm, or None before its sweep has run.

    GATransformer is not tabulated alongside the two four-hot systems in the
    decoding table: it is a direct multi-step regressor with no sampled decoder,
    so best-of-16 does not apply to it and pretending otherwise would be the
    error Table A exists to expose. It appears single-shot instead.
    """
    p = RESULTS / "gat_selection.json"
    return json.loads(p.read_text())["selected"] if p.exists() else None


def gat_seeded(base, key):
    """Mean/sd over the seeds of a GATransformer run.

    `key` is 'ade', 'fde', or a horizon name such as '1h'.

    A seed whose optimizer stalled is dropped rather than averaged in. Such a
    run keeps a finite error, so nothing about its result announces that it
    stopped training partway through, and averaging one in would move the mean
    by more than any effect this table reports. The returned count says how many
    seeds actually contributed, so a cell built from fewer than the rest cannot
    pass silently.
    """
    vals = []
    for suffix in SEED_SUFFIXES:
        name = base + suffix
        r = load(name)
        if r is None:
            continue
        verdict, detail = diverged_status(name)
        if verdict not in (None, "ok"):
            print(f"  WARNING dropping {name} from {base} mean: "
                  f"{verdict} -- {detail}")
            continue
        vals.append(r["ade_fde"][f"{key}_km"] if key in ("ade", "fde")
                    else r["test"][key]["mean_km"])
    return (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), len(vals)) if vals else (None, None, 0)


SELECTION_TOL = 0.005  # relative validation-error margin treated as a tie


def pick_best(sweep):
    """Selected variant of one sweep on the vessel-disjoint split.

    The variant with the lowest validation greedy error is the reference; every
    variant within SELECTION_TOL (0.5%) of it counts as tied, and among the tied
    variants the one with the fewest parameters is selected. Repeated runs of one
    configuration agree on validation error to within about 0.2% but can keep
    different epochs, so 0.5% is a deliberately conservative tie band: it stops
    checkpoint-selection noise from deciding which model the paper reports.
    """
    scored = sorted((load(n)["selection"]["greedy"]["val_score"], n, load(n))
                    for n in sweep if load(n))
    if not scored:
        return None, None, []
    best = scored[0][0]
    tied = [t for t in scored if t[0] <= best * (1 + SELECTION_TOL)]
    pick = min(tied, key=lambda t: (t[2]["n_params"], t[0]))
    return pick[1], pick[2], scored


def seeded(base, horizon):
    """Mean over available seeds of `base` (seed 42 plus any suffixed runs)."""
    vals = []
    for suffix in SEED_SUFFIXES:
        r = load(base + suffix)
        if r:
            vals.append(r["test"][horizon]["mean_km"])
    return (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), len(vals)) if vals else (None, None, 0)


def seeded_decode(base, horizon, decoder):
    """Mean and sd over seeds of one decoder's error for comparator `base`."""
    vals = []
    for suffix in SEED_SUFFIXES:
        r = load(base + suffix)
        if r:
            vals.append(r["test"][horizon][decoder]["mean_km"])
    return (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), len(vals)) if vals else (None, None, 0)


def decoding_rows(label, base):
    """The four decoding protocols of one comparator, averaged over its seeds.

    Seed replication matters more here than it looks. Validation scores across
    repeated runs of the same configuration agree to within 0.2%, but the epoch
    they select does not always agree, and neighboring epochs differ materially
    on test -- so a single run understates the uncertainty on every row below.
    """
    n = seeded_decode(base, "1h", "greedy")[2]
    rows = [
        # Braces here close \textit and then \multicolumn's third argument.
        f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{"
        f"{'AISFormer-inspired, this reconstruction' if label == 'AISFormer' else label + ', this reimplementation'}, "
        "vessel-disjoint split}} \\\\",
    ]
    for name, decoder in [("best-of-16 (published protocol)", "best_of_n"),
                          ("single random draw", "single_draw"),
                          ("mean over 16 draws", "mean_of_n"),
                          ("greedy (deterministic)", "greedy")]:
        cells = []
        for h in HORIZONS:
            m, sd, k = seeded_decode(base, h, decoder)
            cells.append("---" if m is None else
                         (f"{m:.2f} $\\pm$ {sd:.2f}" if k > 1 else f"{m:.2f}"))
        rows.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
    return rows, n


def table_a(best, best_names, out):
    """best: {comparator name -> selected result dict}; best_names: its config name."""
    tf = best["TrAISformer"]
    ours = load("ours_tf_mmsi_time_rope")
    oursi = load("ours_tf_mmsi_index_learned")
    ctrl = load("oracle_control")
    n_seeds = seeded("ours_tf_mmsi_time_rope", "1h")[2]
    lines = [
        "\\begin{table*}",
        "\\caption{Mean displacement error (km) at one, two and three hours on the "
        "vessel-disjoint test split, under TrAISformer's best-of-16 protocol and under "
        "single-shot decoding. Best-of-16 keeps, per trajectory, the sampled rollout closest "
        "to the ground truth; the rows beneath it decode the same trained model without that "
        "selection. AISFormer differs from TrAISformer only in its attention mechanism. "
        "GATransformer is a direct multi-step regressor and appears among the single-shot "
        "references. Lower is better.}\\label{tbl:tfprotocol}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R@{}}",
        "\\toprule",
        "Method (decoding) & 1\\,h & 2\\,h & 3\\,h \\\\",
        "\\midrule",
        row("TrAISformer, as published$^{a}$", [PUBLISHED[h] for h in HORIZONS]),
    ]
    n_comp_seeds = 0
    for name in ("TrAISformer", "AISFormer"):
        if best.get(name) and KEYS[name] in best_names:
            rows, n_comp_seeds = decoding_rows(name, best_names[KEYS[name]])
            lines += rows
    lines += [
        "\\multicolumn{4}{@{}l}{\\textit{References on the identical windows}} \\\\",
        row("\\quad Constant velocity, best-of-16$^{b}$",
            [ctrl["test"][h]["best_of_n"]["mean_km"] for h in HORIZONS] if ctrl else [None] * 3),
        row("\\quad Constant velocity, deterministic",
            [ctrl["test"][h]["deterministic"]["mean_km"] for h in HORIZONS] if ctrl else [None] * 3),
        row("\\quad GATransformer, single-shot$^{e}$",
            [gat_seeded(gat_winner(), h)[0] for h in HORIZONS]
            if gat_winner() else [None] * 3),
        row(f"\\quad This paper's encoder, single-shot{'$^{d}$' if n_seeds > 1 else ''}",
            [seeded("ours_tf_mmsi_time_rope", h)[0] for h in HORIZONS] if ours else [None] * 3,
            bold=True),
        row("\\quad \\quad with \\texttt{index\\_rope} encoding",
            [seeded("ours_tf_mmsi_index_rope", h)[0] for h in HORIZONS]),
        row("\\quad \\quad with \\texttt{index\\_learned} encoding",
            [seeded("ours_tf_mmsi_index_learned", h)[0] for h in HORIZONS] if oursi else [None] * 3),
        row("\\quad Four-hot quantization floor$^{c}$",
            [tf["test"][h]["quantization_floor"]["mean_km"] for h in HORIZONS]),
        "\\bottomrule",
        "\\end{tabular*}",
        # The table body is centered by the class; the notes need to be flush left.
        "\\vspace{2pt}",
        "\\begin{minipage}{\\tblwidth}\\footnotesize\\raggedright",
        "$^{a}$~Table~I of \\citet{nguyen2021traisformer}, converted from nautical miles, "
        "on a chronological split of Danish AIS in which the same vessels appear in "
        "training and test.\\par",
        "$^{b}$~The anchor's reported speed and course propagated forward, perturbed by "
        "isotropic Gaussian noise whose scale is fitted on validation, sampled 16 times and "
        "given the same oracle selection. It reads nothing from the trajectory beyond its "
        "last report.\\par",
        "$^{c}$~Error incurred by encoding the true future position into the four-hot "
        "representation and decoding it back. No model using this representation can go "
        "below it.\\par",
        (f"$^{{d}}$~Mean over {n_seeds} seeds (42/43/44); the largest sample standard "
         f"deviation across horizons is "
         f"{max(seeded('ours_tf_mmsi_time_rope', h)[1] for h in HORIZONS):.3f}~km.\\par"
         if n_seeds > 1 else ""),
        ("$^{e}$~A direct multi-step regressor: it emits the whole horizon at once and "
         "has no sampled decoder, so the best-of-16 protocol above does not apply to it. "
         "Scoring it against those rows rather than against the single-shot ones would be "
         "the comparison this table exists to caution against.\\par"
         if gat_winner() else ""),
        (f"The TrAISformer and AISFormer-inspired rows are likewise means over {n_comp_seeds} seeds, with "
         "sample standard deviations. Repeated runs of one configuration agree on "
         "validation to within 0.2\\%, but not always on which epoch to keep, and "
         "neighboring epochs differ materially on test; a single run therefore "
         "understates the uncertainty on these rows.\\par"
         if n_comp_seeds > 1 else ""),
        "\\end{minipage}",
        "\\end{table*}",
    ]
    lines = [l for l in lines if l]
    out.write_text("\n".join(lines) + "\n")
    return lines


def table_b(best_names, out):
    """Split-regime table. Errors are also reported relative to constant velocity.

    The three regimes partition the same window pool, but they do not produce the
    same test set, and the test sets are not equally hard: the constant-velocity
    reference alone varies by several hundred metres between them. A raw
    across-regime comparison would therefore confound leakage with test-set
    difficulty, so each entry is accompanied by its ratio to constant velocity
    measured on that regime's own test split.
    """
    regimes = [("vessel-disjoint", "mmsi"), ("time-disjoint", "time"),
               ("random windows", "random"), ("region-disjoint", "region")]

    def cv_ref(reg):
        r = load(f"oracle_control{'' if reg == 'mmsi' else '_' + reg}")
        return r["test"]["1h"]["deterministic"]["mean_km"] if r else None

    lines = [
        "\\begin{table*}",
        "\\caption{One-hour mean displacement error (km) as the split convention is "
        "relaxed; window pool, model and training budget are fixed. Ratios to constant "
        "velocity on each regime's own test split are in parentheses, which normalizes for "
        "differences in baseline test-set difficulty. GATransformer and this paper's encoder are single-shot. Means over three seeds (42/43/44) where available, with "
        "sample standard deviations.}\\label{tbl:tfleak}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R R@{}}",
        "\\toprule",
        "System & Vessel-disjoint & Time (vessels shared) & Random windows & Region-disjoint & Ratio gap \\\\",
        "\\midrule",
    ]
    def resolve(key, reg):
        """Result name for one system under one split regime."""
        if key == "ours":
            return f"ours_tf_{reg}_time_rope"
        return best_names[key] if reg == "mmsi" else f"{key}_{reg}"

    def over_seeds(base, decoder):
        """Mean/sd of the 1 h error over the seeds available for `base`."""
        vals = []
        for suffix in SEED_SUFFIXES:
            r = load(base + suffix)
            if r is None:
                continue
            cell = r["test"]["1h"]
            vals.append(cell["mean_km"] if decoder is None else cell[decoder]["mean_km"])
        return (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), len(vals)) if vals else (None, None, 0)

    rows_spec = [
        ("TrAISformer, best-of-16", "tf", "best_of_n"),
        ("TrAISformer, greedy", "tf", "greedy"),
        ("AISFormer, best-of-16", "af", "best_of_n"),
        ("AISFormer, greedy", "af", "greedy"),
    ]
    if gat_winner():
        rows_spec.append(("GATransformer, single-shot", "gat", "gat"))
    rows_spec.append(("This paper's encoder", "ours", None))

    for label, key, decoder in rows_spec:
        if key not in best_names and key not in ("ours", "gat"):
            continue
        cells, ratios = [], []
        for _, reg in regimes:
            if decoder == "gat":
                base = gat_winner() if reg == "mmsi" else f"gat_{reg}"
                (v, sd, n) = gat_seeded(base, "1h")
            else:
                (v, sd, n) = over_seeds(resolve(key, reg), decoder)
            c = cv_ref(reg)
            if v is None or c is None:
                cells.append("---")
                ratios.append(None)
                continue
            ratios.append(v / c)
            cells.append(f"{v:.2f} ({v / c:.3f})" if n < 2
                         else f"{v:.2f}\\,$\\pm$\\,{sd:.2f} ({v / c:.3f})")
        d = (ratios[0] - ratios[2]
             if ratios[0] is not None and ratios[2] is not None else None)
        gap = f"${'+' if d >= 0 else '-'}${abs(d):.3f}" if d is not None else "---"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {gap} \\\\")
    lines.append("\\midrule")
    cv_cells = [f"{cv_ref(reg):.2f}" if cv_ref(reg) else "---" for _, reg in regimes]
    lines.append("Constant velocity (reference) & " + " & ".join(cv_cells) + " & --- \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    out.write_text("\n".join(lines) + "\n")
    return lines


def table_c(best_names, out):
    """GATransformer against the source's own variants, and the neighbor-set arms.

    Two things this table has to do. First, reproduce the source's own ablation
    structure -- its two input feature sets and its three variant models -- on a
    leak-free protocol, so our audit can be read against the change rates the
    source reports rather than against its absolute metres, which a different
    dataset makes meaningless. Second, ask how much of the model rests on traffic
    that a vessel-disjoint manifest cannot hold out: roughly three quarters of a
    test window's neighbors are training vessels. That second question needs a
    control, because restricting a window to its own split also thins the
    neighborhood; the density row thins the unrestricted traffic to the same
    rate, so the step from it to the restricted row is the part attributable to
    neighbor identity rather than to neighbor count.

    Returns False when the runs do not exist yet, so the generator still works
    mid-sweep.
    """
    base = gat_winner()
    if base is None:
        return False
    arms = [
        (base, "GATransformer (full model)", False),
        (f"{base}_4fs", "Kinematics only, no waterway", True),
        (f"{base}_note", "Without temporal encoder", True),
        (f"{base}_nose", "Without spatial encoder", True),
        (f"{base}_ssi", "Single-step iterative decoding", True),
        (f"{base}_density", "Neighbors thinned to restricted", True),
        (f"{base}_splitnbr", "Neighbors from own split only", True),
    ]
    if not any(load(n) for n, _, sub in arms if sub):
        return False

    ref = {k: gat_seeded(base, k)[0] for k in ("ade", "fde")}

    # State the replicate count in the caption, and name any row that has fewer
    # because a seed was disqualified. A reader comparing two rows is entitled to
    # know that one of them rests on less evidence than the other, and leaving it
    # to "the available seeds" hides exactly the row most likely to need it: the
    # density arm, whose sparse neighborhoods make its optimiser the least
    # stable of the set.
    # A row can fall short of the usual count two ways, and they must not be
    # conflated: a replicate that ran and was disqualified is a statement about
    # the configuration's trainability, whereas one that has not been run yet is
    # a statement about this generator being called mid-sweep. Only the first
    # belongs in a caption as a stall.
    def census(base_name):
        n_ok = n_stalled = 0
        for suffix in SEED_SUFFIXES:
            nm = base_name + suffix
            if load(nm) is None:
                continue
            verdict, _ = diverged_status(nm)
            if verdict in (None, "ok"):
                n_ok += 1
            else:
                n_stalled += 1
        return n_ok, n_stalled

    cen = {label: census(n) for n, label, _ in arms}
    oks = [k for k, _ in cen.values()]
    usual = max(set(oks), key=oks.count)
    seed_note = f"Entries are means over {usual} seeds with sample standard deviations"
    short = [(lb, k, st) for lb, (k, st) in cen.items() if 0 < k < usual]
    if short:
        seed_note += ", except " + " and ".join(
            f"``{lb}'' at {k}"
            + (", one replicate having been disqualified by an optimiser stall"
               if st == 1 else
               f", {st} replicates having been disqualified by optimiser stalls"
               if st else "")
            for lb, k, st in short)
    seed_note += "."

    def fmt(m, sd, n):
        if m is None:
            return "---"
        return f"{m:.2f}\\,$\\pm$\\,{sd:.2f}" if n > 1 else f"{m:.2f}"

    lines = [
        "\\begin{table*}",
        "\\caption{GATransformer on the vessel-disjoint split: the source's two input "
        "feature sets, three variant models and two neighbor-set arms. ADE and FDE are the "
        "mean error over the three-hour horizon and at its final step. $\\Delta$ ADE is "
        "relative to the full model; absolute values are not comparable with the source, "
        "because the dataset, region and sampling interval differ. "
        + seed_note + "}\\label{tbl:gatablation}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R@{}}",
        "\\toprule",
        "Configuration & ADE (km) & FDE (km) & $\\Delta$ ADE \\\\",
        "\\midrule",
    ]
    for name, label, is_sub in arms:
        a_m, a_sd, a_n = gat_seeded(name, "ade")
        f_m, f_sd, f_n = gat_seeded(name, "fde")
        if a_m is None:
            lines.append(f"{label} & --- & --- & --- \\\\")
            continue
        if is_sub and ref["ade"]:
            d = 100.0 * (a_m - ref["ade"]) / ref["ade"]
            chg = f"${'+' if d >= 0 else '-'}${abs(d):.1f}\\%"
        else:
            chg = "---"
        lines.append(f"{label} & {fmt(a_m, a_sd, a_n)} & {fmt(f_m, f_sd, f_n)} "
                     f"& {chg} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}",
              "\\vspace{2pt}",
              "\\begin{minipage}{\\tblwidth}\\footnotesize\\raggedright",
              "About three quarters of a test window's neighbors are training vessels. "
              "Restricting a window to its own split thins its neighborhood as well as "
              "changing whose it is, so the ``thinned'' row matches that thinning while "
              "leaving the traffic unrestricted.",
              "\\end{minipage}",
              "\\end{table*}"]
    out.write_text("\n".join(lines) + "\n")
    return True


def figure_bestofk(best, out):
    ctrl = load("oracle_control")
    styles = {"TrAISformer": ("#1f77b4", "o-"), "AISFormer": ("#2ca02c", "^-")}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=False)
    for ax, h in zip(axes, HORIZONS):
        for name, r in best.items():
            if r is None:
                continue
            color, marker = styles[name]
            k = np.arange(1, len(r["best_of_k_curve"][h]) + 1)
            ax.plot(k, r["best_of_k_curve"][h], marker, ms=3.5, lw=1.4,
                    color=color, label=f"{name}, best-of-$k$")
            ax.axhline(r["test"][h]["greedy"]["mean_km"], color=color, lw=1.0,
                       ls=":", alpha=0.9, label=f"{name}, greedy")
        if ctrl:
            ax.plot(k, ctrl["best_of_k_curve"][h], "s--", ms=3.5, lw=1.4,
                    color="#d62728", label="Constant velocity + noise, best-of-$k$")
            ax.axhline(ctrl["test"][h]["deterministic"]["mean_km"], color="#d62728",
                       lw=1.0, ls=":", alpha=0.9, label="Constant velocity, deterministic")
        ax.axhline(PUBLISHED[h], color="#333333", lw=1.1, ls="-.",
                   label="Published best-of-16")
        ax.set_xlabel("Sampled rollouts $k$")
        ax.set_title(f"{h[0]}-hour horizon", fontsize=10)
        ax.set_xlim(0.5, len(k) + 0.5)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Mean displacement error (km)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    best, selection = {}, {}
    for comparator, sweep in SWEEPS.items():
        name, result, scored = pick_best(sweep)
        best[comparator] = result
        if name is None:
            print(f"{comparator}: no results yet, skipping\n")
            continue
        print(f"{comparator} variants by validation greedy error (km):")
        for s, n, r in scored:
            print(f"  {n:16s} val {s:.3f}  params {r['n_params']/1e6:.1f}M  "
                  f"test 1h best16 {r['test']['1h']['best_of_n']['mean_km']:.3f} "
                  f"greedy {r['test']['1h']['greedy']['mean_km']:.3f}")
        print(f"selected: {name}\n")
        selection[comparator] = {"selected": name,
                                 "candidates": {n: s for s, n, _ in scored}}

    # Split-regime runs reuse the architecture selected on the vessel-disjoint
    # split, so table B needs each comparator's selected config name.
    best_names = {KEYS[c]: s["selected"] for c, s in selection.items()}

    PAPER.mkdir(exist_ok=True)
    table_a(best, best_names, PAPER / "table_tf_protocol.tex")
    table_b(best_names, PAPER / "table_tf_leakage.tex")
    written = ["table_tf_protocol.tex", "table_tf_leakage.tex"]
    if table_c(best_names, PAPER / "table_gat_ablation.tex"):
        written.append("table_gat_ablation.tex")
    figure_bestofk(best, PAPER / "figures" / "fig_bestofk.pdf")
    (RESULTS / "traisformer_selection.json").write_text(json.dumps(selection, indent=2))
    print("wrote " + ", ".join(f"paper/{w}" for w in written)
          + ", paper/figures/fig_bestofk.pdf")


if __name__ == "__main__":
    main()
