"""Emit the longer-horizon positional-encoding table (paper/table_horizon.tex).

The 1 h ablation left open whether the null is horizon-specific: cumulative
timing error compounds differently over a longer rollout, and a
continuous-time encoding has more room to act there. This runs the same five
arms at 2 h and 3 h on corpora built by `windows.py --horizon-seconds`, which
reuse the canonical MMSI split, and reports each horizon's arm spread against
its own seed spread.

The three horizons use different corpora --- a 3 h horizon requires longer
tracks, so it draws a smaller vessel pool --- so absolute error is not
comparable across columns and the constant-velocity row is included to give
each column its own scale. What *is* comparable across columns is the spread
among arms relative to the seed noise at that horizon, which is the quantity
the null is about.

Generated file — do not hand-edit paper/table_horizon.tex.
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
OUT = REPO_ROOT / "paper" / "table_horizon.tex"

SEEDS = ["", "_s43", "_s44"]
HORIZONS = [("", "1\\,h"), ("_h2", "2\\,h"), ("_h3", "3\\,h")]
ARMS = [
    ("time_rope", "\\texttt{time\\_rope} (CT rotary)"),
    ("time_linear", "\\texttt{time\\_linear} (CT linear, CTLPE)"),
    ("index_learned", "\\texttt{index\\_learned} (field-standard)"),
    ("index_rope", "\\texttt{index\\_rope}"),
    ("none", "\\texttt{none}"),
]


def per_seed(arm, hsuf):
    """Per-seed test median error, in seed order, for paired differencing."""
    return np.array([
        json.loads((RESULTS / f"{arm}{hsuf}{s}.json").read_text())["test"]["median_km"]
        for s in SEEDS])


def stats(arm, hsuf):
    """3-seed (mean, sd) of test median error for one arm at one horizon."""
    v = []
    for s in SEEDS:
        p = RESULTS / f"{arm}{hsuf}{s}.json"
        if not p.exists():
            return None
        v.append(json.loads(p.read_text())["test"]["median_km"])
    v = np.array(v)
    return v.mean(), v.std()


def cv_at(hsuf):
    for arm, _ in ARMS:
        p = RESULTS / f"{arm}{hsuf}.json"
        if p.exists():
            return json.loads(p.read_text())["baselines_test"]["cv_sog"]["median_km"]
    return None


def main():
    rows, diag = [], []
    for arm, label in ARMS:
        cells = []
        for hsuf, _ in HORIZONS:
            s = stats(arm, hsuf)
            cells.append("---" if s is None else f"{s[0]:.3f}\\,$\\pm$\\,{s[1]:.3f}")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")

    cv_cells = []
    for hsuf, _ in HORIZONS:
        c = cv_at(hsuf)
        cv_cells.append("---" if c is None else f"{c:.3f}")

    lines = [
        r"\begin{table*}",
        r"\caption{Positional-encoding arms at three forecast horizons, "
        r"vessel-disjoint test split, three-seed mean $\pm$ population standard "
        r"deviation of the median error (km). Each horizon uses its own corpus "
        r"(a longer horizon needs longer tracks), so absolute error is not "
        r"comparable across columns; the constant-velocity row gives each column "
        r"its scale. The quantity the null concerns is the spread among arms "
        r"relative to the seed spread, reported in the last two "
        r"rows.}\label{tbl:horizon}",
        r"\begin{tabular*}{\tblwidth}{@{} L R R R@{}}",
        r"\toprule",
        r"Arm & " + " & ".join(h for _, h in HORIZONS) + r" \\",
        r"\midrule",
        *rows,
        r"\midrule",
        r"Constant velocity (SOG/COG) & " + " & ".join(cv_cells) + r" \\",
        r"\midrule",
    ]

    # Diagnostics. A single best-to-worst spread over all five arms is
    # misleading here, because one arm (index_learned, the field standard) is
    # reliably worst at every horizon and inflates it on its own. The two
    # quantities that actually carry the argument are reported separately:
    # how far apart the other four arms are relative to their own seed noise
    # (the null), and how far index_learned sits behind the best of them,
    # differenced per seed (the one resolved encoding effect in the study).
    OTHERS = [a for a, _ in ARMS if a != "index_learned"]
    spread_cells, seed_cells, defi_cells = [], [], []
    for hsuf, hlab in HORIZONS:
        s = {a: stats(a, hsuf) for a, _ in ARMS}
        if any(v is None for v in s.values()):
            spread_cells.append("---")
            seed_cells.append("---")
            defi_cells.append("---")
            continue
        mus = {a: s[a][0] for a in OTHERS}
        sd_max = max(s[a][1] for a in OTHERS)
        spread = max(mus.values()) - min(mus.values())
        best = min(mus, key=mus.get)

        il = per_seed("index_learned", hsuf)
        d = il - per_seed(best, hsuf)
        se = d.std(ddof=1) / np.sqrt(len(d))

        spread_cells.append(f"{1000*spread:.0f}")
        seed_cells.append(f"{1000*sd_max:.0f}")
        defi_cells.append(f"$+${1000*d.mean():.0f}\\,$\\pm$\\,{1000*se:.0f}")
        diag.append((hlab, 1000*spread, 1000*sd_max, best,
                     1000*d.mean(), 1000*se, d.mean()/se))

    lines += [
        r"\textit{Spread among the four non-field-standard arms (m)} & "
        + " & ".join(spread_cells) + r" \\",
        r"\textit{Largest seed sd among those four (m)} & "
        + " & ".join(seed_cells) + r" \\",
        r"\textit{\texttt{index\_learned} deficit vs.\ best other arm (m)} & "
        + " & ".join(defi_cells) + r" \\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}\n")

    print(f"{'horizon':8s} {'spread4_m':>10s} {'seedsd_m':>9s} {'ratio':>6s} "
          f"{'best4':>14s} {'IL_deficit_m':>13s} {'SE':>6s} {'t':>6s}")
    for hlab, spread, sd, best, dm, se, t in diag:
        print(f"{hlab:8s} {spread:10.1f} {sd:9.1f} {spread/sd:6.1f} "
              f"{best:>14s} {dm:+13.1f} {se:6.1f} {t:+6.2f}")


if __name__ == "__main__":
    main()
