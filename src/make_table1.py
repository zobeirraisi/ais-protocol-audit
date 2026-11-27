"""Emit manuscript Table 1 (prediction accuracy) directly from the result JSONs.

Generating the table from the stored results rather than transcribing it by
hand keeps the manuscript numbers and the experiment record in sync.

Usage:
    python src/make_table1.py            # LaTeX to stdout
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"
SEEDS = ["", "_s43", "_s44"]

ROWS = [
    ("head", "Main arms ($\\Delta t$ present as a token feature)"),
    ("seeded", "time_rope", "\\texttt{time\\_rope} (continuous-time rotary)"),
    ("seeded", "index_learned", "\\texttt{index\\_learned} (field-standard)"),
    ("seeded", "index_rope", "\\texttt{index\\_rope}"),
    ("seeded", "time_linear", "\\texttt{time\\_linear} (continuous-time linear, CTLPE)"),
    ("seeded", "none", "\\texttt{none} (no positional encoding)"),
    ("head", "Confound control ($\\Delta t$ feature removed)"),
    ("seeded", "index_learned_nodt", "\\texttt{index\\_learned}, no-$\\Delta t$"),
    ("seeded", "time_rope_nodt", "\\texttt{time\\_rope}, no-$\\Delta t$"),
    ("seeded", "time_linear_nodt", "\\texttt{time\\_linear}, no-$\\Delta t$"),
    ("head", "Architecture comparators (same head, data and budget)"),
    ("seeded", "lstm", "LSTM encoder"),
    ("seeded", "gru", "GRU encoder"),
    ("head", "Motion-model baselines"),
    ("baseline", "cv_sog", "Constant velocity (SOG/COG)"),
    ("baseline", "cv_fd", "Constant velocity (finite-difference)"),
    ("ctra", "ctra", "CTRA (clamps tuned on validation)"),
]


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def seeded_stats(base):
    runs = [load(base + s) for s in SEEDS]
    out = {}
    for k in ("median_km", "mean_km", "p90_km"):
        v = np.array([r["test"][k] for r in runs])
        out[k] = (v.mean(), v.std())
    out["n_params"] = runs[0]["n_params"]
    return out


def fmt(mu, sd):
    return f"{mu:.3f}\\,$\\pm$\\,{sd:.3f}"


def main():
    lines = []
    for row in ROWS:
        if row[0] == "head":
            lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{row[1]}}}}} \\\\")
            continue
        kind, key, label = row
        if kind == "seeded":
            s = seeded_stats(key)
            lines.append(
                f"{label} & {fmt(*s['median_km'])} & {fmt(*s['mean_km'])} & "
                f"{fmt(*s['p90_km'])} & {s['n_params']/1e6:.2f} \\\\")
        elif kind == "baseline":
            b = load("index_learned")["baselines_test"][key]
            lines.append(f"{label} & {b['median_km']:.3f} & {b['mean_km']:.3f} & "
                         f"{b['p90_km']:.3f} & --- \\\\")
        else:
            c = load("ctra")["test"]
            lines.append(f"{label} & {c['median_km']:.3f} & {c['mean_km']:.3f} & "
                         f"{c['p90_km']:.3f} & --- \\\\")

    table = "\n".join([
        "\\begin{table*}",
        "\\caption{One-hour-ahead prediction error on the vessel-disjoint test",
        "split. Learned arms are the mean $\\pm$ population standard deviation",
        "over three seeds (42/43/44); motion-model baselines are",
        "deterministic.}\\label{tbl1}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R@{}}",
        "\\toprule",
        "Arm & Median (km) & Mean (km) & p90 (km) & Params (M) \\\\",
        "\\midrule",
        "\n".join(lines),
        "\\bottomrule",
        "\\end{tabular*}",
        "\\end{table*}",
    ])
    # Written to a file and \input by the manuscript, so adding an arm cannot
    # leave the paper transcribing a stale copy of this table.
    out = REPO_ROOT / "paper" / "table1.tex"
    out.write_text(table + "\n")
    print(table)
    print(f"\n% -> {out}")

    # Spread diagnostics quoted in the body text.
    mains = ["time_rope", "index_learned", "index_rope", "time_linear", "none"]
    med = np.array([seeded_stats(m)["median_km"][0] for m in mains])
    sds = np.array([seeded_stats(m)["median_km"][1] for m in mains])
    allarms = mains + ["index_learned_nodt", "time_rope_nodt"]
    med_all = np.array([seeded_stats(m)["median_km"][0] for m in allarms])
    cv = load("index_learned")["baselines_test"]["cv_sog"]
    print(f"\n% main-arm spread {1000*(med.max()-med.min()):.0f} m; "
          f"all six {1000*(med_all.max()-med_all.min()):.0f} m; "
          f"max seed sd {1000*sds.max():.0f} m; "
          f"best arm vs cv_sog {1000*(cv['median_km']-med_all.min()):.0f} m")
    for m in ("median_km", "mean_km", "p90_km"):
        b = np.array([seeded_stats(a)[m][0] for a in mains]).mean()
        print(f"% mean main-arm {m} {b:.3f} vs cv_sog "
              f"{cv[m]:.3f} -> {100*(b-cv[m])/cv[m]:+.1f}%")


if __name__ == "__main__":
    main()
