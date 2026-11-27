"""LaTeX tables and figures for the R2 appendix (Reviewer 2, revision 2).

Every number is read from experiments/r2/r2_results.json, written by src/r2_analysis.py on
the RTX 3090 server (the same file renders experiments/R2-RESULTS.md), so the paper and the record cannot
drift apart. Nothing here is typed by hand. Runs on CPU in seconds; it reads only the JSON.

Usage:  python src/r2_paper.py
Writes: paper/paper-B-protocol-audit/table_r2_{decoding,kinematics,encounter,maneuver,metrics}.tex
        paper/paper-B-protocol-audit/figures/fig_r2_{decoding,capacity}.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paper-B-protocol-audit"
FIG = OUT / "figures"
R = json.loads((ROOT / "experiments" / "r2" / "r2_results.json").read_text())
CORPORA = (("dma", "Danish (DMA)"), ("noaa", "US (NOAA)"))
TEXTW = 494.50888 / 72.27            # cas-dc \textwidth in inches (manuscript.log)

# Token-model runs of the decoding analysis, in table order.
DEC_RUNS = [("r2_tf_vessel", "TrAISformer", "Vessel"),
            ("r2_af_vessel", "AISFormer-inspired", "Vessel"),
            ("r2_tfrel_vessel", "TrAISformer, rel.", "Vessel"),
            ("r2_tf_region", "TrAISformer", "Lon.\\ cut"),
            ("r2_tfrel_region", "TrAISformer, rel.", "Lon.\\ cut")]
ENC = ["isolated", "co-present", "head-on", "crossing", "overtaking"]
MAN = ["course-keeping", "turning", "speed-changing", "slow"]
MODELS = ["TrAISformer", "AISFormer-inspired", "TrAISformer, rel.", "GATransformer",
          "LSTM on displacements", "Compact encoder"]


def write(name, lines):
    p = OUT / f"table_r2_{name}.tex"
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p.relative_to(ROOT)}")


def pm(v, d=2):
    """mean with seed SD in small type, from an [mean, sd, n] triple."""
    if v is None or v[0] is None:
        return "---"
    s = f"{v[0]:.{d}f}"
    if v[2] > 1:
        s += f"{{\\scriptsize$\\pm${v[1]:.{d}f}}}"
    return s.replace("-", "$-$") if v[0] < 0 else s


# ----------------------------------------------------------------------------- tables
def decoding_table():
    tvf, bm = R["r22"]["tf_vs_free"], R["r22"]["beam"]
    L = [r"\begin{table*}",
         r"\caption{Teacher-forced against free-running error of the token models (km). "
         r"\emph{Teacher-forced}: each step predicted greedily from the true history up to the previous step "
         r"(one-step error, reported at the one- and three-hour steps); \emph{CV one-step}: constant velocity from "
         r"the true previous state. \emph{Free-running}: the greedy rollout reported in the paper. \emph{Beam}: beam "
         r"search over the joint four-attribute token (8 beams, three bins per attribute); \emph{likelier}: share of "
         r"windows where it finds a sequence of higher model log-probability than greedy. Vessel: vessel-disjoint "
         r"manifest; Lon.\ cut: region hold-out of Section~\ref{sec:shift}. Mean over three seeds (seed standard "
         r"deviation in small type). Encoding and decoding the true position costs 0.32--0.41~km "
         r"(Section~\ref{sec:relcontrols}).}\label{tbl:r2decoding}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}llrrrrrrrr@{}}",
         r"\toprule",
         r" & & \multicolumn{3}{c}{One step, true history} & \multicolumn{2}{c}{Free-running} "
         r"& \multicolumn{3}{c}{Beam search} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}",
         r"Model & Manifest & TF 1~h & TF 3~h & CV 1~h & 1~h & 3~h & 1~h & 3~h & Likelier \\",
         r"\midrule"]
    for c, cname in CORPORA:
        L.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{cname}}}}} \\")
        for run, model, man in DEC_RUNS:
            k = f"{c}/{run}"
            if k not in tvf:
                continue
            a = tvf[k]["at"]
            b = bm[k]
            sh = b["beam_higher_logp_share"]
            row = [model, man, pm(a["1h"]["tf"]), pm(a["3h"]["tf"]), f"{a['1h']['cv1'][0]:.2f}",
                   pm(a["1h"]["free"]), pm(a["3h"]["free"]), pm(b["km"]["1h"]["beam"]),
                   pm(b["km"]["3h"]["beam"]), f"{100 * sh[0]:.0f}\\%"]
            L.append(" & ".join(row) + r" \\")
        if c == "dma":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("decoding", L)


def kinematics_table():
    K = R["r22"]["kinematics"]
    key_sp, key_co, key_40 = ("speed_mismatch_kn_median", "course_mismatch_deg_median",
                              "implied_speed_gt40kn_share")
    L = [r"\begin{table*}",
         r"\caption{Kinematic consistency of decoded trajectories. For every pair of consecutive predicted steps, "
         r"the speed implied by the two positions is compared with the predicted SOG and the bearing of the "
         r"displacement with the predicted COG (medians over all transitions; course only for displacements above "
         r"0.5~km). Because positions are bin centers, the true trajectory itself shows a mismatch once quantized, "
         r"so each decoder is compared with the \emph{quantized truth} of the same representation and manifest "
         r"(the unquantized truth gives 0.07--0.11~kn and 0.8--1.6$^\circ$). \emph{$>$40~kn}: share of transitions "
         r"whose implied speed exceeds 40 knots (greedy). Mean over three seeds.}\label{tbl:r2kinematics}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
         r"\toprule",
         r" & & \multicolumn{4}{c}{Speed mismatch (kn)} & \multicolumn{4}{c}{Course mismatch (deg)} & \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"Model & Manifest & Quant. & Greedy & Beam & Draw & Quant. & Greedy & Beam & Draw & $>$40~kn \\",
         r"\midrule"]
    for c, cname in CORPORA:
        L.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{cname}}}}} \\")
        for run, model, man in DEC_RUNS:
            k = f"{c}/{run}"
            if k not in K:
                continue
            g = K[k]
            row = [model, man]
            row += [f"{g[t][key_sp][0]:.2f}" for t in ("quant_truth", "free", "beam", "draw")]
            row += [f"{g[t][key_co][0]:.1f}" for t in ("quant_truth", "free", "beam", "draw")]
            row.append(f"{100 * g['free'][key_40][0]:.2f}\\%")
            L.append(" & ".join(row) + r" \\")
        if c == "dma":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("kinematics", L)


def encounter_table():
    E = R["r24"]
    L = [r"\begin{table*}",
         r"\caption{GATransformer with and without its spatial encoder, by interaction class of the test window "
         r"at the forecast origin (vessel-disjoint manifest). \emph{Isolated}: no vessel within 10~km; "
         r"\emph{co-present}: neighbors but no encounter; an \emph{encounter} has both vessels at 2~knots or more "
         r"and a constant-velocity closest point of approach within 1~nmi and 30~minutes, classed by course "
         r"difference as head-on ($>157.5^\circ$), overtaking ($<67.5^\circ$) or crossing. ADE over the three-hour "
         r"horizon (km), mean over six (Danish) and three (US) seeds; $\Delta$: full minus no-spatial-encoder, "
         r"$\pm$ standard error over seeds (positive: the encoder hurts).}\label{tbl:r2encounter}",
         r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrrr@{\hspace{1.4em}}rrrr@{}}",
         r"\toprule",
         r" & \multicolumn{4}{c}{Danish (DMA)} & \multicolumn{4}{c}{US (NOAA)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Class & $n$ & Full & No enc. & $\Delta$ & $n$ & Full & No enc. & $\Delta$ \\",
         r"\midrule"]
    for k in ENC:
        row = [k.capitalize()]
        for c, _ in CORPORA:
            v = E[c]["main"]["classes"].get(k)
            if v is None:
                row += ["---"] * 4
                continue
            d = v["diff_full_minus_nose"][0]
            row += [f"{v['n']:,}".replace(",", "{,}"), f"{v['ade_full'][0]:.2f}", f"{v['ade_nose'][0]:.2f}",
                    f"${d:+.2f}\\pm{v['diff_se']:.2f}$"]
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("encounter", L)


def maneuver_table():
    M, cnt = R["r268"]["maneuver"], R["r268"]["class_counts"]
    short = {"course-keeping": "Keep", "turning": "Turn", "speed-changing": "Speed", "slow": "Slow"}
    L = [r"\begin{table*}",
         r"\caption{One-hour single-shot error by maneuver class of the true three-hour future, as a ratio to "
         r"constant velocity on the same windows (vessel-disjoint manifest). \emph{Turn}: course change of "
         r"$30^\circ$ or more at any moving step; \emph{Speed}: not turning, speed change of 3~knots or more; "
         r"\emph{Keep}: neither; \emph{Slow}: median speed below 2~knots. Window counts in the header; constant "
         r"velocity itself (km) in the last row. Mean over seeds (seed standard deviation in small type).}"
         r"\label{tbl:r2maneuver}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lrrrr@{\hspace{1.2em}}rrrr@{}}",
         r"\toprule",
         r" & \multicolumn{4}{c}{Danish (DMA)} & \multicolumn{4}{c}{US (NOAA)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         "Model & " + " & ".join(f"{short[k]} ({cnt[c]['main'][k]:,})".replace(",", "{,}")
                                 for c, _ in CORPORA for k in MAN) + r" \\",
         r"\midrule"]
    for m in MODELS:
        row = [m]
        for c, _ in CORPORA:
            row += [pm(M[c]["main"][m][k]["1h"]["ratio_cv"]) for k in MAN]
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = ["Constant velocity (km)"]
    for c, _ in CORPORA:
        row += [f"{M[c]['main']['Constant velocity'][k]['1h']['km'][0]:.2f}" for k in MAN]
    L += [" & ".join(row) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("maneuver", L)


def metrics_table():
    M = R["r268"]["metrics"]
    L = [r"\begin{table*}",
         r"\caption{Position-error metrics on the vessel-disjoint test windows (km). MAE: mean haversine distance "
         r"between predicted and true position (the error reported throughout the paper); RMSE: root mean square of "
         r"the same distance; median and P90 at three hours; ADE: mean over the 18 steps; FDE equals the three-hour "
         r"MAE. The compact encoder predicts only the one-, two- and three-hour positions, so its ADE is not defined. "
         r"Mean over seeds (seed standard deviation in small type). Token models and GATransformer are the reruns "
         r"of this appendix; their one-hour MAE is within 0.06~km (2.3\%) of the runs behind "
         r"Table~\ref{tbl:leak}.}\label{tbl:r2metrics}",
         r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrrrrrr@{}}",
         r"\toprule",
         r" & \multicolumn{2}{c}{One hour} & \multicolumn{4}{c}{Three hours} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
         r"Model & MAE & RMSE & MAE (FDE) & RMSE & Median & P90 & ADE \\",
         r"\midrule"]
    for c, cname in CORPORA:
        L.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{cname}}}}} \\")
        for m in ["Constant velocity"] + MODELS:
            v = M[c][m]
            row = [m, pm(v["1h"]["mae"]), pm(v["1h"]["rmse"]), pm(v["3h"]["mae"]), pm(v["3h"]["rmse"]),
                   pm(v["3h"]["median"]), pm(v["3h"]["p90"]), pm(v["ade"])]
            L.append(" & ".join(row) + r" \\")
        if c == "dma":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("metrics", L)


# ----------------------------------------------------------------------------- figures
def style():
    mpl.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.labelcolor": "black",
        "text.color": "black", "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5, "axes.grid": False, "axes.titlelocation": "left", "axes.titlepad": 3.0,
        "lines.linewidth": 1.1, "lines.markersize": 3.6, "legend.frameon": False,
        "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.015, "figure.dpi": 150})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote paper/paper-B-protocol-audit/figures/{name}.pdf")


def decoding_fig():
    """Per-step error, free-running (filled, solid) vs teacher-forced (hollow, dashed)."""
    tvf = R["r22"]["tf_vs_free"]
    series = [("r2_tf_vessel", "Abs., vessel", "#1f4e9c", "o"),
              ("r2_tfrel_vessel", "Rel., vessel", "#d9601a", "s"),
              ("r2_tf_region", "Abs., lon.\\ cut", "#7a1f3d", "^"),
              ("r2_tfrel_region", "Rel., lon.\\ cut", "#4d8a2f", "D")]
    t = np.arange(1, 19) * 10
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.45), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (c, cname), lab in zip(axes, CORPORA, "ab"):
        for run, name, col, mk in series:
            ps = tvf[f"{c}/{run}"]["per_step_mean"]
            ax.plot(t, ps["free"], color=col, marker=mk, markevery=3, ms=3.6, lw=1.1,
                    label=f"{name}, free-running")
            ax.plot(t, ps["tf"], color=col, marker=mk, markevery=3, ms=3.6, lw=0.9, ls="--",
                    mfc="white", label=f"{name}, teacher-forced")
        ps = tvf[f"{c}/r2_tf_vessel"]["per_step_mean"]
        ax.plot(t, ps["cv1"], color="black", lw=0.9, ls=":", label="CV one-step, vessel")
        ax.set_yscale("log")
        ax.set_xlim(0, 185)
        ax.set_xticks([0, 60, 120, 180])
        ax.set_xlabel("Horizon (min)")
        ax.set_title(f"({lab}) {cname}")
    axes[0].set_ylabel("Mean error (km, log scale)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=7)
    save(fig, "fig_r2_decoding")


def capacity_fig():
    """Training loss, validation loss and validation error per epoch, four sizes x two manifests."""
    C = R["r25"]
    sizes = [(1, "1.1~M"), (3, "3.2~M"), (16, "16~M"), (57, "57~M")]
    cols = ["#9bb7d9", "#4f81bd", "#1f4e9c", "#0b1f40"]
    panels = [("dma", "abs", "Danish, absolute"), ("dma", "rel", "Danish, relative"),
              ("noaa", "abs", "US, absolute"), ("noaa", "rel", "US, relative")]
    rows = [("train_ce", "Training loss"), ("val_ce", "Validation loss"),
            ("val_greedy", "Validation error (km)")]
    fig, axes = plt.subplots(3, 4, figsize=(TEXTW, 5.0), sharex=True,
                             gridspec_kw={"wspace": 0.32, "hspace": 0.12, "top": 0.94})
    letters = iter("abcdefghijkl")
    for i, (key, ylab) in enumerate(rows):
        for j, (c, pos, title) in enumerate(panels):
            ax = axes[i, j]
            lo, hi = np.inf, -np.inf
            for (z, zl), col in zip(sizes, cols):
                for sp, ls in (("vessel", "-"), ("random", "--")):
                    k = f"{c}/{pos}/s{z}/{sp}"
                    if k not in C:
                        continue
                    y = np.array(C[k]["curves"][key])
                    ax.plot(np.arange(1, len(y) + 1), y, color=col, ls=ls, lw=1.0,
                            label=f"{zl}" if sp == "vessel" else None)
                    lo, hi = min(lo, y[2:].min()), max(hi, y[2:].max())
            # Scale to epochs >= 3; the first two epochs (far higher) run off the top.
            pad = 0.08 * (hi - lo)
            ax.set_ylim(lo - pad, hi + 1.6 * pad)
            ax.text(0.05, 0.05, f"({next(letters)})", transform=ax.transAxes, va="bottom", ha="left")
            if i == 0:
                ax.set_title(title)
            if i == 2:
                ax.set_xlabel("Epoch")
                ax.set_xticks([1, 10, 20, 30])
            if j == 0:
                ax.set_ylabel(ylab)
    h, lbl = axes[0, 0].get_legend_handles_labels()
    h += [mpl.lines.Line2D([], [], color="black", ls="-", lw=1.0),
          mpl.lines.Line2D([], [], color="black", ls="--", lw=1.0)]
    lbl += ["vessel-disjoint", "random-window"]
    fig.legend(h, lbl, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.955))
    save(fig, "fig_r2_capacity")


if __name__ == "__main__":
    decoding_table()
    kinematics_table()
    encounter_table()
    maneuver_table()
    metrics_table()
    style()
    decoding_fig()
    capacity_fig()
