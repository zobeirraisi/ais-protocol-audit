"""Figure: vessel-sharing gap against model size, absolute vs relative position tokens (revision R1).

One panel per corpus. y = (vessel-disjoint - random) / vessel-disjoint, from the one-hour greedy
constant-velocity ratios, per seed (small marks) and mean over seeds (line). Same data as
Table tbl:capacity (src/r1_paper_tables.py), read through r1_analyze.cap_rows.

Usage:  python src/r1_fig_capacity.py
Writes: paper/paper-B-protocol-audit/figures/fig_r1_capacity.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r1_analyze import cap_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paper-B-protocol-audit" / "figures" / "fig_r1_capacity"
# Categorical slots 1-2 of the validated default palette (light mode; all checks pass).
COL = {"abs": "#2a78d6", "rel": "#eb6834"}
MARK = {"abs": "o", "rel": "s"}
NAME = {"abs": "absolute tokens", "rel": "relative tokens"}
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"


def series(c, tok):
    xs, mean, pts = [], [], []
    for row in cap_rows(c, tok):
        v, r = row["vessel"], row["random"]
        seeds = sorted(set(v) & set(r))
        if not seeds:
            continue
        g = [100 * (v[s][0] - r[s][0]) / v[s][0] for s in seeds]
        xs.append(row["params"])
        mean.append(np.mean(g))
        pts += [(row["params"], x) for x in g]
    return np.array(xs), np.array(mean), np.array(pts)


def main():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "sans-serif"})
    # Drawn at its printed width (0.9 of the 6.84-in text width).
    fig, axes = plt.subplots(1, 2, figsize=(6.16, 2.45), sharey=True)
    for ax, (c, title) in zip(axes, (("dma", "Danish corpus (DMA)"), ("noaa", "US corpus (NOAA)"))):
        for tok in ("abs", "rel"):
            x, m, p = series(c, tok)
            ax.scatter(p[:, 0], p[:, 1], s=10, color=COL[tok], alpha=0.35, linewidths=0, zorder=2)
            ax.plot(x, m, color=COL[tok], lw=2, marker=MARK[tok], ms=6, mec="white", mew=1.2,
                    label=NAME[tok], zorder=3)
            ax.annotate(NAME[tok], (x[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 60])
        ax.set_xticklabels(["1", "3", "10", "30", "60"])
        ax.set_xlim(0.9, 150)
        ax.set_xlabel("Parameters (M, log scale)")
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Vessel-sharing gap (% of\nvessel-disjoint error)")
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"wrote {OUT.relative_to(ROOT)}.pdf/.png")


if __name__ == "__main__":
    main()
