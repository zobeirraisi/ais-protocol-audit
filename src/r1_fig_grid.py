"""Figure: every prediction model on every manifest, both corpora (revision R1, W12).

One panel per corpus; x = manifest ordered from most permissive to hardest, y = one-hour
single-shot error as a ratio to constant velocity on that manifest's test windows (log scale).
The table view of the same numbers is Tables tbl:leak and tbl:shift (src/r1_paper_tables.py).

Usage:  python src/r1_fig_grid.py
Writes: paper/paper-B-protocol-audit/figures/fig_r1_grid.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r1_paper_tables import cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paper-B-protocol-audit" / "figures" / "fig_r1_grid"
SPLITS = [("random", "Random"), ("time", "Chron."), ("vessel", "Vessel\n(reference)"),
          ("region", "Lon.\ncut"), ("regionlat", "Lat.\ncut"), ("regionblock", "Blocks")]
# Validated categorical slots 1-6 (light mode); marker shape is the secondary encoding.
MODELS = [("tf", "TrAISformer", "#2a78d6", "o"), ("af", "AISFormer-inspired", "#eb6834", "D"),
          ("tfrel", "TrAISformer, relative tokens", "#1baf7a", "s"), ("gat", "GATransformer", "#eda100", "^"),
          ("s2s", "LSTM on displacements", "#e87ba4", "v"), ("ours", "Compact encoder", "#008300", "P")]
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"


def main():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": INK,
                         "ytick.color": MUTED, "font.family": "sans-serif"})
    # Drawn at its printed width (0.9 of the 6.84-in text width).
    fig, axes = plt.subplots(1, 2, figsize=(6.16, 3.05), sharey=True)
    x = np.arange(len(SPLITS))
    for ax, (c, title) in zip(axes, (("dma", "Danish corpus (DMA)"), ("noaa", "US corpus (NOAA)"))):
        ax.axhline(1.0, color=MUTED, lw=0.9, ls="--", zorder=1)
        ax.axvspan(2.5, 5.5, color=GRID, alpha=0.45, lw=0, zorder=0)
        for m, lab, col, mk in MODELS:
            y = np.array([cell(c, m, sp)[0] or np.nan for sp, _ in SPLITS], float)
            ok = ~np.isnan(y)
            ax.plot(x[ok], y[ok], color=col, lw=1.6, marker=mk, ms=6, mec="white", mew=0.8,
                    label=lab, zorder=3)
        ax.set_yscale("log")
        ax.set_yticks([0.4, 0.6, 1, 2, 4, 8])
        ax.set_yticklabels(["0.4", "0.6", "1", "2", "4", "8"])
        ax.set_xticks(x)
        ax.set_xticklabels([s for _, s in SPLITS], fontsize=7.5)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.text(-0.12, 0.98, "leakage tests", transform=ax.get_xaxis_transform(), ha="left",
                va="top", fontsize=7, color=MUTED)
        ax.text(4.0, 0.98, "distribution-shift tests", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("One-hour error / constant velocity")
    axes[1].text(5.45, 1.04, "constant velocity", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"wrote {OUT.relative_to(ROOT)}.pdf/.png")


if __name__ == "__main__":
    main()
