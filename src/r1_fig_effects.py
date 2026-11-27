"""Figure: protocol, formulation and architecture effects on both corpora (revision R1, replaces figB_effects).

Each bar is the increase in one-hour error (%) when the protocol is tightened or a component is
removed. Split effects use constant-velocity ratios on each manifest's own test windows, on BOTH
corpora (the submitted version used raw km on NOAA); oracle effects compare decoders of the same
models on the same windows; architecture effects compare ablations on the vessel-disjoint windows.
Every value is read from the result JSONs through src/r1_analyze.py helpers.

Usage:  python src/r1_fig_effects.py
Writes: paper/paper-B-protocol-audit/figures/fig_r1_effects.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r1_analyze import base_names, best_of_n, cv, runs, single_shot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paper-B-protocol-audit" / "figures" / "fig_r1_effects"
COL = {"protocol": "#2a78d6", "formulation": "#eb6834", "architecture": "#1baf7a"}
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
CLIP = 160.0


def mean(c, base, fn=single_shot):
    v = [fn(r) for r in runs(c, base)]
    return float(np.mean(v)) if v else None


def ratio(c, m, sp):
    return mean(c, base_names(c, m, sp)) / cv(c, sp)


def ade(c, base):
    v = [r["ade_fde"]["ade_km"] for r in runs(c, base)]
    return float(np.mean(v)) if v else None


def pct(a, b):
    return None if a is None or b is None else 100 * (a / b - 1)


def rows():
    R = []
    for c in ("dma", "noaa"):
        tf, rel = base_names(c, "tf", "vessel"), base_names(c, "tfrel", "vessel")
        R += [
            ("protocol", "Oracle removed (TrAISformer)", c, pct(mean(c, tf), mean(c, tf, best_of_n))),
            ("protocol", "Oracle removed (TrAISformer, rel.)", c, pct(mean(c, rel), mean(c, rel, best_of_n))),
            ("protocol", "Random → vessel-disjoint (TrAISformer)", c, pct(ratio(c, "tf", "vessel"), ratio(c, "tf", "random"))),
            ("protocol", "Random → vessel-disjoint (TrAISformer, rel.)", c, pct(ratio(c, "tfrel", "vessel"), ratio(c, "tfrel", "random"))),
            ("protocol", "Random → vessel-disjoint (compact encoder)", c, pct(ratio(c, "ours", "vessel"), ratio(c, "ours", "random"))),
            ("protocol", "Chronological → vessel-disjoint (TrAISformer)", c, pct(ratio(c, "tf", "vessel"), ratio(c, "tf", "time"))),
            ("protocol", "Vessel-disjoint → region, lon. (TrAISformer)", c, pct(ratio(c, "tf", "region"), ratio(c, "tf", "vessel"))),
            ("protocol", "Vessel-disjoint → region, lon. (TrAISformer, rel.)", c, pct(ratio(c, "tfrel", "region"), ratio(c, "tfrel", "vessel"))),
            ("formulation", "Absolute → relative tokens, vessel-disjoint", c, pct(mean(c, rel), mean(c, tf))),
            ("formulation", "Absolute → relative tokens, region, lon.", c, pct(ratio(c, "tfrel", "region"), ratio(c, "tf", "region"))),
            ("architecture", "Frequency-aware attention (AISFormer vs TrAISformer)", c, pct(mean(c, base_names(c, "af", "vessel")), mean(c, tf))),
        ]
    g = {"dma": ("gat_mmsi_do2", "gat_mmsi_do2_4fs", "gat_mmsi_do2_nose", "gat_mmsi_do2_note"),
         "noaa": ("gat_full", "gat_4fs", "gat_nose", None)}
    for c, (full, nowf, nose, note) in g.items():
        R += [("architecture", "Waterway feature removed (GATransformer, ADE)", c, pct(ade(c, nowf), ade(c, full))),
              ("architecture", "Graph attention removed (GATransformer, ADE)", c, pct(ade(c, nose), ade(c, full)))]
        if note:
            R.append(("architecture", "Temporal encoder removed (GATransformer, ADE)", c, pct(ade(c, note), ade(c, full))))
    mg = {"dma": ("mg_mmsi", "mgng_mmsi"), "noaa": ("r1_mg_vessel", "r1_mgng_vessel")}
    for c, (a, b) in mg.items():
        R.append(("architecture", "Waypoint graph removed (MGFormer, gap)", c,
                  pct(np.mean([r["test"]["mean_km"] for r in runs(c, b)]),
                      np.mean([r["test"]["mean_km"] for r in runs(c, a)]))))
    return R


def main():
    R = rows()
    labels = list(dict.fromkeys(r[1] for r in R))
    group = {r[1]: r[0] for r in R}
    val = {(r[1], r[2]): r[3] for r in R}
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK, "font.family": "sans-serif"})
    # Drawn at its printed width (0.9 of the 6.84-in text width).
    fig, ax = plt.subplots(figsize=(6.16, 5.6))
    y0, ticks = 0.0, []
    for lab in labels[::-1]:
        for k, (c, hatch) in enumerate((("noaa", "////"), ("dma", None))):
            v = val.get((lab, c))
            if v is None:
                continue
            yy = y0 + 0.36 * k
            shown = max(min(v, CLIP), -CLIP)
            ax.barh(yy, shown, height=0.32, color=COL[group[lab]], hatch=hatch,
                    edgecolor="white", linewidth=0.6, alpha=1.0 if hatch is None else 0.75)
            txt = f"{v:+.0f}%" + (" →" if v > CLIP else "")
            ax.text(shown + (2 if shown >= 0 else -2), yy, txt, va="center",
                    ha="left" if shown >= 0 else "right", fontsize=6.5, color=INK)
        ticks.append((y0 + 0.18, lab))
        y0 += 1.0
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([l for _, l in ticks], fontsize=7)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-120, CLIP + 40)
    ax.set_xticks([-100, -50, 0, 50, 100, 150, 200])
    ax.grid(axis="x", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Change in one-hour error (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL["protocol"], label="Evaluation protocol"),
                       Patch(color=COL["formulation"], label="Problem formulation"),
                       Patch(color=COL["architecture"], label="Architecture"),
                       Patch(facecolor="white", edgecolor=MUTED, label="Danish (solid)"),
                       Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="US (hatched)")],
              frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    for r in R:
        print(f"{r[2]:5s} {r[0]:12s} {r[1]:60s} {r[3]:+.1f}")
    print(f"wrote {OUT.relative_to(ROOT)}.pdf/.png")


if __name__ == "__main__":
    main()
