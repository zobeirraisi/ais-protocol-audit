"""Paper B figures drawn from the values printed in table_tf_leakage.tex
(ratio to constant velocity on each regime's own test split).

Usage: python src/generate_figures_paperB.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGDIR = Path(__file__).resolve().parents[1] / "paper" / "paper-B-protocol-audit" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

# (label, vessel-disjoint ratio, random-windows ratio) from Table tfleak
ROWS = [
    ("TrAISformer\nbest-of-16", 0.295, 0.196),
    ("TrAISformer\ngreedy", 0.627, 0.484),
    ("AISFormer\nbest-of-16", 0.297, 0.197),
    ("AISFormer\ngreedy", 0.637, 0.477),
    ("GATransformer\nsingle-shot", 0.655, 0.630),
    ("This paper's\nencoder", 0.790, 0.773),
]

def main():
    x = np.arange(len(ROWS)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    v = [r[1] for r in ROWS]; r_ = [r[2] for r in ROWS]
    ax.bar(x - w/2, v, w, label="Vessel-disjoint", color="#1f77b4")
    ax.bar(x + w/2, r_, w, label="Random windows (vessels shared)", color="#d62728")
    for i, (a, b) in enumerate(zip(v, r_)):
        ax.text(i - w/2, a + 0.012, f"{a:.2f}", ha="center", fontsize=7)
        ax.text(i + w/2, b + 0.012, f"{b:.2f}", ha="center", fontsize=7)
    ax.axhline(1.0, color="0.4", ls="--", lw=0.8)
    ax.text(len(ROWS) - 0.5, 1.015, "constant velocity", ha="right", fontsize=7, color="0.3")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in ROWS], fontsize=7.5)
    ax.set_ylabel("One-hour error / constant-velocity error")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figB_leakage_ratio.pdf"); fig.savefig(FIGDIR / "figB_leakage_ratio.png")
    print("wrote figB_leakage_ratio")

def pct(a, b):
    return (a / b - 1) * 100

def fig_effects():
    # (label, value %, group, corpus) ; each = increase in error when factor
    # removed / protocol tightened. Danish rows use the ratio-to-constant-
    # velocity values of table_tf_leakage (controls for unequal split
    # difficulty); NOAA rows use raw km from table_tf_leakage_noaa /
    # table_gat_ablation_noaa, since NOAA has no per-regime CV baseline to
    # normalize against beyond the vessel-disjoint split (see that table's
    # own caption) -- so a Danish and NOAA bar for the "same" row are not on
    # an identical footing, only comparable in sign and rough magnitude.
    # Two Danish architecture ablations (single-step decoding, temporal
    # encoder) were not rerun on NOAA and so have no NOAA bar.
    rows = [
        ("Oracle best-of-16 removed\n(AISFormer, 1 h)", pct(2.27, 1.06), "proto", "Danish"),
        ("Oracle best-of-16 removed\n(AISFormer, 1 h)", pct(2.25, 0.94), "proto", "NOAA"),
        ("Oracle best-of-16 removed\n(TrAISformer, 1 h)", pct(2.23, 1.05), "proto", "Danish"),
        ("Oracle best-of-16 removed\n(TrAISformer, 1 h)", pct(2.20, 0.89), "proto", "NOAA"),
        ("Vessels shared $\\to$ disjoint\n(AISFormer, greedy)", pct(0.637, 0.477), "proto", "Danish"),
        ("Vessels shared $\\to$ disjoint\n(AISFormer, greedy)", pct(2.25, 1.63), "proto", "NOAA"),
        ("Vessels shared $\\to$ disjoint\n(TrAISformer, greedy)", pct(0.627, 0.484), "proto", "Danish"),
        ("Vessels shared $\\to$ disjoint\n(TrAISformer, greedy)", pct(2.20, 1.66), "proto", "NOAA"),
        ("Vessels shared $\\to$ disjoint\n(this paper's encoder)", pct(0.790, 0.773), "proto", "Danish"),
        ("Vessels shared $\\to$ disjoint\n(this paper's encoder)", pct(2.84, 2.93), "proto", "NOAA"),
        ("Waterway feature removed\n(GATransformer, ADE)", 21.9, "arch", "Danish"),
        ("Waterway feature removed\n(GATransformer, ADE)", 11.8, "arch", "NOAA"),
        ("Single-step decoding\n(GATransformer, ADE)", 4.4, "arch", "Danish"),
        ("Temporal encoder removed\n(GATransformer, ADE)", 2.5, "arch", "Danish"),
        ("Spatial graph attention removed\n(GATransformer, ADE)", -2.1, "arch", "Danish"),
        ("Spatial graph attention removed\n(GATransformer, ADE)", -2.7, "arch", "NOAA"),
    ]
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    y = np.arange(len(rows))
    cols = ["#d62728" if r[2] == "proto" else "#1f77b4" for r in rows]
    alphas = [1.0 if r[3] == "Danish" else 0.55 for r in rows]
    hatches = [None if r[3] == "Danish" else "///" for r in rows]
    for yi, r, c, a, h in zip(y, rows, cols, alphas, hatches):
        ax.barh(yi, r[1], color=c, alpha=a, hatch=h, height=0.65,
                edgecolor="white" if h else "none", linewidth=0.5 if h else 0)
        off = 3 if r[1] >= 0 else -3
        ax.text(r[1] + off, yi, f"{r[1]:+.1f}%", va="center",
                ha="left" if r[1] >= 0 else "right", fontsize=7)
    ax.axvline(0, color="0.3", lw=0.8)
    # One y-tick per label (Danish+NOAA pairs share a tick, placed at their midpoint).
    labels, ticks = [], []
    i = 0
    while i < len(rows):
        lab = rows[i][0]
        if i + 1 < len(rows) and rows[i + 1][0] == lab:
            ticks.append((y[i] + y[i + 1]) / 2); labels.append(lab); i += 2
        else:
            ticks.append(y[i]); labels.append(lab); i += 1
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Increase in error when the factor is removed or the protocol tightened (%)")
    ax.set_xlim(-30, 170)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#d62728", label="Evaluation protocol"),
        Patch(color="#1f77b4", label="Architecture / input"),
        Patch(facecolor="white", edgecolor="0.3", label="Danish (solid)"),
        Patch(facecolor="white", edgecolor="0.3", hatch="///", alpha=0.55, label="NOAA (hatched)"),
    ], frameon=False, loc="lower right", fontsize=7.5, ncol=1)
    fig.tight_layout()
    fig.savefig(FIGDIR / "figB_effects.pdf"); fig.savefig(FIGDIR / "figB_effects.png")
    print("wrote figB_effects")


STUDY_AREA = {
    # corpus: window dir, density days, map extent (lon0, lon1, lat0, lat1), map height (in)
    "dma": ("windows", [f"dma/aisdk-2026-05-{d:02d}.parquet" for d in (1, 8, 15, 22)],
            (9.6, 13.4, 54.9, 58.6), 2.5),
    "noaa": ("windows_noaa", [f"noaa/AIS_2023_06_{d:02d}.parquet" for d in (1, 8, 15, 22)],
             (-96.4, -92.9, 27.6, 30.9), 1.6),
}
CUT_COLOR, LAT_COLOR, TEST_COLOR, TRAIN_COLOR = "#d62728", "#ff7f0e", "#d62728", "#1f77b4"


def _clip_halfplane(poly, a, b):
    """Part of convex polygon `poly` (k x 2) with a . p <= b (Sutherland-Hodgman)."""
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        fp, fq = a @ p - b, a @ q - b
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            out.append(p + (q - p) * fp / (fp - fq))
    return np.array(out)


def _block_cells(centers_latlon, roi):
    """Voronoi cells of the k-means block centers inside the region, in the km
    metric r1_make_splits.build_regionblock assigns steps with; returned in degrees."""
    kx = 111.320 * np.cos(np.radians(0.5 * (roi["lat_min"] + roi["lat_max"])))
    to_km = np.array([110.574, kx])
    c = np.asarray(centers_latlon) * to_km
    box = np.array([[roi["lat_min"], roi["lon_min"]], [roi["lat_min"], roi["lon_max"]],
                    [roi["lat_max"], roi["lon_max"]], [roi["lat_max"], roi["lon_min"]]]) * to_km
    cells = []
    for i in range(len(c)):
        poly = box
        for j in range(len(c)):
            if j != i:
                poly = _clip_halfplane(poly, c[j] - c[i], 0.5 * (c[j] @ c[j] - c[i] @ c[i]))
        cells.append(poly / to_km)
    return cells


def fig_study_area(corpus):
    """Study area of one corpus (Figs. 2 and 3): (a) AIS density on 0.01-degree
    cells with the longitude and latitude cuts of the region manifests, (b) the
    spatial-block manifest, (c) ship-type mix on either side of the longitude
    cut. Maps are drawn at true aspect (1/cos latitude). Cuts are the median
    anchor latitude/longitude of the dense pool, as in r1_make_splits.axis_cut;
    block cells and held-out blocks come from SPLITS_R1.json. Ship types are
    the R1 per-vessel labels (experiments/splits/<corpus>_vessel_type.json),
    shares over windows whose vessel has one of the seven classes."""
    import sys
    import pandas as pd
    from matplotlib.patches import Polygon, Rectangle
    from matplotlib.ticker import FuncFormatter
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from windows_traisformer import CONFIG, _CORPORA
    CTX = CONFIG["context_steps"]
    wsub, days, (lo, hi, la, lb), H = STUDY_AREA[corpus]
    wdir = root / "data" / "processed" / wsub
    roi = _CORPORA[corpus]["roi"]

    anc = np.load(wdir / "windows_tf_dense.npz")["seq"][:, CTX - 1, :2]
    lat_cut, lon_cut = np.median(anc[:, 0]), np.median(anc[:, 1])
    meta = json.loads((wdir / "SPLITS_R1.json").read_text())
    assert abs(meta["regionlat"]["cut_lat"] - lat_cut) < 1e-4
    blocks = meta["regionblock"]

    def test_side(name, axis, cut):
        r = np.load(wdir / f"windows_tf_{name}.npz")
        a = r["seq"][:, CTX - 1, axis]
        lo_side = a[r["split"] == 2].mean() < cut
        assert lo_side == (a[r["split"] == 2].max() < cut), name
        return lo_side, r
    lon_test_west, reg = test_side("region", 1, lon_cut)
    lat_test_south, _ = test_side("regionlat", 0, lat_cut)

    classes = ["Cargo", "Tanker", "Passenger", "Fishing", "Sailing", "Pleasure", "Tug"]
    vt = json.loads((root / "experiments" / "splits" / f"{corpus}_vessel_type.json").read_text())
    y = np.array([vt.get(str(int(m)), "Unknown") for m in reg["mmsi"]])
    known = np.isin(y, classes)
    share = lambda mask: np.array([(y[mask & known] == c).mean() for c in classes]) * 100
    test_share, train_share = share(reg["split"] == 2), share(reg["split"] < 2)
    print(f"[{corpus}] lon cut {lon_cut:.3f} (test {'W' if lon_test_west else 'E'}), "
          f"lat cut {lat_cut:.3f} (test {'S' if lat_test_south else 'N'}), "
          f"typed {known.mean():.3f}, test blocks {blocks['test_blocks']}\n"
          f"  train/val {dict(zip(classes, train_share.round(1)))}\n"
          f"  test      {dict(zip(classes, test_share.round(1)))}")

    pos = pd.concat([pd.read_parquet(root / "data" / "processed" / d, columns=["lat", "lon"])
                     for d in days], ignore_index=True)
    nx, ny = int(round((hi - lo) / 0.01)), int(round((lb - la) / 0.01))
    h, _, _ = np.histogram2d(pos.lon.values, pos.lat.values, bins=[nx, ny], range=[[lo, hi], [la, lb]])
    dens = np.log10(h.T + 1)

    # layout in inches: maps at true aspect, full text width (6.84 in)
    asp = lambda x0, x1, y0, y1: (x1 - x0) * np.cos(np.radians(0.5 * (y0 + y1))) / (y1 - y0)
    m = 0.04
    bx = (roi["lon_min"] - m, roi["lon_max"] + m, roi["lat_min"] - m, roi["lat_max"] + m)
    wa, wb = H * asp(lo, hi, la, lb), H * asp(*bx)
    W, bot, top = 6.84, 0.42, 0.42
    xa = 0.5; xcb = xa + wa + 0.06; xb = xcb + 0.08 + 0.95; xc = xb + wb + 0.66
    wc = W - xc - 0.05
    fh = H + bot + top
    rc = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, fh))
        ax = fig.add_axes([xa / W, bot / fh, wa / W, H / fh])
        cax = fig.add_axes([xcb / W, bot / fh, 0.08 / W, H / fh])
        axb = fig.add_axes([xb / W, bot / fh, wb / W, H / fh])
        axc = fig.add_axes([xc / W, bot / fh, wc / W, H / fh])
        lonfmt = FuncFormatter(lambda v, _: f"{abs(v):g}")
        lonlab = "Longitude (°E)" if lo > 0 else "Longitude (°W)"

        im = ax.imshow(dens, origin="lower", extent=[lo, hi, la, lb], cmap="cividis",
                       interpolation="nearest", aspect="auto")
        ax.add_patch(Rectangle((roi["lon_min"], roi["lat_min"]), roi["lon_max"] - roi["lon_min"],
                               roi["lat_max"] - roi["lat_min"], fill=False, ec="white", lw=0.8, ls=":"))
        ax.plot([lon_cut, lon_cut], [roi["lat_min"], roi["lat_max"]], color=CUT_COLOR, lw=1.4, ls="--")
        ax.plot([roi["lon_min"], roi["lon_max"]], [lat_cut, lat_cut], color=LAT_COLOR, lw=1.4, ls="-.")
        bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
        d = 0.04 * (hi - lo)
        ax.text(lon_cut + (-d if lon_test_west else d), roi["lat_max"] + 0.05, "test",
                color=CUT_COLOR, ha="right" if lon_test_west else "left", va="bottom",
                fontsize=6.5, fontweight="bold", bbox=bb)
        dy = 0.04 * (lb - la)
        ax.text(roi["lon_min"] + 0.04, lat_cut + (-dy if lat_test_south else dy), "test",
                color=LAT_COLOR, ha="left", va="top" if lat_test_south else "bottom",
                fontsize=6.5, fontweight="bold", bbox=bb)
        ax.set_xlim(lo, hi); ax.set_ylim(la, lb)
        ax.set_xlabel(lonlab); ax.set_ylabel("Latitude (°N)")
        ax.xaxis.set_major_formatter(lonfmt)
        ax.set_title("(a) Traffic density and\nlongitude/latitude cuts", loc="left")
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("log$_{10}$(reports per cell + 1)", fontsize=7); cb.ax.tick_params(labelsize=6.5)

        axb.imshow(dens, origin="lower", extent=[lo, hi, la, lb], cmap="Greys",
                   vmax=1.6 * dens.max(), interpolation="nearest", aspect="auto")
        for i, cell in enumerate(_block_cells(blocks["centers_latlon"], roi)):
            held = i in blocks["test_blocks"]
            axb.add_patch(Polygon(cell[:, ::-1], closed=True, fc=TEST_COLOR if held else "none",
                                  alpha=0.35 if held else 1, ec="none"))
            axb.add_patch(Polygon(cell[:, ::-1], closed=True, fill=False, ec="0.25", lw=0.6))
        axb.set_xlim(bx[0], bx[1]); axb.set_ylim(bx[2], bx[3])
        axb.set_xlabel(lonlab); axb.xaxis.set_major_formatter(lonfmt)
        axb.set_title("(b) Spatial blocks\n(held out: shaded)", loc="left")

        idx = np.arange(len(classes)); bw = 0.38
        side = lambda west: "west" if west else "east"
        axc.barh(idx - bw / 2, train_share, bw, color=TRAIN_COLOR,
                 label=f"Train/val ({side(not lon_test_west)})")
        axc.barh(idx + bw / 2, test_share, bw, color=TEST_COLOR,
                 label=f"Held-out test ({side(lon_test_west)})")
        axc.set_yticks(idx); axc.set_yticklabels(classes); axc.invert_yaxis()
        axc.set_xlabel("Share of windows (%)")
        axc.set_title("(c) Ship types per side\nof the longitude cut", loc="left")
        axc.legend(frameon=False, loc="best")
        for a in (axc,):
            a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
        name = "fig7_study_area_region" + ("" if corpus == "dma" else "_noaa")
        fig.savefig(FIGDIR / f"{name}.pdf"); fig.savefig(FIGDIR / f"{name}.png", dpi=300)
        plt.close(fig)
    print(f"wrote {name}")


def fig_bestofk_noaa():
    """NOAA counterpart of make_traisformer_tables.py's figure_bestofk: error
    against the number of sampled rollouts k=1..16, seed 42 (the single-seed
    convention that figure already uses -- not a 3-seed mean). No 'published
    best-of-16' reference line here: that value is TrAISformer's own reported
    number on Danish waters and has no NOAA analogue."""
    root = Path(__file__).resolve().parents[1]
    results = root / "experiments" / "results_noaa"
    horizons = ["1h", "2h", "3h"]
    best = {
        "TrAISformer": json.loads((results / "tf_vessel_s42.json").read_text()),
        "AISFormer": json.loads((results / "af_vessel_s42.json").read_text()),
    }
    ctrl = json.loads((results / "oracle_control_vessel.json").read_text())
    styles = {"TrAISformer": ("#1f77b4", "o-"), "AISFormer": ("#2ca02c", "^-")}

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=False)
    for ax, h in zip(axes, horizons):
        for name, r in best.items():
            color, marker = styles[name]
            k = np.arange(1, len(r["best_of_k_curve"][h]) + 1)
            ax.plot(k, r["best_of_k_curve"][h], marker, ms=3.5, lw=1.4,
                    color=color, label=f"{name}, best-of-$k$")
            ax.axhline(r["test"][h]["greedy"]["mean_km"], color=color, lw=1.0,
                       ls=":", alpha=0.9, label=f"{name}, greedy")
        ax.plot(k, ctrl["best_of_k_curve"][h], "s--", ms=3.5, lw=1.4,
                color="#d62728", label="Constant velocity + noise, best-of-$k$")
        ax.axhline(ctrl["test"][h]["deterministic"]["mean_km"], color="#d62728",
                   lw=1.0, ls=":", alpha=0.9, label="Constant velocity, deterministic")
        ax.set_xlabel("Sampled rollouts $k$")
        ax.set_title(f"{h[0]}-hour horizon", fontsize=10)
        ax.set_xlim(0.5, len(k) + 0.5)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Mean displacement error (km)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIGDIR / "fig_bestofk_noaa.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIGDIR / "fig_bestofk_noaa.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_bestofk_noaa")


def fig_intervals():
    """Fig. 4: inter-report intervals on one sample day of each corpus (the first
    of its month), as the share of intervals per log-spaced bin, drawn at the
    column width (3.3 in) so the type prints at its nominal size."""
    import pandas as pd
    root = Path(__file__).resolve().parents[1]
    iv = {}
    for name, f in (("DMA", "dma/aisdk-2026-05-01.parquet"), ("NOAA", "noaa/AIS_2023_06_01.parquet")):
        d = pd.read_parquet(root / "data" / "processed" / f, columns=["track_id", "timestamp"])
        d = d.sort_values(["track_id", "timestamp"])
        v = d.groupby("track_id")["timestamp"].diff().dt.total_seconds().dropna()
        iv[name] = v[v > 0].to_numpy()
        print(f"  {name} median {np.median(iv[name]):.1f} s, n={len(iv[name]):,}, "
              f"beyond 300 s {np.mean(iv[name] > 300):.2%}")
    bins = np.logspace(np.log10(0.8), np.log10(300), 46)
    rc = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.3, 2.1))
        for (name, v), c in zip(iv.items(), ("#1f77b4", "#d62728")):
            ax.hist(np.clip(v, 0.8, 300), bins=bins, weights=np.full(len(v), 100 / len(v)),
                    alpha=0.65, color=c, label=f"{name} (median {np.median(v):.0f} s)")
            ax.axvline(np.median(v), color=c, ls="--", lw=0.9)
        ax.set_xscale("log")
        ax.set_xlabel("Inter-report interval (s, log scale; last bin $\\geq$300 s)")
        ax.set_ylabel("Share of intervals (%)")
        ax.legend(frameon=False, loc="upper right")
        fig.tight_layout(pad=0.3)
        fig.savefig(FIGDIR / "figB_intervals.pdf"); fig.savefig(FIGDIR / "figB_intervals.png", dpi=300)
        plt.close(fig)
    print("wrote figB_intervals")


def fig_bestofk_both():
    """Fig. 5: best-of-k error curves of both corpora in one figure (rows) with
    one legend. Danish: the selected sweep variants of make_traisformer_tables
    (seed 42); US: tf/af_vessel_s42. Same series as the former separate
    fig_bestofk.pdf / fig_bestofk_noaa.pdf, which this replaces in Paper B."""
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    import make_traisformer_tables as mt
    rn = root / "experiments" / "results_noaa"
    data = {
        "Danish corpus (DMA)": ({c: mt.pick_best(sw)[1] for c, sw in mt.SWEEPS.items()},
                                mt.load("oracle_control"), mt.PUBLISHED),
        "US corpus (NOAA)": ({"TrAISformer": json.loads((rn / "tf_vessel_s42.json").read_text()),
                              "AISFormer": json.loads((rn / "af_vessel_s42.json").read_text())},
                             json.loads((rn / "oracle_control_vessel.json").read_text()), None),
    }
    style = {"TrAISformer": ("#1f77b4", "o-", "TrAISformer"),
             "AISFormer": ("#2ca02c", "^-", "AISFormer-inspired")}
    rc = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
          "ytick.labelsize": 7, "legend.fontsize": 7}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(6.84, 4.3))
        for row, (corpus, (best, ctrl, pub)) in zip(axes, data.items()):
            for ax, h in zip(row, ["1h", "2h", "3h"]):
                for name, r in best.items():
                    color, marker, lab = style[name]
                    k = np.arange(1, len(r["best_of_k_curve"][h]) + 1)
                    ax.plot(k, r["best_of_k_curve"][h], marker, ms=2.8, lw=1.2, color=color,
                            label=f"{lab}, best-of-$k$")
                    ax.axhline(r["test"][h]["greedy"]["mean_km"], color=color, lw=0.9, ls=":",
                               label=f"{lab}, greedy")
                ax.plot(k, ctrl["best_of_k_curve"][h], "s--", ms=2.8, lw=1.2, color="#d62728",
                        label="Constant velocity + noise, best-of-$k$")
                ax.axhline(ctrl["test"][h]["deterministic"]["mean_km"], color="#d62728", lw=0.9,
                           ls=":", label="Constant velocity, deterministic")
                if pub:
                    ax.axhline(pub[h], color="#333333", lw=1.0, ls="-.",
                               label="TrAISformer, published best-of-16")
                ax.set_xticks([1, 4, 8, 12, 16]); ax.set_xlim(0.5, 16.5)
                ax.set_ylim(bottom=0)
                ax.grid(alpha=0.25, lw=0.5)
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                ax.set_title(f"{corpus}, {h[0]} h" if h == "1h" else f"{h[0]} h", loc="left")
            row[0].set_ylabel("Mean error (km)")
        for ax in axes[1]:
            ax.set_xlabel("Sampled rollouts $k$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        order = [0, 2, 4, 1, 3, 5, 6]
        fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
                   ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.8)
        fig.savefig(FIGDIR / "figB_bestofk.pdf"); fig.savefig(FIGDIR / "figB_bestofk.png", dpi=300)
        plt.close(fig)
    print("wrote figB_bestofk")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["study_area"]:          # Figs. 2 and 3 only
        fig_study_area("dma"); fig_study_area("noaa")
    elif sys.argv[1:] == ["r1"]:                # Figs. 2-5 of the R1 manuscript
        fig_study_area("dma"); fig_study_area("noaa"); fig_intervals(); fig_bestofk_both()
    else:
        main()
        fig_effects()
        fig_study_area("dma")
        fig_study_area("noaa")
        fig_bestofk_noaa()
