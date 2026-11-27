"""Where do the large imputation errors of Fig. 6 come from? (revision R1, E10, R2.6)

Uses the same checkpoints, test windows and holes as `fig_qualitative_impute.py`
(Danish vessel-disjoint test split) and computes, per test gap:

  error       mean km over the 11 masked steps (MGFormer-inspired, compact
              encoder, linear interpolation)
  chord       straight-line distance between the last observation before the
              gap and the first after it (how far the vessel moved, km)
  path        length of the true track through the gap (km)
  tortuosity  path / chord (1 = straight; large = turning or loitering)
  speed       mean reported SOG over the gap (kn)
  type        vessel type (r1_vessel_types.py)

It reports error binned by each factor, rank correlations, and the share of the
total error carried by the worst gaps, and draws a two-panel figure (error vs
tortuosity, error vs speed). CPU only, like the figure script, so the result is
deterministic.

Usage:  python src/r1_fig6_analysis.py
Output: experiments/results/r1_fig6_analysis.json, paper/.../figures/r1_fig6_error_factors.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from fig_qualitative_impute import load_ckpt
from model_mgformer import build_features, gap_endpoints, linear_interpolation
from model_traisformer import haversine_km
from r1_common import atomic_write_json
from train_impute import errors_km

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "data" / "processed" / "windows"
FIG = ROOT / "paper" / "paper-B-protocol-audit" / "figures"


def main():
    torch.set_num_threads(4)
    w = np.load(W / "windows_tf.npz")
    p = np.load(W / "impute_mmsi.npz")
    meta = json.loads((W / "IMPUTE_CONFIG_mmsi.json").read_text())
    test = w["split"] == 2
    seq_np = w["seq"][test].astype(np.float64)
    seq = torch.from_numpy(w["seq"][test])
    missing = torch.from_numpy(p["missing"][test])
    wp = torch.from_numpy(p["waypoint"][test].astype(np.int64))
    ei, ew = torch.from_numpy(p["edge_index"]), torch.from_numpy(p["edge_weight"])
    feat, target, origin = build_features(seq, missing)
    entry, exit_ = gap_endpoints(wp, missing)

    preds = {}
    with torch.no_grad():
        for name, ck in (("MGFormer-inspired", "mgfig_mmsi"), ("Compact encoder", "oursfig_mmsi")):
            m = load_ckpt(ck, len(p["centers"]), ei, ew, meta["total_steps"], "cpu")
            preds[name] = torch.cat([m(feat[i:i + 1024], missing[i:i + 1024], wp[i:i + 1024],
                                       entry[i:i + 1024], exit_[i:i + 1024])[0]
                                     for i in range(0, len(seq), 1024)])
    preds["Linear interpolation"] = linear_interpolation(target, missing)
    err = {k: torch.nanmean(errors_km(v, seq, origin, missing), dim=1).numpy() for k, v in preds.items()}

    miss = missing.numpy()
    first = miss.argmax(1)
    last = miss.shape[1] - 1 - miss[:, ::-1].argmax(1)
    rows = np.arange(len(seq_np))
    before, after = seq_np[rows, first - 1, :2], seq_np[rows, last + 1, :2]
    chord = haversine_km(*(torch.from_numpy(x) for x in (before[:, 0], before[:, 1], after[:, 0], after[:, 1]))).numpy()
    # seg[:, j] is the step from report j to j+1; the gap's true path runs from
    # the last observation before it (first-1) to the first after it (last+1).
    ll = torch.from_numpy(seq_np[:, :, :2])
    seg = haversine_km(ll[:, :-1, 0], ll[:, :-1, 1], ll[:, 1:, 0], ll[:, 1:, 1]).numpy()
    j = np.arange(seg.shape[1])[None, :]
    path = (seg * ((j >= (first - 1)[:, None]) & (j <= last[:, None]))).sum(1)
    tort = path / np.maximum(chord, 0.05)
    speed = np.array([seq_np[i, first[i]:last[i] + 1, 2].mean() for i in rows])
    vt_path = ROOT / "experiments" / "splits" / "dma_vessel_type.json"
    vt = json.loads(vt_path.read_text()) if vt_path.exists() else {}
    types = np.array([vt.get(str(int(m)), "Unknown") for m in w["mmsi"][test]])

    out = {"n_test_gaps": int(len(rows)), "mean_error_km": {k: float(v.mean()) for k, v in err.items()}}
    mg, li = err["MGFormer-inspired"], err["Linear interpolation"]
    out["spearman_vs_mgformer_error"] = {
        k: float(spearmanr(v, mg).statistic) for k, v in (("chord", chord), ("path", path),
                                                          ("tortuosity", tort), ("speed", speed))}
    order = np.argsort(mg)[::-1]
    for q in (5, 10):
        top = order[: int(len(order) * q / 100)]
        out[f"worst_{q}pct_share_of_total_error"] = float(mg[top].sum() / mg.sum())
        out[f"worst_{q}pct_profile"] = {"median_chord_km": float(np.median(chord[top])),
                                         "median_tortuosity": float(np.median(tort[top])),
                                         "median_speed_kn": float(np.median(speed[top]))}
    out["all_profile"] = {"median_chord_km": float(np.median(chord)),
                          "median_tortuosity": float(np.median(tort)),
                          "median_speed_kn": float(np.median(speed))}

    def binned(x, edges, label):
        res = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() >= 20:
                res.append({"bin": f"{label} [{lo:g}, {hi:g})", "n": int(m.sum()),
                            **{k: float(v[m].mean()) for k, v in err.items()},
                            "mgformer_better_share": float((mg[m] < li[m]).mean())})
        return res
    # Open-ended outer bins so that every gap is counted: path/chord can fall
    # below 1 when both are under the 50-m chord floor (a stationary vessel).
    out["by_tortuosity"] = binned(tort, [0, 1.05, 1.2, 1.5, 2.5, 1e9], "tortuosity")
    out["by_speed"] = binned(speed, [0, 1, 5, 10, 15, 1e9], "speed kn")
    for key in ("by_tortuosity", "by_speed"):
        assert sum(b["n"] for b in out[key]) == len(rows), key
    out["by_chord"] = binned(chord, [0, 1, 5, 10, 20, 30, 1e9], "chord km")
    out["by_type"] = [{"type": c, "n": int((types == c).sum()),
                       **{k: float(v[types == c].mean()) for k, v in err.items()}}
                      for c in np.unique(types) if (types == c).sum() >= 20]
    atomic_write_json(ROOT / "experiments" / "results" / "r1_fig6_analysis.json", out)
    print(json.dumps({k: out[k] for k in ("mean_error_km", "spearman_vs_mgformer_error",
                                          "worst_10pct_share_of_total_error", "worst_10pct_profile",
                                          "all_profile")}, indent=1))
    for key in ("by_tortuosity", "by_speed"):
        for r in out[key]:
            print(f"  {r['bin']:26s} n={r['n']:5d}  MG {r['MGFormer-inspired']:.2f}  enc "
                  f"{r['Compact encoder']:.2f}  interp {r['Linear interpolation']:.2f} km  "
                  f"(MG better {r['mgformer_better_share']:.0%})")

    def tick(b):
        lo, hi = (float(v) for v in b["bin"][b["bin"].index("[") + 1:-1].split(","))
        r = f"< {hi:g}" if lo == 0 else f"$\\geq$ {lo:g}" if hi > 1e8 else f"{lo:g}–{hi:g}"
        return r + f"\nn={b['n']}"

    # Drawn at its printed width (0.85 of the 6.84-in text width).
    fig, axes = plt.subplots(1, 2, figsize=(5.81, 2.45))
    style = {"MGFormer-inspired": ("#d62728", "o"), "Compact encoder": ("#1f77b4", "s"),
             "Linear interpolation": ("#7f7f7f", "^")}
    for ax, key, xl in ((axes[0], "by_tortuosity", "Track tortuosity in the gap (path / chord)"),
                        (axes[1], "by_speed", "Mean speed over the gap (kn)")):
        bins = out[key]
        x = np.arange(len(bins))
        for name, (c, mk) in style.items():
            ax.plot(x, [b[name] for b in bins], marker=mk, ms=4, color=c, label=name, lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([tick(b) for b in bins], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("Mean error over the gap (km)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "r1_fig6_error_factors.pdf")
    fig.savefig(FIG / "r1_fig6_error_factors.png", dpi=150)
    print("wrote figure r1_fig6_error_factors.pdf")


if __name__ == "__main__":
    main()
