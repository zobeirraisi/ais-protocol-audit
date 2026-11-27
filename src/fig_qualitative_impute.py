"""Qualitative gap-imputation figure: what each system draws through the hole.

The imputation tables report distance averaged over thousands of windows, which
says how far a system is wrong but not how it is wrong. This figure shows six
test gaps spanning the error distribution, with the observations on either side,
the true track through the gap, and the reconstruction produced by MGFormer, by
its no-graph counterpart in the form of this paper's encoder, and by linear
interpolation. Panels are chosen at fixed percentiles of MGFormer's own error (the window with
the median interpolation error within each percentile band) so the figure
cannot be accused of showing only its good cases.

Requires the checkpoints written by the `mgfig_mmsi` and `oursfig_mmsi` configs.

Usage:
    python src/fig_qualitative_impute.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_mgformer import (ImputeTransformer, MGFormer, build_features,
                            gap_endpoints, linear_interpolation)
from model_traisformer import haversine_km
from train_impute import errors_km, to_latlon

REPO_ROOT = Path(__file__).resolve().parents[1]
WINDOWS_DIR = REPO_ROOT / "data" / "processed" / "windows"
PAPER = REPO_ROOT / "paper"
PERCENTILES = [5, 25, 50, 75, 90, 98]


def load_ckpt(name, n_nodes, edge_index, edge_weight, total_steps, device):
    ck = torch.load(REPO_ROOT / "experiments" / "pretrained" / f"{name}.pt",
                    map_location=device, weights_only=False)
    cfg = ck["cfg"]
    common = dict(total_steps=total_steps, d_model=cfg["d_model"],
                  n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                  ff=cfg["ff"], dropout=cfg["dropout"])
    if cfg["model"] == "mgformer":
        m = MGFormer(n_nodes, edge_index, edge_weight, d_graph=cfg["d_graph"],
                     ggnn_steps=cfg["ggnn_steps"], graph=True, **common)
    else:
        m = ImputeTransformer(pe_mode=cfg.get("pe_mode", "index_learned"), **common)
    # Checkpoints written before group-wise masking lack `encoder.feat_mask`, a
    # parameter read only when a feat_mask argument is passed (pretraining), never
    # in reconstruction. Allow exactly that key to be missing; anything else fails.
    res = m.load_state_dict(ck["model"], strict=False)
    allowed = {"encoder.feat_mask"}
    if set(res.missing_keys) - allowed or res.unexpected_keys:
        raise RuntimeError(f"{name}: missing {res.missing_keys}, unexpected {res.unexpected_keys}")
    return m.to(device).eval()


@torch.no_grad()
def main():
    # CPU on purpose: panel choice depends on near-tied per-window errors, which
    # differ in the last float digits between GPU and CPU.
    device = "cpu"
    w = np.load(WINDOWS_DIR / "windows_tf.npz")
    p = np.load(WINDOWS_DIR / "impute_mmsi.npz")
    meta = json.loads((WINDOWS_DIR / "IMPUTE_CONFIG_mmsi.json").read_text())
    total_steps = meta["total_steps"]

    test = w["split"] == 2
    seq = torch.from_numpy(w["seq"][test]).to(device)
    missing = torch.from_numpy(p["missing"][test]).to(device)
    wp = torch.from_numpy(p["waypoint"][test].astype(np.int64)).to(device)
    edge_index = torch.from_numpy(p["edge_index"]).to(device)
    edge_weight = torch.from_numpy(p["edge_weight"]).to(device)

    feat, target, origin = build_features(seq, missing)
    entry, exit_ = gap_endpoints(wp, missing)

    models = {
        "MGFormer-inspired": load_ckpt("mgfig_mmsi", len(p["centers"]), edge_index,
                                       edge_weight, total_steps, device),
        "Compact encoder": load_ckpt("oursfig_mmsi", len(p["centers"]),
                                          edge_index, edge_weight, total_steps, device),
    }
    preds = {}
    for name, m in models.items():
        out = []
        for i in range(0, len(seq), 1024):
            s = slice(i, i + 1024)
            out.append(m(feat[s], missing[s], wp[s], entry[s], exit_[s])[0])
        preds[name] = torch.cat(out)
    preds["Linear interpolation"] = linear_interpolation(target, missing)

    # Rank windows by MGFormer's own per-window error, then sample percentiles.
    err = errors_km(preds["MGFormer-inspired"], seq, origin, missing)
    per_window = torch.nanmean(err, dim=1).cpu().numpy()
    order = np.argsort(per_window, kind="stable")
    per_lin = torch.nanmean(errors_km(preds["Linear interpolation"], seq, origin, missing),
                            dim=1).cpu().numpy()
    gap = per_lin - per_window
    for thr in (2.0, 3.0, 5.0):
        big = per_lin > thr
        print(f"  windows with interpolation error > {thr:.0f} km: {big.mean():.1%} of test; "
              f"they carry {gap[big].sum() / gap.sum():.0%} of the total interpolation-minus-MGFormer gap")
    print(f"  mean MGFormer {per_window.mean():.3f}, mean interpolation {per_lin.mean():.3f}, "
          f"median {np.median(per_window):.3f} / {np.median(per_lin):.3f}, "
          f"MGFormer better in {(per_window < per_lin).mean():.0%} of windows")
    # Many windows have near-identical MGFormer error, so the single window at
    # rank q depends on float noise (it differs between GPU and CPU). Take the
    # band of windows within 1% of rank q and show the one whose interpolation
    # error is the band's median: the typical window at that MGFormer error.
    n, half = len(order), max(1, len(order) // 100)
    picks = []
    for q in PERCENTILES:
        c = min(n - 1, int(q / 100 * n))
        band = order[max(0, c - half):min(n, c + half + 1)]
        picks.append(band[np.argsort(per_lin[band], kind="stable")[len(band) // 2]])

    style = {"MGFormer-inspired": ("#d62728", "-", 1.5),
             "Compact encoder": ("#1f77b4", "--", 1.3),
             "Linear interpolation": ("#7f7f7f", ":", 1.3)}

    def enu(lat, lon, lat0, lon0):
        """Local kilometres east/north of the gap's entry point."""
        east = (lon - lon0) * 111.320 * np.cos(np.deg2rad(lat0))
        return east, (lat - lat0) * 110.574

    # Drawn at the full text width (6.84 in) so the type prints at its nominal size.
    plt.rcParams.update({"font.size": 7.5})
    fig, axes = plt.subplots(2, 3, figsize=(6.84, 4.6))
    for ax, q, k in zip(axes.ravel(), PERCENTILES, picks):
        m = missing[k].cpu().numpy()
        lat_t = seq[k, :, 0].cpu().numpy()
        lon_t = seq[k, :, 1].cpu().numpy()
        first, last = int(np.argmax(m)), int(len(m) - 1 - np.argmax(m[::-1]))
        # Frame every panel on the last observed report before the gap, in km, so
        # the six panels are on comparable axes however far apart their tracks are.
        lat0, lon0 = lat_t[first - 1], lon_t[first - 1]
        ex, ny = enu(lat_t, lon_t, lat0, lon0)
        ax.plot(ex[:first], ny[:first], "o-", ms=2.2, lw=1.0, color="#2ca02c",
                label="observed")
        ax.plot(ex[last + 1:], ny[last + 1:], "o-", ms=2.2, lw=1.0, color="#2ca02c")
        ax.plot(ex[first - 1:last + 2], ny[first - 1:last + 2], "o-", ms=3, lw=1.3,
                color="#2ca02c", alpha=0.35, label="true (missing)")
        for name, pr in preds.items():
            lat_p, lon_p = to_latlon(pr[k:k + 1], (origin[0][k:k + 1], origin[1][k:k + 1]))
            px, py = enu(lat_p[0].cpu().numpy(), lon_p[0].cpu().numpy(), lat0, lon0)
            color, ls, lw = style[name]
            # Join each reconstruction to the observed reports on either side of the
            # gap, so it is drawn over the same span as the true track.
            ax.plot(np.r_[ex[first - 1], px[first:last + 1], ex[last + 1]],
                    np.r_[ny[first - 1], py[first:last + 1], ny[last + 1]],
                    ls, lw=lw, color=color, label=name)
        e = {n: float(np.nanmean(errors_km(preds[n][k:k + 1], seq[k:k + 1],
                                           (origin[0][k:k + 1], origin[1][k:k + 1]),
                                           missing[k:k + 1]).cpu().numpy()))
             for n in preds}
        # Zoom to the gap plus one observed report on each side, with a margin.
        gx, gy = ex[first - 1:last + 2], ny[first - 1:last + 2]
        pad = 0.15 * max(gx.ptp(), gy.ptp(), 1.0) + 0.3
        cx, cy = (gx.min() + gx.max()) / 2, (gy.min() + gy.max()) / 2
        half = max(gx.ptp(), gy.ptp()) / 2 + pad
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"p{q}: MGFormer {e['MGFormer-inspired']:.2f} km\n"
                     f"interpolation {e['Linear interpolation']:.2f} km", fontsize=7.5)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
    axes[1, 1].set_xlabel("East of gap entry (km)", fontsize=8)
    axes[0, 0].set_ylabel("North of gap entry (km)", fontsize=8)
    axes[1, 0].set_ylabel("North of gap entry (km)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6, w_pad=0.4)
    # Paper B's file; the legacy fig9_qualitative_impute.pdf of the combined
    # manuscript is left as it was.
    out = PAPER / "figures" / "figB_qualitative_impute.pdf"
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    for q, k in zip(PERCENTILES, picks):
        print(f"  p{q}: window {k}, MGFormer {per_window[k]:.3f} km, interpolation {per_lin[k]:.3f} km")


if __name__ == "__main__":
    main()
