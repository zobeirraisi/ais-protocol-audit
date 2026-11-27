"""Build the long-range gap-imputation protocol used by the MGFormer comparator.

MGFormer (Guo et al., Ocean Engineering 2026) is an *imputation* model, not a
forecaster: it reconstructs a long missing stretch of an AIS track from the
observations on both sides of it. Dropping it into the 1/2/3-hour prediction
protocol of `windows_traisformer.py` would strip it of the right-hand context
its bidirectional encoder is built around and produce a strawman, so this module
defines the task it was actually published for, on the same corpus and the same
three split regimes the prediction audit uses. The two audits are therefore
directly comparable: identical windows, identical vessel/time/random manifests,
different task.

Protocol
--------
Each 36-step window on the regular 10-minute grid loses one *contiguous* block
of 11 steps (30.6% of the window, matching the 30% missing-ratio setting the
source reports) somewhere in its interior, with at least three observed steps
retained on each side. The gap start is drawn once from a seeded generator keyed
by window index, so the mask is fixed across models, runs and seeds: every
comparator imputes exactly the same holes. Error is mean great-circle distance
over masked steps.

Waypoint graph
--------------
MGFormer's spatial prior is a maritime graph whose nodes are waypoints extracted
from crowdsourced traffic and whose edges are observed transitions between them.
Where that graph is fitted from matters for a leakage audit and is not something
the source discusses: a graph built over the whole corpus has seen the routes of
the very vessels held out for testing, so it can carry test-set structure into a
model that is otherwise vessel-disjoint. The default here fits the graph on the
training split alone; `--graph-source all` fits it on every window and is run as
an explicit leakage arm.

Usage:
    python src/windows_impute.py                                   # vessel-disjoint
    python src/windows_impute.py --windows windows_tf_time.npz   --tag time
    python src/windows_impute.py --windows windows_tf_random.npz --tag random
    python src/windows_impute.py --graph-source all --tag mmsi_graphall
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

REPO_ROOT = Path(__file__).resolve().parents[1]
# Corpus-aware (AIS_CORPUS=dma|noaa); for dma this is data/processed/windows as before.
from windows_traisformer import WINDOWS_DIR

CONFIG = {
    "version": "1.0",
    "gap_steps": 11,            # 30.6% of a 36-step window; ~110 min of silence
    "min_edge_steps": 3,        # observed steps kept on each side of the gap
    "mask_seed": 1234,
    "n_waypoints": 256,
    "min_edge_count": 5,        # transitions below this are not graph edges
    "kmeans_sample": 400_000,   # positions subsampled to fit the waypoint centroids
    "kmeans_seed": 0,
}


def gap_masks(n_windows, total_steps):
    """Deterministic contiguous gap per window -> bool [N, T], True = missing."""
    g, edge = CONFIG["gap_steps"], CONFIG["min_edge_steps"]
    lo, hi = edge, total_steps - g - edge          # inclusive start range
    rng = np.random.default_rng(CONFIG["mask_seed"])
    start = rng.integers(lo, hi + 1, size=n_windows)
    offs = np.arange(g)[None, :] + start[:, None]  # [N, g]
    m = np.zeros((n_windows, total_steps), dtype=bool)
    np.put_along_axis(m, offs, True, axis=1)
    return m, start.astype(np.int16)


def fit_waypoints(latlon):
    """K-means centroids over observed positions -> [K, 2] (lat, lon)."""
    rng = np.random.default_rng(CONFIG["kmeans_seed"])
    n = len(latlon)
    if n > CONFIG["kmeans_sample"]:
        latlon = latlon[rng.choice(n, CONFIG["kmeans_sample"], replace=False)]
    km = MiniBatchKMeans(n_clusters=CONFIG["n_waypoints"], random_state=CONFIG["kmeans_seed"],
                         batch_size=4096, n_init=5, max_iter=200)
    km.fit(latlon)
    return km.cluster_centers_.astype(np.float32)


def assign(latlon, centers, chunk=200_000):
    """Nearest waypoint per position. Plain Euclidean in degrees: the ROI spans
    2.5 deg of latitude, so the metric distortion is far below the ~5 km spacing
    between waypoints and cannot change an assignment that matters."""
    out = np.empty(len(latlon), dtype=np.int16)
    for i in range(0, len(latlon), chunk):
        d = ((latlon[i:i + chunk, None, :] - centers[None]) ** 2).sum(-1)
        out[i:i + chunk] = d.argmin(1)
    return out


def build_edges(wp_seq, observed):
    """Directed transition counts between consecutive distinct waypoints.

    Only observed steps contribute, so the graph never reads a masked position --
    otherwise the spatial prior would encode the answer it is meant to help
    recover.
    """
    counts = {}
    for row, obs in zip(wp_seq, observed):
        seq = row[obs]
        if len(seq) < 2:
            continue
        keep = np.concatenate([[True], seq[1:] != seq[:-1]])
        seq = seq[keep]
        for a, b in zip(seq[:-1], seq[1:]):
            counts[(int(a), int(b))] = counts.get((int(a), int(b)), 0) + 1
    edges = [(a, b, c) for (a, b), c in counts.items() if c >= CONFIG["min_edge_count"]]
    if not edges:
        raise SystemExit("waypoint graph has no edges -- lower CONFIG['min_edge_count']")
    e = np.array(edges, dtype=np.int64)
    return e[:, :2].astype(np.int32), e[:, 2].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="windows_tf.npz")
    ap.add_argument("--tag", default="mmsi")
    ap.add_argument("--graph-source", choices=["train", "all"], default="train",
                    help="windows the waypoint graph is fitted on; 'all' is the "
                         "leakage arm (the graph then sees held-out vessels)")
    ap.add_argument("--n-waypoints", type=int, default=CONFIG["n_waypoints"],
                    help="graph resolution; a finer graph can encode a route "
                         "specific enough to identify individual vessels")
    ap.add_argument("--min-edge-count", type=int, default=CONFIG["min_edge_count"])
    args = ap.parse_args()
    CONFIG["n_waypoints"] = args.n_waypoints
    CONFIG["min_edge_count"] = args.min_edge_count

    d = np.load(WINDOWS_DIR / args.windows)
    seq, split = d["seq"], d["split"]                  # [N, T, 4], [N]
    n, T, _ = seq.shape
    miss, gap_start = gap_masks(n, T)
    obs = ~miss

    src = np.ones(n, dtype=bool) if args.graph_source == "all" else (split == 0)
    latlon = seq[..., :2].reshape(-1, 2).astype(np.float32)
    src_obs = (src[:, None] & obs).reshape(-1)
    print(f"fitting {CONFIG['n_waypoints']} waypoints on "
          f"{src_obs.sum():,} observed positions from the "
          f"'{args.graph_source}' source ...", flush=True)
    centers = fit_waypoints(latlon[src_obs])
    wp = assign(latlon, centers).reshape(n, T)
    edge_index, edge_w = build_edges(wp[src], obs[src])

    out = WINDOWS_DIR / f"impute_{args.tag}.npz"
    np.savez_compressed(
        out, missing=miss, gap_start=gap_start, waypoint=wp,
        centers=centers, edge_index=edge_index, edge_weight=edge_w,
        source_windows=src)
    meta = dict(CONFIG, windows=args.windows, tag=args.tag,
                graph_source=args.graph_source, total_steps=int(T),
                n_windows=int(n), n_edges=int(len(edge_w)))
    (WINDOWS_DIR / f"IMPUTE_CONFIG_{args.tag}.json").write_text(json.dumps(meta, indent=2))

    for name, c in [("train", 0), ("val", 1), ("test", 2)]:
        print(f"  {name}: {(split == c).sum():,} windows")
    print(f"gap {CONFIG['gap_steps']}/{T} steps "
          f"({CONFIG['gap_steps'] / T:.1%} missing), start in "
          f"[{gap_start.min()}, {gap_start.max()}]")
    print(f"graph: {CONFIG['n_waypoints']} waypoints, {len(edge_w):,} edges "
          f"(fitted on {args.graph_source})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
