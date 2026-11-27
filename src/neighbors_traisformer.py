"""Co-present traffic and waterway-intersection nodes for the GATransformer comparator.

The two prediction comparators built so far are single-vessel models: a window
is a self-contained sequence, and nothing outside it is consulted.
GATransformer is not. Its published contribution is an inter-vessel graph
attention over *surrounding traffic*, plus an engineered feature measuring the
target's distance to the intersection nodes of the waterway network. Neither
exists in `windows_tf*.npz`, so this script derives both from the same corpus
and writes a side-car keyed to an existing window file.

Two products, written to one npz:

  neighbour tensor  For each window and each of its 18 *context* steps, the K
                    nearest other vessels that were actually on the water at
                    that grid timestamp, within a fixed radius, as relative
                    features. Because every voyage is resampled onto the same
                    absolute 10-minute grid, co-presence is an exact timestamp
                    match rather than an interpolation.

  intersection nodes  The crossings of the waterway network, extracted by the
                    procedure of the source's Section 4.2: rasterize, threshold
                    to navigable water, skeletonize to centrelines, keep
                    skeleton pixels with three or more skeleton neighbours,
                    merge the ones that describe a single crossing. Stored as
                    coordinates; the Haversine distances from a vessel to them
                    are the source's "102-Fs" input augmentation and are
                    computed inside the model from the vessel's own position.

OBSERVATION WINDOW ONLY. Both products are recorded for the 18 context steps and
no further. GATransformer predicts the whole horizon in one shot from the
observation window, so it never needs a neighbour beyond the forecast origin,
and no future position of any vessel -- target or neighbour -- is available to
it even in principle.

VESSEL-DISJOINTNESS IS NOT WELL-DEFINED FOR AN INTERACTION MODEL, which is the
reason each neighbour's split membership is stored alongside its features. A
held-out test vessel can be kept out of training, but the traffic *around* it
cannot: its neighbours are overwhelmingly training vessels. `train_gat.py`
reads these codes to run three arms -- all real traffic, traffic restricted to
the window's own split, and a density-matched control -- because restricting the
neighbour set also thins it, and only the density-matched comparison isolates
neighbour identity from neighbour count.

Usage:
    python src/neighbors_traisformer.py --windows windows_tf.npz --out nbr_tf.npz
    python src/neighbors_traisformer.py --windows windows_tf_time.npz --out nbr_tf_time.npz
    python src/neighbors_traisformer.py --windows windows_tf_random.npz --out nbr_tf_random.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


from windows_traisformer import (CONFIG, MANIFEST_PATH, TOTAL_STEPS, WINDOWS_DIR,
                                 load_roi_month, resample_voyage, segment_voyages)

NBR_CONFIG = {
    "version": "1.0",
    "n_neighbors": 8,             # K: vessels attended over per step
    "radius_km": 10.0,            # interaction range in congested water
    # Waterway-intersection extraction, Section 4.2 of the source article.
    "grid_metres": 100.0,         # rasterization cell (source: 100 m)
    "min_points_per_cell": 20,    # navigable-water threshold (source: 20 points)
    "merge_metres": 150.0,        # nodes closer than this are one crossing
    # The source extracts 98 nodes over Ningbo-Zhoushan Port. The same procedure
    # on this ROI, 27 times the area, yields far more; the busiest 98 are kept so
    # that the feature vector is the source's 102-Fs and the waterway
    # augmentation carries the same weight against the four kinematic features.
    "n_intersections_keep": 98,
}

# Local flat projection for nearest-neighbour search. The ROI spans 2.5 deg of
# latitude, so a fixed scale is accurate to well under the radius it is used to
# threshold.
KM_PER_DEG_LAT = 111.195
LAT_MID = 0.5 * (CONFIG["roi"]["lat_min"] + CONFIG["roi"]["lat_max"])
KM_PER_DEG_LON = KM_PER_DEG_LAT * np.cos(np.radians(LAT_MID))

N_NBR_FEAT = 5  # d_east_km, d_north_km, sog_kn, cos_cog, sin_cog


def resample_all_voyages():
    """Every ROI voyage on the common 10-minute grid.

    Returns (t_sec, mmsi, lat, lon, sog, cog) as flat arrays over all grid
    points of all voyages. Unlike `windows_traisformer.build`, vessels absent
    from the canonical MMSI manifest are *kept*: they are real traffic and a
    deployed system would see them. They are simply marked with split code -1.
    """
    df = load_roi_month()
    df["voy"] = segment_voyages(df)
    ts = df["timestamp"].astype("int64").to_numpy() / 1e9
    mmsi = df["mmsi"].to_numpy()
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    sog, cog = df["sog"].to_numpy(), df["cog"].to_numpy()
    voy = df["voy"].to_numpy()
    del df

    bounds = np.flatnonzero(np.diff(voy)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(voy)]])

    out_t, out_m, out_seq = [], [], []
    for s, e in zip(starts, ends):
        if e - s < CONFIG["min_raw_reports"]:
            continue
        grid, seq = resample_voyage(ts[s:e], lat[s:e], lon[s:e], sog[s:e], cog[s:e])
        if seq is None:
            continue
        out_t.append(grid)
        out_m.append(np.full(len(grid), mmsi[s], dtype=np.int64))
        out_seq.append(seq)
    t_all = np.concatenate(out_t)
    m_all = np.concatenate(out_m)
    seq_all = np.concatenate(out_seq)
    return t_all, m_all, seq_all


def split_code_map():
    """MMSI -> split code (0 train, 1 val, 2 test); absent vessels get -1."""
    sp = json.loads(MANIFEST_PATH.read_text())
    m = {int(x): 0 for x in sp["train"]}
    m.update({int(x): 1 for x in sp["val"]})
    m.update({int(x): 2 for x in sp["test"]})
    return m


def build_neighbors(win_seq, win_mmsi, win_anchor, t_all, m_all, seq_all, code_all):
    """[N, n_ctx, K, 5] relative neighbour features, [N, n_ctx, K] split codes.

    A neighbour slot is empty when fewer than K vessels were within the radius;
    empty slots are all-zero in the feature tensor and -2 in the code tensor, so
    the model can mask them.
    """
    n_ctx = CONFIG["context_steps"]
    step = CONFIG["resample_seconds"]
    K, R = NBR_CONFIG["n_neighbors"], NBR_CONFIG["radius_km"]
    N = len(win_seq)

    feat = np.zeros((N, n_ctx, K, N_NBR_FEAT), dtype=np.float32)
    code = np.full((N, n_ctx, K), -2, dtype=np.int8)

    # Group the corpus by timestamp: co-presence is an exact grid match.
    order = np.argsort(t_all, kind="mergesort")
    t_s, m_s, seq_s, code_s = t_all[order], m_all[order], seq_all[order], code_all[order]
    uniq_t, t_start = np.unique(t_s, return_index=True)
    t_end = np.append(t_start[1:], len(t_s))
    t_lookup = {int(t): (int(a), int(b)) for t, a, b in zip(uniq_t, t_start, t_end)}

    # Query timestamps for every (window, context step) pair, grouped so that
    # each timestamp's KD-tree is built once.
    j_off = (np.arange(n_ctx) - (n_ctx - 1)) * step               # [n_ctx]
    q_time = (win_anchor[:, None] + j_off[None, :]).astype(np.int64)   # [N, n_ctx]
    flat_t = q_time.reshape(-1)
    flat_i = np.repeat(np.arange(N), n_ctx)
    flat_j = np.tile(np.arange(n_ctx), N)

    srt = np.argsort(flat_t, kind="mergesort")
    flat_t, flat_i, flat_j = flat_t[srt], flat_i[srt], flat_j[srt]
    gb = np.flatnonzero(np.diff(flat_t)) + 1
    g_start = np.concatenate([[0], gb])
    g_end = np.concatenate([gb, [len(flat_t)]])

    n_groups = len(g_start)
    for gi, (a, b) in enumerate(zip(g_start, g_end)):
        t = int(flat_t[a])
        if t not in t_lookup:
            continue
        lo, hi = t_lookup[t]
        pool = seq_s[lo:hi]
        pool_m, pool_c = m_s[lo:hi], code_s[lo:hi]
        px = pool[:, 1] * KM_PER_DEG_LON
        py = pool[:, 0] * KM_PER_DEG_LAT
        tree = cKDTree(np.stack([px, py], axis=1))

        wi, wj = flat_i[a:b], flat_j[a:b]
        tgt = win_seq[wi, wj]                                     # [n_q, 4]
        qx = tgt[:, 1] * KM_PER_DEG_LON
        qy = tgt[:, 0] * KM_PER_DEG_LAT
        # K+1 because the target vessel is itself in the pool.
        kq = min(K + 1, len(pool))
        dist, idx = tree.query(np.stack([qx, qy], axis=1), k=kq,
                               distance_upper_bound=R, workers=-1)
        if kq == 1:
            dist, idx = dist[:, None], idx[:, None]

        valid = np.isfinite(dist) & (idx < len(pool))
        # Drop the self match by MMSI rather than by distance: two vessels can
        # sit at the same resampled position.
        safe_idx = np.where(valid, idx, 0)
        not_self = pool_m[safe_idx] != win_mmsi[wi][:, None]
        valid &= not_self

        # Keep the K nearest surviving matches, preserving distance order.
        rank = np.cumsum(valid, axis=1) - 1
        take = valid & (rank < K)
        qi, ci = np.nonzero(take)
        slot = rank[qi, ci]
        nb = pool[safe_idx[qi, ci]]                               # [n_hit, 4]
        tq = tgt[qi]

        cog_rad = np.radians(nb[:, 3])
        f = np.stack([
            (nb[:, 1] - tq[:, 1]) * KM_PER_DEG_LON,
            (nb[:, 0] - tq[:, 0]) * KM_PER_DEG_LAT,
            nb[:, 2],
            np.cos(cog_rad),
            np.sin(cog_rad),
        ], axis=1).astype(np.float32)

        feat[wi[qi], wj[qi], slot] = f
        code[wi[qi], wj[qi], slot] = pool_c[safe_idx[qi, ci]]

        if gi % 500 == 0:
            print(f"  timestamp group {gi:,}/{n_groups:,}", flush=True)

    return feat, code


def rasterize_tracks(latlon, seq_break, ny, nx, dy, dx, roi, chunk=2_000_000):
    """Count grid, accumulating along track *segments* rather than at points.

    The source rasterizes "discrete vessel position coordinates into connected
    digital image coordinates, thereby achieving spatial connectivity of the
    waterways", which is automatic at its one-minute sampling: consecutive
    reports land in neighbouring cells. On this paper's ten-minute grid they do
    not --- a vessel at 10 knots moves about 3 km between reports, thirty cells
    at 100 m --- so rasterizing bare positions would deposit isolated dots and
    skeletonize into noise rather than into a waterway network. Each segment is
    therefore sampled along its length at half a cell, which reproduces the
    connectivity the source gets for free.

    `seq_break[i]` marks positions that begin a new window; the segment joining
    them to the previous position is not a real transit.
    """
    flat = np.zeros(ny * nx, dtype=np.int64)
    a, b = latlon[:-1], latlon[1:]
    valid = ~seq_break[1:]
    a, b = a[valid], b[valid]

    seg_km = np.sqrt((((b[:, 0] - a[:, 0]) * KM_PER_DEG_LAT) ** 2)
                     + (((b[:, 1] - a[:, 1]) * KM_PER_DEG_LON) ** 2))
    n_samp = np.clip(np.ceil(seg_km / (0.5 * NBR_CONFIG["grid_metres"] / 1000.0)),
                     1, 400).astype(np.int32)

    for lo in range(0, len(a), chunk):
        hi = min(lo + chunk, len(a))
        ns = n_samp[lo:hi]
        total = int(ns.sum())
        # One flat parameter array over all samples of all segments in the chunk.
        seg_id = np.repeat(np.arange(hi - lo), ns)
        within = np.arange(total) - np.repeat(np.cumsum(ns) - ns, ns)
        t = within / np.maximum(ns[seg_id] - 1, 1)
        p_lat = a[lo:hi, 0][seg_id] + t * (b[lo:hi, 0] - a[lo:hi, 0])[seg_id]
        p_lon = a[lo:hi, 1][seg_id] + t * (b[lo:hi, 1] - a[lo:hi, 1])[seg_id]
        iy = np.clip(((p_lat - roi["lat_min"]) / dy).astype(np.int64), 0, ny - 1)
        ix = np.clip(((p_lon - roi["lon_min"]) / dx).astype(np.int64), 0, nx - 1)
        # bincount over flattened cell ids; np.add.at on a 2-D index is orders of
        # magnitude slower at this sample count.
        flat += np.bincount(iy * nx + ix, minlength=ny * nx)
        del seg_id, within, t, p_lat, p_lon, iy, ix
    return flat.reshape(ny, nx)


def extract_intersections(latlon, seq_break):
    """Waterway-network intersection nodes, following Section 4.2 of the source.

    Four steps, as the source describes them:

      rasterize   the region is divided into square cells of `grid_metres`; a
                  cell carrying at least `min_points_per_cell` of traffic is
                  navigable water, everything else is not (see
                  `rasterize_tracks` for the one adaptation this step needs);
      skeletonize the navigable mask is thinned to a one-pixel-wide centreline
                  skeleton, which is the waterway network;
      branch      a skeleton pixel with three or more skeleton pixels in its
                  8-neighbourhood is where centrelines meet, i.e. a route
                  intersection;
      merge       branch pixels closer together than `merge_metres` describe the
                  same physical crossing and are collapsed to one node.

    The source rasterizes at 100 m with a threshold of 20 points per cell and
    merges within 150 m, yielding 98 nodes over Ningbo-Zhoushan Port. Those
    numbers are kept; the node count that falls out of our own, much larger and
    more sparsely sampled region is whatever it is, and is reported rather than
    tuned to match.

    Returns [J, 2] node coordinates as lat/lon.
    """
    from skimage.morphology import skeletonize

    cfg = NBR_CONFIG
    roi = CONFIG["roi"]
    dy = cfg["grid_metres"] / 1000.0 / KM_PER_DEG_LAT
    dx = cfg["grid_metres"] / 1000.0 / KM_PER_DEG_LON
    ny = int(np.ceil((roi["lat_max"] - roi["lat_min"]) / dy))
    nx = int(np.ceil((roi["lon_max"] - roi["lon_min"]) / dx))

    counts = rasterize_tracks(latlon, seq_break, ny, nx, dy, dx, roi)
    navigable = counts >= cfg["min_points_per_cell"]

    skel = skeletonize(navigable)
    # Degree of each skeleton pixel: skeleton neighbours in the 8-neighbourhood.
    s = skel.astype(np.uint8)
    deg = np.zeros_like(s, dtype=np.uint8)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if oy == 0 and ox == 0:
                continue
            deg[max(0, oy):ny + min(0, oy), max(0, ox):nx + min(0, ox)] += \
                s[max(0, -oy):ny + min(0, -oy), max(0, -ox):nx + min(0, -ox)]
    branch = s.astype(bool) & (deg >= 3)

    if not branch.any():
        return np.zeros((0, 2), np.float32), int(navigable.sum()), int(skel.sum()), 0

    # Merge: branch pixels within the merge radius describe one physical
    # crossing. Dilating by that radius and taking one node per connected
    # component does this in one pass, where the source's pairwise-distance rule
    # would be quadratic in the number of branch pixels.
    from scipy import ndimage
    r = max(1, int(round(cfg["merge_metres"] / cfg["grid_metres"])))
    ker = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
    lab, n_lab = ndimage.label(ndimage.binary_dilation(branch, ker))
    idx = range(1, n_lab + 1)
    cy, cx = zip(*ndimage.center_of_mass(branch, lab, idx))
    # Traffic through each crossing, used only to rank them.
    traffic = np.asarray(ndimage.sum_labels(counts * branch, lab, idx))
    lat = roi["lat_min"] + (np.asarray(cy) + 0.5) * dy
    lon = roi["lon_min"] + (np.asarray(cx) + 0.5) * dx
    nodes = np.stack([lat, lon], axis=1).astype(np.float32)

    keep = cfg["n_intersections_keep"]
    n_found = len(nodes)
    if keep and n_found > keep:
        nodes = nodes[np.argsort(-traffic)[:keep]]
    return nodes, int(navigable.sum()), int(skel.sum()), n_found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="windows_tf.npz")
    ap.add_argument("--out", default="nbr_tf.npz")
    # The source leaves the neighbourhood definition open, so ours (K=8 within
    # 10 km) is a choice rather than a reproduction. These let that choice be
    # swept, so the inert-spatial-encoder result of Section 5.2 can be shown not
    # to be an artifact of one particular neighbourhood.
    ap.add_argument("--radius-km", type=float, default=None,
                    help="Override NBR_CONFIG['radius_km']")
    ap.add_argument("--n-neighbors", type=int, default=None,
                    help="Override NBR_CONFIG['n_neighbors']")
    args = ap.parse_args()

    if args.radius_km is not None:
        NBR_CONFIG["radius_km"] = args.radius_km
    if args.n_neighbors is not None:
        NBR_CONFIG["n_neighbors"] = args.n_neighbors

    d = np.load(WINDOWS_DIR / args.windows)
    win_seq, win_mmsi = d["seq"], d["mmsi"]
    win_anchor, win_split = d["anchor_t"], d["split"]
    print(f"{len(win_seq):,} windows from {args.windows}", flush=True)

    print("Resampling every ROI voyage onto the grid ...", flush=True)
    t_all, m_all, seq_all = resample_all_voyages()
    print(f"{len(t_all):,} grid points, {len(np.unique(m_all)):,} vessels", flush=True)

    smap = split_code_map()
    code_all = np.array([smap.get(int(m), -1) for m in m_all], dtype=np.int8)

    print("Building neighbour tensor ...", flush=True)
    feat, code = build_neighbors(win_seq, win_mmsi, win_anchor,
                                 t_all, m_all, seq_all, code_all)

    # Intersection nodes are extracted from TRAINING windows only, for the same
    # reason MGFormer's waypoint graph is: a structure fitted on the whole
    # corpus has seen the routes of the held-out vessels.
    print("Extracting waterway intersection nodes on the training split ...", flush=True)
    tr = win_split == 0
    tr_ll = win_seq[tr][:, :, :2].reshape(-1, 2).astype(np.float64)
    brk = np.zeros(len(tr_ll), dtype=bool)
    brk[::TOTAL_STEPS] = True          # window boundaries are not transits
    inter, n_navigable, n_skeleton, n_found = extract_intersections(tr_ll, brk)

    n_slots = int((code >= -1).sum())
    n_train_nbr = int((code == 0).sum())
    out = {
        "nbr_feat": feat, "nbr_split": code, "intersections": inter,
        "config": np.frombuffer(json.dumps(NBR_CONFIG).encode(), dtype=np.uint8),
    }
    np.savez_compressed(WINDOWS_DIR / args.out, **out)
    (WINDOWS_DIR / f"NBR_CONFIG_{Path(args.out).stem}.json").write_text(
        json.dumps({**NBR_CONFIG, "windows": args.windows,
                    "n_intersections": len(inter),
                    "n_intersections_found": n_found,
                    "n_navigable_cells": n_navigable,
                    "n_skeleton_cells": n_skeleton}, indent=2))

    occ = (code >= -1).mean(axis=2).mean()
    print(f"\nneighbour slots filled: {n_slots:,} "
          f"({occ:.1%} of {feat.shape[0]:,}x{feat.shape[1]}x{feat.shape[2]})")
    print(f"  of which train-split vessels: {n_train_nbr:,} "
          f"({n_train_nbr / max(1, n_slots):.1%})")
    for name, c in [("train", 0), ("val", 1), ("test", 2)]:
        m = win_split == c
        if not m.any():
            continue
        sub_c = code[m]
        filled = sub_c >= -1
        frac_tr = (sub_c == 0).sum() / max(1, filled.sum())
        print(f"  {name} windows: {filled.mean():.1%} slots filled, "
              f"{frac_tr:.1%} of neighbours are train vessels")
    print(f"waterway network: {n_navigable:,} navigable cells at "
          f"{NBR_CONFIG['grid_metres']:.0f} m, {n_skeleton:,} skeleton cells, "
          f"{n_found} crossings after merging within "
          f"{NBR_CONFIG['merge_metres']:.0f} m, keeping the busiest {len(inter)}")
    print(f"Wrote -> {WINDOWS_DIR / args.out}")


if __name__ == "__main__":
    main()
