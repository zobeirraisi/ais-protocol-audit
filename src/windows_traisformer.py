"""Build prediction windows under TrAISformer's own protocol, on our splits.

The comparator experiment (manuscript Section "Absolute accuracy and published
systems") needs the field-standard published prediction system evaluated on the
leak-free protocol this paper releases. TrAISformer
(Nguyen and Fablet) cannot consume the irregular windows of `windows.py`: its
four-hot representation and autoregressive rollout both assume a *regular*
sampling grid, and its region of interest is fixed because the lat/lon bins are
defined relative to it. So we rebuild the corpus the way TrAISformer defines it
and run every comparator on that, rather than bending their method to our
windows:

  - region of interest 55.5--58.0 N, 10.3--13.0 E (their ROI, a subregion of
    the Danish feed this paper already uses);
  - voyages re-segmented across day boundaries, split at gaps > 30 min (the
    same segmentation rule as `preprocess_dma.py`, so both pipelines see the
    same notion of a track);
  - linear resampling onto a regular 10-minute grid (their sampling interval),
    with course interpolated through its sine/cosine to avoid the 0/360 wrap;
  - 18 context steps (3 h) and 18 target steps (3 h), so 1 h, 2 h and 3 h
    horizons are read off one common sample set.

Three split regimes are produced from the identical window set, differing only
in how windows are assigned:

  vessel   (default) reuses `experiments/splits/mmsi_split.json`, so these
           windows are vessel-disjoint against exactly the same partition as
           every other experiment in the paper;
  time     a chronological cut with no vessel constraint -- TrAISformer's own
           convention, which trains on early dates and tests on later ones so
           the same vessels appear on both sides;
  random   windows shuffled and dealt out, the most permissive convention.

Training on all three and testing on each gives the prediction-side leakage
gap directly.

Usage:
    python src/windows_traisformer.py
    python src/windows_traisformer.py --split time   --out windows_tf_time.npz
    python src/windows_traisformer.py --split random --out windows_tf_random.npz
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# Corpus switch. Default "dma" reproduces every Danish artifact exactly. Set
# AIS_CORPUS=noaa (environment, so it also reaches neighbors_traisformer.py and
# anything else importing this module) to build the second corpus: US Gulf coast
# (Houston/Galveston), processed by preprocess_noaa.py, with its own manifest and
# output directory so nothing Danish is read or overwritten.
CORPUS = os.environ.get("AIS_CORPUS", "dma")
_CORPORA = {
    "dma": {
        "processed": REPO_ROOT / "data" / "processed" / "dma",
        "glob": "aisdk-*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows",
        "manifest": "mmsi_split.json",
        "results": REPO_ROOT / "experiments" / "results",
        "roi": {"lat_min": 55.5, "lat_max": 58.0, "lon_min": 10.3, "lon_max": 13.0},
    },
    "noaa": {
        "processed": REPO_ROOT / "data" / "processed" / "noaa",
        "glob": "*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows_noaa",
        "manifest": "noaa_mmsi_split.json",
        "results": REPO_ROOT / "experiments" / "results_noaa",
        "roi": {"lat_min": 28.0, "lat_max": 30.5, "lon_min": -96.0, "lon_max": -93.3},
    },
}
if CORPUS not in _CORPORA:
    raise SystemExit(f"AIS_CORPUS must be one of {sorted(_CORPORA)}, got {CORPUS!r}")
_C = _CORPORA[CORPUS]
PROCESSED_DIR = _C["processed"]
WINDOWS_DIR = _C["windows"]
RESULTS_DIR = _C["results"]
SPLITS_DIR = REPO_ROOT / "experiments" / "splits"
MANIFEST_PATH = SPLITS_DIR / _C["manifest"]

CONFIG = {
    "version": "1.0",
    "roi": _C["roi"],
    "resample_seconds": 600,          # TrAISformer's 10-minute grid
    "context_steps": 18,              # 3 h of context
    "target_steps": 18,               # 3 h of prediction (1 h / 2 h / 3 h read off)
    "segment_gap_minutes": 30,        # voyage break; matches preprocess_dma.CONFIG
    "min_raw_reports": 20,            # TrAISformer's minimum observations per voyage
    "stride_steps": 6,                # 1 h between windows in the pool
    "eval_keep_every": 3,             # val/test keep every 3rd window: contexts never overlap
    "sog_max_knots": 30.0,            # TrAISformer's SOG range (also clips DMA sentinels)
    "lat_bin_deg": 0.01,
    "lon_bin_deg": 0.01,
    "sog_bin_knots": 1.0,
    "cog_bin_deg": 5.0,
    "split_seed": 42,
}
CONFIG["n_lat_bins"] = int(round((CONFIG["roi"]["lat_max"] - CONFIG["roi"]["lat_min"]) / CONFIG["lat_bin_deg"]))
CONFIG["n_lon_bins"] = int(round((CONFIG["roi"]["lon_max"] - CONFIG["roi"]["lon_min"]) / CONFIG["lon_bin_deg"]))
CONFIG["n_sog_bins"] = int(round(CONFIG["sog_max_knots"] / CONFIG["sog_bin_knots"]))
CONFIG["n_cog_bins"] = int(round(360.0 / CONFIG["cog_bin_deg"]))

TOTAL_STEPS = CONFIG["context_steps"] + CONFIG["target_steps"]


def load_roi_month():
    """Concatenate every processed day, keeping only reports inside the ROI."""
    roi = CONFIG["roi"]
    frames = []
    for p in sorted(PROCESSED_DIR.glob(_C["glob"])):
        df = pd.read_parquet(p, columns=["mmsi", "timestamp", "lat", "lon", "sog", "cog"])
        df = df[df["lat"].between(roi["lat_min"], roi["lat_max"])
                & df["lon"].between(roi["lon_min"], roi["lon_max"])]
        # DMA encodes "not available" as SOG 102.3 and COG 360; drop those reports
        # rather than resampling through them.
        df = df[df["sog"].notna() & df["cog"].notna()]
        df = df[(df["sog"] >= 0) & (df["sog"] <= 102.0) & (df["cog"] >= 0) & (df["cog"] < 360.0)]
        frames.append(df.astype({"lat": "float64", "lon": "float64",
                                 "sog": "float32", "cog": "float32"}))
        del df
        print(f"  {p.name}: {len(frames[-1]):,} ROI reports", flush=True)
    out = pd.concat(frames, ignore_index=True)
    del frames
    return out.sort_values(["mmsi", "timestamp"], kind="mergesort").reset_index(drop=True)


def segment_voyages(df):
    """Voyage id per MMSI, broken at gaps longer than the segmentation threshold.

    Runs over the concatenated month, so a vessel's track is no longer cut at
    midnight the way the per-day parquet leaves it.
    """
    gap = df.groupby("mmsi")["timestamp"].diff()
    new = gap.isna() | (gap > pd.Timedelta(minutes=CONFIG["segment_gap_minutes"]))
    return new.cumsum().to_numpy()


def resample_voyage(ts, lat, lon, sog, cog):
    """Linear resample onto the regular grid; returns grid_t, [n,4] array or None.

    Course is interpolated through its sine and cosine so that a track crossing
    north does not sweep the long way round through 180 degrees.
    """
    step = CONFIG["resample_seconds"]
    t_start = int(np.ceil(ts[0] / step) * step)
    t_end = int(np.floor(ts[-1] / step) * step)
    if t_end - t_start < (TOTAL_STEPS - 1) * step:
        return None, None
    grid = np.arange(t_start, t_end + 1, step, dtype=np.float64)
    cog_rad = np.radians(cog)
    lat_g = np.interp(grid, ts, lat)
    lon_g = np.interp(grid, ts, lon)
    sog_g = np.interp(grid, ts, sog)
    cs = np.interp(grid, ts, np.cos(cog_rad))
    sn = np.interp(grid, ts, np.sin(cog_rad))
    cog_g = np.degrees(np.arctan2(sn, cs)) % 360.0
    seq = np.stack([lat_g, lon_g,
                    np.clip(sog_g, 0.0, CONFIG["sog_max_knots"]),
                    cog_g], axis=1)
    return grid, seq.astype(np.float32)


def make_vessel_manifest(mmsi_all):
    """Create the vessel-disjoint manifest for a corpus that has none yet.

    Only ever runs for a non-Danish corpus: the Danish manifest is canonical and
    shared by every experiment, so it must exist and is never regenerated here.
    Same recipe as windows.py (seeded shuffle of unique MMSIs, 70/15/15).
    """
    if CORPUS == "dma":
        raise SystemExit(f"{MANIFEST_PATH} is missing; the Danish manifest is canonical and "
                         "is not regenerated by this script.")
    uniq = np.unique(mmsi_all)
    np.random.default_rng(CONFIG["split_seed"]).shuffle(uniq)
    n_tr, n_va = int(len(uniq) * 0.70), int(len(uniq) * 0.15)
    parts = {"train": uniq[:n_tr], "val": uniq[n_tr:n_tr + n_va], "test": uniq[n_tr + n_va:]}
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(
        {"seed": CONFIG["split_seed"], "corpus": CORPUS, "counts": {k: len(v) for k, v in parts.items()},
         **{k: v.tolist() for k, v in parts.items()}}, indent=2))
    print(f"Wrote new vessel manifest {MANIFEST_PATH.name}: "
          f"{ {k: len(v) for k, v in parts.items()} }", flush=True)


def build():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="windows_tf.npz")
    ap.add_argument("--split", choices=["vessel", "time", "random", "region"], default="vessel",
                    help="vessel: MMSI-disjoint (this paper's protocol); "
                         "time: chronological cut, vessels shared (TrAISformer's own "
                         "convention); random: shuffled windows (most permissive); "
                         "region: geographic cut at the median anchor longitude, larger "
                         "side train/val, smaller side test, straddling windows dropped")
    ap.add_argument("--dense", action="store_true",
                    help="also write windows_tf_dense.npz: EVERY window of every vessel "
                         "(no eval thinning), with voyage ids and the vessel-manifest "
                         "split code, for the causal vessel-leakage experiment")
    args = ap.parse_args()

    print("Loading ROI reports ...", flush=True)
    df = load_roi_month()
    print(f"{len(df):,} ROI reports, {df['mmsi'].nunique():,} vessels", flush=True)

    df["voy"] = segment_voyages(df)
    ts_all = df["timestamp"].astype("int64").to_numpy() / 1e9
    mmsi_all = df["mmsi"].to_numpy()
    lat_all = df["lat"].to_numpy()
    lon_all = df["lon"].to_numpy()
    sog_all = df["sog"].to_numpy()
    cog_all = df["cog"].to_numpy()
    voy_all = df["voy"].to_numpy()
    del df

    # Vessel -> split code from the canonical manifest, so these windows are
    # disjoint against the same partition as every other experiment.
    if not MANIFEST_PATH.exists():
        make_vessel_manifest(mmsi_all)
    split_mmsi = json.loads(MANIFEST_PATH.read_text())
    to_split = {int(m): 0 for m in split_mmsi["train"]}
    to_split.update({int(m): 1 for m in split_mmsi["val"]})
    to_split.update({int(m): 2 for m in split_mmsi["test"]})

    bounds = np.flatnonzero(np.diff(voy_all)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(voy_all)]])

    # The window pool is built once, independently of the split regime, so that
    # the three regimes differ only in how identical windows are assigned.
    seqs, meta_mmsi, meta_t0, meta_wpos, meta_voy = [], [], [], [], []
    n_voy_used = n_dropped_mmsi = 0
    for s, e in zip(starts, ends):
        if e - s < CONFIG["min_raw_reports"]:
            continue
        mmsi = int(mmsi_all[s])
        if mmsi not in to_split:
            # Vessel absent from the canonical manifest (fell outside its
            # subsample). Dropping it keeps the vessel partition identical
            # rather than silently introducing vessels with no assignment.
            n_dropped_mmsi += 1
            continue
        grid, seq = resample_voyage(ts_all[s:e], lat_all[s:e], lon_all[s:e],
                                    sog_all[s:e], cog_all[s:e])
        if seq is None:
            continue
        n_voy_used += 1
        for w, k in enumerate(range(0, len(seq) - TOTAL_STEPS + 1, CONFIG["stride_steps"])):
            seqs.append(seq[k:k + TOTAL_STEPS])
            meta_mmsi.append(mmsi)
            meta_t0.append(grid[k + CONFIG["context_steps"] - 1])  # anchor time
            meta_wpos.append(w)
            meta_voy.append(n_voy_used)

    if not seqs:
        raise SystemExit("No windows built — check ROI, voyage length, or grid step.")

    seq_arr = np.stack(seqs)
    mmsi_arr = np.array(meta_mmsi, dtype=np.int64)
    t0_arr = np.array(meta_t0, dtype=np.float64)
    wpos_arr = np.array(meta_wpos, dtype=np.int32)
    n = len(seq_arr)

    if args.split == "vessel":
        code = np.array([to_split[int(m)] for m in mmsi_arr], dtype=np.int8)
    elif args.split == "time":
        # TrAISformer's convention: a chronological cut by anchor date, with no
        # vessel constraint, so the same vessels appear in train and test.
        q = np.quantile(t0_arr, [0.70, 0.85])
        code = np.where(t0_arr < q[0], 0, np.where(t0_arr < q[1], 1, 2)).astype(np.int8)
    elif args.split == "region":
        # Geographic split (the C4 definition): cut at the median anchor longitude;
        # the side with more windows is train (85%) / val (15%), the other side is
        # test. Stricter than C4 in one respect: a window with any of its 36 steps
        # on the far side of the cut is dropped, so no track crosses the boundary
        # inside a window and no window can straddle train and test waters.
        lon = seq_arr[:, :, 1]
        cut = np.median(seq_arr[:, CONFIG["context_steps"] - 1, 1])
        west = (lon < cut).all(axis=1)
        east = (lon >= cut).all(axis=1)
        big_west = west.sum() >= east.sum()
        big, small = (west, east) if big_west else (east, west)
        drop = ~(west | east)
        rng = np.random.default_rng(CONFIG["split_seed"])
        code = np.full(n, 2, dtype=np.int8)
        big_i = np.flatnonzero(big)
        code[big_i] = 0
        code[rng.permutation(big_i)[: int(0.15 * len(big_i))]] = 1
        code[small] = 2
        print(f"Region cut at longitude {cut:.4f}: {'west' if big_west else 'east'} side is "
              f"train/val ({big.sum():,} windows), other side test ({small.sum():,}); "
              f"{drop.sum():,} straddling windows dropped", flush=True)
    else:
        rng = np.random.default_rng(CONFIG["split_seed"])
        perm = rng.permutation(n)
        code = np.empty(n, dtype=np.int8)
        n_tr, n_va = int(0.70 * n), int(0.15 * n)
        code[perm[:n_tr]] = 0
        code[perm[n_tr:n_tr + n_va]] = 1
        code[perm[n_tr + n_va:]] = 2

    # Training windows overlap (1 h apart); val and test keep every third window
    # so that no two evaluated contexts share a report.
    keep = (code == 0) | (wpos_arr % CONFIG["eval_keep_every"] == 0)
    if args.split == "region":
        keep &= ~drop
    arrays = {"seq": seq_arr[keep], "mmsi": mmsi_arr[keep],
              "anchor_t": t0_arr[keep], "split": code[keep],
              "wpos": wpos_arr[keep]}

    WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    if args.dense:
        vcode = np.array([to_split[int(m)] for m in mmsi_arr], dtype=np.int8)
        np.savez_compressed(WINDOWS_DIR / "windows_tf_dense.npz", seq=seq_arr, mmsi=mmsi_arr,
                            anchor_t=t0_arr, wpos=wpos_arr,
                            voy=np.array(meta_voy, dtype=np.int32), vessel_split=vcode)
        print(f"Wrote dense pool: {n:,} windows -> windows_tf_dense.npz")
    np.savez_compressed(WINDOWS_DIR / args.out, **arrays)
    (WINDOWS_DIR / "TF_CONFIG.json").write_text(json.dumps(CONFIG, indent=2))

    print(f"\nSplit regime: {args.split}")
    print(f"Voyages used: {n_voy_used:,} (dropped {n_dropped_mmsi:,} voyages "
          f"from vessels absent from the canonical split); {n:,} windows in pool")
    tr_v = set(np.unique(arrays["mmsi"][arrays["split"] == 0]).tolist())
    for name, c in [("train", 0), ("val", 1), ("test", 2)]:
        m = arrays["split"] == c
        v = set(np.unique(arrays["mmsi"][m]).tolist())
        shared = "" if c == 0 else f", {len(v & tr_v):,}/{len(v):,} of them also in train"
        print(f"  {name}: {m.sum():,} windows, {len(v):,} vessels{shared}")
    print(f"Wrote {len(arrays['seq']):,} windows -> {WINDOWS_DIR / args.out}")


if __name__ == "__main__":
    build()
