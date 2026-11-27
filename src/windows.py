"""Build 1h-ahead prediction samples from processed DMA/NOAA track parquet.

Validation-sprint windowing (PLAN.md Weeks 1-2). For each vessel track we take
anchor points, gather the recent context reports *without resampling* (irregular
sampling is the thesis, C1), and look for the report ~1 h in the future to serve
as ground truth. Features and targets are local ENU offsets (km) relative to the
anchor position, so the model is translation-invariant across the globe.

Also precomputes two constant-velocity baselines (from reported SOG/COG and from
the last finite-difference velocity) and a leak-free MMSI-disjoint split (C4).

Usage:
    python src/windows.py [--days N] [--max-samples N]
    AIS_CORPUS=noaa python src/windows.py [--days N] [--max-samples N]

Writes (paths depend on AIS_CORPUS, same convention as windows_traisformer.py):
    data/processed/<windows_dir>/samples.npz   (all arrays below)
    data/processed/<windows_dir>/CONFIG.json   (versioned window config)
    experiments/splits/mmsi_split.json         (dma only: train/val/test MMSI
                                                 lists, seed-fixed)

On AIS_CORPUS=noaa this ALWAYS reuses experiments/splits/noaa_mmsi_split.json
(built once from the full NOAA month, see preprocess_noaa.py / [[c2-second-
corpus-noaa]]) rather than drawing a fresh split -- every other NOAA artifact
(windows_tf.npz, samples_clf.npz, results_noaa/*) is keyed to that manifest,
so this must never overwrite it.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

CORPUS = os.environ.get("AIS_CORPUS", "dma")
_CORPORA = {
    "dma": {
        "processed": REPO_ROOT / "data" / "processed" / "dma",
        "glob": "aisdk-*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows",
        "manifest": "mmsi_split.json",
    },
    "noaa": {
        "processed": REPO_ROOT / "data" / "processed" / "noaa",
        "glob": "*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows_noaa",
        "manifest": "noaa_mmsi_split.json",
    },
}
if CORPUS not in _CORPORA:
    raise SystemExit(f"AIS_CORPUS must be one of {sorted(_CORPORA)}, got {CORPUS!r}")
_C = _CORPORA[CORPUS]
PROCESSED_DIR = _C["processed"]
WINDOWS_DIR = _C["windows"]
SPLITS_DIR = REPO_ROOT / "experiments" / "splits"
MANIFEST_FILE = SPLITS_DIR / _C["manifest"]

EARTH_RADIUS_M = 6_371_000.0  # matches preprocess_dma.haversine_m
KNOTS_TO_MS = 0.514444

# Window config: bump version whenever any rule below changes.
CONFIG = {
    "version": "1.0",
    "horizon_seconds": 3600,          # predict position 1 h ahead
    "horizon_tol_seconds": 300,       # accept a target report within +-5 min of the horizon
    "context_seconds": 1200,          # look back 20 min for context reports
    "max_tokens": 48,                 # cap context length (keep most recent)
    "min_tokens": 6,                  # require at least this many real reports
    "anchor_stride_seconds": 600,     # space anchors >=10 min apart within a track (decorrelate)
    "feature_names": ["east_km", "north_km", "dt_min", "sog_norm", "cog_cos", "cog_sin"],
    "sog_norm_knots": 20.0,           # sog feature scale
    "split_seed": 42,
    "split_fracs": [0.70, 0.15, 0.15],  # train / val / test, by MMSI
}
N_FEAT = len(CONFIG["feature_names"])


def enu_km(lat, lon, lat0, lon0):
    """Equirectangular local ENU offset in km relative to (lat0, lon0)."""
    east_m = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_RADIUS_M
    north_m = np.radians(lat - lat0) * EARTH_RADIUS_M
    return east_m / 1000.0, north_m / 1000.0


def build_track_samples(ts, lat, lon, sog, cog, cfg):
    """Yield samples for one track. ts is float seconds, sorted ascending."""
    n = len(ts)
    horizon = cfg["horizon_seconds"]
    tol = cfg["horizon_tol_seconds"]
    ctx = cfg["context_seconds"]
    max_tok, min_tok = cfg["max_tokens"], cfg["min_tokens"]
    stride = cfg["anchor_stride_seconds"]

    last_anchor_t = -np.inf
    for i in range(n):
        anchor_t = ts[i]
        if anchor_t - last_anchor_t < stride:
            continue

        # target: report nearest to anchor_t + horizon, within tolerance
        j = np.searchsorted(ts, anchor_t + horizon)
        cand = [k for k in (j - 1, j) if 0 <= k < n and k > i]
        if not cand:
            continue
        tgt = min(cand, key=lambda k: abs(ts[k] - (anchor_t + horizon)))
        if abs(ts[tgt] - (anchor_t + horizon)) > tol:
            continue

        # context: reports in [anchor_t - ctx, anchor_t], most recent max_tok
        lo = np.searchsorted(ts, anchor_t - ctx)
        idx = np.arange(lo, i + 1)
        if len(idx) < min_tok:
            continue
        idx = idx[-max_tok:]
        last_anchor_t = anchor_t

        lat0, lon0 = lat[i], lon[i]
        e, nth = enu_km(lat[idx], lon[idx], lat0, lon0)
        dt_min = (ts[idx] - anchor_t) / 60.0
        cog_rad = np.radians(cog[idx])
        feat = np.stack([
            e, nth, dt_min,
            sog[idx] / cfg["sog_norm_knots"],
            np.cos(cog_rad), np.sin(cog_rad),
        ], axis=1).astype(np.float32)                    # [t, N_FEAT]
        tok_dt = (ts[idx] - anchor_t).astype(np.float32)  # seconds, <=0

        # target ENU offset (km) relative to anchor
        te, tn = enu_km(lat[tgt], lon[tgt], lat0, lon0)
        h = float(ts[tgt] - anchor_t)

        # constant-velocity baselines over the true horizon h
        cog0 = np.radians(cog[i])
        v = sog[i] * KNOTS_TO_MS
        cv_sog = np.array([v * np.sin(cog0) * h / 1000.0,
                           v * np.cos(cog0) * h / 1000.0], dtype=np.float32)
        # finite-difference velocity from the last two context reports
        if len(idx) >= 2:
            dt_fd = ts[idx[-1]] - ts[idx[-2]]
            if dt_fd > 0:
                pe, pn = enu_km(lat[idx[-2]], lon[idx[-2]], lat0, lon0)
                cv_fd = np.array([-pe / dt_fd * h, -pn / dt_fd * h], dtype=np.float32)
            else:
                cv_fd = cv_sog.copy()
        else:
            cv_fd = cv_sog.copy()

        yield {
            "feat": feat, "tok_dt": tok_dt,
            "target": np.array([te, tn], dtype=np.float32),
            "horizon": np.float32(h),
            "anchor_lat": np.float32(lat0), "anchor_lon": np.float32(lon0),
            "target_lat": np.float32(lat[tgt]), "target_lon": np.float32(lon[tgt]),
            "cv_sog": cv_sog, "cv_fd": cv_fd,
        }


def pad_stack(feat_list, tok_dt_list, max_tok):
    """Right-align (anchor last) + left-pad to max_tok; return X, T, mask."""
    n = len(feat_list)
    X = np.zeros((n, max_tok, N_FEAT), dtype=np.float32)
    T = np.zeros((n, max_tok), dtype=np.float32)
    M = np.zeros((n, max_tok), dtype=np.float32)
    for k, (f, t) in enumerate(zip(feat_list, tok_dt_list)):
        L = len(f)
        X[k, max_tok - L:] = f
        T[k, max_tok - L:] = t
        M[k, max_tok - L:] = 1.0
    return X, T, M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=None, help="Process only the first N day parquet files")
    parser.add_argument("--max-samples", type=int, default=None, help="Global cap; subsample if exceeded")
    parser.add_argument("--out", type=str, default="samples.npz",
                         help="Output filename under data/processed/windows/")
    parser.add_argument("--reuse-split", action="store_true",
                         help="Assign splits from the existing experiments/splits/mmsi_split.json "
                              "instead of recomputing (needed for day-limited corpora used only as a "
                              "pretraining pool, so they stay leak-free against the canonical test split)")
    parser.add_argument("--context-seconds", type=int, default=None,
                         help="Override CONFIG['context_seconds'] (longer-context ablation)")
    parser.add_argument("--max-tokens", type=int, default=None,
                         help="Override CONFIG['max_tokens'] (longer-context ablation)")
    parser.add_argument("--horizon-seconds", type=int, default=None,
                         help="Override CONFIG['horizon_seconds'] (longer-horizon PE ablation). "
                              "The +-5 min tolerance is held fixed, so a 3 h corpus is no more "
                              "loosely targeted than the 1 h one.")
    args = parser.parse_args()

    cfg = dict(CONFIG)
    if args.context_seconds:
        cfg["context_seconds"] = args.context_seconds
    if args.max_tokens:
        cfg["max_tokens"] = args.max_tokens
    if args.horizon_seconds:
        cfg["horizon_seconds"] = args.horizon_seconds
    paths = sorted(PROCESSED_DIR.glob(_C["glob"]))
    if args.days:
        paths = paths[: args.days]

    feat_list, tokdt_list = [], []
    scal = {k: [] for k in ["target", "horizon", "anchor_lat", "anchor_lon",
                            "target_lat", "target_lon", "cv_sog", "cv_fd", "mmsi"]}

    for p in paths:
        df = pd.read_parquet(p, columns=["mmsi", "track_id", "timestamp", "lat", "lon", "sog", "cog"])
        df = df.sort_values(["track_id", "timestamp"])
        df["ts"] = df["timestamp"].astype("int64") / 1e9  # seconds
        day_n = 0
        for _, g in df.groupby("track_id", sort=False):
            if len(g) < cfg["min_tokens"] + 1:
                continue
            if g["ts"].iloc[-1] - g["ts"].iloc[0] < cfg["horizon_seconds"]:
                continue  # track too short to contain a 1 h horizon
            ts = g["ts"].to_numpy()
            mmsi = int(g["mmsi"].iloc[0])
            for s in build_track_samples(
                ts, g["lat"].to_numpy(), g["lon"].to_numpy(),
                g["sog"].fillna(0).to_numpy(), g["cog"].fillna(0).to_numpy(), cfg,
            ):
                feat_list.append(s["feat"])
                tokdt_list.append(s["tok_dt"])
                for k in ["target", "horizon", "anchor_lat", "anchor_lon",
                          "target_lat", "target_lon", "cv_sog", "cv_fd"]:
                    scal[k].append(s[k])
                scal["mmsi"].append(mmsi)
                day_n += 1
        print(f"{p.name}: {day_n:,} samples (running total {len(feat_list):,})", flush=True)

    n_total = len(feat_list)
    if n_total == 0:
        raise SystemExit("No samples built — check horizon/tolerance vs track lengths.")

    rng = np.random.default_rng(cfg["split_seed"])
    if args.max_samples and n_total > args.max_samples:
        keep = rng.choice(n_total, args.max_samples, replace=False)
        keep.sort()
        feat_list = [feat_list[k] for k in keep]
        tokdt_list = [tokdt_list[k] for k in keep]
        for k in scal:
            scal[k] = [scal[k][i] for i in keep]
        print(f"Subsampled {n_total:,} -> {len(feat_list):,}", flush=True)

    X, T, M = pad_stack(feat_list, tokdt_list, cfg["max_tokens"])
    arrays = {
        "X": X, "T": T, "M": M,
        "target": np.stack(scal["target"]),
        "horizon": np.array(scal["horizon"], dtype=np.float32),
        "anchor_lat": np.array(scal["anchor_lat"], dtype=np.float32),
        "anchor_lon": np.array(scal["anchor_lon"], dtype=np.float32),
        "target_lat": np.array(scal["target_lat"], dtype=np.float32),
        "target_lon": np.array(scal["target_lon"], dtype=np.float32),
        "cv_sog": np.stack(scal["cv_sog"]),
        "cv_fd": np.stack(scal["cv_fd"]),
        "mmsi": np.array(scal["mmsi"], dtype=np.int64),
    }

    WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reuse_split or CORPUS == "noaa":
        # Day-limited pretraining-only corpus (DMA), or any NOAA build: reuse the
        # canonical MMSI split so it stays leak-free against the fixed downstream
        # test set instead of drawing a fresh (potentially overlapping) split. For
        # NOAA this is mandatory -- windows_tf.npz, samples_clf.npz and every
        # results_noaa/* run already key off noaa_mmsi_split.json, so this must
        # never draw or write a different one.
        split_mmsi = json.loads(MANIFEST_FILE.read_text())
        to_split = {m: 0 for m in split_mmsi["train"]}
        to_split.update({m: 1 for m in split_mmsi["val"]})
        to_split.update({m: 2 for m in split_mmsi["test"]})
        missing = set(int(m) for m in arrays["mmsi"]) - set(to_split)
        if missing:
            keep = np.array([int(m) not in missing for m in arrays["mmsi"]])
            print(f"Dropping {len(missing):,} MMSIs ({(~keep).sum():,} windows) absent from the "
                  f"canonical split — pretraining doesn't need every vessel.", flush=True)
            for k in list(arrays):
                arrays[k] = arrays[k][keep]
        arrays["split"] = np.array([to_split[int(m)] for m in arrays["mmsi"]], dtype=np.int8)
    else:
        # MMSI-disjoint split (leak-free, C4): assign whole vessels to a split.
        uniq = np.unique(arrays["mmsi"])
        rng.shuffle(uniq)
        f_tr, f_va, _ = cfg["split_fracs"]
        n_tr, n_va = int(len(uniq) * f_tr), int(len(uniq) * f_va)
        split_mmsi = {
            "train": uniq[:n_tr].tolist(),
            "val": uniq[n_tr:n_tr + n_va].tolist(),
            "test": uniq[n_tr + n_va:].tolist(),
        }
        to_split = {m: 0 for m in split_mmsi["train"]}
        to_split.update({m: 1 for m in split_mmsi["val"]})
        to_split.update({m: 2 for m in split_mmsi["test"]})
        arrays["split"] = np.array([to_split[m] for m in arrays["mmsi"]], dtype=np.int8)
        (SPLITS_DIR / "mmsi_split.json").write_text(json.dumps(
            {"seed": cfg["split_seed"], "counts": {k: len(v) for k, v in split_mmsi.items()}, **split_mmsi}, indent=2))

    np.savez_compressed(WINDOWS_DIR / args.out, **arrays)
    if args.out == "samples.npz":
        (WINDOWS_DIR / "CONFIG.json").write_text(json.dumps(cfg, indent=2))

    n = len(arrays["mmsi"])
    for name, code in [("train", 0), ("val", 1), ("test", 2)]:
        print(f"  {name}: {(arrays['split'] == code).sum():,} samples, "
              f"{len(set(int(m) for m, s in zip(arrays['mmsi'], arrays['split']) if s == code)):,} vessels")
    print(f"Wrote {n:,} samples to {WINDOWS_DIR/args.out}")


if __name__ == "__main__":
    main()
