"""Build vessel-type classification windows from processed DMA/NOAA track parquet.

C3 sprint. Same context-window features and same MMSI-disjoint split as the
prediction/pretraining pipeline (loaded from experiments/splits/mmsi_split.json,
so the pretrained encoder stays leak-free), but each window carries a vessel-
type label instead of a future-position target. Per-class capping keeps the pool
roughly balanced so the downstream label-efficiency curve isolates pretraining
value from class imbalance.

Usage:
    python src/windows_clf.py [--days N] [--cap-per-class-day N]
    AIS_CORPUS=noaa python src/windows_clf.py [--days N] [--cap-per-class-day N]

Writes <windows_dir>/samples_clf.npz + CLF_CONFIG.json (windows_dir depends on
AIS_CORPUS, see windows_traisformer.py for the same switch).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from windows import CONFIG, N_FEAT, enu_km, pad_stack

REPO_ROOT = Path(__file__).resolve().parents[1]

# Corpus switch, same convention as windows_traisformer.py. Danish "ship_type"
# is already text ("Cargo", ...); NOAA's is the numeric NAIS VesselType code
# and needs NOAA_SHIP_TYPE_MAP below to land on the same 7 class names.
CORPUS = os.environ.get("AIS_CORPUS", "dma")
_CORPORA = {
    "dma": {
        "processed": REPO_ROOT / "data" / "processed" / "dma",
        "glob": "aisdk-*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows",
        "manifest": REPO_ROOT / "experiments" / "splits" / "mmsi_split.json",
    },
    "noaa": {
        "processed": REPO_ROOT / "data" / "processed" / "noaa",
        "glob": "*.parquet",
        "windows": REPO_ROOT / "data" / "processed" / "windows_noaa",
        "manifest": REPO_ROOT / "experiments" / "splits" / "noaa_mmsi_split.json",
    },
}
if CORPUS not in _CORPORA:
    raise SystemExit(f"AIS_CORPUS must be one of {sorted(_CORPORA)}, got {CORPUS!r}")
_C = _CORPORA[CORPUS]
PROCESSED_DIR = _C["processed"]
WINDOWS_DIR = _C["windows"]
SPLIT_FILE = _C["manifest"]

CLASSES = ["Cargo", "Tanker", "Passenger", "Fishing", "Sailing", "Pleasure", "Tug"]
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
WINDOWS_PER_TRACK = 3  # spaced anchors per track (limits within-vessel correlation)

# NAIS/ITU-R M.1371 VesselType numeric code -> our 7 class names. Codes 31/32
# ("Towing" / "Towing, length > 200m") are merged into "Tug": same maritime
# role as code 52, and by far the largest single code in the NOAA ROI (Gulf
# Intracoastal Waterway tug/barge traffic dominates raw AIS point counts
# there), so this decision materially changes NOAA class balance -- see
# [[c2-second-corpus-noaa]]. Everything not listed here (pilot/SAR/dredging/
# military/law-enforcement/"spare-local"/"other type"/code 0, etc.) has no
# equivalent in the 7-class scheme and is dropped, matching how DMA already
# drops any ship_type string not in CLS_ID.
NOAA_SHIP_TYPE_MAP = {
    30: "Fishing",
    31: "Tug",  # Towing
    32: "Tug",  # Towing, length > 200m
    36: "Sailing",
    37: "Pleasure",
    52: "Tug",
    **{c: "Passenger" for c in range(60, 70)},
    **{c: "Cargo" for c in range(70, 80)},
    **{c: "Tanker" for c in range(80, 90)},
}


def track_windows(ts, lat, lon, sog, cog, cfg, max_windows):
    """Yield up to max_windows (feat, tok_dt) context windows for one track."""
    n = len(ts)
    ctx, max_tok, min_tok = cfg["context_seconds"], cfg["max_tokens"], cfg["min_tokens"]
    stride = cfg["anchor_stride_seconds"]
    last_t, made = -np.inf, 0
    for i in range(n):
        if made >= max_windows:
            break
        if ts[i] - last_t < stride:
            continue
        lo = np.searchsorted(ts, ts[i] - ctx)
        idx = np.arange(lo, i + 1)
        if len(idx) < min_tok:
            continue
        idx = idx[-max_tok:]
        last_t = ts[i]
        lat0, lon0 = lat[i], lon[i]
        e, nth = enu_km(lat[idx], lon[idx], lat0, lon0)
        cog_rad = np.radians(cog[idx])
        feat = np.stack([
            e, nth, (ts[idx] - ts[i]) / 60.0,
            sog[idx] / cfg["sog_norm_knots"], np.cos(cog_rad), np.sin(cog_rad),
        ], axis=1).astype(np.float32)
        yield feat, (ts[idx] - ts[i]).astype(np.float32), ts[i], lat0, lon0
        made += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--cap-per-class-day", type=int, default=2500)
    ap.add_argument("--class-cap-day", action="append", default=[],
                     help="Per-class override 'ClassName=N' for --cap-per-class-day"
                          " (repeatable), e.g. --class-cap-day Tug=30 to match a rare"
                          " class's share on another corpus.")
    ap.add_argument("--context-seconds", type=int, default=None,
                     help="Override CONFIG['context_seconds'] (longer-context ablation)")
    ap.add_argument("--max-tokens", type=int, default=None,
                     help="Override CONFIG['max_tokens'] (longer-context ablation)")
    ap.add_argument("--out", type=str, default="samples_clf.npz",
                     help="Output filename under data/processed/windows/")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    if args.context_seconds:
        cfg["context_seconds"] = args.context_seconds
    if args.max_tokens:
        cfg["max_tokens"] = args.max_tokens

    caps = {c: args.cap_per_class_day for c in CLASSES}
    for spec in args.class_cap_day:
        name, _, n = spec.partition("=")
        if name not in CLS_ID:
            raise SystemExit(f"--class-cap-day: {name!r} is not one of {CLASSES}")
        caps[name] = int(n)

    split = json.loads(SPLIT_FILE.read_text())
    mmsi_split = {}
    for code, name in [(0, "train"), (1, "val"), (2, "test")]:
        mmsi_split.update({m: code for m in split[name]})

    paths = sorted(PROCESSED_DIR.glob(_C["glob"]))
    if args.days:
        paths = paths[: args.days]

    feat_list, tokdt_list, ys, mmsis, splits = [], [], [], [], []
    anchor_ts_list, anchor_lat_list, anchor_lon_list = [], [], []
    for p in paths:
        df = pd.read_parquet(p, columns=["mmsi", "track_id", "timestamp", "lat", "lon", "sog", "cog", "ship_type"])
        if CORPUS == "noaa":
            # numeric NAIS code -> class name; unmapped codes become NaN and
            # are skipped below exactly like an unrecognized DMA string.
            df["ship_type"] = df["ship_type"].map(NOAA_SHIP_TYPE_MAP)
        df = df.sort_values(["track_id", "timestamp"])
        df["ts"] = df["timestamp"].astype("int64") / 1e9
        day_cls_count = {c: 0 for c in CLASSES}
        for _, g in df.groupby("track_id", sort=False):
            mmsi = int(g["mmsi"].iloc[0])
            if mmsi not in mmsi_split:
                continue
            stype = g["ship_type"].mode()
            if len(stype) == 0 or stype.iloc[0] not in CLS_ID:
                continue
            cls = stype.iloc[0]
            if day_cls_count[cls] >= caps[cls]:
                continue
            if len(g) < cfg["min_tokens"] + 1:
                continue
            for feat, tokdt, anchor_ts, anchor_lat, anchor_lon in track_windows(
                g["ts"].to_numpy(), g["lat"].to_numpy(), g["lon"].to_numpy(),
                g["sog"].fillna(0).to_numpy(), g["cog"].fillna(0).to_numpy(),
                cfg, WINDOWS_PER_TRACK,
            ):
                feat_list.append(feat)
                tokdt_list.append(tokdt)
                ys.append(CLS_ID[cls])
                mmsis.append(mmsi)
                splits.append(mmsi_split[mmsi])
                anchor_ts_list.append(anchor_ts)
                anchor_lat_list.append(anchor_lat)
                anchor_lon_list.append(anchor_lon)
                day_cls_count[cls] += 1
                if day_cls_count[cls] >= caps[cls]:
                    break
        print(f"{p.name}: total {len(feat_list):,}  " +
              " ".join(f"{c}:{day_cls_count[c]}" for c in CLASSES), flush=True)

    X, T, M = pad_stack(feat_list, tokdt_list, cfg["max_tokens"])
    y = np.array(ys, dtype=np.int64)
    sp = np.array(splits, dtype=np.int8)
    arrays = {"X": X, "T": T, "M": M, "y": y,
              "mmsi": np.array(mmsis, dtype=np.int64), "split": sp,
              "anchor_ts": np.array(anchor_ts_list, dtype=np.float64),
              "anchor_lat": np.array(anchor_lat_list, dtype=np.float32),
              "anchor_lon": np.array(anchor_lon_list, dtype=np.float32)}

    WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WINDOWS_DIR / args.out, **arrays)
    if args.out == "samples_clf.npz":
        (WINDOWS_DIR / "CLF_CONFIG.json").write_text(json.dumps(
            {"classes": CLASSES, "windows_per_track": WINDOWS_PER_TRACK,
             "cap_per_class_day": args.cap_per_class_day, "class_cap_day": caps,
             "window_config": cfg}, indent=2))

    print(f"\nWrote {len(y):,} clf windows to {WINDOWS_DIR/args.out}")
    for name, code in [("train", 0), ("val", 1), ("test", 2)]:
        m = sp == code
        dist = np.bincount(y[m], minlength=len(CLASSES))
        print(f"  {name}: {m.sum():,}  " + " ".join(f"{c}:{n}" for c, n in zip(CLASSES, dist)))


if __name__ == "__main__":
    main()
