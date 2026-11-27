"""DMA daily AIS zip -> cleaned, segmented, columnar track parquet.

Usage:
    python src/preprocess_dma.py [--days N] [--limit-rows N]

Reads every aisdk-YYYY-MM-DD.zip in data/raw/dma/, writes one
data/processed/dma/aisdk-YYYY-MM-DD.parquet per day plus a run-level
data/processed/dma/stats.json (row counts, track counts, interval
histogram) and data/processed/CONFIG.json (versioned pipeline config).
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "dma"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "dma"

# Pipeline version: bump whenever a filtering/segmentation rule below changes,
# so processed parquet can be traced back to the exact rules that produced it.
CONFIG = {
    "version": "1.0",
    "vessel_types": ["Class A", "Class B"],  # drop Base Station / AtoN (not vessels)
    "min_mmsi_digits": 9,  # valid MMSI is a 9-digit number; shorter values are malformed/test transmitters
    "lat_range": (-90.0, 90.0),
    "lon_range": (-180.0, 180.0),
    "segment_gap_minutes": 30,  # gap after which a track is split into a new segment (no motion model spans it)
    "anchor_sog_knots": 0.5,  # below this SOG a vessel is considered stationary
    "anchor_jitter_radius_m": 50.0,  # GPS drift while stationary; collapse consecutive fixes within this radius
}

RAW_COLUMNS = {
    "# Timestamp": "timestamp",
    "Type of mobile": "vessel_class",
    "MMSI": "mmsi",
    "Latitude": "lat",
    "Longitude": "lon",
    "Navigational status": "nav_status",
    "SOG": "sog",
    "COG": "cog",
    "Ship type": "ship_type",
    "Length": "length",
}

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def load_raw_day(zip_path: Path, nrows=None) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        (name,) = z.namelist()
        with z.open(name) as f:
            df = pd.read_csv(
                f,
                usecols=list(RAW_COLUMNS),
                dtype={"MMSI": "int64"},
                nrows=nrows,
            )
    df = df.rename(columns=RAW_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d/%m/%Y %H:%M:%S")
    return df


def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["vessel_class"].isin(CONFIG["vessel_types"])]
    df = df[df["mmsi"].astype(str).str.len() >= CONFIG["min_mmsi_digits"]]
    lat_lo, lat_hi = CONFIG["lat_range"]
    lon_lo, lon_hi = CONFIG["lon_range"]
    df = df[df["lat"].between(lat_lo, lat_hi) & df["lon"].between(lon_lo, lon_hi)]
    df = df.drop_duplicates(subset=["mmsi", "timestamp", "lat", "lon"])
    return df.drop(columns=["vessel_class"])


def segment_tracks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)
    gap = df.groupby("mmsi")["timestamp"].diff()
    new_segment = (gap.isna()) | (gap > pd.Timedelta(minutes=CONFIG["segment_gap_minutes"]))
    segment_idx = new_segment.groupby(df["mmsi"]).cumsum().astype(int)
    df["track_id"] = df["mmsi"].astype(str) + "_" + segment_idx.astype(str)
    return df


def remove_anchor_jitter(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["track_id", "timestamp"]).reset_index(drop=True)
    stationary = df["sog"].fillna(0) < CONFIG["anchor_sog_knots"]

    prev_lat = df.groupby("track_id")["lat"].shift()
    prev_lon = df.groupby("track_id")["lon"].shift()
    prev_track = df["track_id"].shift()
    same_track = df["track_id"] == prev_track
    dist = pd.Series(np.inf, index=df.index)
    valid = same_track & prev_lat.notna()
    dist[valid] = haversine_m(
        df.loc[valid, "lat"], df.loc[valid, "lon"], prev_lat[valid], prev_lon[valid]
    )

    drop_mask = stationary & same_track & (dist < CONFIG["anchor_jitter_radius_m"])
    return df[~drop_mask].reset_index(drop=True)


def process_day(zip_path: Path, nrows=None) -> tuple[pd.DataFrame, dict]:
    raw = load_raw_day(zip_path, nrows=nrows)
    n_raw = len(raw)

    cleaned = clean_and_filter(raw)
    n_cleaned = len(cleaned)

    segmented = segment_tracks(cleaned)
    n_tracks = segmented["track_id"].nunique()

    final = remove_anchor_jitter(segmented)
    n_final = len(final)

    intervals = (
        final.sort_values(["track_id", "timestamp"])
        .groupby("track_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )
    intervals = intervals[intervals > 0]

    stats = {
        "file": zip_path.name,
        "n_raw_rows": int(n_raw),
        "n_after_filter": int(n_cleaned),
        "n_after_jitter_removal": int(n_final),
        "n_vessels": int(cleaned["mmsi"].nunique()),
        "n_tracks": int(n_tracks),
        "interval_seconds": {
            "median": float(intervals.median()) if len(intervals) else None,
            "p90": float(intervals.quantile(0.9)) if len(intervals) else None,
            "mean": float(intervals.mean()) if len(intervals) else None,
        },
        "ship_type_counts": cleaned["ship_type"].value_counts().to_dict(),
    }

    keep_cols = ["mmsi", "track_id", "timestamp", "lat", "lon", "sog", "cog", "ship_type", "length", "nav_status"]
    return final[keep_cols], stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=None, help="Process only the first N zip files (sorted by name)")
    parser.add_argument("--limit-rows", type=int, default=None, help="Read only the first N rows per day (debug)")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "data" / "processed" / "CONFIG.json").write_text(json.dumps(CONFIG, indent=2))

    zip_paths = sorted(RAW_DIR.glob("aisdk-*.zip"))
    if args.days:
        zip_paths = zip_paths[: args.days]

    all_stats = []
    for zip_path in zip_paths:
        if not zipfile.is_zipfile(zip_path):
            print(f"Skipping {zip_path.name}: not a valid/complete zip (still downloading?)", flush=True)
            continue
        out_path = PROCESSED_DIR / (zip_path.stem + ".parquet")
        print(f"Processing {zip_path.name} ...", flush=True)
        final, stats = process_day(zip_path, nrows=args.limit_rows)
        final.to_parquet(out_path, index=False)
        stats["output_rows"] = len(final)
        stats["output_bytes"] = out_path.stat().st_size
        all_stats.append(stats)
        print(
            f"  raw={stats['n_raw_rows']:,} filtered={stats['n_after_filter']:,} "
            f"final={stats['n_after_jitter_removal']:,} tracks={stats['n_tracks']:,} "
            f"vessels={stats['n_vessels']:,} median_interval={stats['interval_seconds']['median']}s "
            f"-> {out_path.name} ({stats['output_bytes'] / 1e6:.1f} MB)",
            flush=True,
        )

    stats_path = PROCESSED_DIR / "stats.json"
    stats_path.write_text(json.dumps(all_stats, indent=2))
    print(f"\nWrote {len(all_stats)} day(s) to {PROCESSED_DIR}, stats -> {stats_path}")


if __name__ == "__main__":
    main()
