"""NOAA MarineCadastre daily AIS -> cleaned, segmented, columnar track parquet.

Second-corpus counterpart of preprocess_dma.py. Cleaning, segmentation and
anchor-jitter rules are imported from it (not copied), so the two corpora are
processed by the same code and the output schema is identical:
    mmsi, track_id, timestamp, lat, lon, sog, cog, ship_type, length, nav_status

Differences forced by the source:
  - two raw layouts: 2023 and earlier (AIS_YYYY_MM_DD.zip, columns MMSI,
    BaseDateTime, LAT, ...) and 2024+ (ais-YYYY-MM-DD.csv.zst, snake_case);
  - the feed is all of US waters, so reports are cropped to a region of interest
    (default: Houston/Galveston, 28.0-30.5 N, 96.0-93.3 W, the same 2.5 x 2.7
    degree size as the Danish TrAISformer region) plus a margin, before
    segmentation, to keep the parquet small;
  - ship_type and nav_status are numeric AIS codes here (text in DMA), and the
    vessel-class filter uses the transceiver class (A/B).

Usage:
    python src/preprocess_noaa.py [--days N] [--limit-rows N] [--margin DEG]
        [--lat-min .. --lat-max .. --lon-min .. --lon-max ..]

Reads data/raw/noaa/{AIS_*.zip, ais-*.csv.zst}; writes
data/processed/noaa/<stem>.parquet, stats.json and CONFIG_NOAA.json.
"""
import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

import preprocess_dma as dma  # shared cleaning / segmentation / jitter rules

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "noaa"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "noaa"

# Region of interest (Houston/Galveston, Sabine to Freeport plus offshore).
ROI = {"lat_min": 28.0, "lat_max": 30.5, "lon_min": -96.0, "lon_max": -93.3}
CROP_MARGIN_DEG = 0.25  # keep a border so tracks are not cut at the ROI edge

# The two NOAA layouts, mapped onto the columns the shared pipeline expects.
COLUMN_MAPS = {
    "legacy": {"MMSI": "mmsi", "BaseDateTime": "timestamp", "LAT": "lat", "LON": "lon",
               "SOG": "sog", "COG": "cog", "VesselType": "ship_type", "Status": "nav_status",
               "Length": "length", "TransceiverClass": "vessel_class"},
    "snake": {"mmsi": "mmsi", "base_date_time": "timestamp", "latitude": "lat",
              "longitude": "lon", "sog": "sog", "cog": "cog", "vessel_type": "ship_type",
              "status": "nav_status", "length": "length", "transceiver": "vessel_class"},
}
NOAA_CLASSES = ["A", "B"]  # drop base stations / AtoN / SAR aircraft etc.
CHUNK_ROWS = 2_000_000


def read_header(path: Path) -> list[str]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            (name,) = z.namelist()
            with z.open(name) as f:
                return f.readline().decode().strip().split(",")
    return list(pd.read_csv(path, nrows=0, compression="zstd").columns)


def load_raw_day(path: Path, roi: dict, margin: float, nrows=None) -> pd.DataFrame:
    """Read one day in chunks, cropping to ROI+margin on the fly."""
    header = read_header(path)
    layout = "legacy" if "BaseDateTime" in header else "snake"
    cmap = COLUMN_MAPS[layout]
    missing = set(cmap) - set(header)
    if missing:
        raise SystemExit(f"{path.name}: expected columns missing: {sorted(missing)}")

    kw = dict(usecols=list(cmap), dtype={("MMSI" if layout == "legacy" else "mmsi"): "int64"},
              chunksize=CHUNK_ROWS, nrows=nrows)
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        reader = pd.read_csv(z.open(z.namelist()[0]), **kw)
    else:
        reader = pd.read_csv(path, compression="zstd", **kw)

    lat_lo, lat_hi = roi["lat_min"] - margin, roi["lat_max"] + margin
    lon_lo, lon_hi = roi["lon_min"] - margin, roi["lon_max"] + margin
    parts, n_raw = [], 0
    for ch in reader:
        n_raw += len(ch)
        ch = ch.rename(columns=cmap)
        ch = ch[ch["lat"].between(lat_lo, lat_hi) & ch["lon"].between(lon_lo, lon_hi)]
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # ISO 8601, both layouts
    df.attrs["n_raw_rows"] = n_raw
    return df


def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Same rules as preprocess_dma.clean_and_filter, class filter adapted."""
    df = df[df["vessel_class"].isin(NOAA_CLASSES)]
    df = df[df["mmsi"].astype(str).str.len() >= dma.CONFIG["min_mmsi_digits"]]
    df = df[df["lat"].between(*dma.CONFIG["lat_range"]) & df["lon"].between(*dma.CONFIG["lon_range"])]
    df = df.drop_duplicates(subset=["mmsi", "timestamp", "lat", "lon"])
    return df.drop(columns=["vessel_class"])


def process_day(path: Path, roi: dict, margin: float, nrows=None):
    raw = load_raw_day(path, roi, margin, nrows=nrows)
    n_raw, n_crop = raw.attrs["n_raw_rows"], len(raw)
    cleaned = clean_and_filter(raw)
    segmented = dma.segment_tracks(cleaned)
    final = dma.remove_anchor_jitter(segmented)

    intervals = (final.sort_values(["track_id", "timestamp"]).groupby("track_id")["timestamp"]
                 .diff().dt.total_seconds().dropna())
    intervals = intervals[intervals > 0]
    stats = {
        "file": path.name,
        "n_raw_rows": int(n_raw),
        "n_after_roi_crop": int(n_crop),
        "n_after_filter": int(len(cleaned)),
        "n_after_jitter_removal": int(len(final)),
        "n_vessels": int(cleaned["mmsi"].nunique()),
        "n_tracks": int(segmented["track_id"].nunique()),
        "interval_seconds": {
            "median": float(intervals.median()) if len(intervals) else None,
            "p90": float(intervals.quantile(0.9)) if len(intervals) else None,
            "mean": float(intervals.mean()) if len(intervals) else None,
        },
        "ship_type_counts": {str(k): int(v) for k, v in cleaned["ship_type"].value_counts().items()},
    }
    keep = ["mmsi", "track_id", "timestamp", "lat", "lon", "sog", "cog", "ship_type", "length", "nav_status"]
    return final[keep], stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None, help="Process only the first N raw files (sorted)")
    ap.add_argument("--limit-rows", type=int, default=None, help="Read only the first N rows per day (debug)")
    ap.add_argument("--margin", type=float, default=CROP_MARGIN_DEG, help="Crop margin around the ROI (deg)")
    for k, v in ROI.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    ap.add_argument("--pattern", default=None,
                    help="Only process raw files whose name matches this glob (e.g. 'AIS_2023_06_*'); "
                         "needed when the raw dir mixes months or years")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    args = ap.parse_args()
    roi = {k: getattr(args, k) for k in ROI}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "CONFIG_NOAA.json").write_text(json.dumps(
        {"roi": roi, "crop_margin_deg": args.margin, "classes": NOAA_CLASSES,
         "shared_rules": dma.CONFIG}, indent=2))

    paths = sorted(list(args.raw_dir.glob("AIS_*.zip")) + list(args.raw_dir.glob("ais-*.csv.zst")))
    if args.pattern:
        paths = [p for p in paths if p.match(args.pattern)]
    if args.days:
        paths = paths[: args.days]

    all_stats = []
    for p in paths:
        if p.suffix == ".zip" and not zipfile.is_zipfile(p):
            print(f"Skipping {p.name}: not a valid/complete zip", flush=True)
            continue
        stem = p.name.removesuffix(".csv.zst").removesuffix(".zip")
        out = args.out_dir / f"{stem}.parquet"
        print(f"Processing {p.name} ...", flush=True)
        final, st = process_day(p, roi, args.margin, nrows=args.limit_rows)
        final.to_parquet(out, index=False)
        st["output_rows"], st["output_bytes"] = len(final), out.stat().st_size
        all_stats.append(st)
        print(f"  raw={st['n_raw_rows']:,} crop={st['n_after_roi_crop']:,} filtered={st['n_after_filter']:,} "
              f"final={st['n_after_jitter_removal']:,} tracks={st['n_tracks']:,} vessels={st['n_vessels']:,} "
              f"median_interval={st['interval_seconds']['median']}s -> {out.name} "
              f"({st['output_bytes'] / 1e6:.1f} MB)", flush=True)

    (args.out_dir / "stats.json").write_text(json.dumps(all_stats, indent=2))
    print(f"\nWrote {len(all_stats)} day(s) to {args.out_dir}")


if __name__ == "__main__":
    main()
