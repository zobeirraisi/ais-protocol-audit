"""Apply a published split manifest to your own AIS windows.

Each manifest row is one prediction window, keyed by (mmsi, anchor_t), with
split in {train, val, test}. Windows are 6 h long (3 h history, 3 h horizon)
at a 10-min step; anchor_t is the Unix time of the last observed report.

    python examples/load_split.py manifests/dma/prediction_vessel_disjoint.csv.gz
"""
import sys

import pandas as pd


def load_split(path):
    """Return {split: DataFrame[mmsi, anchor_t]} for one manifest."""
    m = pd.read_csv(path)
    return {s: g[["mmsi", "anchor_t"]].reset_index(drop=True) for s, g in m.groupby("split")}


def check_vessel_overlap(splits):
    """Count vessels shared between subsets (0 for the vessel-disjoint manifests)."""
    ids = {s: set(df.mmsi) for s, df in splits.items()}
    return {(a, b): len(ids[a] & ids[b]) for a in ids for b in ids if a < b}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "manifests/dma/prediction_vessel_disjoint.csv.gz"
    splits = load_split(path)
    for s, df in splits.items():
        print(f"{s:5s} windows={len(df):6d} vessels={df.mmsi.nunique():5d}")
    print("shared vessels:", check_vessel_overlap(splits))
