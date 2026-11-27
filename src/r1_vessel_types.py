"""Per-vessel ship type for the revision-R1 composition analyses.

Each MMSI gets its modal static AIS type over the whole month, mapped onto the
paper's seven classes (Cargo, Tanker, Passenger, Fishing, Sailing, Pleasure,
Tug). Labelled types outside those seven (HSC, dredging, pilot, SAR, ...)
become "Other"; vessels with no usable type are left out (read as "Unknown").
DMA reports types as text and NOAA as numeric NAIS codes; NOAA codes go through
`windows_clf.NOAA_SHIP_TYPE_MAP`, the mapping the paper already uses, and only
codes absent from it become "Other".

Also stores each vessel's median reported length (m) where available, a
trajectory characteristic reviewers asked to compare across held-out regions.

Output: experiments/splits/<corpus>_vessel_type.json  {mmsi: class}
        experiments/splits/<corpus>_vessel_length.json {mmsi: metres}

Usage:  python src/r1_vessel_types.py      (AIS_CORPUS=noaa for the second corpus)
"""
import collections

import numpy as np
import pandas as pd

from r1_common import atomic_write_json
from windows_clf import CLASSES, NOAA_SHIP_TYPE_MAP
from windows_traisformer import _C, CORPUS, PROCESSED_DIR, REPO_ROOT

OUT_DIR = REPO_ROOT / "experiments" / "splits"
DMA_UNUSABLE = {"Undefined", "Reserved", "Spare 1", "Spare 2", "Not available"}


def to_class(raw):
    """Raw AIS type value -> one of CLASSES, 'Other', or None (unusable)."""
    if CORPUS == "noaa":
        if pd.isna(raw) or int(raw) == 0:
            return None
        return NOAA_SHIP_TYPE_MAP.get(int(raw), "Other")
    if not isinstance(raw, str) or raw in DMA_UNUSABLE:
        return None
    return raw if raw in CLASSES else "Other"


def main():
    counts = collections.defaultdict(collections.Counter)
    lengths = collections.defaultdict(list)
    files = sorted(PROCESSED_DIR.glob(_C["glob"]))
    for f in files:
        df = pd.read_parquet(f, columns=["mmsi", "ship_type", "length"])
        vc = df.groupby(["mmsi", "ship_type"], dropna=True).size()
        for (m, raw), n in vc.items():
            c = to_class(raw)
            if c is not None:
                counts[int(m)][c] += int(n)
        lm = df.dropna(subset=["length"]).groupby("mmsi")["length"].median()
        for m, v in lm.items():
            if v > 0:
                lengths[int(m)].append(float(v))
        print(f"  {f.name}: {len(vc):,} (mmsi, type) pairs", flush=True)

    vtype = {str(m): c.most_common(1)[0][0] for m, c in counts.items()}
    vlen = {str(m): float(np.median(v)) for m, v in lengths.items()}
    atomic_write_json(OUT_DIR / f"{CORPUS}_vessel_type.json", vtype)
    atomic_write_json(OUT_DIR / f"{CORPUS}_vessel_length.json", vlen)
    dist = collections.Counter(vtype.values())
    print(f"[{CORPUS}] {len(vtype):,} typed vessels: " +
          ", ".join(f"{k} {v}" for k, v in dist.most_common()), flush=True)
    print(f"[{CORPUS}] {len(vlen):,} vessels with a length", flush=True)


if __name__ == "__main__":
    main()
