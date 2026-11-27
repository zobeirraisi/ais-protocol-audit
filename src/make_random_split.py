"""Leakage-gap experiment support: a random (non-disjoint) split axis.

Adds a `split_random` column to samples_clf.npz: windows are shuffled and cut
70/15/15 into train/val/test with no regard to MMSI, so the same vessel's
windows can land in both train and test. This is the leakage-permitting
counterpart to the MMSI-disjoint `split` column, used to quantify the
leakage-gap figure referenced in manuscript.md Section 6 / PLAN.md.

Usage:
    python src/make_random_split.py
"""
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = REPO_ROOT / "data" / "processed" / "windows" / "samples_clf.npz"


def make_random_split(n, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr, n_va = int(n * 0.70), int(n * 0.15)
    sp = np.empty(n, dtype=np.int8)
    sp[idx[:n_tr]] = 0
    sp[idx[n_tr:n_tr + n_va]] = 1
    sp[idx[n_tr + n_va:]] = 2
    return sp


def main():
    d = dict(np.load(SAMPLES))
    d["split_random"] = make_random_split(len(d["y"]))
    np.savez_compressed(SAMPLES, **d)
    sp = d["split_random"]
    print(f"split_random  train {(sp==0).sum():,}  val {(sp==1).sum():,}  test {(sp==2).sum():,}")
    print(f"Overwrote {SAMPLES} with split_random column.")


if __name__ == "__main__":
    main()
