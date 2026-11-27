"""Window sets for the causal vessel-leakage experiment.

The split-regime table compares three *different* test pools, so it cannot say
that the gap it finds is caused by vessel identity. This builds the intervention
the comparison lacks: ONE fixed test set E, and training sets that differ only in
whether they contain earlier / non-overlapping windows of E's own vessels.

Everything is cut from the dense window pool (`windows_traisformer.py --dense`),
whose test vessels are the vessel-disjoint manifest's test vessels.

Two ways of choosing the "history" H that the leaky arm may train on, both
sharing no report with any test window:

  early   a global time cut C. H = test-vessel windows ending before C; E =
          test-vessel windows (the standard every-third evaluation subset)
          starting at or after C. H is the past of E's own vessels.
  voyage  each test vessel with >= 2 voyages has its voyages split at random into
          an H half and an E half. H is other voyages of E's vessels, interleaved
          in time with E. (Vessels with a single voyage are excluded from both.)

Arms, per variant (all evaluated on the same E, same validation set):

  clean     all train-vessel windows (n0 windows).
  reduced   train-vessel windows minus |H| random ones (n0 - |H|): the data-volume
            control, no test-vessel content.
  h25/h50/h100
            n0 windows again, of which 25 / 50 / 100 % of the available H comes
            from E's vessels and the rest from train vessels: the same total size
            as `clean`, differing only in where the last windows come from.

`clean` against `h100` is the causal contrast; `reduced` -> `h100` shows the same
H added on top of an identical base; h25/h50/h100 is the dose-response.

Usage:  python src/make_causal_leak_windows.py
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Corpus-aware (AIS_CORPUS=dma|noaa); for dma this is data/processed/windows as before.
from windows_traisformer import WINDOWS_DIR as W
STEP_S = 600
CTX, TGT = 18, 18
SEED = 42


def main():
    d = np.load(W / "windows_tf_dense.npz")
    seq, mmsi, t0, wpos, voy, vs = (d[k] for k in
                                    ("seq", "mmsi", "anchor_t", "wpos", "voy", "vessel_split"))
    start = t0 - (CTX - 1) * STEP_S          # first grid step of the window
    end = t0 + TGT * STEP_S                  # last grid step of the window
    std_eval = wpos % 3 == 0                 # the evaluation subset every table uses
    train_i = np.flatnonzero(vs == 0)
    val_i = np.flatnonzero((vs == 1) & std_eval)
    test_v = vs == 2
    rng = np.random.default_rng(SEED)
    meta = {"n_train_vessel_windows": int(len(train_i)), "n_val": int(len(val_i))}

    def write(name, tr, va, te):
        idx = np.concatenate([tr, va, te])
        code = np.concatenate([np.zeros(len(tr), np.int8), np.ones(len(va), np.int8),
                               np.full(len(te), 2, np.int8)])
        np.savez_compressed(W / f"windows_tf_causal_{name}.npz", seq=seq[idx], mmsi=mmsi[idx],
                            anchor_t=t0[idx], split=code, wpos=wpos[idx])

    for variant in ("early", "voyage"):
        if variant == "early":
            cut = np.median(t0[test_v])
            h_all = np.flatnonzero(test_v & (end < cut))
            e_all = np.flatnonzero(test_v & std_eval & (start >= cut))
            keep_v = set(mmsi[h_all].tolist()) & set(mmsi[e_all].tolist())
        else:
            h_list, e_list = [], []
            for m in np.unique(mmsi[test_v]):
                vo = np.unique(voy[test_v & (mmsi == m)])
                if len(vo) < 2:
                    continue
                vo = rng.permutation(vo)
                half = max(1, len(vo) // 2)
                h_v, e_v = vo[:half], vo[half:]
                h_list.append(np.flatnonzero(test_v & (mmsi == m) & np.isin(voy, h_v)))
                e_list.append(np.flatnonzero(test_v & (mmsi == m) & np.isin(voy, e_v) & std_eval))
            h_all, e_all = np.concatenate(h_list), np.concatenate(e_list)
            keep_v = set(mmsi[h_all].tolist()) & set(mmsi[e_all].tolist())
        # every evaluated vessel must have history, and vice versa
        h_all = h_all[np.isin(mmsi[h_all], list(keep_v))]
        e_all = e_all[np.isin(mmsi[e_all], list(keep_v))]
        # no window of H may share a report with a window of E of the same vessel
        for m in list(keep_v)[:0]:
            pass
        overl = 0
        e_by = {}
        for i in e_all:
            e_by.setdefault(mmsi[i], []).append((start[i], end[i]))
        for i in h_all:
            for s_, e_ in e_by.get(mmsi[i], []):
                if start[i] <= e_ and s_ <= end[i]:
                    overl += 1
                    break
        assert overl == 0, f"{variant}: {overl} H windows overlap an E window"
        h_all = rng.permutation(h_all)
        nH = len(h_all)
        info = {"n_E": int(len(e_all)), "n_E_vessels": len(keep_v), "n_H_available": int(nH)}

        write(f"{variant}_clean", train_i, val_i, e_all)
        red = rng.permutation(train_i)[: len(train_i) - nH]
        write(f"{variant}_reduced", red, val_i, e_all)
        for frac in (25, 50, 100):
            nh = int(round(nH * frac / 100))
            base = rng.permutation(train_i)[: len(train_i) - nh]
            write(f"{variant}_h{frac}", np.concatenate([base, h_all[:nh]]), val_i, e_all)
            info[f"h{frac}_n_H"] = nh
        meta[variant] = info
        print(variant, info, flush=True)
    (W / "CAUSAL_LEAK_CONFIG.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
