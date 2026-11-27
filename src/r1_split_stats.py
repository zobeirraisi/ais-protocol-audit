"""Describe how different train and test are under every split (revision R1).

For each window manifest this reports, for the training side and the test side:
  - vessel-type mix (seven classes + Other + Unknown) and its total-variation
    distance between the two sides,
  - speed (mean SOG over the context), distance travelled over the 6-h window,
    and the two-sample Kolmogorov-Smirnov statistic between the sides,
  - the share of test-context latitude and longitude bins (TrAISformer's
    0.01-degree grid) that never occur in any training window, and the same for
    the relative-offset bins of the relative codec.

It needs no trained model, so it can be run before any GPU job, and it is the
input to the composition-matched evaluation (`r1_reweight.py`).

Usage:  python src/r1_split_stats.py      (AIS_CORPUS=noaa for the second corpus)
Output: experiments/<results dir>/r1_split_stats.json
"""
import json

import numpy as np
from scipy.stats import ks_2samp

from r1_common import atomic_write_json
from train_ours_tf import enu_km
from windows_clf import CLASSES
from windows_traisformer import CONFIG, CORPUS, REPO_ROOT, RESULTS_DIR, WINDOWS_DIR

CTX = CONFIG["context_steps"]
CATS = CLASSES + ["Other", "Unknown"]
MANIFESTS = ["windows_tf.npz", "windows_tf_time.npz", "windows_tf_random.npz",
             "windows_tf_region.npz", "windows_tf_timepurge.npz",
             "windows_tf_regionlat.npz", "windows_tf_regionblock.npz"]
REL_BIN_KM, REL_RANGE_KM = 0.8, 180.0


def type_mix(types, mask):
    t = types[mask]
    return np.array([(t == c).mean() if len(t) else 0.0 for c in CATS])


def main():
    vt_path = REPO_ROOT / "experiments" / "splits" / f"{CORPUS}_vessel_type.json"
    vt = json.loads(vt_path.read_text()) if vt_path.exists() else {}
    if not vt:
        print(f"note: {vt_path.name} missing; type mix will be all Unknown")
    out = {}
    for f in MANIFESTS:
        p = WINDOWS_DIR / f
        if not p.exists():
            continue
        d = np.load(p)
        seq, split = d["seq"].astype(np.float64), d["split"]
        types = np.array([vt.get(str(int(m)), "Unknown") for m in d["mmsi"]])
        tr, te = split == 0, split == 2
        speed = seq[:, :CTX, 2].mean(axis=1)
        e, n = enu_km(seq[:, -1, 0], seq[:, -1, 1], seq[:, 0, 0], seq[:, 0, 1])
        travel = np.hypot(e, n)

        lat_bin = np.floor((seq[:, :CTX, 0] - CONFIG["roi"]["lat_min"]) / CONFIG["lat_bin_deg"])
        lon_bin = np.floor((seq[:, :CTX, 1] - CONFIG["roi"]["lon_min"]) / CONFIG["lon_bin_deg"])
        ae, an = enu_km(seq[:, :, 0], seq[:, :, 1], seq[:, CTX - 1, 0:1], seq[:, CTX - 1, 1:2])
        rel_x = np.floor((ae + REL_RANGE_KM) / REL_BIN_KM)
        rel_y = np.floor((an + REL_RANGE_KM) / REL_BIN_KM)

        def frac_unseen(b):
            seen = np.unique(b[tr])
            return float(np.isin(b[te], seen, invert=True).mean())

        mix_tr, mix_te = type_mix(types, tr), type_mix(types, te)
        out[f] = {
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "type_mix_train": dict(zip(CATS, mix_tr.round(4).tolist())),
            "type_mix_test": dict(zip(CATS, mix_te.round(4).tolist())),
            "type_tvd": float(0.5 * np.abs(mix_tr - mix_te).sum()),
            "speed_kn": {"train_mean": float(speed[tr].mean()), "test_mean": float(speed[te].mean()),
                         "ks": float(ks_2samp(speed[tr], speed[te]).statistic)},
            "travel_6h_km": {"train_mean": float(travel[tr].mean()),
                             "test_mean": float(travel[te].mean()),
                             "ks": float(ks_2samp(travel[tr], travel[te]).statistic)},
            "unseen_test_context_bins": {
                "abs_lat": frac_unseen(lat_bin), "abs_lon": frac_unseen(lon_bin),
                "rel_east": frac_unseen(rel_x[:, :CTX]), "rel_north": frac_unseen(rel_y[:, :CTX])},
        }
        r = out[f]
        print(f"{f:28s} TVD {r['type_tvd']:.3f} | speed {r['speed_kn']['train_mean']:.1f}->"
              f"{r['speed_kn']['test_mean']:.1f} kn (KS {r['speed_kn']['ks']:.2f}) | unseen lat "
              f"{r['unseen_test_context_bins']['abs_lat']:.1%} lon "
              f"{r['unseen_test_context_bins']['abs_lon']:.1%} rel "
              f"{max(r['unseen_test_context_bins']['rel_east'], r['unseen_test_context_bins']['rel_north']):.1%}",
              flush=True)
    atomic_write_json(RESULTS_DIR / "r1_split_stats.json", out)


if __name__ == "__main__":
    main()
