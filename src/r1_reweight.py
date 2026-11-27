"""Composition-matched evaluation of the spatial splits (revision R1, E5).

Reviewers 3 and 5 point out that the held-out side of a region split differs
from the training side in vessel-type mix as well as in geography, so the
region-split degradation may be part traffic-composition shift. This reweights
each test window so that the test side's type mix matches the training side's
(importance weight = train share / test share of the window's vessel type) and
reports the weighted error next to the plain one. Types absent from either side
get weight 0 and are counted.

It also reports error per vessel type, for the per-type comparison between the
vessel-disjoint and region-disjoint arms.

Ferries and other hard classes are also hard for constant velocity, so a matched
error in km mixes the model's transfer with the difficulty of the reweighted test
set. Every other result in the paper is a ratio to constant velocity on the same
windows, so the matched ratio (weighted model error / weighted constant-velocity
error, same weights) is the quantity the paper reports. Besides vessel type, the
test side is also matched on anchor speed (quartiles of the training side's anchor
SOG) and on type x speed, as Reviewer 5 asks; the Kish effective sample size of
each weighting is recorded.

Needs runs with `save_per_window: true` (all r1_* prediction runs) and
`r1_vessel_types.py` output. CPU only.

Usage:  python src/r1_reweight.py      (AIS_CORPUS=noaa for the second corpus)
Output: <results dir>/r1_reweight.json
"""
import collections
import json
import re

import numpy as np

from baselines import displacement_error_km
from r1_common import atomic_write_json
from train_ours_tf import build_tensors
from windows_clf import CLASSES
from windows_traisformer import CORPUS, REPO_ROOT, RESULTS_DIR, WINDOWS_DIR

CATS = CLASSES + ["Other", "Unknown"]
H1 = 5                      # index of the 1-h step in the 18-step error arrays
SPLIT_FILE = {"vessel": "windows_tf.npz", "time": "windows_tf_time.npz",
              "random": "windows_tf_random.npz", "region": "windows_tf_region.npz",
              "timepurge": "windows_tf_timepurge.npz", "regionlat": "windows_tf_regionlat.npz",
              "regionblock": "windows_tf_regionblock.npz"}
NAME_RE = re.compile(r"^r1_(?P<model>tfrel|tf|af|ours|s2s)_(?P<split>[a-z]+)_s(?P<seed>\d+)$")


def one_hour_error(pw):
    """[n_test] 1-h error from a per-window file (greedy for token models)."""
    if "greedy" in pw.files:
        return pw["greedy"][:, H1]
    err = pw["err"]
    if err.shape[1] == 3:              # compact encoder: horizons 1h/2h/3h
        return err[:, 0]
    return err[:, H1]                  # LSTM: 18 steps


def match_weights(key, split, test_index):
    """Importance weights train share / test share of each test window's key, and Kish ESS."""
    k_tr, k_te = key[split == 0], key[test_index]
    tr = {k: float(np.mean(k_tr == k)) for k in np.unique(k_tr)}
    te = {k: float(np.mean(k_te == k)) for k in np.unique(k_te)}
    w = np.array([tr.get(k, 0.0) / te[k] for k in k_te])
    return w, float(w.sum() ** 2 / (w ** 2).sum())


def main():
    vt = json.loads((REPO_ROOT / "experiments" / "splits" / f"{CORPUS}_vessel_type.json").read_text())
    wcfg = json.loads((WINDOWS_DIR / "TF_CONFIG.json").read_text())
    split_types, split_keys = {}, {}
    for sp, f in SPLIT_FILE.items():
        if (WINDOWS_DIR / f).exists():
            d = np.load(WINDOWS_DIR / f)
            types = np.array([vt.get(str(int(m)), "Unknown") for m in d["mmsi"]])
            split_types[sp] = (types, d["split"])
            seq = d["seq"].astype(np.float64)
            _, _, _, alat, alon, per_h = build_tensors(seq, wcfg)
            h = per_h["1h"]
            cv_err = displacement_error_km(h["cv_sog"], alat, alon, h["target_lat"], h["target_lon"])
            sog = seq[:, wcfg["context_steps"] - 1, 2]
            sbin = np.digitize(sog, np.quantile(sog[d["split"] == 0], [0.25, 0.5, 0.75]))
            split_keys[sp] = (cv_err, {"type": types, "speed": sbin,
                                       "type_speed": np.char.add(types, sbin.astype(str))})

    runs = collections.defaultdict(list)
    for p in sorted((RESULTS_DIR / "perwindow").glob("r1_*.npz")):
        m = NAME_RE.match(p.stem)
        if m and m["split"] in split_types:
            runs[(m["model"], m["split"])].append(p)

    out = {}
    for (model, sp), paths in sorted(runs.items()):
        types, split = split_types[sp]
        tr_share = {c: float(np.mean(types[split == 0] == c)) for c in CATS}
        rows = []
        for p in paths:
            pw = np.load(p)
            t = types[pw["test_index"]]
            te_share = {c: float(np.mean(t == c)) for c in CATS}
            w = np.array([tr_share[c] / te_share[c] if te_share[c] > 0 else 0.0 for c in t])
            e = one_hour_error(pw)
            per_type = {c: float(e[t == c].mean()) for c in CATS if (t == c).sum() >= 20}
            cv_err, keys = split_keys[sp]
            c_te = cv_err[pw["test_index"]]
            ratio = {"plain": float(e.mean() / c_te.mean())}
            ess = {}
            for kname, key in keys.items():
                wk, ess[kname] = match_weights(key, split, pw["test_index"])
                ratio[kname] = float((wk * e).sum() / (wk * c_te).sum())
            rows.append({"plain": float(e.mean()),
                         "matched": float((w * e).sum() / w.sum()),
                         "cv_ratio": ratio, "ess": ess, "n_test": int(len(e)),
                         "per_type": per_type,
                         "train_types_missing_in_test": [c for c in CATS
                                                         if tr_share[c] > 0 and te_share[c] == 0]})
        out[f"{model}_{sp}"] = {
            "n_seeds": len(rows),
            "plain_mean": float(np.mean([r["plain"] for r in rows])),
            "matched_mean": float(np.mean([r["matched"] for r in rows])),
            "plain_sd": float(np.std([r["plain"] for r in rows], ddof=1)),
            "matched_sd": float(np.std([r["matched"] for r in rows], ddof=1)),
            "cv_ratio": {k: float(np.mean([r["cv_ratio"][k] for r in rows])) for k in rows[0]["cv_ratio"]},
            "cv_ratio_sd": {k: float(np.std([r["cv_ratio"][k] for r in rows], ddof=1)) for k in rows[0]["cv_ratio"]},
            "ess": rows[0]["ess"], "n_test": rows[0]["n_test"],
            "per_seed": rows}
        o = out[f"{model}_{sp}"]
        q = o["cv_ratio"]
        print(f"{model:6s} {sp:12s} n={o['n_seeds']} 1h plain {o['plain_mean']:.2f} km | "
              f"type-matched {o['matched_mean']:.2f} km | CV ratio {q['plain']:.3f} -> type "
              f"{q['type']:.3f}, speed {q['speed']:.3f}, type x speed {q['type_speed']:.3f}", flush=True)
    atomic_write_json(RESULTS_DIR / "r1_reweight.json", out)


if __name__ == "__main__":
    main()
