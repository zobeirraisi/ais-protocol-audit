"""How much of a best-of-N result is the model, and how much is the metric?

TrAISformer's headline errors come from drawing N = 16 stochastic rollouts per
test trajectory and keeping whichever one lands closest to the truth. Selecting
with the answer in hand rewards spread as well as accuracy, so the protocol
flatters any sufficiently diverse predictor. This script measures that directly
with a deliberately trivial stochastic predictor: take the constant-velocity
extrapolation, add isotropic Gaussian noise growing linearly with the horizon,
draw N samples, keep the best. It learns nothing beyond the anchor's speed and
course; the only free parameter, the noise scale, is fitted on validation.

If this control approaches a trained model's best-of-N error, the protocol
rather than the model is doing much of the work.

Usage:
    python src/oracle_control.py [--windows windows_tf.npz] [--n-samples 16]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines import displacement_error_km, summarize
from train_ours_tf import HORIZON_STEPS, build_tensors
from r1_common import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR  # corpus-aware (AIS_CORPUS)


def sample_errors(base_off, sigma_km, n_samples, alat, alon, tlat, tlon, rng):
    """[n_samples, N] haversine error of noise-perturbed constant-velocity draws."""
    out = np.empty((n_samples, len(base_off)), dtype=np.float64)
    for s in range(n_samples):
        noise = rng.normal(0.0, sigma_km, size=base_off.shape)
        out[s] = displacement_error_km(base_off + noise, alat, alon, tlat, tlon)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="windows_tf.npz")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--name", default="oracle_control")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    wcfg = json.loads((WINDOWS_DIR / "TF_CONFIG.json").read_text())
    d = np.load(WINDOWS_DIR / args.windows)
    seq, split = d["seq"].astype(np.float64), d["split"]
    _, _, _, alat, alon, per_h = build_tensors(seq, wcfg)

    rng = np.random.default_rng(args.seed)
    # Noise grows linearly with horizon; one scale parameter, fitted on validation.
    sigma_grid = np.concatenate([[0.0], np.geomspace(0.25, 32.0, 24)])
    result = {"name": args.name, "model": "cv_plus_noise_oracle",
              "windows": args.windows, "n_samples": args.n_samples,
              "test": {}, "best_of_k_curve": {}, "sigma_km_per_hour": {}}

    for hname, hstep in HORIZON_STEPS.items():
        hours = hstep * wcfg["resample_seconds"] / 3600.0
        base = per_h[hname]["cv_sog"]
        tlat, tlon = per_h[hname]["target_lat"], per_h[hname]["target_lon"]

        best_sigma, best_val = 0.0, np.inf
        for s in sigma_grid:
            m = split == 1
            e = sample_errors(base[m], s * hours, args.n_samples,
                              alat[m], alon[m], tlat[m], tlon[m], rng)
            v = e.min(axis=0).mean()
            if v < best_val:
                best_val, best_sigma = v, s

        m = split == 2
        e = sample_errors(base[m], best_sigma * hours, args.n_samples,
                          alat[m], alon[m], tlat[m], tlon[m], rng)
        result["sigma_km_per_hour"][hname] = float(best_sigma)
        result["test"][hname] = {
            "best_of_n": summarize(e.min(axis=0)),
            "mean_of_n": summarize(e.mean(axis=0)),
            "deterministic": summarize(displacement_error_km(
                base[m], alat[m], alon[m], tlat[m], tlon[m])),
        }
        result["best_of_k_curve"][hname] = [
            float(np.minimum.accumulate(e, axis=0)[k].mean()) for k in range(args.n_samples)]
        r = result["test"][hname]
        print(f"  {hname}: sigma {best_sigma:.2f} km/h -> best-of-{args.n_samples} "
              f"{r['best_of_n']['mean_km']:.3f} | mean-of-{args.n_samples} "
              f"{r['mean_of_n']['mean_km']:.3f} | deterministic CV "
              f"{r['deterministic']['mean_km']:.3f} km", flush=True)

    out = RESULTS_DIR / f"{args.name}.json"
    atomic_write_json(out, result)
    print(f"-> {out.name}")


if __name__ == "__main__":
    main()
