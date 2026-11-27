"""Constant turn-rate and acceleration (CTRA) motion-model baseline.

The constant-velocity baselines already reported hold both heading and speed
fixed over the forecast horizon. CTRA is the standard next step up in the
motion-model family: it estimates a turn rate and a longitudinal acceleration
from the last two context reports and integrates them forward, so it can follow
a vessel that is mid-turn or mid-acceleration at the anchor.

Turn rate and acceleration are clamped before integration. Extrapolating an
unclamped instantaneous turn rate over a full hour sends the track into a tight
spiral, which reflects the estimator's noise rather than any vessel's behaviour.
The two clamp magnitudes are therefore selected on the validation split by grid
search and only then applied to the test split. Zero is included in both grids,
so the tuned model can always fall back to constant velocity: this makes CTRA a
baseline that is by construction no weaker than the constant-velocity
comparator, rather than a strawman weakened by an arbitrary hyperparameter.

Usage:
    python src/baseline_ctra.py
"""
import json
from pathlib import Path

import numpy as np

from baselines import displacement_error_km, summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = REPO_ROOT / "data" / "processed" / "windows" / "samples.npz"
RESULTS_DIR = REPO_ROOT / "experiments" / "results"

KNOTS_TO_MS = 0.514444
SOG_NORM_KNOTS = 20.0
STEP_S = 10.0

# Validation grids. Zero in both -> exact constant-velocity fallback.
TURN_GRID_DEG_MIN = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0, 30.0]
ACCEL_GRID_MS2 = [0.0, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1]


def ctra_predict(X, M, horizon, max_turn_rad_s, max_accel_ms2):
    """Integrate a clamped CTRA model forward from the anchor report.

    X: [N, T, 6] = (east_km, north_km, dt_min, sog/20kn, cos(cog), sin(cog)),
    left-padded; the final token is the anchor (dt = 0, east = north = 0).
    Returns [N, 2] ENU offsets in km, and the fraction of windows whose raw
    turn-rate or acceleration estimate hit a clamp.
    """
    n = len(X)
    lengths = M.sum(1).astype(int)

    # Anchor state (last token) and the report immediately before it.
    v0 = X[:, -1, 3] * SOG_NORM_KNOTS * KNOTS_TO_MS               # m/s
    th0 = np.arctan2(X[:, -1, 5], X[:, -1, 4])                    # compass rad
    v1 = X[:, -2, 3] * SOG_NORM_KNOTS * KNOTS_TO_MS
    th1 = np.arctan2(X[:, -2, 5], X[:, -2, 4])
    dt = (X[:, -1, 2] - X[:, -2, 2]) * 60.0                       # s, > 0

    dth = np.arctan2(np.sin(th0 - th1), np.cos(th0 - th1))        # wrapped
    ok = (lengths >= 2) & (dt > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.where(ok, dth / dt, 0.0)
        accel = np.where(ok, (v0 - v1) / dt, 0.0)
    omega = np.nan_to_num(omega)
    accel = np.nan_to_num(accel)

    clamped = float(np.mean((np.abs(omega) > max_turn_rad_s) |
                            (np.abs(accel) > max_accel_ms2)))
    omega = np.clip(omega, -max_turn_rad_s, max_turn_rad_s)
    accel = np.clip(accel, -max_accel_ms2, max_accel_ms2)

    # Explicit forward integration; the closed form is singular as omega -> 0.
    east = np.zeros(n)
    north = np.zeros(n)
    t = np.zeros(n)
    remaining = horizon.astype(np.float64)
    n_steps = int(np.ceil(remaining.max() / STEP_S))
    for _ in range(n_steps):
        step = np.clip(remaining - t, 0.0, STEP_S)
        v = np.maximum(v0 + accel * t, 0.0)          # vessels do not reverse
        th = th0 + omega * t
        east += v * np.sin(th) * step
        north += v * np.cos(th) * step
        t += step
    return np.stack([east / 1000.0, north / 1000.0], axis=1), clamped


def evaluate(d, sel, turn_deg_min, accel):
    pred, clamped = ctra_predict(
        d["X"][sel], d["M"][sel], d["horizon"][sel],
        np.radians(turn_deg_min) / 60.0, accel)
    err = displacement_error_km(pred, d["anchor_lat"][sel], d["anchor_lon"][sel],
                                d["target_lat"][sel], d["target_lon"][sel])
    return summarize(err), clamped


def main():
    d = np.load(SAMPLES)
    va, te = d["split"] == 1, d["split"] == 2

    best = None
    grid = []
    for turn in TURN_GRID_DEG_MIN:
        for acc in ACCEL_GRID_MS2:
            res, _ = evaluate(d, va, turn, acc)
            grid.append({"turn_deg_min": turn, "accel_m_s2": acc,
                         "val_median_km": round(res["median_km"], 4)})
            if best is None or res["median_km"] < best[0]:
                best = (res["median_km"], turn, acc)
    _, turn, acc = best
    print(f"[ctra] validation-selected turn clamp {turn} deg/min, "
          f"accel clamp {acc} m/s^2")

    res, clamped = evaluate(d, te, turn, acc)
    out = {
        "name": "ctra", "arch": "motion_model", "test": res,
        "selected_on": "validation split",
        "max_turn_deg_per_min": turn, "max_accel_m_s2": acc,
        "clamp_fraction": round(clamped, 4), "step_seconds": STEP_S,
        "val_grid": grid,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ctra.json").write_text(json.dumps(out, indent=2))
    print(f"[ctra] TEST median {res['median_km']:.3f} mean {res['mean_km']:.3f} "
          f"p90 {res['p90_km']:.3f} km  (clamped {clamped:.1%} of windows)")


if __name__ == "__main__":
    main()
