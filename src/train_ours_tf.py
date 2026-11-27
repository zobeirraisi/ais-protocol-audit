"""Train this paper's encoder on the TrAISformer-protocol windows.

Same window file, same splits, same horizons and same haversine metric as
`train_traisformer.py`, so the two systems differ only in the model. Context is
the 18 resampled reports (3 h) preceding the anchor; the head is conditioned on
the horizon, so one model covers 1 h, 2 h and 3 h and each window contributes
three training targets.

Constant-velocity baselines are evaluated on the identical windows: `cv_sog`
propagates the anchor's reported speed and course, `cv_fd` the finite-difference
velocity over the last resampling step.

Usage:
    python src/train_ours_tf.py --config experiments/configs/ours_tf_mmsi.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from baselines import displacement_error_km, summarize
from model import AISTrajModel
from r1_common import atomic_write_json, limit_split, save_perwindow

REPO_ROOT = Path(__file__).resolve().parents[1]
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR  # corpus-aware (AIS_CORPUS)

EARTH_RADIUS_M = 6_371_000.0
KNOTS_TO_MS = 0.514444
SOG_NORM_KNOTS = 20.0            # matches windows.CONFIG, so features are on the same scale
HORIZON_STEPS = {"1h": 6, "2h": 12, "3h": 18}


def enu_km(lat, lon, lat0, lon0):
    """Equirectangular local ENU offset in km; mirrors windows.enu_km."""
    east = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_RADIUS_M
    north = np.radians(lat - lat0) * EARTH_RADIUS_M
    return east / 1000.0, north / 1000.0


def build_tensors(seq, wcfg):
    """[N,36,4] lat/lon/sog/cog -> features, per-horizon targets and CV baselines."""
    n_ctx = wcfg["context_steps"]
    step_s = wcfg["resample_seconds"]
    ctx = seq[:, :n_ctx]
    lat0, lon0 = seq[:, n_ctx - 1, 0], seq[:, n_ctx - 1, 1]        # anchor = last context report
    e, n_ = enu_km(ctx[:, :, 0], ctx[:, :, 1], lat0[:, None], lon0[:, None])
    dt_s = (np.arange(n_ctx) - (n_ctx - 1)) * float(step_s)        # <= 0, seconds
    cog = np.radians(ctx[:, :, 3])
    X = np.stack([e, n_,
                  np.broadcast_to(dt_s / 60.0, e.shape),
                  ctx[:, :, 2] / SOG_NORM_KNOTS,
                  np.cos(cog), np.sin(cog)], axis=2).astype(np.float32)
    T = np.broadcast_to(dt_s, (len(seq), n_ctx)).astype(np.float32).copy()
    M = np.ones((len(seq), n_ctx), dtype=np.float32)

    # Constant-velocity references, computed once per window and reused per horizon.
    v = ctx[:, -1, 2] * KNOTS_TO_MS
    c0 = np.radians(ctx[:, -1, 3])
    unit_sog = np.stack([v * np.sin(c0), v * np.cos(c0)], axis=1) / 1000.0   # km/s
    de = e[:, -1] - e[:, -2]
    dn = n_[:, -1] - n_[:, -2]
    unit_fd = np.stack([de, dn], axis=1) / float(step_s)                     # km/s

    per_h = {}
    for hname, hstep in HORIZON_STEPS.items():
        j = n_ctx + hstep - 1
        h = float(hstep * step_s)
        te, tn = enu_km(seq[:, j, 0], seq[:, j, 1], lat0, lon0)
        per_h[hname] = {
            "target": np.stack([te, tn], axis=1).astype(np.float32),
            "target_lat": seq[:, j, 0].astype(np.float64),
            "target_lon": seq[:, j, 1].astype(np.float64),
            "horizon": np.full(len(seq), h, dtype=np.float32),
            "cv_sog": (unit_sog * h).astype(np.float32),
            "cv_fd": (unit_fd * h).astype(np.float32),
        }
    return X, T, M, lat0.astype(np.float64), lon0.astype(np.float64), per_h


@torch.no_grad()
def predict(model, X, T, M, horizon, batch=8192):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        s = slice(i, i + batch)
        out.append(model(X[s], T[s], M[s], horizon[s]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    wcfg = json.loads((WINDOWS_DIR / "TF_CONFIG.json").read_text())
    d = np.load(WINDOWS_DIR / cfg["windows"])
    seq, split = d["seq"].astype(np.float64), limit_split(d["split"], cfg)
    X, T, M, alat, alon, per_h = build_tensors(seq, wcfg)

    hnames = list(HORIZON_STEPS)
    dev = {}
    for code, name in [(0, "train"), (1, "val"), (2, "test")]:
        m = split == code
        # Each window contributes one sample per horizon; the head is horizon
        # conditioned, so all three are trained and evaluated by one model.
        dev[name] = {
            "X": torch.from_numpy(np.concatenate([X[m]] * len(hnames))).to(device),
            "T": torch.from_numpy(np.concatenate([T[m]] * len(hnames))).to(device),
            "M": torch.from_numpy(np.concatenate([M[m]] * len(hnames))).to(device),
            "target": torch.from_numpy(np.concatenate([per_h[h]["target"][m] for h in hnames])).to(device),
            "horizon": torch.from_numpy(np.concatenate([per_h[h]["horizon"][m] for h in hnames])).to(device),
            "mask": m,
        }
    print(f"[{cfg['name']}] windows train {int((split==0).sum()):,} "
          f"val {int((split==1).sum()):,} test {int((split==2).sum()):,} "
          f"({len(hnames)} horizons each)", flush=True)

    def horizon_errors(model, name):
        """Per-window error for each horizon: {h: [n_windows] km}."""
        m = dev[name]["mask"]
        out = {}
        for h in hnames:
            hz = torch.from_numpy(per_h[h]["horizon"][m]).to(device)
            Xs, Ts, Ms = (torch.from_numpy(a[m]).to(device) for a in (X, T, M))
            pred = predict(model, Xs, Ts, Ms, hz)
            out[h] = displacement_error_km(
                pred, alat[m], alon[m], per_h[h]["target_lat"][m], per_h[h]["target_lon"][m])
        return out

    def eval_horizons(model, name):
        return {h: summarize(e) for h, e in horizon_errors(model, name).items()}

    model = AISTrajModel(
        X.shape[2], pe_mode=cfg["pe_mode"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], ff=cfg["ff"],
        dropout=cfg["dropout"], max_tokens=X.shape[1],
        arch=cfg.get("arch", "transformer"),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.SmoothL1Loss()

    tr = dev["train"]
    n, bs = len(tr["X"]), cfg["batch_size"]
    best, best_state, best_epoch = float("inf"), None, -1
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = model(tr["X"][idx], tr["T"][idx], tr["M"][idx], tr["horizon"][idx])
            loss = loss_fn(pred, tr["target"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        v = eval_horizons(model, "val")
        score = float(np.mean([v[h]["mean_km"] for h in hnames]))
        print(f"  ep {ep:02d} train_huber {tot/n:.4f}  val mean km " +
              " ".join(f"{h} {v[h]['mean_km']:.3f}" for h in hnames) +
              f"  (score {score:.3f})", flush=True)
        if score < best:
            best, best_epoch = score, ep
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    m_te = split == 2
    result = {
        "name": cfg["name"], "model": "ours", "config": cfg,
        "windows": cfg["windows"], "pe_mode": cfg["pe_mode"],
        "arch": cfg.get("arch", "transformer"),
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch, "val_score_km": best,
        "train_minutes": round((time.time() - t0) / 60, 2),
        "n_train": int((split == 0).sum()), "n_val": int((split == 1).sum()),
        "n_test": int(m_te.sum()),
        "val": eval_horizons(model, "val"),
        "test": eval_horizons(model, "test"),
        "baselines_test": {},
    }
    for bname in ("cv_sog", "cv_fd"):
        result["baselines_test"][bname] = {
            h: summarize(displacement_error_km(
                per_h[h][bname][m_te], alat[m_te], alon[m_te],
                per_h[h]["target_lat"][m_te], per_h[h]["target_lon"][m_te]))
            for h in hnames}

    if cfg.get("save_per_window"):
        te_idx = np.flatnonzero(m_te)
        e = horizon_errors(model, "test")
        save_perwindow(RESULTS_DIR, cfg["name"], test_index=te_idx,
                       mmsi=d["mmsi"][te_idx], anchor_t=d["anchor_t"][te_idx],
                       horizons=np.array(hnames),
                       err=np.stack([e[h] for h in hnames], axis=1).astype(np.float32))
    out = RESULTS_DIR / f"{cfg['name']}.json"
    atomic_write_json(out, result)
    print(f"[{cfg['name']}] TEST mean km " +
          " ".join(f"{h} {result['test'][h]['mean_km']:.3f}" for h in hnames) +
          " | CV-sog " +
          " ".join(f"{h} {result['baselines_test']['cv_sog'][h]['mean_km']:.3f}" for h in hnames) +
          f" -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
