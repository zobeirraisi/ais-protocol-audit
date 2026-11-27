"""Recurrent displacement baseline for the revision-R1 spatial-encoding test.

Reviewer 5 asked for models "explicitly designed to generalize, e.g. using
relative positions or SOG/COG rather than absolute coordinates, as often done in
the literature, including the cited benchmark". This is that model in its most
common form: an LSTM encoder over the context, reading per-step displacement
(east/north km since the previous step), speed and course, and a linear head
that emits the 18 future positions as offsets from the anchor in one shot. Its
input never contains an absolute coordinate, so it is translation invariant by
construction: a held-out region cannot present it with an unseen token.

Same windows, splits, horizons and haversine metric as `train_ours_tf.py`;
checkpoint selected on validation error averaged over the 1/2/3-h horizons.

Usage:
    python src/r1_train_seq2seq.py --config experiments/configs_r1/dma/s2s_vessel_s42.yaml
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
from r1_common import atomic_write_json, limit_split, save_perwindow
from train_ours_tf import HORIZON_STEPS, SOG_NORM_KNOTS, enu_km
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR  # corpus-aware (AIS_CORPUS)


def build_inputs(seq, n_ctx):
    """[N,36,4] -> X [N,ctx,5] (dE, dN, sog, cos, sin), Y [N,tgt,2] offsets, anchor."""
    lat0, lon0 = seq[:, n_ctx - 1, 0], seq[:, n_ctx - 1, 1]
    e, n = enu_km(seq[:, :, 0], seq[:, :, 1], lat0[:, None], lon0[:, None])
    de = np.diff(e[:, :n_ctx], axis=1, prepend=e[:, :1])
    dn = np.diff(n[:, :n_ctx], axis=1, prepend=n[:, :1])
    cog = np.radians(seq[:, :n_ctx, 3])
    X = np.stack([de, dn, seq[:, :n_ctx, 2] / SOG_NORM_KNOTS, np.cos(cog), np.sin(cog)],
                 axis=2).astype(np.float32)
    Y = np.stack([e[:, n_ctx:], n[:, n_ctx:]], axis=2).astype(np.float32)
    return X, Y, lat0, lon0


class Seq2SeqLSTM(nn.Module):
    def __init__(self, d_in, hidden, layers, n_tgt, dropout):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_tgt * 2))
        self.n_tgt = n_tgt

    def forward(self, x):
        h, _ = self.lstm(self.inp(x))
        return self.head(h[:, -1]).view(-1, self.n_tgt, 2)


@torch.no_grad()
def predict(model, X, batch=8192):
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


def step_errors(pred, seq_tgt, lat0, lon0):
    """Haversine error [N, tgt] of predicted offsets against the true positions."""
    n, t = pred.shape[:2]
    e = displacement_error_km(pred.reshape(-1, 2), np.repeat(lat0, t), np.repeat(lon0, t),
                              seq_tgt[:, :, 0].reshape(-1), seq_tgt[:, :, 1].reshape(-1))
    return e.reshape(n, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    wcfg = json.loads((WINDOWS_DIR / "TF_CONFIG.json").read_text())
    n_ctx, n_tgt = wcfg["context_steps"], wcfg["target_steps"]
    d = np.load(WINDOWS_DIR / cfg["windows"])
    seq, split = d["seq"].astype(np.float64), limit_split(d["split"], cfg)
    X, Y, lat0, lon0 = build_inputs(seq, n_ctx)
    part = {c: split == c for c in (0, 1, 2)}
    Xt = {c: torch.from_numpy(X[m]).to(device) for c, m in part.items()}
    Yt = {c: torch.from_numpy(Y[m]).to(device) for c, m in part.items()}
    print(f"[{cfg['name']}] train {part[0].sum():,} val {part[1].sum():,} "
          f"test {part[2].sum():,} windows", flush=True)

    model = Seq2SeqLSTM(X.shape[2], cfg["hidden"], cfg["layers"], n_tgt, cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['name']}] {n_params/1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.SmoothL1Loss()
    hj = [s - 1 for s in HORIZON_STEPS.values()]

    def errors(c):
        m = part[c]
        return step_errors(predict(model, Xt[c]), seq[m][:, n_ctx:], lat0[m], lon0[m])

    n, bs = int(part[0].sum()), cfg["batch_size"]
    best = {"score": float("inf"), "epoch": -1, "state": None}
    history, t0 = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = loss_fn(model(Xt[0][idx]), Yt[0][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        ve = errors(1)
        score = float(ve[:, hj].mean())
        history.append({"epoch": ep, "train_huber": tot / n, "val_score_km": score})
        if score < best["score"]:
            best = {"score": score, "epoch": ep,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(f"  ep {ep:02d} train_huber {tot/n:.4f} val {score:.3f} km "
              f"(1h {ve[:, 5].mean():.2f})", flush=True)

    model.load_state_dict(best["state"])
    te = errors(2)
    result = {"name": cfg["name"], "model": "seq2seq_lstm", "config": cfg,
              "windows": cfg["windows"], "n_params": n_params,
              "train_minutes": round((time.time() - t0) / 60, 2),
              "n_train": n, "n_val": int(part[1].sum()), "n_test": int(part[2].sum()),
              "selection": {"epoch": best["epoch"], "val_score_km": best["score"]},
              "history": history,
              "test": {h: summarize(te[:, s - 1]) for h, s in HORIZON_STEPS.items()},
              "ade_fde": {"ade_km": float(te.mean()), "fde_km": float(te[:, -1].mean())}}
    if cfg.get("save_per_window"):
        te_idx = np.flatnonzero(part[2])
        save_perwindow(RESULTS_DIR, cfg["name"], test_index=te_idx, mmsi=d["mmsi"][te_idx],
                       anchor_t=d["anchor_t"][te_idx], err=te.astype(np.float32))
    out = RESULTS_DIR / f"{cfg['name']}.json"
    atomic_write_json(out, result)
    print(f"[{cfg['name']}] TEST " + " ".join(
        f"{h} {result['test'][h]['mean_km']:.3f}" for h in HORIZON_STEPS) + f" -> {out.name}",
        flush=True)


if __name__ == "__main__":
    main()
