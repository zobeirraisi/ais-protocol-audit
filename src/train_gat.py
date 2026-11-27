"""Train and evaluate the GATransformer comparator on this paper's splits.

GATransformer needs its own trainer rather than sharing `train_traisformer.py`,
because it is a different kind of predictor: a direct multi-step regressor
trained with mean squared error, not an autoregressive classifier over a
four-hot vocabulary. Forcing it into the other trainer would mean decoding it
iteratively, which is the variant its own authors ablate and reject
("SSI-Prediction"), and scoring it under a best-of-16 oracle it never asks for.
It is therefore reported single-shot, which is also how this paper's own encoder
is reported, and the two are directly comparable.

Reported for every run:

  ADE, FDE          the source's metrics, over the full 3 h horizon and at its
                    final step;
  1 h / 2 h / 3 h   mean displacement error at the horizons the rest of the
                    paper uses, so this comparator sits in the same tables as
                    the other three.

Neighbour arms, selected by `neighbor_source`, all sharing one side-car:

  all       every vessel really co-present, which is what a deployed system
            observes. The default.
  split     only vessels from the window's own split: the strict reading of
            vessel-disjointness. This also *thins* the neighbourhood, and
            unequally -- a training window keeps about 70% of its neighbours, a
            test window about 13% -- so it cannot be read on its own.
  density   all traffic, thinned at random to the retention rate `split`
            produces on that same split. The control: `split` against `density`
            differs only in which vessels are visible, not how many.

Usage:
    python src/train_gat.py --config experiments/configs/gat_mmsi.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from model_gatransformer import GATransformer
from model_traisformer import haversine_km

REPO_ROOT = Path(__file__).resolve().parents[1]
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR  # corpus-aware (AIS_CORPUS)
from r1_common import atomic_write_json, limit_split, save_perwindow
HORIZON_STEPS = {"1h": 6, "2h": 12, "3h": 18}
KM_PER_DEG_LAT = 111.195
SOG_KM_PER_STEP = 1.852 / 6.0        # 1 knot over a 10-minute step


def summarize(err_km):
    e = np.asarray(err_km, dtype=np.float64)
    return {"mean_km": float(e.mean()), "median_km": float(np.median(e)),
            "p90_km": float(np.percentile(e, 90)), "n": int(e.size)}


def build_inputs(seq, n_ctx, device):
    """Split a window into model inputs and ground truth.

    Positions are carried as east/north kilometres from the *anchor*, the last
    observed report, which is the natural origin for a forecast and keeps the
    regression target centred. Absolute coordinates are kept alongside because
    the waterway-distance feature needs them.
    """
    lat, lon = seq[..., 0], seq[..., 1]
    anchor = seq[:, n_ctx - 1, :2]                                # [N,2] lat/lon
    km_lon = KM_PER_DEG_LAT * torch.cos(torch.deg2rad(anchor[:, 0]))
    east = (lon - anchor[:, 1:2]) * km_lon[:, None]
    north = (lat - anchor[:, 0:1]) * KM_PER_DEG_LAT
    km = torch.stack([east, north], dim=-1)                       # [N,T,2]

    cog = torch.deg2rad(seq[..., 3])
    kin = torch.stack([seq[..., 2] / 10.0, torch.cos(cog), torch.sin(cog)], dim=-1)
    return (km[:, :n_ctx].contiguous(), kin[:, :n_ctx].contiguous(),
            seq[:, :n_ctx, :2].contiguous(), km[:, n_ctx:].contiguous(),
            anchor.contiguous(), seq[:, n_ctx:, :2].contiguous())


def load_side(cfg, win_split, device):
    """Neighbour tensors and intersection nodes under the configured arm."""
    d = np.load(WINDOWS_DIR / cfg["neighbors"])
    feat, code = d["nbr_feat"], d["nbr_split"]
    mask = code >= -1                                             # -2 = empty slot
    source = cfg.get("neighbor_source", "all")
    if source == "split":
        mask &= code == win_split[:, None, None]
    elif source == "density":
        strict = mask & (code == win_split[:, None, None])
        rng = np.random.default_rng(cfg.get("density_seed", 0))
        keep = np.zeros_like(mask)
        for c in np.unique(win_split):
            sel = win_split == c
            rate = strict[sel].sum() / max(1, mask[sel].sum())
            keep[sel] = rng.random(mask[sel].shape) < rate
        mask &= keep
    elif source != "all":
        raise SystemExit(f"unknown neighbor_source '{source}'")
    return (torch.from_numpy(np.ascontiguousarray(feat)).to(device),
            torch.from_numpy(mask).to(device),
            torch.from_numpy(d["intersections"]).to(device))


@torch.no_grad()
def evaluate(model, parts, nbr, mask, anchor, truth_ll, batch):
    """Per-step haversine error in km, [N, n_pred]."""
    model.eval()
    ctx_km, ctx_kin, ctx_ll, _ = parts
    out = np.empty((len(ctx_km), model.n_pred), dtype=np.float32)
    for i in range(0, len(ctx_km), batch):
        s = slice(i, i + batch)
        pred = model(ctx_km[s], ctx_kin[s], ctx_ll[s], nbr[s], mask[s]).float()
        a = anchor[s]
        km_lon = KM_PER_DEG_LAT * torch.cos(torch.deg2rad(a[:, 0]))
        p_lat = a[:, 0:1] + pred[..., 1] / KM_PER_DEG_LAT
        p_lon = a[:, 1:2] + pred[..., 0] / km_lon[:, None]
        t = truth_ll[s]
        out[s] = haversine_km(p_lat, p_lon, t[..., 0], t[..., 1]).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    wcfg = json.loads((WINDOWS_DIR / "TF_CONFIG.json").read_text())
    n_ctx, n_tgt = wcfg["context_steps"], wcfg["target_steps"]
    d = np.load(WINDOWS_DIR / cfg["windows"])
    seq = torch.from_numpy(d["seq"]).to(device)
    split = limit_split(d["split"], cfg)

    nbr_all, mask_all, intersections = load_side(cfg, split, device)
    ctx_km, ctx_kin, ctx_ll, tgt_km, anchor, truth_ll = build_inputs(seq, n_ctx, device)

    def take(c):
        m = torch.from_numpy(split == c).to(device)
        return ((ctx_km[m], ctx_kin[m], ctx_ll[m], tgt_km[m]),
                nbr_all[m], mask_all[m], anchor[m], truth_ll[m])
    tr, va, te = take(0), take(1), take(2)
    print(f"[{cfg['name']}] train {len(tr[0][0]):,} val {len(va[0][0]):,} "
          f"test {len(te[0][0]):,} windows", flush=True)
    print(f"[{cfg['name']}] neighbour slots filled " + ", ".join(
        f"{n} {float(s[2].float().mean()):.1%}" for n, s in
        (("train", tr), ("val", va), ("test", te)))
        + f" (source: {cfg.get('neighbor_source', 'all')})", flush=True)

    model = GATransformer(
        n_pred=n_tgt, obs_len=n_ctx, intersections=intersections,
        d_model=cfg["d_model"], n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
        ff=cfg["ff"], dropout=cfg["dropout"], ffn_layers=cfg.get("ffn_layers", 2),
        gat_heads=cfg.get("gat_heads", 4),
        use_intersections=cfg.get("use_intersections", True),
        spatial=cfg.get("spatial", True), temporal=cfg.get("temporal", True),
        iterative=cfg.get("iterative", False)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['name']}] {n_params/1e6:.2f}M parameters, "
          f"{model.d_in} input features", flush=True)

    teacher_forcing = cfg.get("ssi_teacher", True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n, bs, epochs = len(tr[0][0]), cfg["batch_size"], cfg["epochs"]
    eb = cfg["eval_batch_size"]
    best = {"score": float("inf"), "epoch": -1, "state": None}
    history = []
    # At the source's learning rate the deeper arms can diverge late in training
    # (the 4-layer sweep arm went non-finite around epoch 90). The side-car and
    # window tensors are finite and bounded, so this is optimiser divergence,
    # not bad data. A non-finite step is dropped rather than applied: applying
    # it poisons every weight, after which the run is dead and any epoch that
    # follows is wasted. Dropped steps are counted and reported, so a run that
    # only survived by discarding half its updates cannot be read as a clean one.
    n_skipped = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, n_used = 0.0, 0
        for i in range(0, n, bs):
            sel = perm[i:i + bs]
            (a, b, c, y), nb, mk = tr[0], tr[1], tr[2]
            # The teacher is ignored unless the model decodes iteratively. With
            # it, each step is conditioned on the true history; without it, on
            # the model's own rollout, which is what evaluation does. The source
            # does not say which it uses, so `ssi_teacher` selects it and the
            # choice is made on validation error rather than assumed.
            # Evaluation passes no teacher either way.
            pred = model(a[sel], b[sel], c[sel], nb[sel], mk[sel],
                         teacher=y[sel] if teacher_forcing else None)
            # Source Eq. (10): mean squared displacement between the predicted
            # and true positions, in kilometres on the ground.
            loss = ((pred - y[sel]) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not (torch.isfinite(loss) and torch.isfinite(gn)):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            # Averaged over the samples that actually contributed. Dividing by
            # the epoch's full sample count instead would make a run that
            # dropped most of its updates report a near-zero training loss --
            # the opposite of what it is doing -- and that number is the first
            # thing anyone reads in the log.
            tot += loss.item() * len(sel)
            n_used += len(sel)

        ve = evaluate(model, va[0], va[1], va[2], va[3], va[4], eb)
        ade = float(ve.mean())
        if ade < best["score"]:
            best = {"score": ade, "epoch": ep,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        history.append({"epoch": ep, "train_mse": tot / max(1, n_used), "val_ade_km": ade,
                        "val_fde_km": float(ve[:, -1].mean())})
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  ep {ep:03d} train_mse {tot/max(1, n_used):8.3f} val_ade {ade:.3f} "
                  f"val_fde {ve[:, -1].mean():.3f} km", flush=True)

    train_minutes = round((time.time() - t0) / 60, 2)
    model.load_state_dict(best["state"])
    e = evaluate(model, te[0], te[1], te[2], te[3], te[4], eb)

    result = {
        "name": cfg["name"], "model": "gatransformer", "config": cfg,
        "windows": cfg["windows"], "neighbors": cfg["neighbors"],
        "neighbor_source": cfg.get("neighbor_source", "all"),
        "n_params": n_params, "n_input_features": model.d_in,
        "train_minutes": train_minutes, "n_skipped_steps": n_skipped,
        "n_train": len(tr[0][0]), "n_val": len(va[0][0]), "n_test": len(te[0][0]),
        "selection": {"epoch": best["epoch"], "val_ade_km": best["score"]},
        "neighbor_occupancy": {n_: float(s[2].float().mean()) for n_, s in
                               (("train", tr), ("val", va), ("test", te))},
        "history": history,
        "ade_fde": {"ade_km": float(e.mean()), "fde_km": float(e[:, -1].mean())},
        "test": {h: summarize(e[:, s - 1]) for h, s in HORIZON_STEPS.items()},
    }
    print(f"  ADE {result['ade_fde']['ade_km']:.3f}  "
          f"FDE {result['ade_fde']['fde_km']:.3f} km", flush=True)
    for h in HORIZON_STEPS:
        print(f"  {h}: {result['test'][h]['mean_km']:.3f} km", flush=True)
    print(f"  selected epoch {best['epoch']} (val ADE {best['score']:.3f})", flush=True)
    if n_skipped:
        print(f"  !! {n_skipped} non-finite steps dropped", flush=True)

    # Per-window test errors (revision R2: encounter-type and maneuver breakdowns),
    # written before the result JSON, which the queue reads as "done".
    if cfg.get("save_per_window"):
        te_idx = np.flatnonzero(split == 2)
        save_perwindow(RESULTS_DIR, cfg["name"], test_index=te_idx,
                       mmsi=d["mmsi"][te_idx], anchor_t=d["anchor_t"][te_idx],
                       greedy=e.astype(np.float32))
    out = RESULTS_DIR / f"{cfg['name']}.json"
    atomic_write_json(out, result)
    print(f"[{cfg['name']}] -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
