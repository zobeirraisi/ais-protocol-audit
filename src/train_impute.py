"""Train and evaluate the gap-imputation comparators on this paper's splits.

Runs MGFormer, its no-graph ablation and this paper's encoder over the protocol
built by `windows_impute.py`, all on identical holes: the mask is a deterministic
function of window index, so every model reconstructs exactly the same missing
stretches and the comparison is not confounded by mask sampling. Linear
interpolation is scored on the same windows as the untrained reference.

Error is mean great-circle distance in kilometres over masked steps, reported
overall and at the gap's midpoint, where the observations on either side are
furthest away and a spatial prior should matter most.

Usage:
    python src/train_impute.py --config experiments/configs/mg_mmsi.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from model_mgformer import (POS_SCALE_KM, ImputeTransformer, MGFormer, article_loss,
                            build_features, gap_endpoints, imputation_loss,
                            linear_interpolation)
from model_traisformer import haversine_km

REPO_ROOT = Path(__file__).resolve().parents[1]
# Corpus-aware (AIS_CORPUS=dma|noaa); for dma these are the original paths.
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR
from r1_common import atomic_write_json, limit_split, save_perwindow


def to_latlon(pos, origin):
    """Normalized ENU offsets -> (lat, lon), inverting `build_features`."""
    lat0, lon0 = origin
    lat = lat0[:, None] + pos[..., 1] * POS_SCALE_KM / 110.574
    lon = lon0[:, None] + pos[..., 0] * POS_SCALE_KM / (
        111.320 * torch.cos(torch.deg2rad(lat0))[:, None])
    return lat, lon


def errors_km(pos, seq, origin, missing):
    """Per-masked-step great-circle error, same metric as the prediction audit."""
    lat, lon = to_latlon(pos, origin)
    e = haversine_km(lat, lon, seq[..., 0], seq[..., 1])
    return torch.where(missing, e, torch.full_like(e, float("nan")))


def summarize(err, missing, gap_steps):
    """err/missing: [N, T] on cpu. Overall mean plus the gap-midpoint mean."""
    flat = err[missing]
    # Position within the gap, 0 .. gap_steps-1, for the midpoint slice.
    rank = np.cumsum(missing, axis=1) - 1
    mid = missing & (rank == gap_steps // 2)
    return {"mean_km": float(np.mean(flat)), "median_km": float(np.median(flat)),
            "p90_km": float(np.percentile(flat, 90)),
            "midgap_mean_km": float(np.mean(err[mid])),
            "n_steps": int(flat.size), "n_windows": int(missing.shape[0])}


def build_model(cfg, n_nodes, edge_index, edge_weight, total_steps, device):
    kind = cfg["model"]
    common = dict(total_steps=total_steps, d_model=cfg["d_model"],
                  n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                  ff=cfg["ff"], dropout=cfg["dropout"])
    if kind in ("mgformer", "mgformer_nograph"):
        return MGFormer(n_nodes, edge_index, edge_weight,
                        d_graph=cfg.get("d_graph", 64),
                        ggnn_steps=cfg.get("ggnn_steps", 3),
                        graph=(kind == "mgformer"), **common).to(device)
    if kind == "ours":
        return ImputeTransformer(pe_mode=cfg.get("pe_mode", "index_learned"),
                                 **common).to(device)
    raise SystemExit(f"unknown model '{kind}'")


@torch.no_grad()
def evaluate(model, seq, feat, target, origin, missing, wp, entry, exit_, batch,
             gap_steps):
    model.eval()
    err = np.empty(missing.shape, dtype=np.float32)
    for i in range(0, len(seq), batch):
        s = slice(i, i + batch)
        pos, _ = model(feat[s], missing[s], wp[s], entry[s], exit_[s])
        e = errors_km(pos.float(), seq[s], (origin[0][s], origin[1][s]), missing[s])
        err[s] = e.float().cpu().numpy()
    m = missing.cpu().numpy()
    return summarize(np.nan_to_num(err), m, gap_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    w = np.load(WINDOWS_DIR / cfg["windows"])
    p = np.load(WINDOWS_DIR / cfg["protocol"])
    meta = json.loads((WINDOWS_DIR / f"IMPUTE_CONFIG_{cfg['tag']}.json").read_text())
    gap_steps, total_steps = meta["gap_steps"], meta["total_steps"]

    seq_all = torch.from_numpy(w["seq"]).to(device)
    split = limit_split(w["split"], cfg)
    miss_all = torch.from_numpy(p["missing"]).to(device)
    wp_all = torch.from_numpy(p["waypoint"].astype(np.int64)).to(device)
    edge_index = torch.from_numpy(p["edge_index"]).to(device)
    edge_weight = torch.from_numpy(p["edge_weight"]).to(device)
    n_nodes = len(p["centers"])

    feat_all, tgt_all, origin_all = build_features(seq_all, miss_all)
    entry_all, exit_all = gap_endpoints(wp_all, miss_all)

    def part(code):
        m = torch.from_numpy(split == code).to(device)
        i = m.nonzero(as_tuple=True)[0]
        return dict(seq=seq_all[i], feat=feat_all[i], target=tgt_all[i],
                    origin=(origin_all[0][i], origin_all[1][i]),
                    missing=miss_all[i], wp=wp_all[i],
                    entry=entry_all[i], exit_=exit_all[i])

    tr, va, te = part(0), part(1), part(2)
    print(f"[{cfg['name']}] train {len(tr['seq']):,} val {len(va['seq']):,} "
          f"test {len(te['seq']):,} windows; graph {n_nodes} nodes "
          f"{len(edge_weight):,} edges ({meta['graph_source']})", flush=True)

    model = build_model(cfg, n_nodes, edge_index, edge_weight, total_steps, device)
    n_params = sum(x.numel() for x in model.parameters())
    print(f"[{cfg['name']}] {n_params/1e6:.2f}M parameters", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    n, bs, epochs = len(tr["seq"]), cfg["batch_size"], cfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * ((n + bs - 1) // bs))

    best = {"score": float("inf"), "epoch": -1, "state": None}
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            pos, motion = model(tr["feat"][j], tr["missing"][j], tr["wp"][j],
                                tr["entry"][j], tr["exit_"][j])
            if cfg.get("loss") == "article":
                loss, _ = article_loss(pos, motion, tr["target"][j], tr["missing"][j],
                                       alpha=cfg.get("alpha", 5.0))
            else:
                loss, _ = imputation_loss(pos, motion, tr["target"][j], tr["missing"][j],
                                          w_motion=cfg.get("w_motion", 0.5),
                                          w_consist=cfg.get("w_consist", 0.1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        v = evaluate(model, va["seq"], va["feat"], va["target"], va["origin"],
                     va["missing"], va["wp"], va["entry"], va["exit_"],
                     cfg["eval_batch_size"], gap_steps)
        if v["mean_km"] < best["score"]:
            best = {"score": v["mean_km"], "epoch": ep,
                    "state": {k: x.detach().cpu().clone()
                              for k, x in model.state_dict().items()}}
        history.append({"epoch": ep, "train_loss": tot / n, "val_mean_km": v["mean_km"]})
        print(f"  ep {ep:02d} loss {tot/n:.4f} val {v['mean_km']:.3f} km "
              f"(midgap {v['midgap_mean_km']:.3f})", flush=True)

    model.load_state_dict(best["state"])
    test = evaluate(model, te["seq"], te["feat"], te["target"], te["origin"],
                    te["missing"], te["wp"], te["entry"], te["exit_"],
                    cfg["eval_batch_size"], gap_steps)

    # Untrained reference on the identical holes.
    lin = linear_interpolation(te["target"], te["missing"])
    lin_err = errors_km(lin, te["seq"], te["origin"], te["missing"])
    lin_sum = summarize(np.nan_to_num(lin_err.float().cpu().numpy()),
                        te["missing"].cpu().numpy(), gap_steps)

    result = {"name": cfg["name"], "model": cfg["model"], "config": cfg,
              "protocol": meta, "n_params": n_params,
              "train_minutes": round((time.time() - t0) / 60, 2),
              "n_train": len(tr["seq"]), "n_val": len(va["seq"]),
              "n_test": len(te["seq"]),
              "selected_epoch": best["epoch"], "val_score": best["score"],
              "history": history, "test": test, "linear_interpolation": lin_sum}
    out = RESULTS_DIR / f"{cfg['name']}.json"
    if cfg.get("save_ckpt"):
        # Only the qualitative figure needs weights, so this is off by default.
        ck = REPO_ROOT / cfg["save_ckpt"]
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best["state"], "cfg": cfg, "protocol": meta}, ck)
    atomic_write_json(out, result)
    print(f"  test {test['mean_km']:.3f} km (midgap {test['midgap_mean_km']:.3f}) | "
          f"linear interpolation {lin_sum['mean_km']:.3f} km "
          f"(midgap {lin_sum['midgap_mean_km']:.3f})", flush=True)
    print(f"[{cfg['name']}] -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
