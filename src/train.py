"""Config-driven trainer + evaluator for the C2 validation sprint.

Trains one PE arm on the MMSI-disjoint train split, early-stops on val, reports
haversine displacement error (km) on the held-out test split, and writes a
results JSON alongside the constant-velocity baselines for direct comparison.

Usage:
    python src/train.py --config experiments/configs/time_rope.yaml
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
from model import AISTrajModel, load_pretrained

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = REPO_ROOT / "data" / "processed" / "windows" / "samples.npz"
RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def load_split(d, code, device):
    m = d["split"] == code
    to = lambda a: torch.from_numpy(a[m]).to(device)
    return {
        "X": to(d["X"]), "T": to(d["T"]), "M": to(d["M"]),
        "target": to(d["target"]), "horizon": to(d["horizon"]),
        "anchor_lat": d["anchor_lat"][m], "anchor_lon": d["anchor_lon"][m],
        "target_lat": d["target_lat"][m], "target_lon": d["target_lon"][m],
        "cv_sog": d["cv_sog"][m], "cv_fd": d["cv_fd"][m],
    }


@torch.no_grad()
def predict(model, split, batch=8192):
    model.eval()
    out = []
    for i in range(0, len(split["X"]), batch):
        sl = slice(i, i + batch)
        out.append(model(split["X"][sl], split["T"][sl], split["M"][sl],
                         split["horizon"][sl]).cpu().numpy())
    return np.concatenate(out)


def eval_split(pred_off, split):
    return summarize(displacement_error_km(
        pred_off, split["anchor_lat"], split["anchor_lon"],
        split["target_lat"], split["target_lon"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # `samples` lets one config point at an alternative window corpus built by
    # windows.py --out (the 2 h / 3 h horizon corpora of the longer-horizon PE
    # ablation). Defaults to the canonical 1 h corpus.
    samples = SAMPLES if not cfg.get("samples") else SAMPLES.parent / cfg["samples"]
    d = dict(np.load(samples))
    # Confound control: zero out named feature columns so the encoder can only
    # learn temporal spacing from the positional encoding, not from an input
    # feature (e.g. drop_features:[2] removes dt_min). Isolates the C1 claim.
    drop = cfg.get("drop_features", [])
    if drop:
        d["X"] = d["X"].copy()
        d["X"][:, :, drop] = 0.0
        print(f"[{cfg['name']}] zeroed feature cols {drop}", flush=True)
    n_feat = d["X"].shape[2]
    tr = load_split(d, 0, device)
    va = load_split(d, 1, device)
    te = load_split(d, 2, device)

    # Label-efficiency budget: keep only `label_budget` training samples. The
    # subset is fixed by seed, so from-scratch and pretrained-init runs at the
    # same budget train on identical labels (fair comparison).
    budget = cfg.get("label_budget")
    if budget and budget < len(tr["X"]):
        sub = np.random.default_rng(cfg["seed"]).choice(len(tr["X"]), budget, replace=False)
        sub = torch.from_numpy(sub).to(device)
        for k in ("X", "T", "M", "target", "horizon"):
            tr[k] = tr[k][sub]
    print(f"[{cfg['name']}] train {len(tr['X']):,} val {len(va['X']):,} test {len(te['X']):,}", flush=True)

    model = AISTrajModel(
        n_feat, pe_mode=cfg["pe_mode"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], ff=cfg["ff"], dropout=cfg["dropout"],
        max_tokens=d["X"].shape[1], arch=cfg.get("arch", "transformer"),
        cat=bool(cfg.get("pretrained_cat")),
    ).to(device)

    # Warm-start the encoder from pretraining (masked, contrastive, joint, or a
    # concatenated pair for the Cat arm).
    src = load_pretrained(model, cfg, REPO_ROOT, device)
    if src:
        print(f"[{cfg['name']}] loaded pretrained encoder {src}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.SmoothL1Loss()  # Huber on ENU km (robust to turning-vessel tails)

    n = len(tr["X"])
    bs = cfg["batch_size"]
    best_val, best_state, best_epoch = float("inf"), None, -1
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
        val = eval_split(predict(model, va), va)
        print(f"  ep {ep:02d} train_huber {tot/n:.4f}  val_median {val['median_km']:.3f} "
              f"val_mean {val['mean_km']:.3f} km", flush=True)
        if val["median_km"] < best_val:
            best_val, best_epoch = val["median_km"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test = eval_split(predict(model, te), te)
    val_final = eval_split(predict(model, va), va)

    # constant-velocity baselines on the same test split (computed once, arm-independent)
    cv = {name: eval_split(te[name], te) for name in ("cv_sog", "cv_fd")}

    result = {
        "name": cfg["name"], "pe_mode": cfg["pe_mode"],
        "arch": cfg.get("arch", "transformer"), "config": cfg,
        "label_budget": budget, "pretrained": cfg.get("pretrained") or cfg.get("pretrained_cat"),
        "n_train_used": len(tr["X"]),
        "best_epoch": best_epoch, "train_minutes": round((time.time() - t0) / 60, 2),
        "n_params": sum(p.numel() for p in model.parameters()),
        "val": val_final, "test": test, "baselines_test": cv,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{cfg['name']}.json"
    out.write_text(json.dumps(result, indent=2))

    # Opt-in: persist the selected checkpoint so the trained predictor can be
    # reloaded for qualitative inspection without retraining. No effect on the
    # reported metrics; omitted from every config used for the ablations.
    if cfg.get("save_ckpt"):
        ck = REPO_ROOT / cfg["save_ckpt"]
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "cfg": cfg, "n_feat": n_feat,
                    "max_tokens": int(d["X"].shape[1])}, ck)
        print(f"[{cfg['name']}] saved checkpoint -> {ck}", flush=True)
    print(f"[{cfg['name']}] TEST median {test['median_km']:.3f} mean {test['mean_km']:.3f} "
          f"p90 {test['p90_km']:.3f} km | CV-sog median {cv['cv_sog']['median_km']:.3f} "
          f"mean {cv['cv_sog']['mean_km']:.3f} km -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
