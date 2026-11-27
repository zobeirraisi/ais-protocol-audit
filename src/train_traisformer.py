"""Train and evaluate the four-hot published comparators on this paper's splits.

Three comparators share this trainer because they share a representation, a loss
and a decoder, and differ only in the mechanism each one's source claims:
TrAISformer (`model: traisformer`, the default), AISFormer (`model: aisformer`,
frequency-aware attention) and GATransformer (`model: gatransformer`, graph
attention over co-present traffic plus a waterway-intersection feature). Running
all three through identical training, checkpoint-selection and decoding code is
what makes them comparable.

GATransformer additionally reads a side-car of surrounding traffic built by
`neighbors_traisformer.py` and named by `neighbors:` in the config. Its
neighbours are frozen at the forecast origin, so nothing in that side-car
carries a future position; see `model_gatransformer`. Setting
`neighbor_source: split` restricts every window's neighbours to vessels from its
own split, which is the strict reading of vessel-disjointness and is run as an
explicit arm against the default of keeping all real traffic.

Test error is reported under three decoding protocols:

  best-of-16   the published protocol: draw 16 stochastic rollouts per test
               trajectory and keep the closest one to ground truth. This is an
               oracle selection; it needs the answer to pick the sample.
  greedy       one deterministic rollout, which is what a single-shot regression
               model such as this paper's encoder is compared against.
  mean-of-16   the average error of a single random draw, reported so the
               oracle's contribution can be read off directly.

A 57M-parameter model on this corpus overfits within a couple of epochs, so
checkpoint selection matters more than it usually would, and selecting on one
criterion would quietly handicap the others. Each protocol therefore gets the
checkpoint that is best for *it* on validation: validation cross-entropy, val
greedy error, and val best-of-N error are tracked separately every epoch and
three checkpoints are kept. The reported test number for each protocol comes
from its own selection, so no reported figure is depressed by a checkpoint
chosen to favour a different decoder.

Usage:
    python src/train_traisformer.py --config experiments/configs/tf_mmsi.yaml
    python src/train_traisformer.py --config experiments/configs/af_mmsi.yaml
    python src/train_traisformer.py --config experiments/configs/gat_mmsi.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from model_aisformer import AISFormer
try:  # GATransformer is trained by train_gat.py; its interface has moved on from
    # the four-hot one this file's `gatransformer` branch expects, so importing
    # it must not block the two comparators (TrAISformer, AISFormer) this file runs.
    from model_gatransformer import GATransformer, expand_neighbors
except ImportError:
    GATransformer = expand_neighbors = None
from model_traisformer import TrAISformer, build_codec, haversine_km
from r1_common import atomic_write_json, limit_split, save_perwindow

REPO_ROOT = Path(__file__).resolve().parents[1]
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR  # corpus-aware (AIS_CORPUS)
HORIZON_STEPS = {"1h": 6, "2h": 12, "3h": 18}


def build_model(cfg, n_bins, max_len, wcfg=None, intersections=None):
    """Instantiate the comparator named by `cfg['model']` (default TrAISformer)."""
    kind = cfg.get("model", "traisformer")
    common = dict(n_bins=n_bins, max_len=max_len, n_layers=cfg["n_layers"],
                  n_heads=cfg["n_heads"], dropout=cfg["dropout"],
                  embed_dims=tuple(cfg["embed_dims"]))
    # Published TrAISformer loss/decoder details (see model_traisformer); shared by
    # the two four-hot comparators, off unless the config asks for them.
    proto = dict(blur_n=cfg.get("blur_n", 0), blur_w=cfg.get("blur_w", 1.0),
                 top_k=cfg.get("top_k"), r_vicinity=cfg.get("r_vicinity"))
    if kind == "traisformer":
        return TrAISformer(**common, **proto)
    if kind == "aisformer":
        return AISFormer(n_modes=cfg.get("n_modes", 16),
                         decomp_kernel=cfg.get("decomp_kernel", 5),
                         d_freq=cfg.get("d_freq", 96), **common, **proto)
    if kind == "gatransformer":
        roi = wcfg["roi"]
        return GATransformer(
            codec_cfg={"lat_min": roi["lat_min"], "lon_min": roi["lon_min"],
                       "lat_bin_deg": wcfg["lat_bin_deg"],
                       "lon_bin_deg": wcfg["lon_bin_deg"]},
            intersections=intersections,
            d_spatial=cfg.get("d_spatial", 128),
            gat_heads=cfg.get("gat_heads", 4),
            n_inter_use=cfg.get("n_inter_use", 8),
            graph=cfg.get("graph", True),
            use_intersections=cfg.get("use_intersections", True), **common)
    raise SystemExit(f"unknown model '{kind}'")


def load_side(cfg, total_steps, win_split, device):
    """Surrounding-traffic side-car for GATransformer, or (None, None).

    Returns a dict of per-window tensors aligned to `total_steps` (neighbours
    frozen at the forecast origin) and the intersection-node coordinates.

    `neighbor_source` selects which co-present vessels a window may attend to:

      all      every vessel that was really there, which is what a deployed
               system observes. The default.
      split    only vessels from the window's own split -- the strict reading of
               vessel-disjointness. This *also* thins the neighbourhood, and
               unequally: a training window keeps most of its neighbours while a
               test window keeps roughly an eighth of them.
      density  all traffic, randomly thinned to the retention rate `split`
               produces on that same split. This is the control that separates
               the two effects: `split` against `density` differs only in *which*
               vessels are visible, not how many.
    """
    if not cfg.get("neighbors"):
        return None, None
    d = np.load(WINDOWS_DIR / cfg["neighbors"])
    feat = expand_neighbors(d["nbr_feat"], total_steps)            # [N,T,K,F]
    code = expand_neighbors(d["nbr_split"][..., None], total_steps)[..., 0]
    mask = code >= -1                                              # -2 = empty slot
    source = cfg.get("neighbor_source", "all")
    if source == "split":
        # Unassigned vessels (code -1) are dropped along with the rest.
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
    side = {"nbr": torch.from_numpy(np.ascontiguousarray(feat)).to(device),
            "nbr_mask": torch.from_numpy(mask).to(device)}
    inter = torch.from_numpy(d["intersections"]).to(device)
    return side, inter


def take(side, sel):
    """Index a side-car dict the same way the batch indexes the sequences."""
    return None if side is None else {k: v[sel] for k, v in side.items()}


def summarize(err_km):
    e = np.asarray(err_km, dtype=np.float64)
    return {"mean_km": float(e.mean()), "median_km": float(np.median(e)),
            "p90_km": float(np.percentile(e, 90)), "n": int(e.size)}


@torch.no_grad()
def val_loss(model, idx, batch, side=None):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        sl = slice(i, i + batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += model.loss(b, take(side, sl)).item() * len(b)
        n += len(b)
    return tot / n


@torch.no_grad()
def rollout_errors(model, codec, idx, truth_ll, n_ctx, n_steps, mode,
                   temperature, batch, n_samples=1, side=None, anchors=None):
    """Return [n_samples, N, n_steps] haversine error in km.

    `anchors` ([N, 2] lat/lon of each window's last context report) is needed
    only by the relative-position codec, which decodes offsets from it.
    """
    model.eval()
    out = np.empty((n_samples, len(idx), n_steps), dtype=np.float32)
    for s in range(n_samples):
        for i in range(0, len(idx), batch):
            ctx = idx[i:i + batch, :n_ctx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_bins = model.rollout(ctx, n_steps, mode=mode,
                                          temperature=temperature,
                                          side=take(side, slice(i, i + batch)))
            anc = None if anchors is None else anchors[i:i + batch]
            pred = codec.decode(pred_bins, anc)                  # [b, n_steps, 4]
            tgt = truth_ll[i:i + batch]                          # [b, n_steps, 2]
            err = haversine_km(pred[..., 0], pred[..., 1], tgt[..., 0], tgt[..., 1])
            out[s, i:i + batch] = err.float().cpu().numpy()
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
    seq = torch.from_numpy(d["seq"]).to(device)                  # [N, 36, 4]
    split = limit_split(d["split"], cfg)

    # Absolute four-hot bins (the published representation) unless the config
    # sets `position: relative` (revision R1, spatial-encoding test).
    codec = build_codec(cfg, wcfg)
    anchors_all = seq[:, n_ctx - 1, :2]
    idx_all = codec.encode(seq, anchors_all)
    va_anchor = anchors_all[split == 1]
    te_anchor = anchors_all[split == 2]
    tr = idx_all[split == 0]
    va = idx_all[split == 1]
    te = idx_all[split == 2]
    side_all, intersections = load_side(cfg, n_ctx + n_tgt, split, device)
    side_tr = take(side_all, split == 0)
    side_va = take(side_all, split == 1)
    side_te = take(side_all, split == 2)
    del side_all
    # Ground truth stays in continuous coordinates: the model is scored against
    # the real position, not against its own discretization of it.
    va_truth = seq[split == 1][:, n_ctx:, :2]
    te_truth = seq[split == 2][:, n_ctx:, :2]
    print(f"[{cfg['name']}] train {len(tr):,} val {len(va):,} test {len(te):,} windows",
          flush=True)

    model = build_model(cfg, codec.n_bins, n_ctx + n_tgt, wcfg, intersections).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['name']}] {n_params/1e6:.1f}M parameters", flush=True)
    if side_tr is not None:
        occ = {n: float(s["nbr_mask"].float().mean())
               for n, s in (("train", side_tr), ("val", side_va), ("test", side_te))}
        print(f"[{cfg['name']}] neighbour slots filled "
              + ", ".join(f"{n} {v:.1%}" for n, v in occ.items())
              + f" (source: {cfg.get('neighbor_source', 'all')})", flush=True)
        result_occupancy = occ
    else:
        result_occupancy = None

    # Positional embeddings and AISFormer's spectral gains are exempt from weight
    # decay. The gains scale the frequency branch as a whole, so decaying them
    # would quietly shrink the one mechanism that distinguishes that comparator.
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        exempt = p.ndim < 2 or "pos_emb" in n_ or ".gain_" in n_
        (no_decay if exempt else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95))

    n, bs, epochs = len(tr), cfg["batch_size"], cfg["epochs"]
    steps_per_epoch = (n + bs - 1) // bs
    total_steps = steps_per_epoch * epochs
    warmup = cfg.get("warmup_steps", 200)

    def lr_at(step):
        if step < warmup:
            return step / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))

    # One checkpoint per selection criterion (see module docstring).
    best = {k: {"score": float("inf"), "epoch": -1, "state": None}
            for k in ("ce", "greedy", "best_of_n")}
    n_val_samp = cfg.get("val_samples", 8)
    eb = cfg["eval_batch_size"]
    history = []
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * lr_at(step)
            sel = perm[i:i + bs]
            b = tr[sel]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(b, take(side_tr, sel))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
            step += 1

        vl = val_loss(model, va, eb, side_va)
        vg = rollout_errors(model, codec, va, va_truth, n_ctx, n_tgt,
                            "greedy", 1.0, eb, side=side_va, anchors=va_anchor)[0]
        vs = rollout_errors(model, codec, va, va_truth, n_ctx, n_tgt, "sample",
                            cfg.get("temperature", 1.0), eb,
                            n_samples=n_val_samp, side=side_va, anchors=va_anchor)
        hj = [s - 1 for s in HORIZON_STEPS.values()]
        # Selection score: error averaged over the three reported horizons.
        greedy_score = float(vg[:, hj].mean())
        bon_score = float(vs.min(axis=0)[:, hj].mean())
        for key, score in (("ce", vl), ("greedy", greedy_score), ("best_of_n", bon_score)):
            if score < best[key]["score"]:
                best[key] = {"score": score, "epoch": ep,
                             "state": {k: v.detach().cpu().clone()
                                       for k, v in model.state_dict().items()}}
        history.append({"epoch": ep, "train_ce": tot / n, "val_ce": vl,
                        "val_greedy_mean_km": greedy_score,
                        f"val_best_of_{n_val_samp}_mean_km": bon_score})
        print(f"  ep {ep:02d} train_ce {tot/n:.4f} val_ce {vl:.4f} "
              f"val_greedy {greedy_score:.3f} val_best{n_val_samp} {bon_score:.3f} km "
              f"(1h greedy {vg[:, 5].mean():.2f})", flush=True)

    train_minutes = round((time.time() - t0) / 60, 2)

    # Quantization floor: encode the true future and decode it back. No model can
    # beat this under the four-hot representation, whatever it predicts.
    floor_ll = codec.decode(codec.encode(seq[split == 2][:, n_ctx:], te_anchor), te_anchor)
    floor = haversine_km(floor_ll[..., 0], floor_ll[..., 1],
                         te_truth[..., 0], te_truth[..., 1]).float().cpu().numpy()

    n_samp = cfg.get("n_samples", 16)
    result = {
        "name": cfg["name"], "model": cfg.get("model", "traisformer"), "config": cfg,
        "windows": cfg["windows"], "window_config": wcfg,
        "n_params": n_params, "train_minutes": train_minutes,
        "position": cfg.get("position", "absolute"), "n_bins": list(codec.n_bins),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "selection": {k: {"epoch": v["epoch"], "val_score": v["score"]}
                      for k, v in best.items()},
        "history": history, "test": {}, "best_of_k_curve": {}, "ade_fde": {},
        "neighbor_occupancy": result_occupancy,
        "neighbor_source": cfg.get("neighbor_source", "all") if side_tr is not None else None,
    }
    for hname, hstep in HORIZON_STEPS.items():
        result["test"][hname] = {"quantization_floor": summarize(floor[:, hstep - 1])}

    # Each protocol is scored from the checkpoint selected for that protocol.
    for key in ("greedy", "best_of_n", "ce"):
        model.load_state_dict(best[key]["state"])
        if key == "greedy":
            e = rollout_errors(model, codec, te, te_truth, n_ctx, n_tgt,
                               "greedy", 1.0, eb, side=side_te, anchors=te_anchor)[0]
            perwin = {"greedy": e.astype(np.float32)}
            for hname, hstep in HORIZON_STEPS.items():
                result["test"][hname]["greedy"] = summarize(e[:, hstep - 1])
            # ADE/FDE over the full 3 h horizon: the metric pair GATransformer's
            # source reports, so its numbers can also be read in its own units.
            result["ade_fde"]["greedy"] = {"ade_km": float(e.mean()),
                                           "fde_km": float(e[:, -1].mean())}
        else:
            s = rollout_errors(model, codec, te, te_truth, n_ctx, n_tgt, "sample",
                               cfg.get("temperature", 1.0), eb, n_samples=n_samp,
                               side=side_te, anchors=te_anchor)
            tag = "" if key == "best_of_n" else "_ce_sel"
            for hname, hstep in HORIZON_STEPS.items():
                j = hstep - 1
                r = result["test"][hname]
                r[f"best_of_n{tag}"] = summarize(s.min(axis=0)[:, j])
                r[f"mean_of_n{tag}"] = summarize(s.mean(axis=0)[:, j])
                r[f"single_draw{tag}"] = summarize(s[0, :, j])
                if key == "best_of_n":
                    result["best_of_k_curve"][hname] = [
                        float(np.minimum.accumulate(s, axis=0)[k, :, j].mean())
                        for k in range(n_samp)]
            if key == "best_of_n":
                bo = s.min(axis=0)
                perwin["best_of_n"] = bo.astype(np.float32)
                perwin["single_draw"] = s[0].astype(np.float32)
                result["ade_fde"]["best_of_n"] = {"ade_km": float(bo.mean()),
                                                  "fde_km": float(bo[:, -1].mean())}
            if key == "ce":
                e = rollout_errors(model, codec, te, te_truth, n_ctx, n_tgt,
                                   "greedy", 1.0, eb, side=side_te, anchors=te_anchor)[0]
                for hname, hstep in HORIZON_STEPS.items():
                    result["test"][hname]["greedy_ce_sel"] = summarize(e[:, hstep - 1])

    for hname in HORIZON_STEPS:
        r = result["test"][hname]
        print(f"  {hname}: best-of-{n_samp} {r['best_of_n']['mean_km']:.3f} | "
              f"greedy {r['greedy']['mean_km']:.3f} | "
              f"mean-of-{n_samp} {r['mean_of_n']['mean_km']:.3f} | "
              f"quant floor {r['quantization_floor']['mean_km']:.3f} km", flush=True)
    if result["ade_fde"]:
        for k, v in result["ade_fde"].items():
            print(f"  ADE/FDE ({k}): {v['ade_km']:.3f} / {v['fde_km']:.3f} km", flush=True)
    print(f"  selected epochs: " + ", ".join(
        f"{k}={v['epoch']}" for k, v in result["selection"].items()), flush=True)

    # Per-window test errors (revision R1) are written before the result file:
    # the queue treats the JSON as "done", so everything else must exist first.
    if cfg.get("save_per_window"):
        te_idx = np.flatnonzero(split == 2)
        save_perwindow(RESULTS_DIR, cfg["name"], test_index=te_idx,
                       mmsi=d["mmsi"][te_idx], anchor_t=d["anchor_t"][te_idx],
                       quant_floor=floor.astype(np.float32), **perwin)
    out = RESULTS_DIR / f"{cfg['name']}.json"
    if cfg.get("save_ckpt"):
        ck = REPO_ROOT / cfg["save_ckpt"]
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best["greedy"]["state"], "cfg": cfg,
                    "window_config": wcfg}, ck)
    atomic_write_json(out, result)
    print(f"[{cfg['name']}] -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
