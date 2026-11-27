"""Revision R2 (Reviewer 2, points 2 and 3): decoding diagnostics of the token models.

Loads the greedy-selected checkpoint written by an R2 run of
`train_traisformer.py` (`save_ckpt`) and scores the test windows of its own
manifest five ways, all with the decoder settings of the run (vicinity mask,
top-k):

  free-running    greedy autoregressive rollout from the context, each predicted
                  step fed back (what the paper reports as "greedy");
  teacher-forced  every target step predicted greedily from the TRUE history up
                  to the previous step (one-step-ahead error at each horizon step);
  cv one-step     constant velocity from the true state at the previous step, the
                  reference for how hard a single 10-minute step is;
  beam            beam search over the joint four-attribute token (beam B, top-3
                  bins per attribute), returning the highest-probability sequence
                  found, to test whether greedy's per-step choice costs accuracy;
  single draw     one draw of the published stochastic sampler.

Within a step the model factorizes p(lat, lon, SOG, COG | history) into four
categoricals that share one hidden state, so the per-attribute argmax IS the
joint per-step mode under the model; the attributes interact across steps only
through feedback. Beam search therefore searches sequence probability, the one
thing greedy does not.

Decoded trajectories (lat, lon, SOG, COG per step) of greedy, beam and the single
draw, plus the encode-decode of the truth (quantized truth), are saved for the
kinematic-consistency analysis in r2_analysis.py.

Output: <results>/r2_eval/<name>.npz and <name>.json.
Usage (AIS_CORPUS=dma|noaa): python src/r2_eval_tokens.py --ckpt experiments/ckpt_r2/dma/r2_tf_vessel_s42.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_traisformer import (_top_k, _vicinity_mask, build_codec, decode_step,
                               haversine_km)
from r1_common import atomic_write_json
from train_traisformer import build_model
from windows_traisformer import RESULTS_DIR, WINDOWS_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320
STEP_H = 1.0 / 6.0                       # 10 minutes in hours
KN_TO_KMH = 1.852


def filtered_logp(model, lg, last_idx):
    """Log-probabilities after the run's decoder filters (temperature 1)."""
    out = []
    for k, x in enumerate(lg):
        x = x.float()
        if model.r_vicinity is not None and k < 2:
            x = _vicinity_mask(x, last_idx[:, k], model.r_vicinity)
        if model.top_k is not None:
            x = _top_k(x, model.top_k)
        out.append(F.log_softmax(x, dim=-1))
    return out


@torch.no_grad()
def beam_rollout(model, ctx, n_steps, beam, k_attr=3):
    """Beam search over the joint token. Returns best tokens [N, n_steps, 4] and
    its log-probability [N]; beam=1, k_attr=1 reproduces greedy and its score."""
    N, T, _ = ctx.shape
    max_len = model.pos_emb.size(1)
    seqs = ctx[:, None]                                       # [N, b, T, 4]
    score = torch.zeros(N, 1, device=ctx.device)
    for _ in range(n_steps):
        b = seqs.size(1)
        flat = seqs.reshape(N * b, seqs.size(2), 4)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(flat[:, -max_len:])
        lp = filtered_logp(model, [x[:, -1] for x in logits], flat[:, -1])
        tv, ti = zip(*[torch.topk(x, k_attr, dim=-1) for x in lp])   # 4 x [Nb, k]
        joint = (tv[0][:, :, None, None, None] + tv[1][:, None, :, None, None]
                 + tv[2][:, None, None, :, None] + tv[3][:, None, None, None, :])
        kk = k_attr ** 4
        tot = (score.reshape(N * b, 1) + joint.reshape(N * b, kk)).reshape(N, b * kk)
        tot = torch.nan_to_num(tot, nan=-float("inf"))
        nb = min(beam, b * kk)
        best, j = torch.topk(tot, nb, dim=-1)                 # [N, nb]
        parent, combo = j // kk, j % kk
        c = [(combo // k_attr ** (3 - a)) % k_attr for a in range(4)]
        rows = (torch.arange(N, device=ctx.device)[:, None] * b + parent).reshape(-1)
        tok = torch.stack([ti[a][rows, c[a].reshape(-1)] for a in range(4)], dim=-1)
        par = flat[rows].reshape(N, nb, -1, 4)
        seqs = torch.cat([par, tok.reshape(N, nb, 1, 4)], dim=2)
        score = best
    return seqs[:, 0, T:], score[:, 0]


@torch.no_grad()
def teacher_forced(model, idx, n_ctx):
    """Greedy one-step predictions of every target step from the true history."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(idx[:, :-1])
    out = []
    for t in range(n_ctx, idx.size(1)):
        lg = [x[:, t - 1] for x in logits]
        out.append(decode_step(lg, idx[:, t - 1], "greedy", 1.0, model.top_k, model.r_vicinity))
    return torch.stack(out, dim=1)


def cv_one_step(seq, n_ctx):
    """Constant velocity from the true state at t-1 to t, km error [N, n_tgt]."""
    prev = seq[:, n_ctx - 1:-1]
    cur = seq[:, n_ctx:]
    d_km = prev[..., 2] * KN_TO_KMH * STEP_H
    c = torch.deg2rad(prev[..., 3])
    lat = prev[..., 0] + d_km * torch.cos(c) / KM_PER_DEG_LAT
    lon = prev[..., 1] + d_km * torch.sin(c) / (KM_PER_DEG_LON_EQ * torch.cos(torch.deg2rad(prev[..., 0])))
    return haversine_km(lat, lon, cur[..., 0], cur[..., 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    ck = torch.load(REPO_ROOT / a.ckpt, map_location="cpu")
    cfg, wcfg = ck["cfg"], ck["window_config"]
    device = "cuda"
    torch.manual_seed(a.seed)
    n_ctx, n_tgt = wcfg["context_steps"], wcfg["target_steps"]
    d = np.load(WINDOWS_DIR / cfg["windows"])
    te_index = np.flatnonzero(d["split"] == 2)
    seq = torch.from_numpy(d["seq"][te_index]).to(device)
    codec = build_codec(cfg, wcfg)
    anchor = seq[:, n_ctx - 1, :2]
    idx = codec.encode(seq, anchor)
    model = build_model(cfg, codec.n_bins, n_ctx + n_tgt, wcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    truth = seq[:, n_ctx:]

    def err(p):
        return haversine_km(p[..., 0], p[..., 1], truth[..., 0], truth[..., 1])

    keys = ("free", "tf", "beam", "draw")
    bins = {k: [] for k in keys}
    lp = {"greedy": [], "beam": []}
    for i in range(0, len(seq), a.batch):
        s = slice(i, i + a.batch)
        ctx = idx[s, :n_ctx]
        g, glp = beam_rollout(model, ctx, n_tgt, beam=1, k_attr=1)
        bins["free"].append(g)
        lp["greedy"].append(glp)
        bins["tf"].append(teacher_forced(model, idx[s], n_ctx))
        bm, blp = beam_rollout(model, ctx, n_tgt, beam=a.beam)
        bins["beam"].append(bm)
        lp["beam"].append(blp)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bins["draw"].append(model.rollout(ctx, n_tgt, mode="sample", temperature=cfg.get("temperature", 1.0)))
    dec = {k: codec.decode(torch.cat(v), anchor) for k, v in bins.items()}
    errs = {k: err(v).float().cpu().numpy() for k, v in dec.items()}
    errs["cv1"] = cv_one_step(seq, n_ctx).float().cpu().numpy()
    qtruth = codec.decode(codec.encode(truth, anchor), anchor)
    errs["quant"] = err(qtruth).float().cpu().numpy()
    lp = {k: torch.cat(v).float().cpu().numpy() for k, v in lp.items()}

    # Sanity: the free-running rollout must reproduce the trainer's greedy errors.
    pw = RESULTS_DIR / "perwindow" / f"{cfg['name']}.npz"
    match = None
    if pw.exists():
        z = np.load(pw)
        if np.array_equal(z["test_index"], te_index):
            match = float(np.abs(z["greedy"] - errs["free"]).max())

    out_dir = RESULTS_DIR / "r2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{cfg['name']}.npz", test_index=te_index,
        **{f"err_{k}": v.astype(np.float32) for k, v in errs.items()},
        **{f"pred_{k}": dec[k].float().cpu().numpy().astype(np.float32) for k in ("free", "beam", "draw")},
        quant_truth=qtruth.float().cpu().numpy().astype(np.float32),
        logp_greedy=lp["greedy"], logp_beam=lp["beam"])
    summ = {"name": cfg["name"], "position": cfg.get("position", "absolute"),
            "model": cfg.get("model", "traisformer"), "beam": a.beam, "n_test": int(len(seq)),
            "free_vs_trainer_max_abs_km": match,
            "mean_logp": {k: float(v.mean()) for k, v in lp.items()},
            "beam_beats_greedy_logp_share": float((lp["beam"] > lp["greedy"] + 1e-4).mean()),
            "per_step_mean_km": {k: v.mean(0).tolist() for k, v in errs.items()},
            "minutes": round((time.time() - t0) / 60, 2)}
    atomic_write_json(out_dir / f"{cfg['name']}.json", summ)
    h = [5, 11, 17]
    print(f"[{cfg['name']}] sanity max|free-trainer| = {match}")
    for k, v in errs.items():
        print(f"  {k:6s} " + "  ".join(f"{v[:, j].mean():7.3f}" for j in h) + " km (1/2/3 h)")
    print(f"  mean logp greedy {summ['mean_logp']['greedy']:.2f} beam {summ['mean_logp']['beam']:.2f}"
          f"  ({summ['minutes']} min)")


if __name__ == "__main__":
    main()
