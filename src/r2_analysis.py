"""Revision R2 (RINENG-D-26-20702R1, Reviewer 2): all CPU analyses.

  R2.1  relative tokens: share of context/target offsets outside +/-range (clamped)
  R2.2  teacher-forced vs free-running error per horizon step     (r2_eval/*.npz)
  R2.3  kinematic consistency of decoded trajectories; beam vs greedy
  R2.4  GATransformer with vs without its spatial encoder by encounter type,
        plus encounter time scales against the 10-minute grid
  R2.5  capacity runs: selected epochs and train/validation curves
  R2.6  errors by maneuver class (course-keeping / turning / speed-changing / slow)
  R2.8  MAE, RMSE, median, P90, ADE, FDE for every model on the vessel-disjoint split

Runs on the RTX 3090 server (CPU), from the repo root: .venv/bin/python src/r2_analysis.py
Writes experiments/r2/r2_results.json (all numbers, read by r2_paper_tables.py)
and experiments/R2-RESULTS.md (human-readable).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = {"dma": ROOT / "experiments/results", "noaa": ROOT / "experiments/results_noaa"}
WIN = {"dma": ROOT / "data/processed/windows", "noaa": ROOT / "data/processed/windows_noaa"}
OUT_JSON = ROOT / "experiments/r2/r2_results.json"
OUT_MD = ROOT / "experiments/R2-RESULTS.md"
N_CTX, N_TGT, STEP_S = 18, 18, 600
H = {"1h": 5, "2h": 11, "3h": 17}
R_EARTH_KM = 6371.0
KN_KMMIN = 1.852 / 60.0                      # knots -> km per minute
SEEDS3, SEEDS6 = [42, 43, 44], [42, 43, 44, 45, 46, 47]

# Vessel-disjoint runs with per-window errors: (label, run base, per-window key, seeds)
MODELS = {
    "dma": [("TrAISformer", "r2_tf_vessel", "greedy", SEEDS3),
            ("AISFormer-inspired", "r2_af_vessel", "greedy", SEEDS3),
            ("TrAISformer, rel.", "r2_tfrel_vessel", "greedy", SEEDS3),
            ("GATransformer", "r2_gat_vessel", "greedy", SEEDS6),
            ("LSTM on displacements", "r1_s2s_vessel", "err", SEEDS3),
            ("Compact encoder", "r1_ours_vessel", "err", SEEDS3)],
    "noaa": [("TrAISformer", "r2_tf_vessel", "greedy", SEEDS3),
             ("AISFormer-inspired", "r2_af_vessel", "greedy", SEEDS3),
             ("TrAISformer, rel.", "r2_tfrel_vessel", "greedy", SEEDS3),
             ("GATransformer", "r2_gat_vessel", "greedy", SEEDS3),
             ("LSTM on displacements", "r1_s2s_vessel", "err", SEEDS3),
             ("Compact encoder", "r1_ours_vessel", "err", SEEDS3)],
}


# ----------------------------------------------------------------------------- utils
def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def enu(lat, lon, lat0, lon0):
    e = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * R_EARTH_KM
    n = np.radians(lat - lat0) * R_EARTH_KM
    return e, n


def bearing(lat1, lon1, lat2, lon2):
    e, n = enu(lat2, lon2, lat1, lon1)
    return np.degrees(np.arctan2(e, n)) % 360.0


def wrap(d):
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return [None, None, 0]
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))]


def load_windows(c, name="windows_tf.npz"):
    d = np.load(WIN[c] / name)
    return d["seq"].astype(np.float64), d["split"]


def cv_steps(seq):
    """Constant velocity (anchor SOG/COG), haversine error at every target step [N, 18]."""
    a = seq[:, N_CTX - 1]
    d_km = a[:, 2:3] * KN_KMMIN * (np.arange(1, N_TGT + 1) * STEP_S / 60.0)[None]
    c = np.radians(a[:, 3:4])
    lat = a[:, 0:1] + np.degrees(d_km * np.cos(c) / R_EARTH_KM)
    lon = a[:, 1:2] + np.degrees(d_km * np.sin(c) / (R_EARTH_KM * np.cos(np.radians(a[:, 0:1]))))
    t = seq[:, N_CTX:]
    return hav(lat, lon, t[..., 0], t[..., 1])


def perwindow(c, base, seed, key):
    p = RES[c] / "perwindow" / f"{base}_s{seed}.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    return z["test_index"], z[key].astype(np.float64)


# ----------------------------------------------------------------------------- R2.1
def r21_clamp(range_km=180.0):
    out = {}
    for c in RES:
        for w in ("windows_tf.npz", "windows_tf_region.npz"):
            seq, split = load_windows(c, w)
            a = seq[:, N_CTX - 1]
            e, n = enu(seq[..., 0], seq[..., 1], a[:, None, 0], a[:, None, 1])
            off = np.maximum(np.abs(e), np.abs(n))
            out[f"{c}/{w}"] = {
                "context_clamped_share": float((off[:, :N_CTX] > range_km).mean()),
                "target_clamped_share": float((off[:, N_CTX:] > range_km).mean()),
                "windows_any_clamped_share": float((off > range_km).any(1).mean()),
                "max_target_offset_km": float(off[:, N_CTX:].max()),
                "p999_target_offset_km": float(np.percentile(off[:, N_CTX:], 99.9)),
                "max_context_offset_km": float(off[:, :N_CTX].max()),
            }
    return out


# ----------------------------------------------------------------------------- R2.6 labels
def maneuver_labels(seq, turn_deg=30.0, dv_kn=3.0, slow_kn=2.0):
    """Label each window from its TRUE three-hour target: slow, turning, speed-changing, course-keeping.

    slow: median SOG over the anchor and target below `slow_kn` (course undefined).
    turning: some moving target step (SOG >= slow_kn) whose COG differs from the anchor COG
             by >= turn_deg.
    speed-changing: not turning, |SOG_k - SOG_anchor| >= dv_kn at some target step.
    course-keeping: the rest.
    """
    a = seq[:, N_CTX - 1]
    t = seq[:, N_CTX:]
    sog_all = np.concatenate([a[:, None, 2], t[..., 2]], 1)
    slow = np.median(sog_all, 1) < slow_kn
    moving = t[..., 2] >= slow_kn
    dpsi = np.abs(wrap(t[..., 3] - a[:, None, 3]))
    turning = ((dpsi >= turn_deg) & moving).any(1) & ~slow
    speed = (np.abs(t[..., 2] - a[:, None, 2]) >= dv_kn).any(1) & ~slow & ~turning
    lab = np.full(len(seq), "course-keeping", dtype=object)
    lab[speed] = "speed-changing"
    lab[turning] = "turning"
    lab[slow] = "slow"
    return lab


CLASSES = ["course-keeping", "turning", "speed-changing", "slow"]


# ----------------------------------------------------------------------------- R2.6 + R2.8
def metrics_block(err):
    """err [N, 18] or [N, 3] (1/2/3 h) -> dict of metrics."""
    cols = H if err.shape[1] == N_TGT else {"1h": 0, "2h": 1, "3h": 2}
    m = {}
    for h, j in cols.items():
        e = err[:, j]
        m[h] = {"mae": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}
    m["ade"] = float(err.mean()) if err.shape[1] == N_TGT else None
    m["fde"] = float(err[:, -1].mean())
    return m


def r26_r28():
    out = {"metrics": {}, "maneuver": {}, "maneuver_sensitivity": {}, "class_counts": {}}
    for c in RES:
        seq, split = load_windows(c)
        te = np.flatnonzero(split == 2)
        s_te = seq[te]
        cv = cv_steps(s_te)
        labs = {"main": maneuver_labels(s_te),
                "loose": maneuver_labels(s_te, 20.0, 2.0),
                "strict": maneuver_labels(s_te, 45.0, 5.0)}
        out["class_counts"][c] = {k: {cl: int((v == cl).sum()) for cl in CLASSES} for k, v in labs.items()}
        rows = [("Constant velocity", None, None, [0])]
        rows += MODELS[c]
        out["metrics"][c], out["maneuver"][c], out["maneuver_sensitivity"][c] = {}, {}, {}
        for label, base, key, seeds in rows:
            per_seed = []
            for s in seeds:
                if base is None:
                    ti, e = te, cv
                else:
                    ti, e = perwindow(c, base, s, key)
                    if ti is None:
                        continue
                    assert np.array_equal(ti, te), (c, base, s)
                per_seed.append(e)
            if not per_seed:
                continue
            mb = [metrics_block(e) for e in per_seed]
            agg = {}
            for h in ("1h", "2h", "3h"):
                agg[h] = {k: ms([m[h][k] for m in mb]) for k in ("mae", "rmse", "median", "p90")}
            agg["ade"] = ms([m["ade"] for m in mb])
            agg["fde"] = ms([m["fde"] for m in mb])
            out["metrics"][c][label] = agg
            # Maneuver classes: mean error (km) and ratio to CV on the same class windows.
            for lk, lab in labs.items():
                tgt = out["maneuver"] if lk == "main" else out["maneuver_sensitivity"]
                tgt[c].setdefault(lk, {})[label] = {}
                for cl in CLASSES:
                    m = lab == cl
                    r = {}
                    for h, j in H.items():
                        jj = j if per_seed[0].shape[1] == N_TGT else list(H).index(h)
                        km = [e[m, jj].mean() for e in per_seed]
                        cvm = cv[m, j].mean()
                        r[h] = {"km": ms(km), "ratio_cv": ms([k / cvm for k in km])}
                    tgt[c][lk][label][cl] = r
    return out


# ----------------------------------------------------------------------------- R2.2 + R2.3
def kin_stats(lat, lon, sog, cog):
    """Kinematic-consistency statistics of trajectories [N, 18] (transitions 1..17)."""
    d = hav(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    v_imp = d / (STEP_S / 3600.0) / 1.852                       # knots
    v_rep = 0.5 * (sog[:, :-1] + sog[:, 1:])
    brg = bearing(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    c_rep = (cog[:, :-1] + 0.5 * wrap(cog[:, 1:] - cog[:, :-1])) % 360.0
    mov = d > 0.5
    turn = np.abs(wrap(cog[:, 1:] - cog[:, :-1]))
    acc = np.abs(sog[:, 1:] - sog[:, :-1])
    fast = sog[:, :-1] >= 5.0
    return {
        "speed_mismatch_kn_median": float(np.median(np.abs(v_imp - v_rep))),
        "speed_mismatch_kn_p90": float(np.percentile(np.abs(v_imp - v_rep), 90)),
        "course_mismatch_deg_median": float(np.median(np.abs(wrap(brg - c_rep))[mov])),
        "course_mismatch_deg_p90": float(np.percentile(np.abs(wrap(brg - c_rep))[mov], 90)),
        "turn_deg_p90": float(np.percentile(turn, 90)),
        "turn_deg_p99": float(np.percentile(turn, 99)),
        "accel_kn_p90": float(np.percentile(acc, 90)),
        "accel_kn_p99": float(np.percentile(acc, 99)),
        "implied_speed_gt40kn_share": float((v_imp > 40).mean()),
        "turn_gt90_at_speed_share": float(((turn > 90) & fast).mean()),
    }


def r22_r23():
    out = {"tf_vs_free": {}, "kinematics": {}, "beam": {}}
    runs = {"vessel": ["r2_tf_vessel", "r2_tfrel_vessel", "r2_af_vessel"],
            "region": ["r2_tf_region", "r2_tfrel_region"]}
    for c in RES:
        seqs = {"vessel": load_windows(c)[0], "region": load_windows(c, "windows_tf_region.npz")[0]}
        for sp, bases in runs.items():
            for base in bases:
                agg = {"free": [], "tf": [], "cv1": [], "quant": [], "beam": []}
                kin = {k: [] for k in ("truth", "quant_truth", "free", "beam", "draw")}
                lpg, lpb, share = [], [], []
                for s in SEEDS3:
                    p = RES[c] / "r2_eval" / f"{base}_s{s}.npz"
                    if not p.exists():
                        continue
                    z = np.load(p)
                    for k in agg:
                        agg[k].append(z[f"err_{k}"].mean(0))
                    t = seqs[sp][z["test_index"], N_CTX:]
                    kin["truth"].append(kin_stats(t[..., 0], t[..., 1], t[..., 2], t[..., 3]))
                    q = z["quant_truth"].astype(np.float64)
                    kin["quant_truth"].append(kin_stats(q[..., 0], q[..., 1], q[..., 2], q[..., 3]))
                    for k in ("free", "beam", "draw"):
                        pr = z[f"pred_{k}"].astype(np.float64)
                        kin[k].append(kin_stats(pr[..., 0], pr[..., 1], pr[..., 2], pr[..., 3]))
                    lpg.append(float(z["logp_greedy"].mean()))
                    lpb.append(float(z["logp_beam"].mean()))
                    share.append(float((z["logp_beam"] > z["logp_greedy"] + 1e-4).mean()))
                if not agg["free"]:
                    continue
                key = f"{c}/{base}"
                curves = {k: np.stack(v) for k, v in agg.items()}           # [seeds, 18]
                out["tf_vs_free"][key] = {
                    "per_step_mean": {k: v.mean(0).tolist() for k, v in curves.items()},
                    "at": {h: {k: ms(curves[k][:, j]) for k in curves} for h, j in H.items()},
                    "free_over_tf": {h: ms(curves["free"][:, j] / curves["tf"][:, j]) for h, j in H.items()},
                    "tf_over_cv1": {h: ms(curves["tf"][:, j] / curves["cv1"][:, j]) for h, j in H.items()},
                    # Error a random walk of independent one-step errors would accumulate.
                    "rw_accum": {h: ms(np.sqrt((curves["tf"][:, :j + 1] ** 2).sum(1))) for h, j in H.items()},
                    "n_seeds": len(agg["free"])}
                out["kinematics"][key] = {k: {m: ms([d[m] for d in v]) for m in v[0]} for k, v in kin.items() if v}
                out["beam"][key] = {"logp_greedy": ms(lpg), "logp_beam": ms(lpb),
                                    "beam_higher_logp_share": ms(share),
                                    "km": {h: {"greedy": ms(curves["free"][:, j]), "beam": ms(curves["beam"][:, j])}
                                           for h, j in H.items()}}
    return out


# ----------------------------------------------------------------------------- R2.4
def encounters(seq, nbr_feat, nbr_code, dcpa_km=1.852, tcpa_min=30.0, min_kn=2.0):
    """Encounter class of each window at the forecast origin (last context step)."""
    a = seq[:, N_CTX - 1]
    f = nbr_feat[:, N_CTX - 1].astype(np.float64)                   # [N, K, 5]
    valid = nbr_code[:, N_CTX - 1] >= -1
    r = f[..., 0:2]                                                 # east, north km
    v_own = a[:, 2:3, None] * KN_KMMIN * np.stack([np.sin(np.radians(a[:, 3])), np.cos(np.radians(a[:, 3]))], -1)[:, None, :]
    v_nb = f[..., 2:3] * KN_KMMIN * np.stack([f[..., 4], f[..., 3]], -1)  # sin, cos -> east, north
    vr = v_nb - v_own                                               # [N, K, 2] km/min
    vv = (vr ** 2).sum(-1)
    tcpa = np.where(vv > 1e-9, -(r * vr).sum(-1) / np.maximum(vv, 1e-9), np.inf)
    dcpa = np.linalg.norm(r + vr * np.where(np.isfinite(tcpa), tcpa, 0)[..., None], axis=-1)
    nb_cog = np.degrees(np.arctan2(f[..., 4], f[..., 3])) % 360.0
    dpsi = np.abs(wrap(nb_cog - a[:, 3:4]))
    moving = (a[:, 2:3] >= min_kn) & (f[..., 2] >= min_kn)
    enc = valid & moving & (dcpa <= dcpa_km) & (tcpa >= 0) & (tcpa <= tcpa_min)
    tk = np.where(enc, tcpa, np.inf)
    j = tk.argmin(1)
    has = enc.any(1)
    rows = np.arange(len(seq))
    dp = dpsi[rows, j]
    lab = np.full(len(seq), "co-present", dtype=object)
    lab[~valid.any(1)] = "isolated"
    lab[has & (dp >= 157.5)] = "head-on"
    lab[has & (dp <= 67.5)] = "overtaking"
    lab[has & (dp > 67.5) & (dp < 157.5)] = "crossing"
    # Time scales of the chosen encounter, for the sampling-interval question.
    dc = dcpa[rows, j]
    speed = np.sqrt(vv[rows, j])
    inside = np.where(has & (speed > 1e-6), 2 * np.sqrt(np.maximum(dcpa_km ** 2 - dc ** 2, 0)) / np.maximum(speed, 1e-6), np.nan)
    return lab, np.where(has, tcpa[rows, j], np.nan), inside


ENC = ["isolated", "co-present", "head-on", "crossing", "overtaking"]


def r24():
    out = {}
    for c in RES:
        seq, split = load_windows(c)
        nb = np.load(WIN[c] / "nbr_tf.npz")
        te = np.flatnonzero(split == 2)
        cv = cv_steps(seq[te])
        res = {}
        for tag, kw in (("main", {}), ("wide", {"dcpa_km": 2 * 1.852, "tcpa_min": 60.0})):
            lab, tcpa, inside = encounters(seq[te], nb["nbr_feat"][te], nb["nbr_split"][te], **kw)
            enc = ~np.isnan(tcpa)
            blk = {"counts": {k: int((lab == k).sum()) for k in ENC},
                   "tcpa_min_median": float(np.nanmedian(tcpa)) if enc.any() else None,
                   "tcpa_lt10_share": float((tcpa[enc] < 10).mean()) if enc.any() else None,
                   "close_phase_min_median": float(np.nanmedian(inside)) if enc.any() else None,
                   "close_phase_lt10_share": float((inside[enc] < 10).mean()) if enc.any() else None,
                   "classes": {}}
            seeds = SEEDS6 if c == "dma" else SEEDS3
            for k in ENC:
                m = lab == k
                if m.sum() == 0:
                    continue
                full, nose, diff = [], [], []
                for s in seeds:
                    ti, ef = perwindow(c, "r2_gat_vessel", s, "greedy")
                    tj, en = perwindow(c, "r2_gatnose_vessel", s, "greedy")
                    if ti is None or tj is None:
                        continue
                    assert np.array_equal(ti, te) and np.array_equal(tj, te)
                    full.append(ef[m].mean())
                    nose.append(en[m].mean())
                    diff.append(ef[m].mean() - en[m].mean())
                d = ms(diff)
                blk["classes"][k] = {"n": int(m.sum()), "ade_full": ms(full), "ade_nose": ms(nose),
                                     "diff_full_minus_nose": d,
                                     "diff_se": (d[1] / np.sqrt(d[2])) if d[2] > 1 else None,
                                     "rel_diff_pct": (100 * d[0] / np.mean(nose)) if nose else None,
                                     "cv_ade": float(cv[m].mean())}
            res[tag] = blk
        out[c] = res
    return out


# ----------------------------------------------------------------------------- R2.5
def r25():
    out = {}
    names = {"dma": {"abs": "tfcap_s{z}_{sp}", "rel": "r1_tfrelcap_s{z}_{sp}"},
             "noaa": {"abs": "r1_tfcap_s{z}_{sp}", "rel": "r1_tfrelcap_s{z}_{sp}"}}
    for c in RES:
        for pos, pat in names[c].items():
            for z in (1, 3, 16, 57):
                for sp in ("vessel", "random"):
                    hs, sel, params = [], [], None
                    for s in SEEDS3:
                        p = RES[c] / f"{pat.format(z=z, sp=sp)}_s{s}.json"
                        if not p.exists():
                            continue
                        r = json.loads(p.read_text())
                        params = r["n_params"]
                        hs.append(r["history"])
                        sel.append(r["selection"])
                    if not hs:
                        continue
                    key = f"{c}/{pos}/s{z}/{sp}"
                    vg = np.array([[h["val_greedy_mean_km"] for h in hh] for hh in hs])
                    vc = np.array([[h["val_ce"] for h in hh] for hh in hs])
                    tc = np.array([[h["train_ce"] for h in hh] for hh in hs])
                    out[key] = {
                        "n_params": params,
                        "epochs": int(vg.shape[1]),
                        "sel_epoch_greedy": [x["greedy"]["epoch"] for x in sel],
                        "sel_epoch_ce": [x["ce"]["epoch"] for x in sel],
                        "val_greedy_best": ms(vg.min(1)), "val_greedy_last": ms(vg[:, -1]),
                        "val_ce_best": ms(vc.min(1)), "val_ce_last": ms(vc[:, -1]),
                        "train_ce_first_last": [float(tc[:, 0].mean()), float(tc[:, -1].mean())],
                        "train_ce_last5_slope": float(np.polyfit(np.arange(5), tc[:, -5:].mean(0), 1)[0]),
                        "curves": {"val_greedy": vg.mean(0).tolist(), "val_ce": vc.mean(0).tolist(),
                                   "train_ce": tc.mean(0).tolist()}}
    return out


# ----------------------------------------------------------------------------- report
def fmt(x, d=2):
    if x is None or x[0] is None:
        return "—"
    return f"{x[0]:.{d}f}±{x[1]:.{d}f}" if x[2] > 1 else f"{x[0]:.{d}f}"


def report(R):
    L = ["# Revision R2 results (Reviewer 2)", "",
         "Generated by `src/r2_analysis.py` on the RTX 3090 server. Means ± sample SD over seeds. Vessel-disjoint test windows unless stated.", ""]
    L += ["## R2.1 Relative tokens: offsets beyond ±180 km (clamped to the edge bin)", "",
          "| windows | context clamped | target clamped | windows with any | max target offset km | P99.9 target km |", "|---|---|---|---|---|---|"]
    for k, v in R["r21"].items():
        L.append(f"| {k} | {v['context_clamped_share']:.2e} | {v['target_clamped_share']:.2e} | {v['windows_any_clamped_share']:.2e} | {v['max_target_offset_km']:.1f} | {v['p999_target_offset_km']:.1f} |")
    L += ["", "## R2.2 Teacher-forced (one-step, true history) vs free-running (greedy rollout), km", ""]
    for k, v in R["r22"]["tf_vs_free"].items():
        L.append(f"**{k}** ({v['n_seeds']} seeds)")
        L.append("| h | free-running | teacher-forced | CV one-step | quant floor | beam | free/TF | TF/CV1 | RW accum. of TF |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for h in H:
            a = v["at"][h]
            L.append(f"| {h} | {fmt(a['free'])} | {fmt(a['tf'], 3)} | {fmt(a['cv1'], 3)} | {fmt(a['quant'], 3)} | {fmt(a['beam'])} | {fmt(v['free_over_tf'][h], 1)} | {fmt(v['tf_over_cv1'][h])} | {fmt(v['rw_accum'][h])} |")
        L.append("")
    L += ["## R2.3 Kinematic consistency (transitions between consecutive predicted steps)", ""]
    mk = ["speed_mismatch_kn_median", "course_mismatch_deg_median", "turn_deg_p99", "accel_kn_p99",
          "implied_speed_gt40kn_share", "turn_gt90_at_speed_share"]
    for k, v in R["r22"]["kinematics"].items():
        L.append(f"**{k}**")
        L.append("| trajectory | " + " | ".join(mk) + " |")
        L.append("|---" * (len(mk) + 1) + "|")
        for t, s in v.items():
            L.append(f"| {t} | " + " | ".join(fmt(s[m], 3) for m in mk) + " |")
        b = R["r22"]["beam"][k]
        L.append(f"\nBeam (B=8): mean log p greedy {fmt(b['logp_greedy'])}, beam {fmt(b['logp_beam'])}, "
                 f"share of windows where beam finds a likelier sequence {fmt(b['beam_higher_logp_share'])}; "
                 + "; ".join(f"{h}: greedy {fmt(b['km'][h]['greedy'])} vs beam {fmt(b['km'][h]['beam'])} km" for h in H) + "\n")
    L += ["## R2.4 GATransformer spatial encoder by encounter type (ADE km over 3 h)", ""]
    for c, res in R["r24"].items():
        for tag, blk in res.items():
            L.append(f"**{c} / {tag}** counts {blk['counts']}; encounters: median TCPA {blk['tcpa_min_median']} min, "
                     f"TCPA<10 min {blk['tcpa_lt10_share']}, close phase median {blk['close_phase_min_median']} min, "
                     f"close phase <10 min {blk['close_phase_lt10_share']}")
            L.append("| class | n | full | no spatial enc. | full − no-SE (±SE) | % | CV ADE |")
            L.append("|---|---|---|---|---|---|---|")
            for k, v in blk["classes"].items():
                se = f"{v['diff_full_minus_nose'][0]:+.3f} ± {v['diff_se']:.3f}" if v["diff_se"] is not None else "—"
                pct = "—" if v["rel_diff_pct"] is None else f"{v['rel_diff_pct']:+.1f}"
                L.append(f"| {k} | {v['n']} | {fmt(v['ade_full'])} | {fmt(v['ade_nose'])} | {se} | {pct} | {v['cv_ade']:.2f} |")
            L.append("")
    L += ["## R2.5 Capacity runs: selected epochs (of 30) and validation", "",
          "| run | params | sel. epoch greedy | sel. epoch CE | val greedy best | val greedy last | val CE best | val CE last | train CE first→last | train CE slope last 5 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in R["r25"].items():
        L.append(f"| {k} | {v['n_params']/1e6:.1f}M | {v['sel_epoch_greedy']} | {v['sel_epoch_ce']} | {fmt(v['val_greedy_best'])} | {fmt(v['val_greedy_last'])} | {fmt(v['val_ce_best'])} | {fmt(v['val_ce_last'])} | {v['train_ce_first_last'][0]:.2f}→{v['train_ce_first_last'][1]:.2f} | {v['train_ce_last5_slope']:+.3f} |")
    L += ["", "## R2.6 Errors by maneuver class (1 h / 3 h km; [ratio to CV at 1 h])", ""]
    for c, v in R["r268"]["maneuver"].items():
        L.append(f"**{c}** class counts (main / loose 20°,2 kn / strict 45°,5 kn): {R['r268']['class_counts'][c]}")
        L.append("| model | " + " | ".join(CLASSES) + " |")
        L.append("|---" * (len(CLASSES) + 1) + "|")
        for m, cl in v["main"].items():
            L.append(f"| {m} | " + " | ".join(f"{fmt(cl[k]['1h']['km'])} / {fmt(cl[k]['3h']['km'])} [{fmt(cl[k]['1h']['ratio_cv'])}]" for k in CLASSES) + " |")
        L.append("")
    L += ["## R2.8 Metrics on the vessel-disjoint test windows (km)", ""]
    for c, v in R["r268"]["metrics"].items():
        L.append(f"**{c}**")
        L.append("| model | MAE 1h | RMSE 1h | MAE 3h (=FDE) | RMSE 3h | median 3h | P90 3h | ADE |")
        L.append("|---|---|---|---|---|---|---|---|")
        for m, a in v.items():
            L.append(f"| {m} | {fmt(a['1h']['mae'])} | {fmt(a['1h']['rmse'])} | {fmt(a['3h']['mae'])} | {fmt(a['3h']['rmse'])} | {fmt(a['3h']['median'])} | {fmt(a['3h']['p90'])} | {fmt(a['ade'])} |")
        L.append("")
    OUT_MD.write_text("\n".join(L) + "\n")


def main():
    R = {"r21": r21_clamp(), "r25": r25()}
    print("R2.1, R2.5 done", flush=True)
    R["r268"] = r26_r28()
    print("R2.6/R2.8 done", flush=True)
    R["r22"] = r22_r23()
    print("R2.2/R2.3 done", flush=True)
    R["r24"] = r24()
    print("R2.4 done", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(R, indent=1))
    report(R)
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
