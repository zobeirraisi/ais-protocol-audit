"""Additional split manifests for the Results in Engineering revision (R1).

All manifests are cut from the dense window pool written by
`windows_traisformer.py --dense`, i.e. the *same* windows the published
manifests are cut from, with the same evaluation thinning (validation and test
keep every third window of a voyage, so no two evaluated contexts share a
report). The published manifests can therefore be rebuilt from the pool, and
`--verify` does exactly that and checks they are array-identical to the files
the paper's tables were computed from, before anything new is written.

New manifests (reviewer comment in brackets):

  timepurge    chronological 70/15/15 by anchor time, as `time`, plus a purge:
               a window is dropped if its 6-h span overlaps any window of the
               next subset, so no report lies on two sides of a boundary
               [R1.2].
  regionlat    the region-disjoint rule with a latitude (horizontal) cut at the
               median anchor latitude instead of a longitude cut [R5.5].
  regionblock  a traffic-aware spatial-block partition: k-means on anchor
               positions (so blocks follow traffic density), whole blocks held
               out until they hold >= 15% of the pool. A held-out block shares
               its latitude range with training blocks at other longitudes and
               vice versa, so most of its latitude and longitude
               bins *are* seen in training on other blocks; the absolute-bin
               explanation of the region collapse predicts much smaller damage
               here than under a straight cut [R3.4, R5.5].
  type_<C>     vessel-type hold-out: test = the vessel-disjoint test windows of
               vessels of type C (identical to those windows in windows_tf.npz);
               train/val = the vessel-manifest train/val vessels of every other
               type. Evaluated against the vessel-disjoint model on the same
               test windows [R5.7, optional].
  typectl_<C>  control for type_<C>: same validation and test sets, training
               windows drawn at random from all train vessels (type C kept) down
               to the size of type_<C>'s training set, so the contrast isolates
               the missing type from the smaller training set.

Straddling windows (any of the 36 steps on both sides of a spatial boundary)
are dropped, as in the published region manifest.

Usage:
    python src/r1_make_splits.py --verify
    python src/r1_make_splits.py --build timepurge regionlat regionblock
    python src/r1_make_splits.py --build type --types Fishing Passenger Tanker
    (prefix AIS_CORPUS=noaa for the second corpus)
"""
import argparse
import json

import numpy as np
from sklearn.cluster import KMeans

from r1_common import atomic_write_json
from windows_traisformer import CONFIG, CORPUS, REPO_ROOT, WINDOWS_DIR

CTX, TGT = CONFIG["context_steps"], CONFIG["target_steps"]
STEP_S = CONFIG["resample_seconds"]
SEED = CONFIG["split_seed"]
TYPES_PATH = REPO_ROOT / "experiments" / "splits" / f"{CORPUS}_vessel_type.json"
BLOCK_K = 8                # spatial blocks (k-means clusters of anchor positions)
BLOCK_TEST_FRAC = 0.15     # held-out blocks are added until they hold this share
PURGE_NOTE = "window span = anchor-(ctx-1)*step .. anchor+tgt*step"


def load_pool():
    d = np.load(WINDOWS_DIR / "windows_tf_dense.npz")
    return {k: d[k] for k in d.files}


def eval_keep(code, wpos):
    """Training windows all kept; val/test every third window of a voyage."""
    return (code == 0) | (wpos % CONFIG["eval_keep_every"] == 0)


def published_codes(pool, kind):
    """Re-derive the split code of a published manifest (windows_traisformer.build)."""
    seq, t0, vs = pool["seq"], pool["anchor_t"], pool["vessel_split"]
    n = len(seq)
    drop = np.zeros(n, bool)
    if kind == "vessel":
        code = vs.astype(np.int8)
    elif kind == "time":
        q = np.quantile(t0, [0.70, 0.85])
        code = np.where(t0 < q[0], 0, np.where(t0 < q[1], 1, 2)).astype(np.int8)
    elif kind == "random":
        perm = np.random.default_rng(SEED).permutation(n)
        code = np.empty(n, np.int8)
        n_tr, n_va = int(0.70 * n), int(0.15 * n)
        code[perm[:n_tr]], code[perm[n_tr:n_tr + n_va]], code[perm[n_tr + n_va:]] = 0, 1, 2
    elif kind == "region":
        code, drop = axis_cut(seq, axis=1)
    else:
        raise ValueError(kind)
    return code, drop


def axis_cut(seq, axis):
    """Median-anchor cut along lat (axis 0) or lon (axis 1); larger side train/val."""
    v = seq[:, :, axis]
    cut = np.median(seq[:, CTX - 1, axis])
    lo, hi = (v < cut).all(axis=1), (v >= cut).all(axis=1)
    big_lo = lo.sum() >= hi.sum()
    big, small = (lo, hi) if big_lo else (hi, lo)
    return side_codes(big, small), ~(lo | hi)


def side_codes(big, small):
    """Train side split 85/15 at random, held-out side all test (published rule)."""
    code = np.full(len(big), 2, np.int8)
    big_i = np.flatnonzero(big)
    code[big_i] = 0
    rng = np.random.default_rng(SEED)
    code[rng.permutation(big_i)[: int(0.15 * len(big_i))]] = 1
    code[small] = 2
    return code


def assemble(pool, code, drop, extra_keep=None):
    keep = eval_keep(code, pool["wpos"]) & ~drop
    if extra_keep is not None:
        keep &= extra_keep
    return {"seq": pool["seq"][keep], "mmsi": pool["mmsi"][keep],
            "anchor_t": pool["anchor_t"][keep], "split": code[keep],
            "wpos": pool["wpos"][keep]}


def verify(pool):
    files = {"vessel": "windows_tf.npz", "time": "windows_tf_time.npz",
             "random": "windows_tf_random.npz", "region": "windows_tf_region.npz"}
    ok = True
    for kind, f in files.items():
        if not (WINDOWS_DIR / f).exists():
            print(f"  {kind:7s} {f}: missing, skipped")
            continue
        ref = np.load(WINDOWS_DIR / f)
        code, drop = published_codes(pool, kind)
        a = assemble(pool, code, drop)
        same = all(np.array_equal(a[k], ref[k]) for k in ("seq", "mmsi", "anchor_t", "split", "wpos"))
        ok &= same
        print(f"  {kind:7s} {f}: {'IDENTICAL' if same else 'DIFFERS'} "
              f"({len(a['seq']):,} vs {len(ref['seq']):,} windows)")
    if not ok:
        raise SystemExit("pool does not reproduce the published manifests; not writing anything")
    return ok


def build_timepurge(pool):
    code, _ = published_codes(pool, "time")
    keep = eval_keep(code, pool["wpos"])
    t0 = pool["anchor_t"]
    start, end = t0 - (CTX - 1) * STEP_S, t0 + TGT * STEP_S
    purge = np.zeros(len(code), bool)
    info = {}
    for c in (0, 1):
        nxt = keep & (code == c + 1)
        first_next = start[nxt].min()
        p = keep & (code == c) & (end >= first_next)
        purge |= p
        info[f"purged_from_{['train', 'val'][c]}"] = int(p.sum())
    a = assemble(pool, code, purge)
    # Check: every subset's last window ends before the next subset's first begins.
    s, e = a["anchor_t"] - (CTX - 1) * STEP_S, a["anchor_t"] + TGT * STEP_S
    for c in (0, 1):
        gap_h = (s[a["split"] == c + 1].min() - e[a["split"] == c].max()) / 3600
        assert gap_h > 0, f"subset {c} still overlaps subset {c + 1}"
        info[f"gap_h_{c}_{c + 1}"] = round(float(gap_h), 2)
    return a, info


def build_regionlat(pool):
    code, drop = axis_cut(pool["seq"], axis=0)
    a = assemble(pool, code, drop)
    return a, {"cut_lat": float(np.median(pool["seq"][:, CTX - 1, 0])),
               "dropped_straddling": int(drop.sum())}


def build_regionblock(pool):
    seq = pool["seq"]
    lat_mid = 0.5 * (CONFIG["roi"]["lat_min"] + CONFIG["roi"]["lat_max"])
    kx = 111.320 * np.cos(np.radians(lat_mid))

    def km(latlon):
        return np.stack([latlon[..., 0] * 110.574, latlon[..., 1] * kx], axis=-1)

    anchors = km(seq[:, CTX - 1, :2])
    km_ = KMeans(n_clusters=BLOCK_K, random_state=SEED, n_init=10).fit(anchors)
    steps = km(seq[:, :, :2]).reshape(-1, 2)
    lab = np.empty(len(steps), np.int16)
    for i in range(0, len(steps), 500_000):
        d = ((steps[i:i + 500_000, None, :] - km_.cluster_centers_[None]) ** 2).sum(-1)
        lab[i:i + 500_000] = d.argmin(1)
    lab = lab.reshape(len(seq), -1)

    anchor_lab = lab[:, CTX - 1]
    order = np.random.default_rng(SEED).permutation(BLOCK_K)
    test_blocks = []
    for b in order:
        test_blocks.append(int(b))
        if np.isin(anchor_lab, test_blocks).mean() >= BLOCK_TEST_FRAC:
            break
    in_test = np.isin(lab, test_blocks)
    small, big = in_test.all(axis=1), (~in_test).all(axis=1)
    drop = ~(small | big)
    code = side_codes(big, small)
    a = assemble(pool, code, drop)
    centers_deg = np.stack([km_.cluster_centers_[:, 0] / 110.574,
                            km_.cluster_centers_[:, 1] / kx], axis=1)
    return a, {"k": BLOCK_K, "test_blocks": test_blocks,
               "centers_latlon": centers_deg.round(4).tolist(),
               "anchor_share_test_blocks": float(np.isin(anchor_lab, test_blocks).mean()),
               "dropped_straddling": int(drop.sum())}


def build_type(pool, cls):
    if not TYPES_PATH.exists():
        raise SystemExit(f"{TYPES_PATH} missing: run src/r1_vessel_types.py first")
    vt = json.loads(TYPES_PATH.read_text())
    typ = np.array([vt.get(str(int(m)), "Unknown") for m in pool["mmsi"]])
    vs, is_c = pool["vessel_split"], typ == cls
    keep_eval = pool["wpos"] % CONFIG["eval_keep_every"] == 0
    tr = np.flatnonzero((vs == 0) & ~is_c)
    va = np.flatnonzero((vs == 1) & ~is_c & keep_eval)
    te = np.flatnonzero((vs == 2) & is_c & keep_eval)

    def pack(tr_i):
        idx = np.concatenate([tr_i, va, te])
        code = np.concatenate([np.zeros(len(tr_i), np.int8), np.ones(len(va), np.int8),
                               np.full(len(te), 2, np.int8)])
        return {"seq": pool["seq"][idx], "mmsi": pool["mmsi"][idx],
                "anchor_t": pool["anchor_t"][idx], "split": code, "wpos": pool["wpos"][idx]}

    all_tr = np.flatnonzero(vs == 0)
    ctl_tr = np.sort(np.random.default_rng(SEED).choice(all_tr, size=len(tr), replace=False))
    info = {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "n_test_vessels": int(len(np.unique(pool["mmsi"][te]))),
            "train_windows_removed": int(len(all_tr) - len(tr)),
            "ctl_type_share_train": float(np.mean(typ[ctl_tr] == cls))}
    return pack(tr), pack(ctl_tr), info


def write(name, arrays, info):
    out = WINDOWS_DIR / f"windows_tf_{name}.npz"
    np.savez_compressed(out, **arrays)
    n = {k: int((arrays["split"] == c).sum()) for k, c in (("train", 0), ("val", 1), ("test", 2))}
    print(f"  wrote {out.name}: {n} {info}", flush=True)
    return {"file": out.name, "counts": n, **info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--build", nargs="*", default=[],
                    choices=["timepurge", "regionlat", "regionblock", "type"])
    ap.add_argument("--types", nargs="*", default=["Fishing", "Passenger", "Tanker"])
    args = ap.parse_args()

    pool = load_pool()
    print(f"[{CORPUS}] dense pool: {len(pool['seq']):,} windows", flush=True)
    verify(pool)              # always: nothing new is written from a pool that drifted
    meta_path = WINDOWS_DIR / "SPLITS_R1.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for kind in args.build:
        if kind == "timepurge":
            meta["timepurge"] = write("timepurge", *build_timepurge(pool))
        elif kind == "regionlat":
            meta["regionlat"] = write("regionlat", *build_regionlat(pool))
        elif kind == "regionblock":
            meta["regionblock"] = write("regionblock", *build_regionblock(pool))
        elif kind == "type":
            for cls in args.types:
                hold, ctl, info = build_type(pool, cls)
                meta[f"type_{cls}"] = write(f"type_{cls}", hold, info)
                meta[f"typectl_{cls}"] = write(f"typectl_{cls}", ctl, info)
    meta["purge_note"] = PURGE_NOTE
    atomic_write_json(meta_path, meta)


if __name__ == "__main__":
    main()
