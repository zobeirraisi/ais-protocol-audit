"""Aggregate every revision-R1 result into one report (tables only, no prose).

Reads the original paper runs where they exist (so the published numbers are the
reference) and the r1_* runs for everything new, groups seeds by name
(`<base>`, `<base>_s43`, ...), and writes experiments/R1-RESULTS.md with:

  T1  prediction, 1-h single-shot error by model x split, both corpora, with the
      ratio to constant velocity on the same test set and the change relative to
      the random split (R5: random column first, consistent names)
  T2  best-of-16 for the token models, same layout
  T3  reproducibility of the reruns (r1_tf/ours vessel+region vs the paper runs)
  T4  imputation, model x split, both corpora, ratio to linear interpolation
  T5  capacity sweep, both corpora, gap and trend statistics
  T6  causal vessel-history test, both corpora
  T7  composition-matched region errors (from r1_reweight.json)
  T8  split statistics (from r1_split_stats.json)
  T9  vessel-type hold-out (E9)

Usage:  python src/r1_analyze.py
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = {"dma": ROOT / "experiments" / "results", "noaa": ROOT / "experiments" / "results_noaa"}
CORP = {"dma": "Danish (DMA)", "noaa": "US (NOAA)"}
SPLITS = ["random", "time", "timepurge", "vessel", "region", "regionlat", "regionblock"]
SPLIT_LABEL = {"random": "Random", "time": "Chronological", "timepurge": "Chron. purged",
               "vessel": "Vessel-disj.", "region": "Region (lon)", "regionlat": "Region (lat)",
               "regionblock": "Region (blocks)"}
MODELS = ["tf", "af", "tfrel", "gat", "s2s", "ours"]
MODEL_LABEL = {"tf": "TrAISformer (abs. tokens)", "af": "AISFormer-insp. (abs. tokens)",
               "tfrel": "TrAISformer (rel. tokens)", "gat": "GATransformer",
               "s2s": "LSTM (displacement)", "ours": "Compact encoder"}
H = ["1h", "2h", "3h"]


def base_names(corpus, model, split):
    """Result base names for one cell, original paper runs preferred."""
    d = {"dma": {
        ("tf", "vessel"): "tf_mmsi_small", ("tf", "random"): "tf_random",
        ("tf", "time"): "tf_time", ("tf", "region"): "tf_region",
        ("af", "vessel"): "af_mmsi_small", ("af", "random"): "af_random",
        ("af", "time"): "af_time", ("af", "region"): "af_region",
        # Compact encoder: revision reruns (current code, three seeds) on every manifest.
        ("ours", "vessel"): "r1_ours_vessel", ("ours", "random"): "r1_ours_random",
        ("ours", "time"): "r1_ours_time", ("ours", "region"): "r1_ours_region",
        ("gat", "vessel"): "gat_mmsi_do2", ("gat", "random"): "gat_random",
        ("gat", "time"): "gat_time", ("gat", "region"): "gat_region"},
         "noaa": {
        ("tf", "vessel"): "tf_vessel", ("tf", "random"): "tf_random",
        ("tf", "time"): "tf_time", ("tf", "region"): "tf_region",
        ("af", "vessel"): "af_vessel", ("af", "random"): "af_random",
        ("ours", "vessel"): "ours_vessel_time_rope", ("ours", "random"): "ours_random_time_rope",
        ("ours", "time"): "ours_time_time_rope", ("ours", "region"): "ours_region_time_rope",
        ("gat", "vessel"): "gat_full"}}[corpus]
    return d.get((model, split), f"r1_{model}_{split}")


def runs(corpus, base):
    pat = re.compile(rf"^{re.escape(base)}(_s\d+)?$")
    out = []
    for p in sorted(RES[corpus].glob(f"{base}*.json")):
        if pat.match(p.stem):
            out.append(json.loads(p.read_text()))
    return out


def single_shot(r, h="1h"):
    t = r["test"][h]
    return t["greedy"]["mean_km"] if "greedy" in t else t["mean_km"]


def best_of_n(r, h="1h"):
    return r["test"][h].get("best_of_n", {}).get("mean_km")


def cv(corpus, split, h="1h"):
    p = RES[corpus] / f"r1_oracle_{split}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["test"][h]["deterministic"]["mean_km"]


def ms(vals):
    v = np.array([x for x in vals if x is not None], float)
    if not len(v):
        return None, None, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def fmt(m, s, n, digits=2):
    if m is None:
        return "—"
    sd = f"±{s:.{digits}f}" if n > 1 else ""
    return f"{m:.{digits}f}{sd} ({n})"


def table_predict(lines, corpus, metric, title, models=MODELS):
    lines += [f"\n### {title} — {CORP[corpus]}\n",
              "Cell: mean±SD (seeds); [ratio to constant velocity on the same test set]; "
              "{change vs Random}.\n",
              "| Model | " + " | ".join(SPLIT_LABEL[s] for s in SPLITS) + " |",
              "|---|" + "---|" * len(SPLITS)]
    for m in models:
        vals = {}
        for s in SPLITS:
            rs = runs(corpus, base_names(corpus, m, s))
            vals[s] = ms([metric(r) for r in rs])
        if all(v[2] == 0 for v in vals.values()):
            continue
        ref = vals["random"][0]
        cells = []
        for s in SPLITS:
            mean, sd, n = vals[s]
            c = cv(corpus, s)
            cell = fmt(mean, sd, n)
            if mean is not None and c:
                cell += f" [{mean / c:.3f}]"
            if mean is not None and ref and s != "random":
                cell += f" {{{100 * (mean / ref - 1):+.0f}%}}"
            cells.append(cell)
        lines.append(f"| {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")
    lines.append("| Constant velocity | " + " | ".join(
        f"{cv(corpus, s):.2f}" if cv(corpus, s) else "—" for s in SPLITS) + " |")


def table_repro(lines):
    lines += ["\n### T3 Reproducibility of reruns (1-h greedy / single-shot, km)\n",
              "| Corpus | Model | Split | Paper runs | R1 rerun |", "|---|---|---|---|---|"]
    for c in ("dma", "noaa"):
        for m in ("tf", "ours"):
            for s in ("vessel", "region"):
                orig = {"vessel": "ours_tf_mmsi_time_rope", "region": "ours_tf_region_time_rope"}
                base = orig[s] if (c, m) == ("dma", "ours") else base_names(c, m, s)
                a = ms([single_shot(r) for r in runs(c, base)])
                b = ms([single_shot(r) for r in runs(c, f"r1_{m}_{s}")])
                lines.append(f"| {c} | {m} | {s} | {fmt(*a)} | {fmt(*b)} |")


def table_impute(lines):
    lines += ["\n### T4 Gap imputation (mean km over masked steps)\n",
              "Cell: mean±SD (seeds) [ratio to linear interpolation on the same test set]; "
              "midgap in the vessel column.\n",
              "| Corpus | Model | Random | Chronological | Vessel-disj. | Region (lon) | Vessel, graph on all |",
              "|---|---|---|---|---|---|---|"]
    names = {"dma": {"vessel": "{m}_mmsi", "random": "{m}_random", "time": "{m}_time",
                     "region": "{m}_region", "graphall": "{m}_mmsi_graphall"},
             "noaa": {"vessel": "r1_{m}_vessel", "random": "r1_{m}_random", "time": "r1_{m}_time",
                      "region": "r1_{m}_region", "graphall": "r1_{m}_vessel_graphall"}}
    for c in ("dma", "noaa"):
        for m, lab in (("mg", "MGFormer-insp."), ("mgng", "MGFormer, no graph"), ("oursimp", "Compact encoder")):
            cells, lin = [], []
            for s in ("random", "time", "vessel", "region", "graphall"):
                base = names[c][s].format(m=m)
                rs = runs(c, base)
                if c == "dma" and s in ("random", "time", "region"):
                    rs = rs + runs(c, f"r1_{m}_{s}")       # paper seed 42 + R1 seeds 43/44
                mean, sd, n = ms([r["test"]["mean_km"] for r in rs])
                li = ms([r["linear_interpolation"]["mean_km"] for r in rs])[0]
                cell = fmt(mean, sd, n, 3)
                if mean is not None:
                    cell += f" [{mean / li:.3f}]"
                    if s == "vessel":
                        cell += f" mid {ms([r['test']['midgap_mean_km'] for r in rs])[0]:.3f}"
                cells.append(cell)
                lin.append(li)
            if any(c_ != "—" for c_ in cells):
                lines.append(f"| {c} | {lab} | " + " | ".join(cells) + " |")
        lines.append(f"| {c} | Linear interpolation | " + " | ".join(
            f"{x:.3f}" if x else "—" for x in lin) + " |")


def cap_rows(c, tok="abs"):
    """Capacity points for absolute (E6) or relative (E6b/E6c) position tokens."""
    sizes = [("s1", 1.1), ("s3", 3.2), ("s7", 7.4), ("s16", 16.5), ("s57", 57.4)]
    out = []
    for sz, p in sizes:
        row = {"params": p, "n_params": []}
        for sp in ("vessel", "random"):
            if sz == "s7":
                base = base_names(c, "tf" if tok == "abs" else "tfrel", sp)
            elif tok == "rel":
                base = f"r1_tfrelcap_{sz}_{sp}"
            else:
                base = f"tfcap_{sz}_{sp}" if c == "dma" else f"r1_tfcap_{sz}_{sp}"
            rs = runs(c, base)
            seeds = {r["config"]["seed"]: r for r in rs}
            row["n_params"] += [r["n_params"] for r in rs if r.get("n_params")]
            row[sp] = {k: (single_shot(r) / cv(c, sp), best_of_n(r) / cv(c, sp)) for k, r in seeds.items()}
        if row["n_params"]:
            row["params"] = round(float(np.mean(row["n_params"])) / 1e6, 1)
        out.append(row)
    return out


def slope_boot(x, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) >= 2:
            boots.append(np.polyfit(x[i], y[i], 1)[0])
    return np.array(boots)


def table_capacity(lines):
    lines += ["\n### T5 Capacity sweep (TrAISformer, 1-h error / constant velocity)\n",
              "Params = mean trainable parameters of the runs (absolute and relative vocabularies differ "
              "slightly). Slopes use log10 of those counts.\n",
              "| Corpus | Tokens | Params (M) | Seeds (v/r) | Greedy vessel | Greedy random | Greedy gap (rel.) | "
              "Bo16 vessel | Bo16 random | Bo16 gap (rel.) |", "|---|---|---|---|---|---|---|---|---|---|"]
    stats = []
    for c in ("dma", "noaa"):
        fits = {}
        for tok in ("abs", "rel"):
            pts = []          # (log10 params, gap) per paired seed, greedy
            for row in cap_rows(c, tok):
                v, r = row["vessel"], row["random"]
                if not v or not r:
                    lines.append(f"| {c} | {tok} | {row['params']} | {len(v)}/{len(r)} | — | — | — | — | — | — |")
                    continue
                gv = np.mean([x[0] for x in v.values()]); gr = np.mean([x[0] for x in r.values()])
                bv = np.mean([x[1] for x in v.values()]); br = np.mean([x[1] for x in r.values()])
                lines.append(f"| {c} | {tok} | {row['params']} | {len(v)}/{len(r)} | {gv:.3f} | {gr:.3f} | "
                             f"{gv - gr:.3f} ({100 * (gv - gr) / gv:.0f}%) | {bv:.3f} | {br:.3f} | "
                             f"{bv - br:.3f} ({100 * (bv - br) / bv:.0f}%) |")
                for s in set(v) & set(r):
                    pts.append((np.log10(row["params"] * 1e6), v[s][0] - r[s][0]))
            if len({p for p, _ in pts}) >= 3:
                x, y = np.array(pts).T
                slope = np.polyfit(x, y, 1)[0]
                boots = slope_boot(x, y)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rho, p = spearmanr(x, y)
                fits[tok] = boots
                stats.append(f"- {c} {tok}: greedy gap vs log10(params): slope {slope:.3f} per decade "
                             f"(95% bootstrap CI [{lo:.3f}, {hi:.3f}], {len(x)} paired seed points); "
                             f"Spearman rho {rho:.2f} (p={p:.1e})")
        if len(fits) == 2:
            k = min(len(fits["abs"]), len(fits["rel"]))
            d = fits["abs"][:k] - fits["rel"][:k]          # independent bootstraps, paired by index
            lo, hi = np.percentile(d, [2.5, 97.5])
            stats.append(f"- {c}: slope difference abs − rel {np.median(d):.3f} per decade "
                         f"(95% CI [{lo:.3f}, {hi:.3f}])")
    lines += ["", *stats]


def table_type(lines):
    lines += ["\n### T9 Vessel-type hold-out (DMA, E9; 1-h single-shot km)\n",
              "Same test set per type: held-out vessels of that type. *Held out* trains without the type; "
              "*control* trains on an equal-size random subset of the vessel-disjoint training side "
              "(type included). Ratio = held-out / control, per seed, mean±SD.\n",
              "| Type | Model | n test | Held out | Control | Ratio |", "|---|---|---|---|---|---|"]
    for t in ("Fishing", "Passenger", "Tanker"):
        for m in ("tf", "tfrel", "ours"):
            a = {r["config"]["seed"]: r for r in runs("dma", f"r1_{m}_type_{t}")}
            b = {r["config"]["seed"]: r for r in runs("dma", f"r1_{m}_typectl_{t}")}
            if not a or not b:
                lines.append(f"| {t} | {MODEL_LABEL[m]} | — | — | — | — |")
                continue
            ka, kb = [single_shot(r) for r in a.values()], [single_shot(r) for r in b.values()]
            rat = [single_shot(a[s]) / single_shot(b[s]) for s in set(a) & set(b)]
            n = next(iter(a.values()))["n_test"]
            lines.append(f"| {t} | {MODEL_LABEL[m]} | {n} | {fmt(*ms(ka))} | {fmt(*ms(kb))} | {fmt(*ms(rat), digits=3)} |")


def table_causal(lines):
    lines += ["\n### T6 Causal vessel-history test (1-h km; Δ = per-seed difference to clean, mean±SE)\n",
              "| Corpus | Arm | Greedy | Δ greedy | Bo16 | Δ Bo16 | seeds |", "|---|---|---|---|---|---|---|"]
    for c in ("dma", "noaa"):
        pre = "tfc_" if c == "dma" else "r1_tfc_"
        for v, arms in (("early", ("clean", "reduced", "h25", "h50", "h100")), ("voyage", ("clean", "h100"))):
            clean = {r["config"]["seed"]: r for r in runs(c, f"{pre}{v}_clean")}
            for a in arms:
                rs = {r["config"]["seed"]: r for r in runs(c, f"{pre}{v}_{a}")}
                if not rs:
                    continue
                g = ms([single_shot(r) for r in rs.values()])
                b = ms([best_of_n(r) for r in rs.values()])
                common = sorted(set(rs) & set(clean))
                def delta(fn):
                    d = np.array([fn(rs[s]) - fn(clean[s]) for s in common])
                    if a == "clean" or not len(d):
                        return "—"
                    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                    return f"{d.mean():+.3f}±{se:.3f}"
                lines.append(f"| {c} | {v} {a} | {fmt(*g)} | {delta(single_shot)} | "
                             f"{fmt(*b, 3)} | {delta(best_of_n)} | {len(rs)} |")


def table_reweight(lines):
    lines += ["\n### T7 Composition-matched 1-h error (test reweighted to the training side)\n",
              "km columns: vessel-type matching only. Ratio columns: weighted error / weighted constant "
              "velocity, same weights (the quantity the paper reports). ESS: Kish effective sample size.\n",
              "| Corpus | Run | Seeds | Plain km | Type-matched km | Ratio plain | type | speed | type×speed | "
              "ESS type / type×speed (n) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in ("dma", "noaa"):
        p = RES[c] / "r1_reweight.json"
        if not p.exists():
            continue
        for k, v in json.loads(p.read_text()).items():
            q, sd, e = v["cv_ratio"], v["cv_ratio_sd"], v["ess"]
            lines.append(f"| {c} | {k} | {v['n_seeds']} | {v['plain_mean']:.2f}±{v['plain_sd']:.2f} | "
                         f"{v['matched_mean']:.2f}±{v['matched_sd']:.2f} | {q['plain']:.3f} | "
                         f"{q['type']:.3f}±{sd['type']:.3f} | {q['speed']:.3f} | "
                         f"{q['type_speed']:.3f}±{sd['type_speed']:.3f} | "
                         f"{e['type']:.0f} / {e['type_speed']:.0f} ({v['n_test']}) |")


def table_stats(lines):
    lines += ["\n### T8 Train vs test shift per split\n",
              "| Corpus | Manifest | type TVD | speed train→test (KS) | 6-h travel train→test km (KS) | "
              "unseen abs lat / lon bins | unseen rel bins |", "|---|---|---|---|---|---|---|"]
    for c in ("dma", "noaa"):
        p = RES[c] / "r1_split_stats.json"
        for k, r in json.loads(p.read_text()).items():
            u = r["unseen_test_context_bins"]
            lines.append(f"| {c} | {k.replace('windows_tf', '').replace('.npz', '') or '_vessel'} | "
                         f"{r['type_tvd']:.3f} | {r['speed_kn']['train_mean']:.1f}→{r['speed_kn']['test_mean']:.1f} "
                         f"({r['speed_kn']['ks']:.2f}) | {r['travel_6h_km']['train_mean']:.0f}→"
                         f"{r['travel_6h_km']['test_mean']:.0f} ({r['travel_6h_km']['ks']:.2f}) | "
                         f"{100 * u['abs_lat']:.1f}% / {100 * u['abs_lon']:.1f}% | "
                         f"{100 * max(u['rel_east'], u['rel_north']):.1f}% |")


def main():
    lines = ["# Revision R1 — aggregated results (auto-generated by src/r1_analyze.py; do not hand-edit)\n",
             "1-h horizon unless stated. Paper runs are used where they exist; r1_* runs otherwise.\n"]
    for c in ("dma", "noaa"):
        table_predict(lines, c, single_shot, "T1 Prediction, 1-h single-shot error (km)")
    for c in ("dma", "noaa"):
        table_predict(lines, c, best_of_n, "T2 Prediction, 1-h best-of-16 error (km)",
                      models=["tf", "af", "tfrel"])
    table_repro(lines)
    table_impute(lines)
    table_capacity(lines)
    table_causal(lines)
    table_reweight(lines)
    table_stats(lines)
    table_type(lines)
    out = ROOT / "experiments" / "R1-RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(ROOT)} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
