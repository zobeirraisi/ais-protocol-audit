"""Tables for the two leakage experiments added in response to review.

Causal vessel-leakage test (make_causal_leak_windows.py, configs tfc_*):
  one fixed test set per variant, training sets that differ only in whether they
  hold windows of the test vessels. Reports the 1 h error on that fixed set per arm
  (mean +/- SD over seeds) and, per seed, the paired difference to the size-matched
  clean arm, so the contrast is not confounded by which windows are being scored.

Within-family capacity sweep (configs tfcap_*):
  TrAISformer at six sizes on the vessel-disjoint pool and on the random-window
  pool, three seeds each. Reports the 1 h greedy and best-of-16 error as a ratio to
  constant velocity on each pool, and the resulting leakage gap per size.

Usage: python src/make_leak_causal_capacity_tables.py
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "experiments" / "results"
OUT = REPO / "paper" / "paper-B-protocol-audit"
SEEDS = (42, 43, 44)


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cv(name, h="1h"):
    r = load(name)
    return r["test"][h]["deterministic"]["mean_km"] if r else None


def vals(prefix, dec, h="1h"):
    out = []
    for s in SEEDS:
        r = load(f"{prefix}_s{s}")
        out.append(r["test"][h][dec]["mean_km"] if r else np.nan)
    return np.array(out)


def vals_alias(prefix, dec, h="1h"):
    """Like vals(), but the unsuffixed file is seed 42 (as for tf_mmsi_small)."""
    out = []
    for s_ in SEEDS:
        r = load(f"{prefix}_s{s_}") or (load(prefix) if s_ == SEEDS[0] else None)
        out.append(r["test"][h][dec]["mean_km"] if r else np.nan)
    return np.array(out)


def ms(a, nd=2):
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return "---"
    return f"{a.mean():.{nd}f}\\,$\\pm$\\,{a.std(ddof=1):.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f}"


def causal(out):
    arms = [("clean", "Clean (train vessels only)"),
            ("reduced", "Clean, reduced by $|H|$ windows"),
            ("h25", "Leaky, 25\\% of $H$"), ("h50", "Leaky, 50\\% of $H$"),
            ("h100", "Leaky, 100\\% of $H$")]
    cfg = json.loads((REPO / "data/processed/windows/CAUSAL_LEAK_CONFIG.json").read_text())
    lines = [
        "\\begin{table*}",
        "\\caption{Causal vessel-leakage test. The test set is held fixed within each block; "
        "only the training set changes. $H$ is the set of windows of the test vessels that "
        "share no report with any test window (earlier in time for \\emph{early}; other "
        "voyages of the same vessels for \\emph{voyage}). Every arm except \\emph{reduced} "
        "has the same number of training windows as the clean arm, the leaky arms "
        "replacing that many train-vessel windows by windows of the test vessels. "
        "Entries: one-hour mean displacement error (km), mean\\,$\\pm$\\,SD over three "
        "seeds; $\\Delta$ is the per-seed difference to the clean arm, mean\\,$\\pm$\\,SE, "
        "negative meaning the test vessels' own history helped.}\\label{tbl:causalleak}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R@{}}",
        "\\toprule",
        "Training set & Greedy & $\\Delta$ greedy & Best-of-16 & $\\Delta$ best-of-16 \\\\",
    ]
    summary = {}
    for var, label in (("early", "Early history"), ("voyage", "Other voyages")):
        info = cfg[var]
        c = cv(f"oracle_control_causal_{var}")
        lines += ["\\midrule",
                  f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{label}}}: "
                  f"{info['n_E']:,} test windows from {info['n_E_vessels']} vessels; "
                  f"$|H|$\\,=\\,{info['n_H_available']:,}; constant velocity {c:.2f}~km}} \\\\"
                  if c else "\\midrule"]
        clean_g, clean_b = vals(f"tfc_{var}_clean", "greedy"), vals(f"tfc_{var}_clean", "best_of_n")
        for arm, name in arms:
            g, b = vals(f"tfc_{var}_{arm}", "greedy"), vals(f"tfc_{var}_{arm}", "best_of_n")
            if np.isnan(g).all():
                continue
            if arm == "clean":
                dg = db = "---"
            else:
                dgv, dbv = g - clean_g, b - clean_b
                se = lambda a: np.nanstd(a, ddof=1) / np.sqrt(np.sum(~np.isnan(a))) if np.sum(~np.isnan(a)) > 1 else float("nan")
                dg = f"{np.nanmean(dgv):+.3f}\\,$\\pm$\\,{se(dgv):.3f}"
                db = f"{np.nanmean(dbv):+.3f}\\,$\\pm$\\,{se(dbv):.3f}"
                summary[(var, arm)] = (np.nanmean(dgv), se(dgv), np.nanmean(dbv), se(dbv),
                                       np.nanmean(dgv) / np.nanmean(clean_g))
            lines.append(f"{name} & {ms(g)} & {dg} & {ms(b, 3)} & {db} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    (OUT / "table_causal_leak.tex").write_text("\n".join(lines) + "\n")
    for k, v in summary.items():
        print(f"causal {k}: greedy delta {v[0]:+.3f}+/-{v[1]:.3f} ({v[4]:+.1%}), "
              f"best16 delta {v[2]:+.3f}+/-{v[3]:.3f}")


def capacity(out):
    # 7.4 M is the selected TrAISformer configuration (tf_mmsi_small / tf_random);
    # the s06 and s7 sweep configs were never run, so 0.6 M is omitted.
    sizes = [("s1", "1.1"), ("s3", "3.2"), ("s7", "7.4"),
             ("s16", "16.5"), ("s57", "57.4")]
    alias = {"tfcap_s7_vessel": "tf_mmsi_small", "tfcap_s7_random": "tf_random"}
    cv_v, cv_r = cv("oracle_control"), cv("oracle_control_random")
    lines = [
        "\\begin{table*}",
        "\\caption{Leakage gap within one model family. TrAISformer (published loss and "
        "decoder) trained at five sizes on the vessel-disjoint pool and on the random-window "
        "pool, three seeds each except 57.4~M (one seed), everything else fixed. Entries: one-hour error as a ratio to "
        "constant velocity on the pool's own test split (mean over seeds); gap is the ratio "
        "difference, and ``relative'' the fraction of the vessel-disjoint error removed by "
        "the permissive split.}\\label{tbl:capleak}",
        "\\begin{tabular*}{\\tblwidth}{@{} R R R R R R R@{}}",
        "\\toprule",
        "Params (M) & \\multicolumn{3}{c}{Greedy} & \\multicolumn{3}{c}{Best-of-16} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        " & Vessel & Random & Gap (rel.) & Vessel & Random & Gap (rel.) \\\\",
        "\\midrule",
    ]
    for key, par in sizes:
        cells = []
        for dec in ("greedy", "best_of_n"):
            pv, pr = f"tfcap_{key}_vessel", f"tfcap_{key}_random"
            v = np.nanmean(vals_alias(alias.get(pv, pv), dec)) / cv_v
            r = np.nanmean(vals_alias(alias.get(pr, pr), dec)) / cv_r
            if np.isnan(v) or np.isnan(r):
                cells += ["---"] * 3
                continue
            cells += [f"{v:.3f}", f"{r:.3f}", f"{v - r:.3f} ({(v - r) / v * 100:.0f}\\%)"]
            print(f"capacity {par}M {dec}: vessel {v:.3f} random {r:.3f} gap {v - r:.3f} ({(v - r) / v:.1%})")
        lines.append(f"{par} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    (OUT / "table_capacity_leak.tex").write_text("\n".join(lines) + "\n")


def protocol_ablation(out):
    """Which released TrAISformer detail moves the number: loss, decoder, or both."""
    arms = [("Plain cross-entropy, unrestricted sampling", "tfa_plain"),
            ("+ multi-resolution (blur) loss", "tfa_blur"),
            ("+ vicinity / top-$k$ decoder", "tfa_dec"),
            ("Both (published protocol)", "tf_mmsi_small")]
    lines = [
        "\\begin{table*}",
        "\\caption{Which released TrAISformer detail moves the number. The 7.4~M model on the "
        "vessel-disjoint split, one-hour mean displacement error (km), mean\\,$\\pm$\\,SD over "
        "three seeds. The blur loss is the released multi-resolution cross-entropy "
        "(two smoothing passes, weight 1); the decoder restricts each step to the top-10 logits "
        "and, for latitude and longitude, to a 40-bin vicinity of the previous position. "
        "Oracle factor is greedy over best-of-16.}\\label{tbl:protocolabl}",
        "\\begin{tabular*}{\\tblwidth}{@{} L R R R R@{}}",
        "\\toprule",
        "Configuration & Greedy & Single draw & Best-of-16 & Oracle factor \\\\",
        "\\midrule",
    ]
    for label, base in arms:
        def v(dec):
            out_ = []
            for suf in ("_s42" if base.startswith("tfa") else "", "_s43", "_s44"):
                r = load(base + suf)
                if r:
                    out_.append(r["test"]["1h"][dec]["mean_km"])
            return np.array(out_) if out_ else np.array([np.nan])
        g, sd_, b = v("greedy"), v("mean_of_n"), v("best_of_n")
        f = np.nanmean(g) / np.nanmean(b)
        lines.append(f"{label} & {ms(g)} & {ms(sd_)} & {ms(b, 3)} & {f:.2f} \\\\")
        print(f"protocol {label}: greedy {np.nanmean(g):.3f} single {np.nanmean(sd_):.3f} best16 {np.nanmean(b):.3f} factor {f:.2f}")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    (OUT / "table_protocol_ablation.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    causal(OUT)
    capacity(OUT)
    protocol_ablation(OUT)
