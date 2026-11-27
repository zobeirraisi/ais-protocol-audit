"""LaTeX tables for the revised Sections 8 (leakage) and 9 (distribution shift) and Appendix C.

Every number is read from the result JSONs through the same helpers as
`src/r1_analyze.py` (which writes the Markdown record, experiments/R1-RESULTS.md),
so the paper and the record cannot drift apart. Nothing here is typed by hand.

Usage:  python src/r1_paper_tables.py
Writes: paper/paper-B-protocol-audit/table_r1_{leak,shift,causal,capacity,type}.tex
"""
from pathlib import Path

import numpy as np

from r1_analyze import (MODEL_LABEL, base_names, best_of_n, cap_rows, cv, ms, runs,
                        single_shot, slope_boot)
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paper-B-protocol-audit"
CORPORA = (("dma", "Danish (DMA)"), ("noaa", "US (NOAA)"))
PRED = ["tf", "af", "tfrel", "gat", "s2s", "ours"]
SHORT = {"tf": "TrAISformer", "af": "AISFormer-inspired", "tfrel": "TrAISformer, rel.",
         "gat": "GATransformer", "s2s": "LSTM on displacements", "ours": "Compact encoder"}


def cell(c, m, sp, fn=single_shot):
    """Mean constant-velocity ratio over seeds, or None."""
    base = cv(c, sp)
    rs = runs(c, base_names(c, m, sp))
    if not rs or base is None:
        return None, 0
    v = [fn(r) for r in rs]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)) / base if v else None), len(v)


def cell_sd(c, m, sp, fn=single_shot):
    """Sample SD over seeds of the constant-velocity ratio (R2.7), or None."""
    base = cv(c, sp)
    rs = runs(c, base_names(c, m, sp))
    if not rs or base is None:
        return None
    v = [x for x in (fn(r) for r in rs) if x is not None]
    return float(np.std(v, ddof=1)) / base if len(v) > 1 else None


def sd_cell(x):
    """Second-line SD entry, small type (R2.7)."""
    return "" if x is None else f"{{\\scriptsize$\\pm${x:.3f}}}"


def f3(x):
    return "---" if x is None else f"{x:.3f}"


def vs_random(x, rnd):
    """Ratio with its change against the random-window ratio in brackets (Reviewer 5)."""
    if x is None or rnd is None:
        return f3(x)
    return (f"{x:.3f}\\,{{\\scriptsize[{100 * (x - rnd) / rnd:+.0f}\\%]}}").replace("-", "$-$")


def neg(s):
    """Typeset hyphen-minus as a math minus."""
    return s.replace("-", "$-$")


def write(name, lines):
    p = OUT / f"table_r1_{name}.tex"
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p.relative_to(ROOT)}")


def leak_table():
    """Sec. 8: vessel-disjoint -> purged -> chronological -> random, CV ratios, both corpora.

    The random-window column comes last, after the stricter manifests (Reviewer 5)."""
    cols = ("vessel", "timepurge", "time", "random")
    L = [r"\begin{table*}",
         r"\caption{One-hour single-shot error as a ratio to constant velocity on each manifest's own "
         r"test windows, from the vessel-disjoint reference to the most permissive manifest. "
         r"\emph{Gap} is the vessel-disjoint ratio minus the random-window ratio, as a share of the "
         r"vessel-disjoint ratio: the error reduction a random split would report. For the chronological "
         r"manifests, the change of the ratio against the random-window ratio is given in brackets. Mean over three seeds "
         r"(six for Danish GATransformer), with the sample standard deviation over seeds in the line below; raw errors in km are in "
         r"\texttt{experiments/R1-RESULTS.md} of the released archive~\citep{raisi2026code}. \emph{rel.}: relative position tokens. Lower is better.}\label{tbl:leak}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lrrrrr@{\hspace{1.2em}}rrrrr@{}}",
         r"\toprule",
         r" & \multicolumn{5}{c}{Danish (DMA)} & \multicolumn{5}{c}{US (NOAA)} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         r"Model & Vessel & Purged & Chron. & Random & Gap & Vessel & Purged & Chron. & Random & Gap \\",
         r"\midrule"]
    for m in PRED:
        row = [SHORT[m]]
        for c, _ in CORPORA:
            v = {sp: cell(c, m, sp)[0] for sp in cols}
            row += [vs_random(v[sp], v["random"]) if sp in ("timepurge", "time") else f3(v[sp])
                    for sp in cols]
            g = (None if v["random"] is None or v["vessel"] is None
                 else 100 * (v["vessel"] - v["random"]) / v["vessel"])
            row.append("---" if g is None else f"{g:.0f}\\%".replace("-", "$-$"))
        L.append(" & ".join(row) + r" \\")
        sd = [""]
        for c, _ in CORPORA:
            sd += [sd_cell(cell_sd(c, m, sp)) for sp in cols] + [""]
        L.append(" & ".join(sd) + r" \\")
        if m == "af":
            L.append(r"\addlinespace")
    L.append(r"\midrule")
    row = ["Constant velocity (km)"]
    for c, _ in CORPORA:
        row += [f"{cv(c, sp):.2f}" for sp in cols] + [""]
    L += [" & ".join(row) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("leak", L)


def shift_table():
    """Sec. 9: vessel-disjoint reference against the three spatial hold-outs, CV ratios."""
    cols = ("vessel", "region", "regionlat", "regionblock")
    L = [r"\begin{table*}",
         r"\caption{One-hour single-shot error as a ratio to constant velocity under the spatial "
         r"hold-outs, against the vessel-disjoint reference. A ratio above 1 is worse than "
         r"extrapolating the anchor's speed and course. Constant velocity itself (km) is in the last "
         r"row; the unseen-bin rows give the share of test-context absolute latitude/longitude bins that "
         r"never occur in training. In brackets: the change of each hold-out's ratio against the same model's "
         r"random-window ratio (Table~\ref{tbl:leak}). \emph{rel.}: relative position tokens. Mean over three seeds (six for Danish "
         r"GATransformer), with the sample standard deviation over seeds in the line below.}\label{tbl:shift}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lrrrr@{\hspace{1.2em}}rrrr@{}}",
         r"\toprule",
         r" & \multicolumn{4}{c}{Danish (DMA)} & \multicolumn{4}{c}{US (NOAA)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Model & Vessel & Lon.\ cut & Lat.\ cut & Blocks & Vessel & Lon.\ cut & Lat.\ cut & Blocks \\",
         r"\midrule"]
    for m in PRED:
        row = [SHORT[m]]
        for c, _ in CORPORA:
            rnd = cell(c, m, "random")[0]
            row += [f3(cell(c, m, sp)[0]) if sp == "vessel" else vs_random(cell(c, m, sp)[0], rnd)
                    for sp in cols]
        L.append(" & ".join(row) + r" \\")
        sd = [""]
        for c, _ in CORPORA:
            sd += [sd_cell(cell_sd(c, m, sp)) for sp in cols]
        L.append(" & ".join(sd) + r" \\")
        if m == "af":
            L.append(r"\addlinespace")
    L.append(r"\midrule")
    row = ["Constant velocity (km)"]
    for c, _ in CORPORA:
        row += [f"{cv(c, sp):.2f}" for sp in cols]
    L.append(" & ".join(row) + r" \\")
    # unseen absolute bins, from the split statistics
    import json
    row = ["Unseen abs.\\ lat./lon.\\ bins"]
    for c, _ in CORPORA:
        st = json.loads((ROOT / ("experiments/results" if c == "dma" else "experiments/results_noaa")
                         / "r1_split_stats.json").read_text())
        files = {"vessel": "windows_tf.npz", "region": "windows_tf_region.npz",
                 "regionlat": "windows_tf_regionlat.npz", "regionblock": "windows_tf_regionblock.npz"}
        for sp in cols:
            u = st.get(files[sp], {}).get("unseen_test_context_bins")
            row.append("---" if u is None else f"{100 * u['abs_lat']:.0f}/{100 * u['abs_lon']:.0f}\\%")
    L += [" & ".join(row) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("shift", L)


def causal_table():
    """Sec. 8.3: causal vessel-history test, both corpora."""
    L = [r"\begin{table}",
         r"\caption{Causal test of vessel leakage (TrAISformer, one-hour error, km). The test set is fixed "
         r"within each block and only the training set changes; $\Delta$ is the seed-paired difference to "
         r"\emph{clean} (mean $\pm$ SE, three seeds). \emph{reduced}: clean minus $|H|$ random windows "
         r"(data-volume control); \emph{h25}--\emph{h100}: equal-size training sets in which 25--100\% of "
         r"the test vessels' available history $H$ replaces training-vessel windows.}\label{tbl:causal}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}llrrrr@{}}",
         r"\toprule",
         r" & Arm & Greedy & $\Delta$ greedy & Bo16 & $\Delta$ Bo16 \\",
         r"\midrule"]
    for c, name in CORPORA:
        pre = "tfc_" if c == "dma" else "r1_tfc_"
        first = True
        for v, arms in (("early", ("clean", "reduced", "h25", "h50", "h100")), ("voyage", ("clean", "h100"))):
            clean = {r["config"]["seed"]: r for r in runs(c, f"{pre}{v}_clean")}
            for a in arms:
                rs = {r["config"]["seed"]: r for r in runs(c, f"{pre}{v}_{a}")}
                if not rs:
                    continue
                common = sorted(set(rs) & set(clean))

                def delta(fn):
                    if a == "clean":
                        return "---"
                    d = np.array([fn(rs[s]) - fn(clean[s]) for s in common])
                    return f"${d.mean():+.3f}\\pm{d.std(ddof=1) / np.sqrt(len(d)):.3f}$"
                g = np.mean([single_shot(r) for r in rs.values()])
                b = np.mean([best_of_n(r) for r in rs.values()])
                L.append(f"{name.split(' ')[0] if first else ''} & {v}, {a} & {g:.2f} & {delta(single_shot)} & "
                         f"{b:.3f} & {delta(best_of_n)} \\\\")
                first = False
        if c == "dma":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("causal", L)


def capacity_table():
    """Appendix C: capacity sweep, absolute vs relative tokens, with the slope statistics."""
    L = [r"\begin{table*}",
         r"\caption{Capacity sweep. TrAISformer with absolute or relative position tokens at five sizes, "
         r"one-hour error as a ratio to constant velocity on the vessel-disjoint (V) and random-window (R) "
         r"manifests, three seeds per point. \emph{Gap} = (V $-$ R)/V. The slope is that of the per-seed "
         r"greedy gap (V $-$ R) on $\log_{10}$ parameters, with a 95\% seed-bootstrap interval.}\label{tbl:capacity}",
         r"\centering\small",
         r"\begin{tabular}{@{}llrrrrrrr@{}}",
         r"\toprule",
         r"Corpus & Tokens & Params (M) & Greedy V & Greedy R & Gap & Bo16 V & Bo16 R & Gap \\",
         r"\midrule"]
    notes = []
    for c, name in CORPORA:
        fits = {}
        for tok in ("abs", "rel"):
            pts = []
            for row in cap_rows(c, tok):
                v, r = row["vessel"], row["random"]
                if not v or not r:
                    continue
                gv, gr = np.mean([x[0] for x in v.values()]), np.mean([x[0] for x in r.values()])
                bv, br = np.mean([x[1] for x in v.values()]), np.mean([x[1] for x in r.values()])
                L.append(f"{name.split(' ')[0]} & {'absolute' if tok == 'abs' else 'relative'} & "
                         f"{row['params']} & {gv:.3f} & {gr:.3f} & {neg(f'{100 * (gv - gr) / gv:.0f}')}\\% & "
                         f"{bv:.3f} & {br:.3f} & {neg(f'{100 * (bv - br) / bv:.0f}')}\\% \\\\")
                pts += [(np.log10(row["params"] * 1e6), v[s][0] - r[s][0]) for s in set(v) & set(r)]
            x, y = np.array(pts).T
            boots = slope_boot(x, y)
            fits[tok] = boots
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rho, p = spearmanr(x, y)
            notes.append(f"{name.split(' ')[0]}, {'absolute' if tok == 'abs' else 'relative'}: slope "
                         + neg(f"{np.polyfit(x, y, 1)[0]:.3f} per decade [{lo:.3f}, {hi:.3f}], ")
                         + f"Spearman $\\rho={rho:.2f}$")
            L.append(r"\addlinespace" if tok == "abs" else "")
        k = min(len(fits["abs"]), len(fits["rel"]))
        d = fits["abs"][:k] - fits["rel"][:k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        notes.append(f"{name.split(' ')[0]}, absolute $-$ relative: " + neg(f"{np.median(d):.3f} [{lo:.3f}, {hi:.3f}]"))
        if c == "dma":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\footnotesize " + "; ".join(notes) + ".",
          r"\end{table*}"]
    write("capacity", L)


def type_table():
    """Appendix C: vessel-type hold-out (Danish, E9)."""
    L = [r"\begin{table}",
         r"\caption{Vessel-type hold-out on the Danish corpus (one-hour single-shot error, km). Both arms "
         r"are tested on the same held-out vessels of one type; \emph{held out} trains without that type, "
         r"the \emph{control} on an equal-size random subset that includes it. Ratio = held out / control, "
         r"per seed, mean over three seeds.}\label{tbl:type}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llrrrr@{}}",
         r"\toprule",
         r"Type & Model & $n$ & Held out & Control & Ratio \\",
         r"\midrule"]
    for t in ("Fishing", "Passenger", "Tanker"):
        for m in ("tf", "tfrel", "ours"):
            a = {r["config"]["seed"]: r for r in runs("dma", f"r1_{m}_type_{t}")}
            b = {r["config"]["seed"]: r for r in runs("dma", f"r1_{m}_typectl_{t}")}
            rat = [single_shot(a[s]) / single_shot(b[s]) for s in sorted(set(a) & set(b))]
            n = next(iter(a.values()))["n_test"]
            L.append(f"{t if m == 'tf' else ''} & {SHORT[m]} & {n if m == 'tf' else ''} & "
                     f"{np.mean([single_shot(r) for r in a.values()]):.2f} & "
                     f"{np.mean([single_shot(r) for r in b.values()]):.2f} & {np.mean(rat):.2f} \\\\")
        if t != "Tanker":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("type", L)


def impute_table():
    """Secs. 7.3 / 8.5: gap imputation, both corpora, vessel -> chronological -> region -> random."""
    names = {"dma": {"vessel": "{m}_mmsi", "random": "{m}_random", "time": "{m}_time",
                     "region": "{m}_region", "graphall": "{m}_mmsi_graphall"},
             "noaa": {"vessel": "r1_{m}_vessel", "random": "r1_{m}_random", "time": "r1_{m}_time",
                      "region": "r1_{m}_region", "graphall": "r1_{m}_vessel_graphall"}}
    cols = ("vessel", "time", "region", "random")

    def get(c, m, sp):
        rs = runs(c, names[c][sp].format(m=m))
        if c == "dma" and sp in ("random", "time", "region"):
            rs = rs + runs(c, f"r1_{m}_{sp}")              # original seed 42 + revision seeds 43/44
        if not rs:
            return None
        km = np.mean([r["test"]["mean_km"] for r in rs])
        li = np.mean([r["linear_interpolation"]["mean_km"] for r in rs])
        mid = np.mean([r["test"]["midgap_mean_km"] for r in rs])
        return km, km / li, li, mid, len(rs)

    L = [r"\begin{table*}",
         r"\caption{Long-range gap imputation (11 of 36 steps masked, about 110~minutes). Each cell is the "
         r"mean error over the masked steps in km, with the ratio to linear interpolation on the same test "
         r"windows in parentheses; for every other manifest the ratio's change against the random-window "
         r"manifest (\emph{Random} column) is given in brackets. \emph{Mid} is the error at the middle step of the gap on the "
         r"vessel-disjoint manifest; \emph{graph on all} fits the waypoint graph on every window instead of "
         r"the training windows. Mean over three seeds.}\label{tbl:impute}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{@{}llrrrrrr@{}}",
         r"\toprule",
         r"Corpus & Model & Vessel & Chronological & Lon.\ cut & Random & Mid & Graph on all \\",
         r"\midrule"]
    for c, name in CORPORA:
        lin = {}
        for m, lab in (("mg", "MGFormer-inspired"), ("mgng", "MGFormer, no graph"), ("oursimp", "Compact encoder")):
            cells = []
            rnd = get(c, m, "random")
            ref = rnd[1] if rnd else None
            for sp in cols:
                g = get(c, m, sp)
                if g is None:
                    cells.append("---")
                    continue
                lin[sp] = g[2]
                txt = f"{g[0]:.3f} ({g[1]:.3f})"
                if sp != "random" and ref is not None:
                    d = 100 * (g[1] - ref) / ref
                    txt += f" [{d:+.0f}\\%]".replace("-", "$-$")
                cells.append(txt)
            v = get(c, m, "vessel")
            ga = get(c, m, "graphall") if m == "mg" else None
            cells.append(f"{v[3]:.3f}" if v else "---")
            cells.append(f"{ga[0]:.3f}" if ga else "---")
            L.append(f"{name.split(' ')[0] if m == 'mg' else ''} & {lab} & " + " & ".join(cells) + r" \\")
        L.append(" & Linear interpolation & " + " & ".join(f"{lin[sp]:.3f}" for sp in cols) + r" & & \\")
        if c == "dma":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("impute", L)


def decoding_table():
    """Sec. 6: decoding protocols on the vessel-disjoint manifest, both corpora, 1/2/3 h."""
    H = ("1h", "2h", "3h")

    def dec(c, m, key):
        rs = runs(c, base_names(c, m, "vessel"))
        out = []
        for h in H:
            v = [r["test"][h][key]["mean_km"] if key != "single" else single_shot(r, h) for r in rs]
            out.append((np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)))
        return out

    def oracle(c, key):
        import json
        p = ROOT / ("experiments/results" if c == "dma" else "experiments/results_noaa") / "r1_oracle_vessel.json"
        t = json.loads(p.read_text())["test"]
        return [(t[h][key]["mean_km"], None, 1) for h in H]

    def floor(c, m):
        r = runs(c, base_names(c, m, "vessel"))[0]
        return [(r["test"][h]["quantization_floor"]["mean_km"], None, 1) for h in H]

    def fmt_(cells, bold=False):
        out = []
        for m_, sd, n in cells:
            t = f"{m_:.2f}" + (f" $\\pm$ {sd:.2f}" if n > 1 else "")
            out.append(t)
        return out

    rows = [("\\multicolumn{7}{@{}l}{\\emph{TrAISformer, absolute tokens}}", None)]
    rows += [("\\quad as published$^{a}$", ([(0.89, None, 1), (1.74, None, 1), (3.04, None, 1)], None))]
    for m, title in (("tf", "TrAISformer, absolute tokens"), ("af", "AISFormer-inspired, absolute tokens"),
                     ("tfrel", "TrAISformer, relative tokens")):
        if m != "tf":
            rows.append((f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}}", None))
        for key, lab in (("best_of_n", "best-of-16 (oracle)"), ("single_draw", "single random draw"),
                         ("greedy", "greedy")):
            rows.append((f"\\quad {lab}", (dec("dma", m, key), dec("noaa", m, key))))
    rows.append(("\\multicolumn{7}{@{}l}{\\emph{Single-shot regressors}}", None))
    for m, lab in (("gat", "GATransformer"), ("s2s", "LSTM on displacements"), ("ours", "Compact encoder")):
        rows.append((f"\\quad {lab}", (dec("dma", m, "single"), dec("noaa", m, "single"))))
    rows.append(("\\multicolumn{7}{@{}l}{\\emph{References}}", None))
    rows.append(("\\quad constant velocity, best-of-16$^{b}$", (oracle("dma", "best_of_n"), oracle("noaa", "best_of_n"))))
    rows.append(("\\quad constant velocity, deterministic", (oracle("dma", "deterministic"), oracle("noaa", "deterministic"))))
    rows.append(("\\quad quantization floor, absolute tokens$^{c}$", (floor("dma", "tf"), floor("noaa", "tf"))))
    rows.append(("\\quad quantization floor, relative tokens$^{c}$", (floor("dma", "tfrel"), floor("noaa", "tfrel"))))

    L = [r"\begin{table*}",
         r"\caption{Mean displacement error (km) at one, two and three hours on the vessel-disjoint test windows "
         r"of both corpora, under the best-of-16 oracle and under single-shot decoding of the same trained "
         r"models. Best-of-16 keeps, per window and horizon, the sampled rollout closest to the ground truth. "
         r"Means $\pm$ standard deviations over three seeds (six for Danish GATransformer). Lower is "
         r"better.}\label{tbl:tfprotocol}",
         r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrr@{\hspace{1.5em}}rrr@{}}",
         r"\toprule",
         r" & \multicolumn{3}{c}{Danish (DMA)} & \multicolumn{3}{c}{US (NOAA)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model and decoding & 1\,h & 2\,h & 3\,h & 1\,h & 2\,h & 3\,h \\",
         r"\midrule"]
    for lab, val in rows:
        if val is None:
            L.append(lab + r" \\")
        elif val[1] is None:
            L.append(lab + " & " + " & ".join(fmt_(val[0])) + r" & --- & --- & --- \\")
        else:
            L.append(lab + " & " + " & ".join(fmt_(val[0]) + fmt_(val[1])) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\begin{minipage}{0.95\textwidth}\footnotesize\raggedright",
          r"$^{a}$~Table~I of \citet{nguyen2021traisformer}, converted from nautical miles, on a chronological "
          r"split of Danish AIS in which the same vessels appear in training and test.\par",
          r"$^{b}$~The anchor's speed and course propagated forward, perturbed by isotropic Gaussian noise whose "
          r"scale is fitted on validation, sampled 16 times and given the same oracle selection; it reads nothing "
          r"from the trajectory beyond its last report.\par",
          r"$^{c}$~Error incurred by encoding the true future position into the tokens and decoding it back; no "
          r"model using that representation can go below it.\par",
          r"\end{minipage}", r"\end{table*}"]
    write("decoding", L)


def comp_table():
    """Sec. 9.3: spatial hold-outs with the test side matched to the training side on vessel type
    and on type x anchor speed (src/r1_reweight.py), as constant-velocity ratios, same weights in
    numerator and denominator. Cells whose Kish effective sample size is below 5% of the test windows
    are suppressed, below 10% marked."""
    import json
    models = ["tf", "af", "tfrel", "s2s", "ours"]
    sps = (("region", "Longitude cut"), ("regionlat", "Latitude cut"), ("regionblock", "Spatial blocks"))
    L = [r"\begin{table*}",
         r"\caption{Spatial hold-outs with the test windows reweighted to the training side's vessel-type "
         r"mix (\emph{type}) or to its joint distribution of vessel type and anchor speed in quartiles "
         r"(\emph{type $\times$ speed}). Values are one-hour single-shot error as a ratio to constant "
         r"velocity, both weighted alike, so a harder reweighted test set does not register as worse "
         r"transfer. \emph{ESS}: Kish effective sample size of the weights, as a share of the test windows; "
         r"cells below 5\% are omitted and those below 10\% marked $^{\dagger}$. All rows of a block come from "
         r"the same three runs per model, those that saved per-window errors; some are re-runs of the runs in "
         r"Table~\ref{tbl:shift}, so the unmatched ratios can differ slightly from it. "
         r"\emph{rel.}: relative position tokens.}\label{tbl:compmatch}",
         r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrrrr@{}}",
         r"\toprule",
         r"Corpus & Test windows & TrAISformer & AISFormer-insp. & TrAISformer, rel. & LSTM & Compact enc. & ESS \\",
         r"\midrule"]
    for c, name in CORPORA:
        j = json.loads((ROOT / ("experiments/results" if c == "dma" else "experiments/results_noaa")
                        / "r1_reweight.json").read_text())

        def val(m, sp, key):
            v = j.get(f"{m}_{sp}")
            if v is None:
                return "---"
            share = v["ess"][key] / v["n_test"] if key in v["ess"] else 1.0
            if share < 0.05:
                return "---"
            return f"{v['cv_ratio'][key]:.2f}" + ("$^{\\dagger}$" if share < 0.10 else "")

        first = True
        L.append(f"{name.split(' ')[0]} & Vessel-disjoint & " +
                 " & ".join(val(m, "vessel", "plain") for m in models) + r" & \\")
        for sp, lab in sps:
            ref = j[f"tf_{sp}"]
            for key, klab in (("plain", lab), ("type", "\\quad type-matched"),
                              ("type_speed", "\\quad type $\\times$ speed")):
                ess = "" if key == "plain" else f"{100 * ref['ess'][key] / ref['n_test']:.0f}\\%"
                L.append(f" & {klab} & " + " & ".join(val(m, sp, key) for m in models) + f" & {ess} \\\\")
        if c == "dma":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("compmatch", L)


if __name__ == "__main__":
    comp_table()
    leak_table()
    shift_table()
    causal_table()
    capacity_table()
    type_table()
    impute_table()
    decoding_table()
