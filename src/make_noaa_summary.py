"""Summarize the second-corpus (NOAA) runs: mean +- population SD over seeds.

Reads experiments/results_noaa/*.json (seed suffix _s42/_s43/_s44) and writes
experiments/NOAA-SUMMARY.md with one table per model family, split regime in
rows, so the three protocol effects can be read straight off:
  - oracle:  TrAISformer best-of-16 vs greedy / single draw   (same model)
  - leakage: vessel-disjoint vs time vs random split           (greedy, ours)
  - region:  region-disjoint split
Danish numbers are NOT mixed in here; compare against the paper's tables.

Usage:  python src/make_noaa_summary.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES = REPO_ROOT / "experiments" / "results_noaa"
OUT = REPO_ROOT / "experiments" / "NOAA-SUMMARY.md"
H = ["1h", "2h", "3h"]
SPLITS = ["vessel", "time", "random", "region"]


def groups():
    g = defaultdict(list)
    for p in sorted(RES.glob("*.json")):
        m = re.match(r"(.+)_s(\d+)$", p.stem)
        if m:
            g[m.group(1)].append(json.loads(p.read_text()))
    return g


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def cell(runs, getter):
    try:
        return [ms([getter(r, h) for r in runs]) for h in H] + [str(len(runs))]
    except (KeyError, TypeError):
        return ["–"] * 3 + [str(len(runs))]


def table(title, rows):
    out = [f"### {title}", "", "| Row | 1 h | 2 h | 3 h | seeds |", "|---|---|---|---|---|"]
    out += ["| " + " | ".join([name] + c) + " |" for name, c in rows]
    return out + [""]


def main():
    g = groups()
    md = ["# NOAA Houston/Galveston (June 2023) — second corpus", "",
          "Mean displacement error (km) on each split's test set; mean ± population SD over seeds.", ""]
    for fam, label in [("tf", "TrAISformer"), ("af", "AISFormer-inspired")]:
        rows = []
        for sp in SPLITS:
            runs = g.get(f"{fam}_{sp}", [])
            if not runs:
                continue
            for dec in ["best_of_n", "single_draw", "greedy"]:
                rows.append((f"{sp}, {dec}", cell(runs, lambda r, h, d=dec: r["test"][h][d]["mean_km"])))
        if rows:
            md += table(label, rows)
    rows = []
    for sp in SPLITS:
        for pe in ["time_rope", "index_learned"]:
            runs = g.get(f"ours_{sp}_{pe}", [])
            if runs:
                rows.append((f"{sp}, {pe}", cell(runs, lambda r, h: r["test"][h]["mean_km"])))
    if rows:
        md += table("This paper's encoder (single-shot)", rows)

    gat = []
    for arm in ["full", "4fs", "nose"]:
        runs = g.get(f"gat_{arm}", [])
        if runs:
            try:
                ade = [r["ade_fde"]["ade_km"] if "ade_km" in r["ade_fde"] else list(r["ade_fde"].values())[0]
                       for r in runs]
                gat.append(f"| {arm} | {ms(ade)} | {len(runs)} |")
            except Exception as e:  # schema differs from the TrAISformer trainers; show raw keys
                gat.append(f"| {arm} | (parse error: {e}; keys={list(runs[0])[:8]}) | {len(runs)} |")
    if gat:
        md += ["### GATransformer arms (vessel-disjoint; ADE km)", "", "| Arm | ADE | seeds |", "|---|---|---|"] + gat + [""]

    oc = RES / "oracle_control_vessel.json"
    if oc.exists():
        d = json.loads(oc.read_text())
        md += ["### Oracle control (constant velocity + noise, best-of-16)", "", "```",
               json.dumps(d.get("test", d), indent=1)[:1500], "```", ""]
    OUT.write_text("\n".join(md))
    print("\n".join(md))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
