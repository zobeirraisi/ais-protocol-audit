"""Appendix table of split-manifest sizes for both corpora (revision R1).

Reads the window files every prediction run trains on and writes, per manifest,
train/validation/test window counts, the number of test vessels and the share of
them that also appear in training. Numbers come from the files, never typed.

Usage:  python src/r1_make_split_table.py
Output: paper/paper-B-protocol-audit/table_split_counts.tex
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIN = {"dma": ROOT / "data/processed/windows", "noaa": ROOT / "data/processed/windows_noaa"}
OUT = ROOT / "paper/paper-B-protocol-audit/table_split_counts.tex"
ROWS = [("Random window", "windows_tf_random.npz"),
        ("Chronological", "windows_tf_time.npz"),
        ("Chronological, purged", "windows_tf_timepurge.npz"),
        ("Vessel-disjoint", "windows_tf.npz"),
        ("Region, longitude cut", "windows_tf_region.npz"),
        ("Region, latitude cut", "windows_tf_regionlat.npz"),
        ("Region, spatial blocks", "windows_tf_regionblock.npz")]


def stats(path):
    z = np.load(path)
    sp, m = z["split"], z["mmsi"]
    n = [int((sp == k).sum()) for k in (0, 1, 2)]
    te, tr = set(m[sp == 2].tolist()), set(m[sp == 0].tolist())
    return n, len(te), 100.0 * len(te & tr) / max(1, len(te))


def main():
    lines = [r"\begin{table*}",
             r"\caption{Size of every prediction split manifest: training, validation and test windows, "
             r"the number of test vessels, and the share of those vessels that also appear in the training "
             r"windows. All manifests are cut from one dense window pool per corpus; validation and test "
             r"keep every third window of a voyage, so no two evaluated contexts share a report. Region "
             r"manifests drop every window with steps on both sides of a boundary.}\label{tbl:splitcounts}",
             r"\centering\small",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}",
             r"\toprule",
             r" & \multicolumn{4}{c}{Danish (DMA)} & \multicolumn{4}{c}{US (NOAA)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Manifest & Train & Val. & Test & Test vessels (shared) & Train & Val. & Test & Test vessels (shared) \\",
             r"\midrule"]
    for name, f in ROWS:
        cells = []
        for c in ("dma", "noaa"):
            (tr, va, te), nv, sh = stats(WIN[c] / f)
            cells += [f"{tr:,}", f"{va:,}", f"{te:,}", f"{nv:,} ({sh:.0f}\\%)"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
