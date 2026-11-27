# Protocol before progress: leakage-aware evaluation of AIS trajectory prediction

[![Paper](https://img.shields.io/badge/Results%20in%20Engineering-10.1016%2Fj.rineng.2026.114381-blue)](https://doi.org/10.1016/j.rineng.2026.114381)
[![arXiv](https://img.shields.io/badge/arXiv-2609.25827-b31b1b)](https://arxiv.org/abs/2609.25827)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.22868234-1682d4)](https://doi.org/10.5281/zenodo.22868234)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Code, split manifests, configurations and results for

> Z. Raisi and V. M. Nazarzehi Had, "Protocol before progress: Leakage-aware evaluation of AIS-based vessel trajectory prediction," *Results in Engineering*, vol. 32, 114381, 2026. https://doi.org/10.1016/j.rineng.2026.114381 (open access)

When a new AIS trajectory model reports a lower error, how much of the gain belongs to the model, and how much to the split and the decoder? The paper builds a protocol that separates **leakage** (vessel-sharing, chronological and causal-history splits) from **distribution shift** (spatial and vessel-type hold-outs), and applies it to one month each of Danish (DMA) and US Gulf Coast (NOAA) AIS with four published systems and three controls. In short:

- A best-of-16 **oracle decoder** lowers TrAISformer's error by 2.1–3.2×; about three fifths of that a noise-perturbed constant-velocity predictor also obtains.
- **Sharing vessels** between training and test lowers the absolute-position models' 1-h error by 23–30% (62–67% at 57 M parameters), but by at most 9% with relative position tokens.
- **Region hold-outs** raise the absolute models' error to 5–8× that of constant velocity; the relative variant stays within 1.2×.

## Using the splits with your own model

The manifests are the main deliverable. Each `manifests/{dma,noaa}/prediction_<protocol>.csv.gz` has one row per prediction window:

| Column | Meaning |
|---|---|
| `mmsi` | Vessel identifier |
| `anchor_t` | Unix time of the last observed step of the window |
| `split` | `train`, `val` or `test` |

A window is 3 h of history and 3 h of horizon on a 10-min grid (errors are read off at 1, 2 and 3 h). Build your windows from the raw feed, key them by `(mmsi, anchor_t)`, and join:

```bash
python examples/load_split.py manifests/dma/prediction_vessel_disjoint.csv.gz
# test  windows=  3528 vessels=  465
# train windows= 46168 vessels= 2218
# val   windows=  3887 vessels=  463
# shared vessels: {('test', 'train'): 0, ('test', 'val'): 0, ('train', 'val'): 0}
```

**Recommended reporting** (Table 16 of the paper, abridged): use a vessel-disjoint manifest for any claim about new vessels; report single-shot error, with any best-of-N figure beside it together with a null-predictor control; add a spatial hold-out for claims about new waters; and normalize by constant velocity on the same test windows when comparing splits or corpora.

### Protocols

| Manifest | Protocol | Tests for |
|---|---|---|
| `random_control` | Random window split | Leaky control (what most papers report) |
| `vessel_disjoint` | No vessel in more than one subset | Reference split |
| `time_disjoint`, `time_disjoint_purged` | Chronological cut (purged: no window spans a boundary) | Temporal leakage |
| `causal_<early\|voyage>_<arm>` | Fixed test set; training differs only in earlier windows (`early`) or other voyages (`voyage`) of the test vessels. Arms: `clean`, `reduced` (data-volume control), `h25`/`h50`/`h100` (share of available history) | Causal-history leakage |
| `region_disjoint_lon`, `region_disjoint_lat` | Geographic cut at the median anchor longitude / latitude | Spatial shift |
| `spatial_blocks` | Traffic-aware k-means blocks inside the region | Location memorization |
| `type_holdout_<C>`, `type_control_<C>` | Vessel type C held out (DMA: Fishing, Passenger, Tanker), and a size-matched control | Vessel-type shift |

Window counts per manifest:

| Corpus | Manifest | Train | Val | Test |
|---|---|---:|---:|---:|
| DMA | `vessel_disjoint` | 46,168 | 3,887 | 3,528 |
| DMA | `random_control` | 46,027 | 3,676 | 3,757 |
| DMA | `time_disjoint` | 46,016 | 3,757 | 3,781 |
| DMA | `region_disjoint_lon` | 17,750 | 1,193 | 8,185 |
| NOAA | `vessel_disjoint` | 30,207 | 2,408 | 3,147 |
| NOAA | `random_control` | 30,833 | 2,631 | 2,689 |
| NOAA | `time_disjoint` | 30,828 | 2,678 | 2,585 |
| NOAA | `region_disjoint_lon` | 14,732 | 1,048 | 6,541 |

Table C.1 of the paper gives the size of every manifest. `experiments/splits/` holds the per-vessel modal ship type and length.

## Data

Neither raw AIS feed is redistributed. Download them from the providers:

- **DMA**: Danish Maritime Authority, http://aisdata.ais.dk/ (May 2026, 31 daily archives).
- **NOAA**: MarineCadastre, https://marinecadastre.gov/ais/ (Houston–Galveston, June 2023); `src/download_noaa_ais.sh`.

The manifests and results contain only MMSI, timestamps, split labels and model errors derived from these public feeds. Place the raw files under `data/`; all paths are relative to the repository root.

## Reproducing the paper

```bash
pip install -r requirements.txt

# 1. Preprocess and build windows (prefix with AIS_CORPUS=noaa for the US corpus)
python src/preprocess_dma.py            # or src/preprocess_noaa.py
python src/windows_traisformer.py       # also windows.py, windows_impute.py

# 2. Check that the manifests rebuild identically, and build the additional ones
python src/r1_make_splits.py --verify
python src/r1_make_splits.py --build timepurge regionlat regionblock
python src/make_causal_leak_windows.py

# 3. Train (one run; every run's config is in experiments/configs*/)
python src/train_traisformer.py --config experiments/configs/tf_mmsi.yaml

# 4. Full sweeps: resumable queues that skip runs whose result file exists
python experiments/r1/run_queue.py --machine all --lanes 1 --optional
python experiments/r2/make_jobs.py && python experiments/r2/run.py --lanes 2

# 5. Tables
python src/r1_analyze.py                # writes experiments/R1-RESULTS.md
python src/r2_analysis.py               # writes experiments/R2-RESULTS.md
```

The original first-submission sweeps are in `scripts/runs/`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Preprocessing (`preprocess_*.py`, `windows*.py`); the four comparators: TrAISformer and GATransformer reimplementations, AISFormer- and MGFormer-inspired reconstructions (`model_*.py`); controls (relative position tokens via `position: relative`, LSTM in `r1_train_seq2seq.py`, compact encoder `model.py`); training (`train_*.py`); oracle control (`oracle_control.py`); analysis and table/figure scripts |
| `manifests/` | Split manifests, as above |
| `experiments/configs*/` | YAML configuration of every run (first submission, R1, R2) |
| `experiments/results/`, `results_noaa/` | JSON metrics and training history of every run |
| `experiments/R1-RESULTS.md`, `R2-RESULTS.md` | Aggregated tables |
| `experiments/r1/`, `r2/` | Job lists and resumable runners |
| `examples/` | Applying a manifest to your own windows |

Per-window errors (`perwindow/*.npz`) and decoded trajectories (`r2_eval/*.npz`) used by the bootstrap and figure scripts are not in this repository because of their size. Get them from the [Zenodo record](https://doi.org/10.5281/zenodo.22868234), v1.3.0 and v1.4.0.

## Requirements

Python 3.10+, PyTorch 2.2 (developed with 2.2.1 and CUDA 11.8), NumPy 1.26, pandas 2.2, SciPy, scikit-learn, PyYAML and matplotlib (a LaTeX installation for the figures). Training was done on single RTX 4090 and RTX 3090 GPUs.

## Citation

```bibtex
@article{raisi2026protocol,
  author  = {Raisi, Zobeir and Nazarzehi Had, Vali Mohammad},
  title   = {Protocol before progress: Leakage-aware evaluation of {AIS}-based vessel trajectory prediction},
  journal = {Results in Engineering},
  volume  = {32},
  pages   = {114381},
  year    = {2026},
  doi     = {10.1016/j.rineng.2026.114381}
}
```

## License

Code: MIT (see `LICENSE`). The paper is open access under CC BY 4.0.
