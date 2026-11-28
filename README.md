# Protocol before progress: Leakage-aware evaluation of AIS trajectory prediction

[![Paper](https://img.shields.io/badge/Results%20in%20Engineering-114381-blue)](https://doi.org/10.1016/j.rineng.2026.114381)
[![arXiv](https://img.shields.io/badge/arXiv-2609.25827-b31b1b)](https://arxiv.org/abs/2609.25827)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.22868234-1682d4)](https://doi.org/10.5281/zenodo.22868234)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official code and split manifests for our *Results in Engineering* paper (open access).

How much of a reported gain in AIS trajectory prediction comes from the model, and how much from the split and the decoder? We give leakage-aware split manifests for two AIS corpora (Danish DMA and US NOAA) and use them to audit four published models.

<p align="center"><img src="assets/framework.png" width="90%"></p>

**Main findings**
- The best-of-16 **oracle decoder** lowers the error by 2–3×, and a noisy constant-velocity baseline gets most of that gain too.
- **Sharing vessels** between train and test lowers the 1-h error by 23–30%.
- On **unseen regions**, models that use absolute positions do 5–8× worse than constant velocity.

## Use the splits with your own model

Each `manifests/{dma,noaa}/prediction_<protocol>.csv.gz` lists one prediction window per row: `mmsi`, `anchor_t` (Unix time of the last observed step) and `split`. Each window has 3 h of history and 3 h of horizon on a 10-min grid. Key your windows by `(mmsi, anchor_t)` and join:

```bash
python examples/load_split.py manifests/dma/prediction_vessel_disjoint.csv.gz
```

| Manifest | What it tests |
|---|---|
| `vessel_disjoint` | **Reference split** (no vessel shared across subsets) |
| `random_control` | Leaky random split (what most papers report) |
| `time_disjoint[_purged]`, `causal_*` | Temporal and causal-history leakage |
| `region_disjoint_{lon,lat}`, `spatial_blocks` | Unseen sea areas |
| `type_holdout_<C>` | Unseen vessel type (DMA) |

**Recommendation:** report single-shot error on `vessel_disjoint`, normalized by constant velocity. If you report best-of-N, give it next to a null-predictor control.

## Reproduce

Raw AIS is not redistributed. Download [DMA](http://aisdata.ais.dk/) (May 2026) and [NOAA MarineCadastre](https://marinecadastre.gov/ais/) (Houston–Galveston, June 2023) into `data/`.

```bash
pip install -r requirements.txt
python src/preprocess_dma.py && python src/windows_traisformer.py          # AIS_CORPUS=noaa for NOAA
python src/r1_make_splits.py --verify                                       # rebuild and check the manifests
python src/train_traisformer.py --config experiments/configs/tf_mmsi.yaml   # one run
```

The YAML config of every run is in `experiments/configs*/`, and its metrics are in `experiments/results*/`. `experiments/r1/` and `experiments/r2/` have the full sweep runners. Per-window errors (`.npz`) are on [Zenodo](https://doi.org/10.5281/zenodo.22868234).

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

Code: MIT. Paper: CC BY 4.0.
