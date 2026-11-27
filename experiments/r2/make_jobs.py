"""Revision R2 (RINENG-D-26-20702R1, Reviewer 2): configs and job list.

Every R2 run is a rerun of a configuration already in the paper, unchanged
except for output flags:
  save_per_window  per-window, per-step test errors (R2.4, R2.6, R2.8)
  save_ckpt        the greedy-selected checkpoint of the token models, read by
                   r2_eval_tokens.py (teacher-forced vs free-running, R2.2;
                   decoded trajectories for kinematic consistency, R2.3)
Names: r2_<model>_<split>_s<seed>. Outputs go to the corpus result directory
like every other run.

Usage: python experiments/r2/make_jobs.py
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "configs_r2"
SEEDS3 = [42, 43, 44]
SEEDS6 = [42, 43, 44, 45, 46, 47]

# (corpus, model, split) -> (source config with {s} seed placeholder, trainer, seeds)
# Sources are the runs behind the paper's table cells (src/r1_analyze.base_names).
TF = "src/train_traisformer.py"
GAT = "src/train_gat.py"
OURS = "src/train_ours_tf.py"


def dma_seed(base):
    """DMA paper configs: seed 42 has no suffix."""
    return lambda s: f"experiments/configs/{base}.yaml" if s == 42 else \
        f"experiments/configs/{base}_s{s}.yaml"


SOURCES = {
    ("dma", "tf", "vessel"): (dma_seed("tf_mmsi_small"), TF, SEEDS3),
    ("dma", "af", "vessel"): (dma_seed("af_mmsi_small"), TF, SEEDS3),
    ("dma", "tfrel", "vessel"): (lambda s: f"experiments/configs_r1/dma/r1_tfrel_vessel_s{s}.yaml", TF, SEEDS3),
    ("dma", "tf", "region"): (dma_seed("tf_region"), TF, SEEDS3),
    ("dma", "tfrel", "region"): (lambda s: f"experiments/configs_r1/dma/r1_tfrel_region_s{s}.yaml", TF, SEEDS3),
    ("dma", "gat", "vessel"): (dma_seed("gat_mmsi_do2"), GAT, SEEDS6),
    ("dma", "gatnose", "vessel"): (dma_seed("gat_mmsi_do2_nose"), GAT, SEEDS6),
    ("noaa", "tf", "vessel"): (lambda s: f"experiments/configs_noaa/tf_vessel_s{s}.yaml", TF, SEEDS3),
    ("noaa", "af", "vessel"): (lambda s: f"experiments/configs_noaa/af_vessel_s{s}.yaml", TF, SEEDS3),
    ("noaa", "tfrel", "vessel"): (lambda s: f"experiments/configs_r1/noaa/r1_tfrel_vessel_s{s}.yaml", TF, SEEDS3),
    ("noaa", "tf", "region"): (lambda s: f"experiments/configs_noaa/tf_region_s{s}.yaml", TF, SEEDS3),
    ("noaa", "tfrel", "region"): (lambda s: f"experiments/configs_r1/noaa/r1_tfrel_region_s{s}.yaml", TF, SEEDS3),
    ("noaa", "gat", "vessel"): (lambda s: f"experiments/configs_noaa/gat_full_s{s}.yaml", GAT, SEEDS3),
    ("noaa", "gatnose", "vessel"): (lambda s: f"experiments/configs_noaa/gat_nose_s{s}.yaml", GAT, SEEDS3),
    ("noaa", "ours", "vessel"): (lambda s: f"experiments/configs_noaa/ours_vessel_time_rope_s{s}.yaml", OURS, SEEDS3),
}
EST_MIN = {"tf": 10, "af": 12, "tfrel": 7, "gat": 3, "gatnose": 3, "ours": 5}


def main():
    jobs = []
    for (corpus, model, split), (src, trainer, seeds) in SOURCES.items():
        d = OUT / corpus
        d.mkdir(parents=True, exist_ok=True)
        res = "experiments/results" if corpus == "dma" else "experiments/results_noaa"
        for s in seeds:
            cfg = yaml.safe_load((ROOT / src(s)).read_text())
            assert cfg["seed"] == s, (src(s), cfg["seed"])
            name = f"r2_{model}_{split}_s{s}"
            cfg["name"] = name
            cfg["save_per_window"] = True
            if trainer == TF:
                cfg["save_ckpt"] = f"experiments/ckpt_r2/{corpus}/{name}.pt"
            p = d / f"{name}.yaml"
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            jobs.append({"id": f"{corpus}:{name}", "corpus": corpus,
                         "cmd": ["python", trainer, "--config", str(p.relative_to(ROOT))],
                         "done": f"{res}/{name}.json", "est": EST_MIN[model]})
    # Longest first so the two lanes finish together.
    jobs.sort(key=lambda j: -j["est"])
    (ROOT / "experiments" / "r2" / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} jobs, ~{sum(j['est'] for j in jobs) / 60:.1f} GPU-h serial")


if __name__ == "__main__":
    main()
