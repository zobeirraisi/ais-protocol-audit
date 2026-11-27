"""Emit the config grid for the revision's two positional-encoding additions.

Two things are being closed here, both raised in review of the first draft:

  1. The CTLPE arm. The original ablation contrasted continuous-time rotary
     against index-based encodings, which leaves open whether the null is a
     property of continuous *time* or of *rotary*. `time_linear` (Kim & Lee,
     arXiv:2409.20092) is continuous-time and additive/monotone rather than
     multiplicative/periodic, so running it separates those two.

  2. The horizon. The original ablation ran at 1 h only, so the null was scoped
     to one operational horizon. This runs the full arm set at 2 h and 3 h on
     corpora built by `windows.py --horizon-seconds`, which reuse the canonical
     MMSI split and are therefore leak-free against the same test vessels.

Everything except the PE arm, the seed and the corpus is held at the values the
1 h ablation already used, so the new cells drop straight into Table 1.
"""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"

BASE = {
    "d_model": 128, "n_heads": 4, "n_layers": 3, "ff": 256, "dropout": 0.1,
    "lr": 0.0008, "weight_decay": 0.01, "batch_size": 1024, "epochs": 20,
}
ARMS = ["time_rope", "index_learned", "index_rope", "none", "time_linear"]
SEEDS = [42, 43, 44]
# (suffix, samples file). None = the canonical 1 h corpus.
HORIZONS = [("", None), ("_h2", "samples_h2.npz"), ("_h3", "samples_h3.npz")]


def emit(name, pe_mode, seed, samples=None, drop_features=None):
    cfg = dict(BASE, name=name, pe_mode=pe_mode, seed=seed)
    if samples:
        cfg["samples"] = samples
    if drop_features:
        cfg["drop_features"] = drop_features
    (CONFIG_DIR / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return name


def main():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for hsuf, samples in HORIZONS:
        for arm in ARMS:
            # The 1 h cells for the four original arms already exist and are
            # reported in Table 1; only the new CTLPE arm is added there.
            if hsuf == "" and arm != "time_linear":
                continue
            for seed in SEEDS:
                ssuf = "" if seed == 42 else f"_s{seed}"
                written.append(emit(f"{arm}{hsuf}{ssuf}", arm, seed, samples))

    # Confound control for the new arm at 1 h, matching the existing
    # *_nodt arms: zero the dt_min feature column so the positional encoding is
    # the model's only surviving temporal signal.
    for seed in SEEDS:
        ssuf = "" if seed == 42 else f"_s{seed}"
        written.append(emit(f"time_linear_nodt{ssuf}", "time_linear", seed,
                            drop_features=[2]))

    print(f"wrote {len(written)} configs to {CONFIG_DIR}")
    for n in written:
        print(" ", n)


if __name__ == "__main__":
    main()
