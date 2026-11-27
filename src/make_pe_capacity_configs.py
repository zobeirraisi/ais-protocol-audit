"""Emit the large-backbone positional-encoding configs.

The encoding ablation was run at 0.43 M parameters, deliberately: the point was
to isolate the encoding rather than to win on capacity. That leaves the
reviewer's question open --- a continuous-time encoding might only pay off in a
model with enough capacity to exploit fine timing structure, and a null measured
on a compact backbone would not see it.

This re-runs the full arm set at roughly ten times the parameters (d_model 256,
6 layers, ff 1024, 8 heads) at the one-hour horizon, three seeds each. The
learning rate is lowered to 4e-4, the usual concession a wider model needs;
everything else is held at the small model's values so the arms remain
comparable to each other, which is what the null is about.

A capacity control is included: if the large backbone does not beat the small
one on the shared arms, the extra capacity is not being used and the comparison
says nothing about capacity. That check is reported alongside the arms.
"""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"

BIG = {
    "d_model": 256, "n_heads": 8, "n_layers": 6, "ff": 1024, "dropout": 0.1,
    "lr": 0.0004, "weight_decay": 0.01, "batch_size": 1024, "epochs": 20,
}
ARMS = ["time_rope", "index_learned", "index_rope", "none", "time_linear"]
SEEDS = [42, 43, 44]


def main():
    written = []
    for arm in ARMS:
        for s in SEEDS:
            suf = "" if s == 42 else f"_s{s}"
            name = f"{arm}_big{suf}"
            cfg = dict(BIG, name=name, pe_mode=arm, seed=s)
            (CONFIG_DIR / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            written.append(name)
    (REPO_ROOT / "logs" / "pe_big_run_order.txt").write_text("\n".join(written) + "\n")
    print(f"wrote {len(written)} configs")


if __name__ == "__main__":
    main()
