"""Small helpers shared by the revision-R1 (Results in Engineering) experiments.

Three things every trainer needs once runs are queued over several days and two
machines:

  atomic writes   a result file appears only when it is complete, so the job
                  queue can treat "result exists" as "job done" and a run killed
                  mid-write is simply rerun.
  smoke subsets   `max_windows` in a config keeps the first N windows of each
                  split and marks the rest -1, so a CPU smoke test exercises the
                  real code path in seconds. Unset, nothing changes.
  per-window      test errors per window, so composition-matched and per-type
  errors          analyses can be done afterwards without retraining.
"""
import io
import json
import os
from pathlib import Path

import numpy as np


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2))


def limit_split(split, cfg):
    """Return a copy of `split` with at most cfg['max_windows'] windows per code.

    Windows beyond the limit get code -1, which no trainer selects. Used only by
    smoke tests; without `max_windows` the input is returned unchanged.
    """
    n_max = cfg.get("max_windows")
    if not n_max:
        return split
    out = np.full_like(split, -1)
    for c in (0, 1, 2):
        idx = np.flatnonzero(split == c)[: int(n_max)]
        out[idx] = c
    return out


def save_perwindow(results_dir, name, **arrays):
    """Write per-window test arrays to <results_dir>/perwindow/<name>.npz atomically."""
    out = Path(results_dir) / "perwindow" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, out)
    return out
