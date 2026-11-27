"""Minimal resumable lane runner for the R2 jobs (runs on the RTX 3090 server only).

A job is done when its result JSON exists (trainers write it last, atomically).
Each lane takes the next job that is neither done nor claimed; claims are
directories in logs/r2/locks (mkdir is atomic). A failed job is logged and
skipped. Logs: logs/r2/<corpus>__<name>.log.

Usage (from the repo root on the 3090):
    .venv/bin/python experiments/r2/run.py --lanes 2 [--jobs experiments/r2/jobs.json]
    .venv/bin/python experiments/r2/run.py --status
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs" / "r2"
LOCKS = LOGS / "locks"


def load(path):
    return json.loads(Path(path).read_text())


def done(j):
    return (ROOT / j["done"]).exists()


def lane(jobs, lane_id, failed, lock):
    while True:
        with lock:
            nxt = None
            for j in jobs:
                lk = LOCKS / j["id"].replace(":", "__")
                if done(j) or j["id"] in failed:
                    continue
                try:
                    lk.mkdir(parents=True)
                except FileExistsError:
                    continue
                nxt = (j, lk)
                break
        if nxt is None:
            return
        j, lk = nxt
        log = LOGS / f"{j['id'].replace(':', '__')}.log"
        cmd = [sys.executable] + j["cmd"][1:]
        env = dict(os.environ, AIS_CORPUS=j["corpus"], PYTHONUNBUFFERED="1")
        print(f"[lane {lane_id}] start {j['id']}", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if rc != 0 or not done(j):
            with lock:
                failed.add(j["id"])
                with open(LOGS / "failed.txt", "a") as fh:
                    fh.write(f"{j['id']} rc={rc}\n")
            print(f"[lane {lane_id}] FAILED {j['id']} (rc {rc}), see {log.name}", flush=True)
        else:
            print(f"[lane {lane_id}] done  {j['id']}", flush=True)
        shutil.rmtree(lk, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "experiments" / "r2" / "jobs.json"))
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    jobs = load(a.jobs)
    if a.status:
        n = sum(done(j) for j in jobs)
        print(f"{n}/{len(jobs)} done")
        for j in jobs:
            if not done(j):
                print("  pending", j["id"])
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(LOCKS, ignore_errors=True)       # single runner per machine
    LOCKS.mkdir(parents=True)
    failed, lock = set(), threading.Lock()
    ts = [threading.Thread(target=lane, args=(jobs, i, failed, lock)) for i in range(a.lanes)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"finished: {sum(done(j) for j in jobs)}/{len(jobs)} done, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
