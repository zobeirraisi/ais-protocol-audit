"""Resumable job queue for the Results in Engineering revision (R1).

Reads experiments/r1/jobs.json (written by make_jobs.py) and runs the jobs
assigned to one machine, in priority order, with N parallel lanes.

Resumable by construction:
  - a job is DONE when all of its `done` files exist; trainers write their
    result file atomically and last, so a run killed at any point leaves no
    result and is simply started again next time;
  - a job is READY when all of its `needs` files exist; jobs waiting on another
    machine's output are reported and skipped, never failed;
  - each running job holds a lock directory (logs/r1/locks/<id>) recording host
    and pid; a lock left by a dead process on this host is cleared;
  - Ctrl-C / SIGTERM stops the children, clears their locks and exits; restart
    with the same command to continue.
A job that fails is retried once (same run), then marked in
logs/r1/state/failed.txt and skipped until that line is removed.

Usage:
    python experiments/r1/run_queue.py --status
    python experiments/r1/run_queue.py --machine 4090 --lanes 2
    python experiments/r1/run_queue.py --machine 3090 --lanes 2       (on the RTX 3090 server)
    python experiments/r1/run_queue.py --machine all --lanes 2        (one machine does everything)
    python experiments/r1/run_queue.py --machine 4090 --cpu-only      (CPU preparation only)
    python experiments/r1/run_queue.py --smoke                        (tiny CPU test of every trainer)
Filters: --only <exp ...> (prep, E1..E9), --optional (include E9), --dry-run.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "experiments" / "r1" / "jobs.json"
LOGS = ROOT / "logs" / "r1"
LOCKS = LOGS / "locks"
STATE = LOGS / "state"
HOST = socket.gethostname()
STOP = threading.Event()
CHILDREN = {}
LOCK = threading.Lock()


def now():
    return datetime.now().strftime("%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with LOCK:
        STATE.mkdir(parents=True, exist_ok=True)
        with open(STATE / f"queue_{HOST}.log", "a") as f:
            f.write(line + "\n")


def exists_all(paths):
    return all((ROOT / p).exists() for p in paths)


def failed_ids():
    f = STATE / "failed.txt"
    return set(f.read_text().split()) if f.exists() else set()


def mark_failed(jid):
    with LOCK:
        with open(STATE / "failed.txt", "a") as f:
            f.write(jid + "\n")


def lock_path(jid):
    return LOCKS / jid.replace(":", "__")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def try_lock(jid):
    p = lock_path(jid)
    LOCKS.mkdir(parents=True, exist_ok=True)
    try:
        p.mkdir()
    except FileExistsError:
        info = p / "owner.json"
        try:
            o = json.loads(info.read_text())
        except Exception:
            return False
        if o.get("host") == HOST and not pid_alive(o.get("pid", -1)):
            shutil.rmtree(p, ignore_errors=True)       # stale lock from a dead run
            return try_lock(jid)
        return False
    (p / "owner.json").write_text(json.dumps({"host": HOST, "pid": os.getpid(), "since": now()}))
    return True


def unlock(jid):
    shutil.rmtree(lock_path(jid), ignore_errors=True)


def select(jobs, args):
    out = []
    for j in jobs:
        if args.machine != "all" and j["machine"] != args.machine:
            continue
        if args.only and j["exp"] not in args.only:
            continue
        if j["optional"] and not args.optional:
            continue
        if args.cpu_only and j["kind"] != "cpu":
            continue
        out.append(j)
    return out


def run_job(j, lane):
    LOGS.mkdir(parents=True, exist_ok=True)
    logf = LOGS / f"{j['id'].replace(':', '__')}.log"
    env = dict(os.environ, AIS_CORPUS=j["corpus"], PYTHONUNBUFFERED="1")
    cmd = [sys.executable if c == "python" else c for c in j["cmd"]]
    for attempt in (1, 2):
        if STOP.is_set():
            return False
        log(f"lane {lane} START {j['id']} (try {attempt}, est {j['est']} min)")
        t0 = time.time()
        with open(logf, "a") as f:
            f.write(f"\n===== {now()} {HOST} lane {lane} try {attempt}: {' '.join(cmd)}\n")
            f.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            CHILDREN[j["id"]] = p
            rc = p.wait()
            CHILDREN.pop(j["id"], None)
        mins = (time.time() - t0) / 60
        if STOP.is_set():
            log(f"lane {lane} STOPPED {j['id']} after {mins:.1f} min (will rerun next time)")
            return False
        if rc == 0 and exists_all(j["done"]):
            log(f"lane {lane} DONE  {j['id']} in {mins:.1f} min")
            return True
        log(f"lane {lane} FAIL  {j['id']} rc={rc} after {mins:.1f} min; see {logf.relative_to(ROOT)}")
    mark_failed(j["id"])
    return False


def worker(lane, queue, args):
    while not STOP.is_set():
        job = None
        with LOCK:
            failed = failed_ids()
            for j in queue:
                if j["id"] in failed or exists_all(j["done"]) or not exists_all(j["needs"]):
                    continue
                if j.get("_taken"):
                    continue
                if try_lock(j["id"]):
                    j["_taken"] = True
                    job = j
                    break
        if job is None:
            # Nothing runnable now. Wait if another lane may still produce inputs.
            with LOCK:
                busy = any(j.get("_taken") and not j.get("_finished") for j in queue)
            if not busy:
                return
            time.sleep(20)
            continue
        try:
            run_job(job, lane)
        finally:
            unlock(job["id"])
            with LOCK:
                job["_finished"] = True


def status(jobs, args):
    sel = select(jobs, args)
    failed = failed_ids()
    rows = {"done": 0, "ready": 0, "waiting": 0, "failed": 0, "running": 0}
    est_left = 0.0
    waiting = []
    for j in sel:
        if exists_all(j["done"]):
            rows["done"] += 1
        elif j["id"] in failed:
            rows["failed"] += 1
        elif lock_path(j["id"]).exists():
            rows["running"] += 1
            est_left += j["est"]
        elif exists_all(j["needs"]):
            rows["ready"] += 1
            est_left += j["est"]
        else:
            rows["waiting"] += 1
            est_left += j["est"]
            waiting.append(j)
    print(f"machine={args.machine} jobs={len(sel)} " + " ".join(f"{k}={v}" for k, v in rows.items())
          + f" | ~{est_left/60:.1f} GPU-h left (1 lane, 4090 minutes)")
    by_exp = {}
    for j in sel:
        e = by_exp.setdefault(j["exp"], [0, 0])
        e[0] += exists_all(j["done"])
        e[1] += 1
    print("  " + "  ".join(f"{k}:{d}/{n}" for k, (d, n) in sorted(by_exp.items())))
    for j in waiting[:8]:
        miss = [p for p in j["needs"] if not (ROOT / p).exists()]
        print(f"  waiting {j['id']}: needs {miss[0]}" + (f" (+{len(miss)-1})" if len(miss) > 1 else ""))
    if failed & {j["id"] for j in sel}:
        print("  failed: " + ", ".join(sorted(failed & {j['id'] for j in sel})))


def smoke(jobs):
    """Run one tiny CPU instance of every distinct training script/config type."""
    seen, picked = set(), []
    for j in jobs:
        if j["kind"] != "gpu":
            continue
        cfg_path = next((c for c in j["cmd"] if c.endswith(".yaml")), None)
        cfg = yaml.safe_load((ROOT / cfg_path).read_text())
        key = (j["cmd"][1], cfg.get("model", ""), cfg.get("position", ""), j["corpus"])
        if key in seen or not exists_all([n for n in j["needs"] if not n.endswith(".yaml")]):
            continue
        seen.add(key)
        picked.append((j, cfg))
    tmp = ROOT / "experiments" / "configs_r1" / "_smoke"
    tmp.mkdir(parents=True, exist_ok=True)
    ok = True
    for j, cfg in picked:
        name = "smoke__" + cfg["name"]
        c = dict(cfg, name=name, max_windows=192, epochs=1, n_samples=2, val_samples=2,
                 save_per_window=True, eval_batch_size=64)
        p = tmp / f"{name}.yaml"
        p.write_text(yaml.safe_dump(c))
        cmd = [sys.executable, j["cmd"][1], "--config", str(p.relative_to(ROOT))]
        env = dict(os.environ, AIS_CORPUS=j["corpus"], CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        res_dir = ROOT / ("experiments/results" if j["corpus"] == "dma" else "experiments/results_noaa")
        out, pw = res_dir / f"{name}.json", res_dir / "perwindow" / f"{name}.npz"
        good = r.returncode == 0 and out.exists()
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {j['corpus']:4s} {j['cmd'][1]:28s} "
              f"{cfg.get('model', '')}{'/' + cfg['position'] if cfg.get('position') else ''} "
              f"({time.time() - t0:.0f}s){' perwindow' if pw.exists() else ''}")
        if not good:
            print("\n".join("      " + l for l in (r.stdout + r.stderr).strip().splitlines()[-15:]))
        for f in (out, pw):
            f.unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("smoke test:", "ALL OK" if ok else "FAILURES (see above)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=["4090", "3090", "all"], default="4090")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--optional", action="store_true", help="include optional jobs (E9)")
    ap.add_argument("--cpu-only", action="store_true",
                    help="run only CPU preparation/analysis jobs (never touches the GPU)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    jobs = json.loads(JOBS.read_text())
    if args.smoke:
        sys.exit(0 if smoke(jobs) else 1)
    if args.status:
        status(jobs, args)
        return
    queue = select(jobs, args)
    if not args.dry_run and any(j["kind"] == "gpu" for j in queue):
        # The trainers fall back to CPU silently; a GPU job on CPU would take
        # days and still "succeed". Refuse instead (e.g. NVIDIA driver/library
        # mismatch after an update without reboot).
        import torch
        if not torch.cuda.is_available():
            sys.exit("CUDA is not available on this machine; refusing to run GPU jobs. "
                     "Check nvidia-smi (a driver update needs a reboot), or use --only prep.")
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    if args.dry_run:
        for j in queue:
            st = "done" if exists_all(j["done"]) else ("ready" if exists_all(j["needs"]) else "waiting")
            print(f"{j['prio']:>3} {j['exp']:5s} {st:7s} {j['id']}")
        return

    def stop(signum, frame):
        if STOP.is_set():
            return
        STOP.set()
        log(f"signal {signum}: stopping {len(CHILDREN)} running job(s); rerun to resume")
        for p in list(CHILDREN.values()):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    log(f"queue start: machine={args.machine} lanes={args.lanes} jobs={len(queue)} host={HOST}")
    lanes = [threading.Thread(target=worker, args=(i, queue, args), daemon=True)
             for i in range(args.lanes)]
    for t in lanes:
        t.start()
        time.sleep(2)
    while any(t.is_alive() for t in lanes):
        time.sleep(1)
    remaining = [j for j in queue if not exists_all(j["done"])]
    log(f"queue exit: {len(queue) - len(remaining)}/{len(queue)} done, {len(remaining)} not done "
        f"(failed or waiting on inputs; see --status)")


if __name__ == "__main__":
    main()
