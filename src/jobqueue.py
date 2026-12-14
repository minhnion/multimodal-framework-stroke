"""A file-based job queue for the shared GPUs.

Each line of the queue file is one shell command (for example `python -u src/run.py train --exp
mmtrans --seed 1 --folds 0`). Workers pop lines under a file lock, so no job runs twice, and run
them with CUDA_VISIBLE_DEVICES set to their GPU. A worker takes a job only when its GPU has at
least --min-free MiB free (other users' jobs come and go). A failed job goes back to the end of the
queue until it has failed --max-attempts times; then it is written to <queue>.failed.

  python src/jobqueue.py work data/logs/e3.queue --gpu 0 --name g0a --logdir data/logs/e3
  python src/jobqueue.py status data/logs/e3.queue

Files next to the queue: .lock, .running (job + worker), .done, .failed, .attempts (json).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked(queue: Path):
    with open(queue.with_suffix(queue.suffix + ".lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _side(queue: Path, ext: str) -> Path:
    return queue.with_suffix(queue.suffix + ext)


def _lines(path: Path) -> list[str]:
    return [l for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def pop(queue: Path, worker: str) -> str | None:
    with locked(queue):
        jobs = _lines(queue)
        if not jobs:
            return None
        job, rest = jobs[0], jobs[1:]
        queue.write_text("".join(j + "\n" for j in rest))
        with open(_side(queue, ".running"), "a") as fh:
            fh.write(f"{worker}\t{job}\n")
        return job


def finish(queue: Path, worker: str, job: str, ok: bool, max_attempts: int) -> str:
    """Record the outcome. Returns 'done', 'retry' or 'failed'."""
    with locked(queue):
        running = _side(queue, ".running")
        rows = [r for r in _lines(running) if r != f"{worker}\t{job}"]
        running.write_text("".join(r + "\n" for r in rows))
        if ok:
            with open(_side(queue, ".done"), "a") as fh:
                fh.write(job + "\n")
            return "done"
        att_path = _side(queue, ".attempts")
        att = json.loads(att_path.read_text()) if att_path.exists() else {}
        att[job] = att.get(job, 0) + 1
        att_path.write_text(json.dumps(att, indent=1))
        if att[job] >= max_attempts:
            with open(_side(queue, ".failed"), "a") as fh:
                fh.write(job + "\n")
            return "failed"
        with open(queue, "a") as fh:
            fh.write(job + "\n")
        return "retry"


def gpu_free_mib(gpu: str) -> int | None:
    """Free memory of one GPU (nvidia-smi index), or None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0] == str(gpu):
            return int(parts[2]) - int(parts[1])
    return None


def log_name(job: str) -> str:
    """A file name for a job's log: the experiment, seed and folds of a run.py train command."""
    m = {k: re.search(rf"--{k} (\S+)", job) for k in ("exp", "seed", "folds")}
    if m["exp"]:
        parts = [m["exp"].group(1)] + [f"{k[0]}{m[k].group(1).replace(',', '-')}" for k in ("seed", "folds") if m[k]]
        return "_".join(parts) + ".log"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", job)[:80] + ".log"


def work(queue: Path, gpu: str, name: str, logdir: Path, min_free: int, max_attempts: int, poll: float,
         log=print) -> dict:
    logdir.mkdir(parents=True, exist_ok=True)
    counts = {"done": 0, "retry": 0, "failed": 0}
    while True:
        if min_free > 0:
            # Wait for memory only while there is work left: a worker on a full GPU must still
            # exit when the other workers empty the queue.
            while _lines(queue) and (free := gpu_free_mib(gpu)) is not None and free < min_free:
                time.sleep(poll)
        job = pop(queue, name)
        if job is None:
            log(f"[{time.strftime('%H:%M:%S')}] {name}: queue empty, {counts}")
            return counts
        log(f"[{time.strftime('%H:%M:%S')}] {name}: start {job}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_ALLOC_CONF="expandable_segments:True")
        with open(logdir / log_name(job), "a") as fh:
            fh.write(f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {name} GPU {gpu}: {job}\n")
            fh.flush()
            rc = subprocess.run(job, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            fh.write(f"### exit {rc}\n")
        state = finish(queue, name, job, rc == 0, max_attempts)
        counts[state] += 1
        log(f"[{time.strftime('%H:%M:%S')}] {name}: {state} (exit {rc}) {job}")


def status(queue: Path) -> str:
    att_path = _side(queue, ".attempts")
    att = json.loads(att_path.read_text()) if att_path.exists() else {}
    return (f"pending {len(_lines(queue))}, running {len(_lines(_side(queue, '.running')))}, "
            f"done {len(_lines(_side(queue, '.done')))}, failed {len(_lines(_side(queue, '.failed')))}, "
            f"retried jobs {len(att)}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("work")
    w.add_argument("queue", type=Path)
    w.add_argument("--gpu", required=True)
    w.add_argument("--name", required=True)
    w.add_argument("--logdir", type=Path, required=True)
    w.add_argument("--min-free", type=int, default=2500, help="MiB free on the GPU before a job starts")
    w.add_argument("--max-attempts", type=int, default=3)
    w.add_argument("--poll", type=float, default=60.0)
    s = sub.add_parser("status")
    s.add_argument("queue", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "status":
        print(status(a.queue))
        return 0
    counts = work(a.queue, a.gpu, a.name, a.logdir, a.min_free, a.max_attempts, a.poll,
                  log=lambda m: print(m, flush=True))
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
