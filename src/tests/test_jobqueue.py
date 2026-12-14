"""The GPU job queue: every job runs exactly once, failures are retried then given up."""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jobqueue  # noqa: E402


def test_each_job_runs_once_with_concurrent_workers(tmp_path):
    q = tmp_path / "q.queue"
    out = tmp_path / "out"
    out.mkdir()
    jobs = [f"echo $CUDA_VISIBLE_DEVICES > {out}/job{i}.txt; sleep 0.05" for i in range(24)]
    q.write_text("".join(j + "\n" for j in jobs))
    results = []
    threads = [threading.Thread(target=lambda g=g: results.append(
        jobqueue.work(q, str(g), f"w{g}", tmp_path / "logs", 0, 3, 0.01, log=lambda *_: None))) for g in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(p.name for p in out.iterdir()) == sorted(f"job{i}.txt" for i in range(24))
    assert sum(r["done"] for r in results) == 24
    done = (tmp_path / "q.queue.done").read_text().splitlines()
    assert sorted(done) == sorted(jobs)  # each exactly once
    assert q.read_text() == "" and (tmp_path / "q.queue.running").read_text() == ""
    assert {p.read_text().strip() for p in out.iterdir()} <= {"0", "1", "2", "3"}


def test_failed_job_is_retried_then_given_up(tmp_path):
    q = tmp_path / "q.queue"
    flag = tmp_path / "flag"
    flaky = f"test -f {flag} || (touch {flag}; exit 1)"  # fails once, then succeeds
    q.write_text(f"false\n{flaky}\necho ok\n")
    counts = jobqueue.work(q, "0", "w", tmp_path / "logs", 0, 2, 0.01, log=lambda *_: None)
    assert counts == {"done": 2, "retry": 2, "failed": 1}
    assert (tmp_path / "q.queue.failed").read_text().splitlines() == ["false"]
    assert sorted((tmp_path / "q.queue.done").read_text().splitlines()) == sorted([flaky, "echo ok"])
    assert "pending 0" in jobqueue.status(q)


def test_log_names():
    assert jobqueue.log_name("python -u src/run.py train --exp mmtrans --seed 1 --folds 0") == "mmtrans_s1_f0.log"
    assert jobqueue.log_name("python -u src/run.py train --exp text_longformer --seed 2 --folds 3,4") == \
        "text_longformer_s2_f3-4.log"
    assert jobqueue.log_name("echo a b").endswith(".log")


def test_worker_on_a_full_gpu_exits_when_the_queue_empties(tmp_path, monkeypatch):
    q = tmp_path / "q.queue"
    q.write_text("echo a\n")
    calls = []

    def full_gpu(gpu):
        calls.append(gpu)
        if len(calls) == 3:  # another worker takes the last job meanwhile
            q.write_text("")
        return 0
    monkeypatch.setattr(jobqueue, "gpu_free_mib", full_gpu)
    done = []
    t = threading.Thread(target=lambda: done.append(
        jobqueue.work(q, "2", "w", tmp_path / "logs", 2500, 3, 0.01, log=lambda *_: None)))
    t.start()
    t.join(timeout=10)
    assert not t.is_alive() and done == [{"done": 0, "retry": 0, "failed": 0}]
