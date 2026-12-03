"""The out-dir lock that lets one run be queued on several partitions
(scripts/slurm_run_lock.sh, used by scripts/slurm_train_common.sh with RUN_LOCK=1).

SLURM is replaced by small fake ``squeue`` / ``scancel`` scripts.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

DSD = Path(__file__).resolve().parents[1]
LOCK_SH = DSD.parent / "scripts" / "slurm_run_lock.sh"


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _fake_squeue(tmp: Path, mode: str) -> Path:
    body = {
        "running": 'echo RUNNING\n',
        "pending": 'echo PENDING\n',
        "gone": 'exit 0\n',
        "purged": 'echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1\n',
        "broken": 'echo "slurm_load_jobs error: Unable to contact slurm controller" >&2; exit 1\n',
    }[mode]
    return _script(tmp / f"squeue_{mode}", body)


def _acquire(out: Path, job: str, squeue: Path):
    cmd = f'source "{LOCK_SH}"; run_lock_acquire "{out}" "{job}"; rc=$?; echo "$RUN_LOCK_STATUS"; exit $rc'
    env = dict(os.environ, SQUEUE_BIN=str(squeue), RUN_LOCK_RETRY_SEC="0")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env, timeout=60)
    return r.returncode, r.stdout.strip()


def _holder(out: Path) -> str:
    return (out / "RUN_LOCK").read_text().split()[0]


def test_acquire_on_free_directory(tmp_path):
    rc, status = _acquire(tmp_path, "111", _fake_squeue(tmp_path, "gone"))
    assert rc == 0 and "acquired" in status
    assert _holder(tmp_path) == "111"
    assert not (tmp_path / ".RUN_LOCK.mutex").exists()


def test_running_holder_keeps_the_directory(tmp_path):
    (tmp_path / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    rc, status = _acquire(tmp_path, "222", _fake_squeue(tmp_path, "running"))
    assert rc == 1 and "held by running job 111" in status
    assert _holder(tmp_path) == "111"


@pytest.mark.parametrize("mode", ["gone", "purged", "pending"])
def test_stale_lock_is_replaced(tmp_path, mode):
    (tmp_path / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    rc, status = _acquire(tmp_path, "222", _fake_squeue(tmp_path, mode))
    assert rc == 0 and "stale lock of job 111 replaced" in status
    assert _holder(tmp_path) == "222"


def test_non_slurm_holder_is_stale(tmp_path):
    (tmp_path / "RUN_LOCK").write_text("nojob-4242 login 2026-01-01\n")
    rc, _ = _acquire(tmp_path, "222", _fake_squeue(tmp_path, "running"))
    assert rc == 0 and _holder(tmp_path) == "222"


def test_unknown_holder_state_refuses(tmp_path):
    (tmp_path / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    rc, status = _acquire(tmp_path, "222", _fake_squeue(tmp_path, "broken"))
    assert rc == 2 and "could not be queried" in status
    assert _holder(tmp_path) == "111"


def test_reacquire_by_the_same_job(tmp_path):
    sq = _fake_squeue(tmp_path, "running")
    assert _acquire(tmp_path, "111", sq)[0] == 0
    assert _acquire(tmp_path, "111", sq)[0] == 0


def test_release_only_by_the_holder(tmp_path):
    (tmp_path / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    for job, still_there in (("222", True), ("111", False)):
        subprocess.run(["bash", "-c", f'source "{LOCK_SH}"; run_lock_release "{tmp_path}" "{job}"'], check=True)
        assert (tmp_path / "RUN_LOCK").exists() is still_there


def test_concurrent_starts_yield_one_holder(tmp_path):
    sq = _fake_squeue(tmp_path, "running")   # every holder counts as alive
    cmd = f'source "{LOCK_SH}"; run_lock_acquire "{tmp_path}" "$1"; echo "$1 $?"'
    env = dict(os.environ, SQUEUE_BIN=str(sq), RUN_LOCK_RETRY_SEC="0")
    procs = [subprocess.Popen(["bash", "-c", cmd, "x", str(1000 + i)], stdout=subprocess.PIPE, text=True, env=env)
             for i in range(12)]
    results = dict(p.communicate(timeout=120)[0].split() for p in procs)
    winners = [job for job, rc in results.items() if rc == "0"]
    assert len(winners) == 1 and set(results.values()) == {"0", "1"}
    assert _holder(tmp_path) == winners[0]


# ---------------------------------------------------------------- the launcher

FAKE_PYTHON = r'''
# stands in for the interpreter: real python for the launcher's own checks, a fake trainer for "-m <module>"
for a in "$@"; do if [[ "$a" == "-m" ]]; then trainer=1; fi; done
if [[ -z "${trainer:-}" ]]; then exec "__REAL__" "$@"; fi
while [[ $# -gt 0 ]]; do if [[ "$1" == "--out-dir" ]]; then out="$2"; fi; shift; done
echo "fake trainer in $out; lock: $(cat "$out/RUN_LOCK" 2>/dev/null)"
cat "$out/RUN_LOCK" > "$out/lock_seen_by_trainer" 2>/dev/null
echo ckpt > "$out/last.pt"; echo '{}' > "$out/report.json"
'''


def _launch(tmp: Path, out: Path, squeue_mode: str, job_id: str | None):
    fake_py = _script(tmp / "fake_python", FAKE_PYTHON.replace("__REAL__", sys.executable))
    scancel = _script(tmp / "scancel", f'echo "$@" >> "{tmp}/scancel_calls"\n')
    env = dict(os.environ, PYTHON=str(fake_py), CONFIG="configs/td_smoke.yaml", OUT_DIR=str(out), ALLOW_CPU="1",
               WANDB_MODE="disabled", MIN_FREE_GB="0", CHAIN="0", SQUEUE_BIN=str(_fake_squeue(tmp, squeue_mode)),
               SCANCEL_BIN=str(scancel), RUN_LOCK_RETRY_SEC="0", SLURM_JOB_NAME="td-test")
    for k in ("SLURM_JOB_ID", "SLURM_SUBMIT_DIR", "SLURM_ARRAY_TASK_ID", "SEED", "MAX_STEPS", "RUN_LOCK"):
        env.pop(k, None)
    if job_id:
        env["SLURM_JOB_ID"] = job_id
    return subprocess.run(["bash", "slurm/train_td_owt.sbatch"], cwd=DSD, env=env, capture_output=True, text=True,
                          timeout=300)


def test_launcher_trains_under_the_lock_and_releases_it(tmp_path):
    out = tmp_path / "run"
    r = _launch(tmp_path, out, "gone", None)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "run lock" in r.stdout and "RUN COMPLETE" in r.stdout
    assert (out / "lock_seen_by_trainer").read_text().startswith("nojob-")   # held while training
    assert not (out / "RUN_LOCK").exists()                                   # released at exit
    assert (out / "DONE").exists()
    assert "--name=td-test" in (tmp_path / "scancel_calls").read_text()      # pending duplicates cancelled


def test_launcher_leaves_a_directory_held_by_a_running_job(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    r = _launch(tmp_path, out, "running", None)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "another job is training in this directory" in r.stdout
    assert not (out / "last.pt").exists() and not (out / "DONE").exists()    # trainer never started
    assert _holder(out) == "111"


def test_launcher_takes_over_a_stale_lock(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "RUN_LOCK").write_text("111 node 2026-01-01\n")
    r = _launch(tmp_path, out, "gone", None)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "stale lock of job 111 replaced" in r.stdout and (out / "DONE").exists()


def test_finished_run_is_not_restarted(tmp_path):
    out = tmp_path / "run"
    assert _launch(tmp_path, out, "gone", None).returncode == 0
    (out / "last.pt").unlink()
    r = _launch(tmp_path, out, "gone", None)
    assert r.returncode == 0 and "already finished" in r.stdout
    assert not (out / "last.pt").exists()
