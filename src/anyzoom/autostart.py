"""Start the transfer-node job on demand from any job that needs data.

ORCD lets jobs submit jobs, so a trainer or an extra filler that finds no fetch daemon submits
`slurm/dtn_fetchd.sbatch` itself, with the same config files. A daemon counts as present when the cache's writer
lock has a live holder (it is refreshed every few seconds) or when `squeue` shows an `anyzoom-fetchd` job of this
user, running or pending. A short-lived submit lock keeps several jobs that start together from submitting more
than one daemon.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .cache.fsutil import LockFile
from .storage import Layout

JOB_NAME = "anyzoom-fetchd"


def repo_root() -> Path:
    env = os.environ.get("ANYZOOM_REPO")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "slurm" / "dtn_fetchd.sbatch").exists():
            return parent
    raise FileNotFoundError("cannot find the anyzoom checkout; set ANYZOOM_REPO")


def queued_daemons(run=subprocess.run) -> list[str]:
    if shutil.which("squeue") is None:
        return []
    user = os.environ.get("USER", "")
    r = run(["squeue", "-h", "-u", user, "-n", JOB_NAME, "-o", "%i %T"], capture_output=True, text=True,
            timeout=60, check=False)
    return [line.split()[0] for line in r.stdout.splitlines() if line.strip()]


def daemon_present(lay: Layout, run=subprocess.run) -> str:
    """A short description of the running or queued daemon, or '' if there is none."""
    lock = LockFile(lay.cache / "writer.lock")
    if lock.path.exists() and not lock._stale():
        h = lock.holder()
        return f"writer lock held on {h.get('host')} (job {h.get('slurm_job') or '?'})"
    jobs = queued_daemons(run)
    return f"queued or running as job {', '.join(jobs)}" if jobs else ""


def ensure_fetchd(lay: Layout, config_files: list[str], overrides: list[str], fill: bool = True,
                  dry_run: bool = False, run=subprocess.run, log=print) -> str:
    """Submit the transfer-node job unless one is present. Returns the job id, or '' when none was submitted."""
    present = daemon_present(lay, run)
    if present:
        log(f"fetch daemon present: {present}")
        return ""
    guard = LockFile(lay.root / "fetchd" / "submit.lock", stale_s=600)
    guard.path.parent.mkdir(parents=True, exist_ok=True)
    if not guard.acquire():
        log(f"another job is submitting the fetch daemon: {guard.holder()}")
        return ""
    try:
        present = daemon_present(lay, run)  # re-check now that we hold the guard
        if present:
            log(f"fetch daemon present: {present}")
            return ""
        repo = repo_root()
        lay.logs.mkdir(parents=True, exist_ok=True)
        cmd = ["sbatch", "--parsable", "-J", JOB_NAME, "-o", str(lay.logs / "%x-%j.out"), "--chdir", str(repo),
               str(repo / "slurm" / "dtn_fetchd.sbatch"),
               *[str(Path(c).resolve()) for c in config_files], *overrides, *(["--fill"] if fill else [])]
        if dry_run:
            log("would run: " + " ".join(cmd))
            return ""
        env = {**os.environ, "ANYZOOM_REPO": str(repo), "ANYZOOM_ROOT": str(lay.root)}
        r = run(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"sbatch failed: {r.stderr.strip()}")
        job = r.stdout.strip().split(";")[0]
        (lay.root / "fetchd" / "autostart.json").write_text(json.dumps(
            {"job": job, "by_job": os.environ.get("SLURM_JOB_ID", ""), "time": time.time(), "cmd": cmd}))
        log(f"submitted the fetch daemon as job {job}")
        return job
    finally:
        guard.release()
