"""Small helpers for writing files safely on shared (Lustre or flash) scratch."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a temporary file in the same directory, fsync, then rename over the target."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(path, json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


class LockFile:
    """A lock that works across nodes on a shared filesystem without relying on flock.

    The lock is a file created with O_EXCL that holds host, pid and start time. Its holder touches it every few
    seconds (`heartbeat`). A lock is taken over when its holder's process is gone on the same host, or when its
    mtime is older than `stale_s` on another host.
    """

    def __init__(self, path: Path, stale_s: float = 300.0):
        self.path = Path(path)
        self.stale_s = stale_s
        self.held = False
        self.ident = {"host": socket.gethostname(), "pid": os.getpid(), "started": time.time(),
                      "slurm_job": os.environ.get("SLURM_JOB_ID", "")}

    def _stale(self) -> bool:
        info = read_json(self.path, {}) or {}
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return True
        if info.get("host") == self.ident["host"] and isinstance(info.get("pid"), int):
            try:
                os.kill(info["pid"], 0)
                return False
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
        return age > self.stale_s

    def acquire(self) -> bool:
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
            except FileExistsError:
                if self._stale():
                    try:
                        self.path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                return False
            with os.fdopen(fd, "w") as f:
                json.dump(self.ident, f)
            self.held = True
            return True
        return False

    def holder(self) -> dict:
        return read_json(self.path, {}) or {}

    def heartbeat(self) -> None:
        if self.held:
            os.utime(self.path)

    def release(self) -> None:
        if self.held:
            try:
                if (read_json(self.path, {}) or {}).get("pid") == self.ident["pid"]:
                    self.path.unlink()
            except FileNotFoundError:
                pass
            self.held = False
