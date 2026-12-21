"""A request queue on shared scratch between compute jobs and the data-transfer-node fetch daemon.

No ports are opened: clients write small JSON request files and the daemon, running on `mit_data_transfer`, claims
them by renaming, fetches every (url, byte range) into the pack cache, and writes a done marker. Clients then read the
objects from the cache through a `PackReader`. This keeps compute nodes off the network and puts all external
traffic on the transfer nodes, while every job sees one cache.

    queue/pending/<id>.json   written by a client (atomic rename into place)
    queue/claimed/<id>.json   moved here by the daemon while it works
    queue/done/<id>.json      result: {"ok": n, "missing": [...], "failed": [...]}
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .fsutil import atomic_write_json, read_json


class RequestQueue:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.pending = self.root / "pending"
        self.claimed = self.root / "claimed"
        self.done = self.root / "done"
        for d in (self.pending, self.claimed, self.done):
            d.mkdir(parents=True, exist_ok=True)

    # ----- client side -----
    def submit(self, items: list[tuple[str, tuple | None]], priority: int = 5) -> str:
        rid = f"{priority}-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        payload = {"id": rid, "items": [[u, list(r) if r else None] for u, r in items], "submitted": time.time(),
                   "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID", "")}
        atomic_write_json(self.pending / f"{rid}.json", payload)
        return rid

    def wait(self, rid: str, timeout: float, poll: float = 0.25) -> dict | None:
        deadline = time.monotonic() + timeout
        path = self.done / f"{rid}.json"
        while time.monotonic() < deadline:
            result = read_json(path)
            if result is not None:
                path.unlink(missing_ok=True)
                return result
            time.sleep(poll)
            poll = min(poll * 1.5, 2.0)
        # give up: withdraw the request if the daemon has not taken it yet
        (self.pending / f"{rid}.json").unlink(missing_ok=True)
        return None

    # ----- daemon side -----
    def claim(self, limit: int = 64) -> list[dict]:
        out = []
        for path in sorted(self.pending.glob("*.json"))[:limit]:
            target = self.claimed / path.name
            try:
                os.rename(path, target)
            except FileNotFoundError:
                continue  # withdrawn or claimed by another daemon
            try:
                req = json.loads(target.read_text())
            except (json.JSONDecodeError, FileNotFoundError):
                target.unlink(missing_ok=True)
                continue
            req["items"] = [(u, tuple(r) if r else None) for u, r in req["items"]]
            out.append(req)
        return out

    def finish(self, req: dict, result: dict) -> None:
        atomic_write_json(self.done / f"{req['id']}.json", result)
        (self.claimed / f"{req['id']}.json").unlink(missing_ok=True)

    def requeue_stale_claims(self, older_than_s: float = 600.0) -> int:
        """Return claimed requests of a daemon that died (restart after preemption) to pending."""
        n = 0
        now = time.time()
        for path in self.claimed.glob("*.json"):
            try:
                if now - path.stat().st_mtime > older_than_s:
                    os.rename(path, self.pending / path.name)
                    n += 1
            except FileNotFoundError:
                pass
        return n

    def clean_done(self, older_than_s: float = 3600.0) -> None:
        now = time.time()
        for path in self.done.glob("*.json"):
            try:
                if now - path.stat().st_mtime > older_than_s:
                    path.unlink()
            except FileNotFoundError:
                pass

    def depth(self) -> dict:
        return {k: sum(1 for _ in getattr(self, k).glob("*.json")) for k in ("pending", "claimed", "done")}
