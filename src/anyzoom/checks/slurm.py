"""Slurm variables in run records, without what could name a person (issues #78, #100).

Snapshot-bank parts and training records are committed (snapshot-bank, records), and the repository is public.
They keep the job id, which finds a run in the scheduler's accounting, and never a node or host name. A partition is
kept, since it says what kind of allocation a run had (quick test, preemptable, GPU), unless it is a PI's own partition:
those are named ``pi_<user name>``, so the record says ``pi_*`` instead."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

PI_PARTITION = "pi_*"


def public_partition(name: str | None) -> str | None:
    """``name`` unless it is a PI's partition (``pi_<user name>``, any case): then ``pi_*``. A list (``a,b``) item by item."""
    if not name:
        return name
    return ",".join(PI_PARTITION if p.strip().lower().startswith("pi_") else p for p in name.split(","))


def slurm_vars(keys: Iterable[str], environ: Mapping[str, str] | None = None) -> dict:
    """The Slurm variables named in ``keys`` that are set, with the partition passed through :func:`public_partition`."""
    env = os.environ if environ is None else environ
    return {k: public_partition(env[k]) if k == "SLURM_JOB_PARTITION" else env[k] for k in keys if k in env}
