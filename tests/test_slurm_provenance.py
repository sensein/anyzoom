"""Run records keep no PI partition name (issue #100).

A PI's own Slurm partition is named ``pi_<user name>``. Snapshot-bank provenance records it as ``pi_*``; shared partitions are
kept, since they say what
 kind of allocation a run had. The partition below is made up and built from pieces, so that this file passes the
personal-path check, which flags a ``pi_`` partition name (tests/test_no_personal_paths.py)."""

import json

import pytest

from anyzoom.checks import slurm
from anyzoom.checks import snapshot as S

PI = "pi" + "_someone"  # a made-up PI partition


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        (PI, "pi_*"),
        (PI.upper(), "pi_*"),
        ("mit_normal_gpu", "mit_normal_gpu"),
        ("mit_preemptable," + PI, "mit_preemptable,pi_*"),  # a job submitted to several partitions
        ("api_gateway", "api_gateway"),  # starts with something else
        ("", ""),
        (None, None),
    ],
)
def test_public_partition(name, kept):
    assert slurm.public_partition(name) == kept


def test_slurm_vars_keep_the_job_and_hide_a_pi_partition():
    env = {"SLURM_JOB_ID": "42", "SLURM_JOB_PARTITION": PI, "HOME": "/x"}
    assert slurm.slurm_vars(("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_ARRAY_TASK_ID"), env) == {
        "SLURM_JOB_ID": "42",
        "SLURM_JOB_PARTITION": "pi_*",
    }


def test_snapshot_provenance_records_no_pi_partition(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_JOB_PARTITION", PI)
    prov = S.provenance(argv=["snapshot_bank.py", "sample"])
    assert prov["slurm"]["SLURM_JOB_ID"] == "42" and prov["slurm"]["SLURM_JOB_PARTITION"] == "pi_*"
    assert "someone" not in json.dumps(prov)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "mit_normal")
    assert S.provenance(argv=["x"])["slurm"]["SLURM_JOB_PARTITION"] == "mit_normal"
