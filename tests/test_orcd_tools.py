"""The ORCD tools in scripts/orcd_tools: the stop rules of the run watch and the run table, on made-up run files."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "scripts" / "orcd_tools"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def val(samples: int, loss: float) -> dict:
    return {"samples": samples, "loss_by_dataset": {"a": {"0.5": loss, "0.75": loss}, "b": {"0.5": loss, "0.75": loss}}}


def test_stop_rules():
    w = load("watch_run")
    assert w.score(val(1, 0.5)) == 0.5
    calm = [val(500_000 * k, 1.0 - 0.02 * k) for k in range(1, 5)]
    assert w.stop_reason(calm, [{"grad_alarm": False}], None, 3e6) is None
    assert w.stop_reason(calm, [{"grad_alarm": True}], None, 3e6) == "GRAD ALARM"
    assert "rose" in w.stop_reason(calm + [val(2_500_000, 1.0)], [{}], None, 9e6)
    assert "reached" in w.stop_reason(calm, [{}], None, 2e6)
    ref = {k: 0.8 for k in range(1, 20)}
    assert "WORSE" in w.stop_reason([val(3_000_000, 0.9)], [{}], ref, 9e6)
    assert w.stop_reason([val(3_000_000, 0.8)], [{}], ref, 9e6) is None


def test_run_table(tmp_path):
    run = tmp_path / "sw-demo-0123456789"
    run.mkdir()
    rows = [json.dumps(val(n, loss)) for n, loss in ((500_000, 0.9), (1_000_000, 0.8))]
    (run / "validation.jsonl").write_text("\n".join(rows) + "\n")
    cmd = [sys.executable, str(TOOLS / "run_table.py"), str(tmp_path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert "sw-demo" in out and "0.8000" in out and "1,000,000" in out
