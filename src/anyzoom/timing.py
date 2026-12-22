"""Where the time of a multi-threaded data job goes: wall time, CPU time, calls and bytes per named stage."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager


class StageClock:
    """Totals over all threads. Wall time above the elapsed time means that several threads were in the stage.

    CPU time is that of the calling thread only: work a library hands to its own threads is not in it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._start = time.perf_counter()
            self._cpu_start = time.process_time()
            self._stages: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0, 0])

    def record(self, stage: str, wall: float, cpu: float = 0.0, n_bytes: int = 0) -> None:
        with self._lock:
            s = self._stages[stage]
            s[0] += wall
            s[1] += cpu
            s[2] += 1
            s[3] += n_bytes

    @contextmanager
    def __call__(self, stage: str):
        t, c = time.perf_counter(), time.thread_time()
        try:
            yield
        finally:
            self.record(stage, time.perf_counter() - t, time.thread_time() - c)

    def summary(self) -> dict:
        """Per stage: calls, mean seconds per call, threads in the stage on average, CPU cores used, MB per second."""
        with self._lock:
            dt = max(time.perf_counter() - self._start, 1e-9)
            cpu = time.process_time() - self._cpu_start
            return {"seconds": round(dt, 2), "cpu_cores": round(cpu / dt, 2), "stages": {
                name: {"calls": n, "s_per_call": round(w / n, 4), "threads": round(w / dt, 2), "cores": round(c / dt, 2),
                       **({"mb_per_s": round(b / dt / 1e6, 1)} if b else {})}
                for name, (w, c, n, b) in sorted(self._stages.items())}}
