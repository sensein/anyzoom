"""Steps whose gradient is not finite are skipped, counted and recorded; too many of them stop the run.

A nearly blank crop can make the backward pass of an untrained transformer overflow. Clipping such a gradient would turn every
weight into NaN, so the trainer leaves weights, optimizer and teacher as they are for that step. A step with a finite gradient is
the same as without this.
"""

from __future__ import annotations

import math

IN_A_ROW = 20  # skipped steps one after another
SHARE, AFTER = 0.01, 1000  # from step AFTER + 1 on: the share of all steps so far that may be skipped


class StepGuard:
    def __init__(self):
        self.skipped = 0  # steps of the run so far
        self.in_row = 0
        self.largest = 0.0  # largest finite gradient norm before clipping since the last row of the log

    def __call__(self, grad_norm: float) -> bool:
        """Whether the step with this gradient norm, taken before clipping, may change the weights."""
        if math.isfinite(grad_norm):
            self.in_row = 0
            self.largest = max(self.largest, grad_norm)
            return True
        self.skipped += 1
        self.in_row += 1
        return False

    def window(self) -> float:
        """The largest norm since the last call."""
        out, self.largest = self.largest, 0.0
        return out

    def problem(self, step: int) -> str | None:
        """Why the run has to stop after `step` steps, if it has to."""
        if self.in_row >= IN_A_ROW:
            return f"the gradient was not finite in {self.in_row} steps in a row"
        if step > AFTER and self.skipped > SHARE * step:
            return f"the gradient was not finite in {self.skipped} of {step} steps, more than {100 * SHARE:g} %"
        return None

    def state_dict(self) -> dict:
        return dict(vars(self))

    def load_state_dict(self, state: dict) -> None:
        vars(self).update(state)
