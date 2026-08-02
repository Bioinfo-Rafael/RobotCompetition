from __future__ import annotations

from collections import deque

import numpy as np


class ActionQueue:
    """Validated FIFO for `(chunk_length, 7)` actions.

    When `replan_interval` is set, remaining actions are discarded after that
    many pops so the next request triggers a fresh model invocation.
    """

    def __init__(self, chunk_length: int, replan_interval: int | None = None):
        if chunk_length <= 0:
            raise ValueError("chunk_length must be positive")
        if replan_interval is not None and not 1 <= replan_interval <= chunk_length:
            raise ValueError("replan_interval must be between 1 and chunk_length")
        self.chunk_length = chunk_length
        self.replan_interval = replan_interval
        self._queue: deque[np.ndarray] = deque()
        self._steps_since_plan = 0

    @property
    def empty(self) -> bool:
        return not self._queue

    @property
    def needs_replan(self) -> bool:
        return self.empty

    def __len__(self) -> int:
        return len(self._queue)

    def reset(self) -> None:
        self._queue.clear()
        self._steps_since_plan = 0

    def load(self, chunk: np.ndarray) -> None:
        if not isinstance(chunk, np.ndarray):
            raise TypeError("Action chunk must be a numpy.ndarray")
        if chunk.shape != (self.chunk_length, 7):
            raise ValueError(
                f"Action chunk must have shape ({self.chunk_length}, 7), got {chunk.shape}"
            )
        if not np.issubdtype(chunk.dtype, np.number):
            raise TypeError(f"Action chunk must be numeric, got {chunk.dtype}")
        if not np.isfinite(chunk).all():
            raise ValueError("Action chunk contains NaN or Inf")
        values = np.asarray(chunk, dtype=np.float32)
        self._queue = deque(row.copy() for row in values)
        self._steps_since_plan = 0

    def pop(self) -> np.ndarray:
        if self.empty:
            raise IndexError("Action queue is empty")
        action = self._queue.popleft().copy()
        self._steps_since_plan += 1
        if self.replan_interval is not None and self._steps_since_plan >= self.replan_interval:
            self._queue.clear()
        if action.shape != (7,) or action.dtype != np.float32 or not np.isfinite(action).all():
            raise RuntimeError("ActionQueue internal invariant failed")
        return action
