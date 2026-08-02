from __future__ import annotations

import numpy as np
import pytest

from parc_policy.action_queue import ActionQueue


def test_returns_chunk_one_step_at_a_time_and_resets() -> None:
    queue = ActionQueue(3)
    chunk = np.arange(21, dtype=np.float64).reshape(3, 7)
    queue.load(chunk)
    assert len(queue) == 3
    for expected in chunk:
        action = queue.pop()
        assert action.dtype == np.float32
        np.testing.assert_array_equal(action, expected.astype(np.float32))
    assert queue.empty
    queue.load(chunk)
    queue.reset()
    assert queue.empty


def test_replan_interval_discards_remaining_actions() -> None:
    queue = ActionQueue(4, replan_interval=2)
    queue.load(np.zeros((4, 7), dtype=np.float32))
    queue.pop()
    assert len(queue) == 3
    queue.pop()
    assert queue.needs_replan


@pytest.mark.parametrize(
    "chunk",
    [
        np.zeros((2, 7), dtype=np.float32),
        np.zeros((3, 6), dtype=np.float32),
        np.full((3, 7), np.nan, dtype=np.float32),
        np.full((3, 7), np.inf, dtype=np.float32),
    ],
)
def test_rejects_bad_chunks(chunk) -> None:
    with pytest.raises(ValueError):
        ActionQueue(3).load(chunk)
