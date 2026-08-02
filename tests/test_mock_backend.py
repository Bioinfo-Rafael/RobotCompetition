from __future__ import annotations

import numpy as np

from parc_policy.config import load_policy_config
from parc_policy.mock_backend import MockBackend
from parc_policy.observation_adapter import ObservationAdapter
from tests.smolvla_helpers import POLICY_CONFIG, synthetic_observation


def adapted(instruction: str):
    config = load_policy_config(POLICY_CONFIG, backend_override="mock")
    return ObservationAdapter(config).adapt(synthetic_observation(), instruction)


def test_mock_is_deterministic_finite_and_instruction_conditioned() -> None:
    backend = MockBackend(chunk_length=50)
    first = backend.predict_action_chunk(adapted("instruction A"))
    second = backend.predict_action_chunk(adapted("instruction A"))
    different = backend.predict_action_chunk(adapted("instruction B"))
    assert first.shape == (50, 7)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)
