from __future__ import annotations

import numpy as np
import pytest

from submissions.smolvla_baseline.policy_server import MyPolicy
from submissions.smolvla_baseline.parc_policy.config import PolicyConfigError
from tests.smolvla_helpers import POLICY_CONFIG, synthetic_observation


def test_policy_passes_instruction_consumes_queue_and_resets() -> None:
    policy = MyPolicy(POLICY_CONFIG, backend_override="mock")
    policy.reset("put bowl on plate")
    first = policy.get_action(synthetic_observation())
    assert first.shape == (7,)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert policy.backend.last_instruction == "put bowl on plate"
    assert len(policy.actions) == 49
    policy.reset("put bowl on plate")
    assert policy.actions.empty
    repeated = policy.get_action(synthetic_observation())
    np.testing.assert_array_equal(first, repeated)


def test_real_backend_never_falls_back_to_mock() -> None:
    with pytest.raises(PolicyConfigError, match="state_layout_verified"):
        MyPolicy(POLICY_CONFIG)
