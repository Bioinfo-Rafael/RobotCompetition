from __future__ import annotations

import numpy as np
import pytest

import submissions.smolvla_baseline.policy_server as policy_server
from submissions.smolvla_baseline.policy_server import MyPolicy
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


def test_real_backend_never_falls_back_to_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_real_backend(_config):
        raise RuntimeError("real backend selected")

    monkeypatch.setattr(policy_server, "SmolVLABackend", fail_real_backend)
    with pytest.raises(RuntimeError, match="real backend selected"):
        MyPolicy(POLICY_CONFIG)


def test_diagnostics_are_a_noop_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The competition path must not write files without the explicit opt-in."""
    monkeypatch.delenv("PARC_DIAGNOSTICS", raising=False)
    monkeypatch.setenv("PARC_DIAGNOSTICS_DIR", str(tmp_path))
    policy = MyPolicy(POLICY_CONFIG, backend_override="mock")
    policy.reset("task")
    policy.get_action(synthetic_observation())
    assert not list(tmp_path.iterdir())
