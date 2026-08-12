from __future__ import annotations

import numpy as np
import pytest
from diagnostics.run_rollouts import _privileged


def test_privileged_tracks_target_and_non_target_displacement_separately() -> None:
    initial = {
        "target_1": np.array([0.10, 0.00, 0.00]),
        "bystander_1": np.array([0.00, 0.20, 0.00]),
    }
    observation = {
        "robot0_eef_pos": np.array([0.12, 0.00, 0.00]),
        "target_1_pos": np.array([0.11, 0.00, 0.00]),
        "bystander_1_pos": np.array([0.00, 0.202, 0.00]),
        "target_1_to_robot0_eef_pos": np.array([99.0, 99.0, 99.0]),
    }

    result = _privileged(observation, initial, {"target_1"})

    np.testing.assert_allclose(result["target_object_position"], [0.11, 0.00, 0.00])
    assert result["target_object_displacement"] == pytest.approx(0.01)
    assert result["object_moved"] is True
    assert result["eef_object_distance"] == pytest.approx(0.01)
    assert result["non_target_max_displacement"] == pytest.approx(0.002)
    assert result["collision"] is True
