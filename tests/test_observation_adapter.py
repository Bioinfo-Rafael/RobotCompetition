from __future__ import annotations

import numpy as np
import pytest

from parc_policy.config import load_policy_config
from parc_policy.observation_adapter import ObservationAdapter
from tests.smolvla_helpers import POLICY_CONFIG, synthetic_observation


def make_adapter() -> ObservationAdapter:
    return ObservationAdapter(load_policy_config(POLICY_CONFIG, backend_override="mock"))


def test_converts_two_views_state_and_batch() -> None:
    obs = synthetic_observation()
    obs["robot0_eef_pos"] = np.array([1, 2, 3], dtype=np.float32)
    obs["robot0_eef_quat"] = np.array([0, 0, 0, 1], dtype=np.float32)
    obs["robot0_gripper_qpos"] = np.array([8, 9], dtype=np.float32)
    obs["robot0_joint_pos"] = np.arange(7, dtype=np.float32)
    adapted = make_adapter().adapt(obs, "pick the bowl")

    assert set(adapted.images) == {"observation.images.front", "observation.images.wrist"}
    assert all(image.shape == (3, 256, 256) for image in adapted.images.values())
    assert all(image.dtype == np.float32 for image in adapted.images.values())
    np.testing.assert_array_equal(adapted.state, [1, 2, 3, 0, 0, 0, 8, 9])
    assert adapted.instruction == "pick the bowl"
    batch = adapted.as_numpy_batch()
    assert batch["observation.images.front"].shape == (1, 3, 256, 256)
    assert batch["observation.state"].shape == (1, 8)
    assert batch["task"] == ["pick the bowl"]


def test_flips_image_and_normalizes_range() -> None:
    obs = synthetic_observation()
    obs["agentview_image"][0, 0] = [255, 128, 0]
    image = make_adapter().adapt(obs, "task").images["observation.images.front"]
    np.testing.assert_allclose(image[:, -1, -1], [1.0, 128 / 255, 0.0], atol=1e-6)
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (lambda obs: obs.pop("robot0_eef_pos"), ValueError),
        (lambda obs: obs.__setitem__("robot0_joint_pos", np.zeros(6, dtype=np.float32)), ValueError),
        (lambda obs: obs.__setitem__("agentview_image", np.zeros((128, 128, 3), dtype=np.float32)), TypeError),
        (lambda obs: obs["robot0_eef_pos"].__setitem__(0, np.nan), ValueError),
    ],
)
def test_rejects_invalid_observations(mutation, error) -> None:
    obs = synthetic_observation()
    mutation(obs)
    with pytest.raises(error):
        make_adapter().adapt(obs, "task")


def test_allows_unrelated_extra_observation_keys() -> None:
    obs = synthetic_observation()
    obs["robot0_joint_vel"] = np.zeros(7, dtype=np.float64)
    assert make_adapter().adapt(obs, "task").state.shape == (8,)
