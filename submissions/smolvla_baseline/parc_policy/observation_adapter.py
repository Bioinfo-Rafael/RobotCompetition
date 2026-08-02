from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .config import PolicyConfig


REQUIRED_OBSERVATION_SHAPES = {
    "agentview_image": (128, 128, 3),
    "robot0_eye_in_hand_image": (128, 128, 3),
    "robot0_joint_pos": (7,),
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_gripper_qpos": (2,),
}


@dataclass(frozen=True)
class AdaptedObservation:
    images: dict[str, np.ndarray]
    state: np.ndarray
    instruction: str
    device: str
    dtype: str = "float32"

    def as_numpy_batch(self) -> dict[str, np.ndarray | list[str]]:
        batch: dict[str, np.ndarray | list[str]] = {
            key: value[np.newaxis, ...].copy() for key, value in self.images.items()
        }
        batch["observation.state"] = self.state[np.newaxis, ...].copy()
        batch["task"] = [self.instruction]
        return batch


class ObservationAdapter:
    """Convert PARC observations using LeRobot v0.6.0 LiberoProcessorStep semantics."""

    def __init__(self, config: PolicyConfig):
        self.config = config

    def adapt(self, obs: Mapping[str, np.ndarray], instruction: str) -> AdaptedObservation:
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        self._validate(obs)
        images = {
            self.config.front_model_key: self._convert_image(obs["agentview_image"]),
            self.config.wrist_model_key: self._convert_image(obs["robot0_eye_in_hand_image"]),
        }
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        axis_angle = self._quat_xyzw_to_axis_angle(obs["robot0_eef_quat"])
        gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
        state = np.concatenate((eef_pos, axis_angle, gripper)).astype(np.float32, copy=False)
        if state.shape != (self.config.expected_state_dim,):
            raise ValueError(f"Adapted state must have shape ({self.config.expected_state_dim},), got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("Adapted state contains NaN or Inf")
        return AdaptedObservation(
            images=images,
            state=np.ascontiguousarray(state),
            instruction=instruction,
            device=self.config.device,
        )

    def _validate(self, obs: Mapping[str, np.ndarray]) -> None:
        if not isinstance(obs, Mapping):
            raise TypeError("obs must be a mapping")
        missing = sorted(set(REQUIRED_OBSERVATION_SHAPES) - set(obs))
        if missing:
            raise ValueError(f"Missing observation keys: {', '.join(missing)}")
        for key, shape in REQUIRED_OBSERVATION_SHAPES.items():
            value = obs[key]
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{key} must be a numpy.ndarray")
            if value.shape != shape:
                raise ValueError(f"{key} must have shape {shape}, got {value.shape}")
            if key.endswith("_image"):
                if value.dtype != np.uint8:
                    raise TypeError(f"{key} must have dtype uint8, got {value.dtype}")
            else:
                if not np.issubdtype(value.dtype, np.number):
                    raise TypeError(f"{key} must be numeric, got {value.dtype}")
                if not np.isfinite(value).all():
                    raise ValueError(f"{key} contains NaN or Inf")

    def _convert_image(self, image: np.ndarray) -> np.ndarray:
        converted = image
        if self.config.flip_images_180:
            converted = converted[::-1, ::-1, :]
        target_h, target_w = self.config.target_image_size
        if converted.shape[:2] != (target_h, target_w):
            y = np.linspace(0, converted.shape[0] - 1, target_h).round().astype(np.int64)
            x = np.linspace(0, converted.shape[1] - 1, target_w).round().astype(np.int64)
            converted = converted[y][:, x]
        converted = converted.transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
        if converted.shape != (3, target_h, target_w):
            raise ValueError(f"Converted image has unexpected shape: {converted.shape}")
        return np.ascontiguousarray(converted)

    @staticmethod
    def _quat_xyzw_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
        quat = np.asarray(quaternion, dtype=np.float32)
        w = float(np.clip(quat[3], -1.0, 1.0))
        denominator = float(np.sqrt(max(0.0, 1.0 - w * w)))
        if denominator <= 1.0e-10:
            return np.zeros(3, dtype=np.float32)
        angle = np.float32(2.0 * np.arccos(w))
        return (quat[:3] / np.float32(denominator) * angle).astype(np.float32)
