from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .config import PolicyConfig
from .observation_adapter import AdaptedObservation


def _load_pretrained_config(
    config_class: Any,
    model_ref: str | Path,
    *,
    lerobot_version: str,
    revision: str | None,
    local_files_only: bool,
) -> Any:
    """Load an exported config, migrating the one known v0.6 -> v0.4 field."""
    if lerobot_version != "0.4.4":
        return config_class.from_pretrained(
            model_ref,
            revision=revision,
            local_files_only=local_files_only,
        )

    model_path = Path(model_ref)
    if not model_path.is_dir():
        raise RuntimeError("LeRobot 0.4.4 compatibility mode requires a local exported model")
    config_path = model_path / "config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("type") != "smolvla":
        raise RuntimeError(f"Expected a SmolVLA config, got type={raw.get('type')!r}")

    # LeRobot v0.6.0 added this provenance field. It does not affect the model
    # architecture or weights, but v0.4.4's strict Draccus decoder rejects it.
    raw.pop("pretrained_revision", None)
    with tempfile.TemporaryDirectory(prefix="parc-smolvla-config-") as temporary:
        migrated_path = Path(temporary) / "config.json"
        migrated_path.write_text(json.dumps(raw), encoding="utf-8")
        return config_class.from_pretrained(
            migrated_path.parent,
            revision=revision,
            local_files_only=local_files_only,
        )


class SmolVLABackend:
    """Lazy LeRobot backend using only APIs verified in v0.6.0 and v0.4.4."""

    def __init__(self, config: PolicyConfig):
        self.config = config
        self._torch: Any = None
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._load()

    def _load(self) -> None:
        try:
            version = importlib.metadata.version("lerobot")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                "LeRobot is not installed. Use the mock backend locally or install a verified inference runtime."
            ) from exc
        if version not in self.config.expected_lerobot_versions:
            raise RuntimeError(
                f"Unsupported LeRobot {version}; expected one of {self.config.expected_lerobot_versions}"
            )
        if version == "0.4.4" and not self.config.allow_legacy_lerobot:
            raise RuntimeError(
                "LeRobot 0.4.4 is a Python 3.10 compatibility candidate, but checkpoint loading is unverified. "
                "Set allow_legacy_lerobot only after remote load and numerical checks."
            )

        model_ref = self._model_reference()
        if self.config.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            if version == "0.4.4":
                from lerobot.configs.policies import PreTrainedConfig
            else:
                from lerobot.configs import PreTrainedConfig
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                f"LeRobot {version} does not expose the verified SmolVLA inference API: {exc}"
            ) from exc

        if self.config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Configured device {self.config.device!r}, but CUDA is unavailable")
        if (
            self.config.dtype == "bfloat16"
            and self.config.device.startswith("cuda")
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("bfloat16 was requested, but this CUDA device does not support BF16")

        if not hasattr(SmolVLAPolicy, "predict_action_chunk"):
            raise RuntimeError("SmolVLAPolicy.predict_action_chunk is unavailable in this LeRobot build")
        policy_config = _load_pretrained_config(
            PreTrainedConfig,
            model_ref,
            lerobot_version=version,
            revision=self.config.model_revision,
            local_files_only=self.config.offline,
        )
        policy_config.device = self.config.device
        policy_config.use_peft = False
        policy_config.load_vlm_weights = False

        overrides: dict[str, dict[str, str]] = {
            "device_processor": {"device": self.config.device},
        }
        if self.config.vlm_assets_path is not None:
            if not self.config.vlm_assets_path.is_dir():
                raise FileNotFoundError(f"Bundled VLM assets not found: {self.config.vlm_assets_path}")
            policy_config.vlm_model_name = str(self.config.vlm_assets_path)
            overrides["tokenizer_processor"] = {"tokenizer_name": str(self.config.vlm_assets_path)}
        elif self.config.offline:
            raise FileNotFoundError(
                "Offline SmolVLA requires bundled model.vlm_assets_path; a Hugging Face cache fallback is forbidden"
            )

        input_features = getattr(policy_config, "input_features", {})
        state_feature = input_features.get(self.config.state_model_key)
        state_shape = tuple(getattr(state_feature, "shape", ())) if state_feature is not None else ()
        if state_shape != (self.config.expected_state_dim,):
            raise RuntimeError(
                f"Exported checkpoint state schema is {state_shape}, expected ({self.config.expected_state_dim},)"
            )

        try:
            policy = SmolVLAPolicy.from_pretrained(
                model_ref,
                config=policy_config,
                strict=False,
                local_files_only=self.config.offline,
            ).eval()
            if self.config.dtype != "auto":
                requested_dtype = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }[self.config.dtype]
                policy = policy.to(dtype=requested_dtype)
            processor_kwargs: dict[str, Any] = {
                "policy_cfg": policy.config,
                "pretrained_path": str(model_ref),
                "preprocessor_overrides": overrides,
            }
            if version == "0.6.0":
                processor_kwargs["pretrained_revision"] = self.config.model_revision
            preprocessor, postprocessor = make_pre_post_processors(**processor_kwargs)
        except TypeError as exc:
            raise RuntimeError(
                f"LeRobot {version} processor/model signature differs from the verified API: {exc}"
            ) from exc

        self._torch = torch
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self.reset()

    def _model_reference(self) -> str | Path:
        if self.config.model_path is not None:
            if not self.config.model_path.is_dir():
                raise FileNotFoundError(f"Local model directory not found: {self.config.model_path}")
            required = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]
            missing = [name for name in required if not (self.config.model_path / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Local model is incomplete; missing: {', '.join(missing)}")
            return self.config.model_path
        if not self.config.allow_hub_download:
            raise RuntimeError("Hugging Face download is disabled; provide a local model.path")
        assert self.config.model_id is not None
        return self.config.model_id

    def reset(self) -> None:
        for component in (self._policy, self._preprocessor, self._postprocessor):
            reset = getattr(component, "reset", None)
            if callable(reset):
                reset()

    def predict_action_chunk(self, observation: AdaptedObservation) -> np.ndarray:
        torch = self._torch
        raw: dict[str, Any] = {
            key: torch.from_numpy(value.copy()) for key, value in observation.images.items()
        }
        raw[self.config.state_model_key] = torch.from_numpy(observation.state.copy())
        raw["task"] = observation.instruction
        batch = self._preprocessor(raw)
        with torch.inference_mode():
            normalized = self._policy.predict_action_chunk(batch)
            if normalized.ndim != 3 or normalized.shape[0] != 1 or normalized.shape[2] != 7:
                raise RuntimeError(f"SmolVLA returned unexpected chunk shape: {tuple(normalized.shape)}")
            # LeRobot's async inference path postprocesses each timestep separately.
            steps = [self._postprocessor(normalized[:, index, :]) for index in range(normalized.shape[1])]
            chunk = torch.stack(steps, dim=1)
        result = chunk[0].detach().to("cpu").float().numpy()
        if result.shape != (self.config.chunk_length, 7):
            raise RuntimeError(
                f"Postprocessed action chunk must be ({self.config.chunk_length}, 7), got {result.shape}"
            )
        if not np.isfinite(result).all():
            raise RuntimeError("SmolVLA returned NaN or Inf")
        return np.ascontiguousarray(result, dtype=np.float32)
