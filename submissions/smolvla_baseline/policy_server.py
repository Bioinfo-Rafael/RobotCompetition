from __future__ import annotations

import argparse
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

import msgpack
import numpy as np
from fastapi import FastAPI, Request, Response
import uvicorn

from parc_policy import ActionQueue, MockBackend, ObservationAdapter, SmolVLABackend, load_policy_config
from parc_policy.policy_diagnostics import PolicyDiagnostics


class BasePolicy(ABC):
    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        ...

    @abstractmethod
    def reset(self, instruction: str = "") -> None:
        ...


class MyPolicy(BasePolicy):
    """SmolVLA policy with an explicit deterministic mock mode."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        backend_override: str | None = None,
        backend_instance=None,
    ):
        root = Path(__file__).resolve().parent
        config_path = config_path or os.environ.get("PARC_POLICY_CONFIG") or root / "policy_config.yaml"
        self.config = load_policy_config(config_path, backend_override=backend_override)
        self.adapter = ObservationAdapter(self.config)
        if backend_instance is not None:
            self.backend = backend_instance
        elif self.config.backend == "mock":
            self.backend = MockBackend(self.config.chunk_length)
        else:
            self.backend = SmolVLABackend(self.config)
        self.actions = ActionQueue(self.config.chunk_length, self.config.replan_interval)
        self.instruction = ""
        self.last_inference_seconds: float | None = None
        self.diagnostics = PolicyDiagnostics()

    def reset(self, instruction: str = "") -> None:
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        self.instruction = instruction
        self.actions.reset()
        self.backend.reset()
        self.last_inference_seconds = None
        self.diagnostics.reset()

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        adapter_started = time.perf_counter()
        adapted = self.adapter.adapt(obs, self.instruction)
        adapter_seconds = time.perf_counter() - adapter_started
        replan = self.actions.needs_replan
        queue_before = len(self.actions)
        chunk = None
        if replan:
            started = time.perf_counter()
            chunk = self.backend.predict_action_chunk(adapted)
            self.last_inference_seconds = time.perf_counter() - started
            self.actions.load(chunk)
        action = self.actions.pop()
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (7,):
            raise RuntimeError(f"Policy action must have shape (7,), got {action.shape}")
        if not np.isfinite(action).all():
            raise RuntimeError("Policy action contains NaN or Inf")
        self.diagnostics.record(replan=replan, chunk=chunk, inference_s=self.last_inference_seconds if replan else None,
                                adapter_s=adapter_seconds, queue_before=queue_before, queue_after=len(self.actions), action=action)
        return action


def deserialize_obs(data: bytes) -> dict[str, np.ndarray]:
    unpacked = msgpack.unpackb(data, raw=False)
    obs = {}
    for key, val in unpacked.items():
        arr = np.frombuffer(val["data"], dtype=np.dtype(val["dtype"]))
        obs[key] = arr.reshape(val["shape"]).copy()
    return obs


def serialize_action(action: np.ndarray) -> bytes:
    return msgpack.packb({"data": action.astype(np.float32).tobytes()}, use_bin_type=True)


app = FastAPI(title="VLA Policy Server")
_policy: BasePolicy | None = None


def set_policy(policy: BasePolicy) -> None:
    global _policy
    _policy = policy


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
async def reset_policy(request: Request):
    body = await request.body()
    instruction = ""
    if body:
        data = json.loads(body)
        instruction = data.get("instruction", "")
    if _policy is None:
        raise RuntimeError("Policy is not initialized")
    _policy.reset(instruction=instruction)
    return {"status": "ok"}


@app.post("/act")
async def act(request: Request):
    if _policy is None:
        raise RuntimeError("Policy is not initialized")
    body = await request.body()
    obs = deserialize_obs(body)
    action = _policy.get_action(obs)
    return Response(content=serialize_action(action), media_type="application/x-msgpack")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--config")
    parser.add_argument("--backend", choices=["smolvla", "mock"])
    args = parser.parse_args()
    set_policy(MyPolicy(args.config, backend_override=args.backend))
    print(f"Policy server starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
