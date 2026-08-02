from __future__ import annotations

import hashlib

import numpy as np

from .observation_adapter import AdaptedObservation


class MockBackend:
    """Download-free deterministic backend for local validation."""

    def __init__(self, chunk_length: int = 50):
        if chunk_length <= 0:
            raise ValueError("chunk_length must be positive")
        self.chunk_length = chunk_length
        self.last_instruction = ""

    def reset(self) -> None:
        self.last_instruction = ""

    def predict_action_chunk(self, observation: AdaptedObservation) -> np.ndarray:
        self.last_instruction = observation.instruction
        seed = hashlib.sha256()
        seed.update(observation.instruction.encode("utf-8"))
        for key in sorted(observation.images):
            seed.update(key.encode("utf-8"))
            seed.update(observation.images[key].tobytes(order="C"))
        seed.update(observation.state.tobytes(order="C"))

        needed = self.chunk_length * 7
        raw = bytearray()
        counter = 0
        digest = seed.digest()
        while len(raw) < needed:
            raw.extend(hashlib.sha256(digest + counter.to_bytes(8, "little")).digest())
            counter += 1
        values = np.frombuffer(bytes(raw[:needed]), dtype=np.uint8).astype(np.float32)
        values = values / np.float32(127.5) - np.float32(1.0)
        return np.ascontiguousarray(values.reshape(self.chunk_length, 7), dtype=np.float32)
