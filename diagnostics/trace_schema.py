"""Versioned on-disk schema for diagnostic episode traces."""

from __future__ import annotations

SCHEMA_VERSION = 1

# Fields are intentionally documented here so traces remain portable across
# machines without importing LIBERO or a learned policy.
TRACE_FIELDS = {
    "timestep": "int64 [T]",
    "timestamp_s": "float64 [T] (monotonic elapsed seconds)",
    "actions": "float32 [T,7] executed action",
    "joint_pos": "float32 [T,7]",
    "eef_pos": "float32 [T,3]",
    "eef_quat": "float32 [T,4] xyzw",
    "gripper_qpos": "float32 [T,2]",
    "front": "uint8 [T,H,W,3] optional raw agentview frames",
    "wrist": "uint8 [T,H,W,3] optional raw wrist frames",
    "front_adapter": "float32 [T,3,H,W] optional model input",
    "wrist_adapter": "float32 [T,3,H,W] optional model input",
    "action_chunk": "float32 [N,L,7] optional predicted chunks",
    "chunk_step": "int64 [N] generation timesteps",
    "chunk_id": "int64 [N]",
    "latency_s": "float64 [T] end-to-end /act time",
}
