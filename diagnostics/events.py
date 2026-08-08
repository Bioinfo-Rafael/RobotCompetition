"""Transparent, threshold-based event detectors used by the report.

They intentionally emit multiple tags.  A detector is evidence, not an oracle:
thresholds are stored alongside its output and can be tuned per experiment.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(x, dtype=float), axis=-1)


def _runs(mask: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    out=[]; start=None
    for i, value in enumerate(mask):
        if value and start is None: start=i
        if start is not None and (not value or i == len(mask)-1):
            end=i if value and i == len(mask)-1 else i-1
            if end-start+1 >= minimum: out.append((start,end))
            start=None
    return out


def detect_events(arrays: dict[str, np.ndarray], metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return multi-label events without assuming privileged state exists."""
    metadata = metadata or {}; actions=np.asarray(arrays.get("actions", []), dtype=float)
    n=len(actions); events=[]
    if n == 0: return events
    translation=_norm(actions[:, :3]); rotation=_norm(actions[:, 3:6])
    action_norm=_norm(actions[:, :6]); eef=np.asarray(arrays.get("eef_pos", np.zeros((n,3))), dtype=float)
    velocity=np.r_[0., _norm(np.diff(eef, axis=0))] if len(eef)==n else np.zeros(n)
    for s,e in _runs((action_norm < 1e-3) & (velocity < 1e-4), 12):
        events.append({"type":"stuck", "step":s, "end_step":e, "evidence":"low action and EEF motion"})
    # Alternating translation direction with material amplitude is an oscillation.
    if n >= 8:
        unit=np.divide(actions[:, :3], translation[:,None], out=np.zeros_like(actions[:,:3]), where=translation[:,None]>1e-5)
        cosine=np.sum(unit[1:]*unit[:-1],axis=1)
        for s,e in _runs((cosine < -0.5) & (translation[1:] > 0.01), 3):
            events.append({"type":"oscillation", "step":s+1, "end_step":e+1, "evidence":"repeated opposing translation"})
    if np.any(rotation > 0.25): events.append({"type":"excessive_rotation", "step":int(np.argmax(rotation)), "value":float(rotation.max())})
    if np.any(translation > 0.20): events.append({"type":"excessive_motion", "step":int(np.argmax(translation)), "value":float(translation.max())})
    gripper = actions[:,6]
    changes=np.flatnonzero(np.abs(np.diff(np.sign(gripper))) > 0)
    if len(changes) >= 4: events.append({"type":"gripper_chatter", "step":int(changes[0]+1), "count":int(len(changes))})
    close=np.flatnonzero(gripper < -0.05)
    if len(close): events.append({"type":"gripper_close", "step":int(close[0])})
    for key, label in (("privileged__collision", "collision"), ("privileged__object_moved", "object_first_move"),
                       ("privileged__grasp_proxy", "grasp_proxy")):
        values=np.asarray(arrays.get(key, []))
        if values.size and np.any(values.astype(bool)):
            events.append({"type":label, "step":int(np.flatnonzero(values.astype(bool).reshape(-1))[0])})
    if metadata.get("collided") and not any(x["type"] == "collision" for x in events):
        events.append({"type":"collision", "step":n-1, "evidence":"episode metadata"})
    if metadata.get("success"): events.append({"type":"success", "step":n-1})
    elif n and not metadata.get("collided"):
        events.append({"type":"timeout", "step":n-1})
    return events


def classify_failure(metadata: dict[str, Any], arrays: dict[str, np.ndarray], events: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Return an exclusive primary class and all supported labels."""
    if metadata.get("success"): return "Success", ["success"]
    tags={event["type"] for event in events}
    actions=np.asarray(arrays.get("actions", [])); n=len(actions)
    labels=[]
    if "collision" in tags: labels.append("Collision")
    if "oscillation" in tags: labels.append("Oscillation")
    if "stuck" in tags: labels.append("Stuck")
    if "gripper_chatter" in tags: labels.append("Gripper chatter")
    if "excessive_rotation" in tags: labels.append("Excessive rotation")
    grasped="grasp_proxy" in tags or "object_first_move" in tags
    closed="gripper_close" in tags
    if not grasped and closed: labels.append("Grasp failed")
    if not grasped and not closed: labels.append("Never approached object")
    if grasped and not metadata.get("success"): labels.append("Timeout after grasp")
    if "timeout" in tags and not grasped: labels.append("Timeout before grasp")
    priority=["Collision","Grasp failed","Never approached object","Oscillation","Stuck","Excessive rotation","Timeout after grasp","Timeout before grasp"]
    primary=next((x for x in priority if x in labels), "Unknown")
    return primary, labels or ["Unknown"]
