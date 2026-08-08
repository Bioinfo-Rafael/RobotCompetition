from __future__ import annotations

from typing import Any
import numpy as np

from .events import classify_failure, detect_events


def _safe_stat(values: np.ndarray, fn, default=float("nan")) -> float:
    return float(fn(values)) if values.size else default


def _sparc_like(speed: np.ndarray) -> float:
    """A stable spectral-arc proxy: lower is smoother; avoids scipy dependency."""
    if len(speed) < 8 or np.allclose(speed, 0): return 0.0
    power=np.abs(np.fft.rfft(speed-speed.mean()))**2; power/=max(power.sum(),1e-12)
    return float(np.sum(np.abs(np.diff(np.log(power+1e-12)))))


def chunk_disagreement(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    chunks=np.asarray(arrays.get("action_chunk", []), dtype=float); starts=np.asarray(arrays.get("chunk_step", []), dtype=int)
    if chunks.ndim != 3 or len(chunks) < 2 or len(starts) != len(chunks):
        return {"chunk_disagreement_mse":float("nan"),"chunk_disagreement_mae":float("nan"),"chunk_disagreement_cosine":float("nan"),"chunk_sign_disagreement":float("nan"),"chunk_gripper_disagreement":float("nan"),"replan_boundary_delta":float("nan"),"chunk_tail_drift":float("nan")}
    old=[]; new=[]
    for i in range(len(chunks)-1):
        offset=starts[i+1]-starts[i]
        overlap=min(chunks.shape[1]-offset,chunks.shape[1])
        if offset >= 0 and overlap > 0: old.append(chunks[i,offset:offset+overlap]); new.append(chunks[i+1,:overlap])
    if not old: return chunk_disagreement({})
    a=np.concatenate(old); b=np.concatenate(new); dot=np.sum(a*b,axis=1); denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    boundary=[np.linalg.norm(chunks[i+1,0]-chunks[i,min(max(starts[i+1]-starts[i]-1,0),chunks.shape[1]-1)]) for i in range(len(chunks)-1)]
    tail=np.linalg.norm(chunks[:, -1, :6]-chunks[:, 0, :6],axis=1)
    return {"chunk_disagreement_mse":float(np.mean((a-b)**2)),"chunk_disagreement_mae":float(np.mean(np.abs(a-b))),"chunk_disagreement_cosine":float(np.nanmean(np.divide(dot,denom,out=np.zeros_like(dot),where=denom>1e-9))),"chunk_sign_disagreement":float(np.mean(np.sign(a)!=np.sign(b))),"chunk_gripper_disagreement":float(np.mean(np.sign(a[:,6])!=np.sign(b[:,6]))),"replan_boundary_delta":float(np.mean(boundary)),"chunk_tail_drift":float(np.mean(tail))}


def extract_episode_features(metadata: dict[str, Any], arrays: dict[str, np.ndarray], events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    actions=np.asarray(arrays.get("actions", []),dtype=float); n=len(actions); eef=np.asarray(arrays.get("eef_pos",np.zeros((n,3))),dtype=float)
    dpos=np.diff(eef,axis=0) if n>1 else np.empty((0,3)); velocity=np.linalg.norm(dpos,axis=1); acceleration=np.diff(velocity); jerk=np.diff(acceleration)
    trans=np.linalg.norm(actions[:,:3],axis=1) if n else np.array([]); rot=np.linalg.norm(actions[:,3:6],axis=1) if n else np.array([]); total=np.linalg.norm(actions[:,:6],axis=1) if n else np.array([])
    events=events or detect_events(arrays,metadata); primary,labels=classify_failure(metadata,arrays,events)
    row={"episode_id":metadata.get("episode_id"),"task":metadata.get("task","unknown"),"seed":metadata.get("seed"),"success":int(bool(metadata.get("success"))),"collided":int(bool(metadata.get("collided"))),"steps":n,"failure_primary":primary,"failure_tags":"; ".join(labels),"trajectory_length":float(velocity.sum()),"eef_velocity_mean":_safe_stat(velocity,np.mean,0.0),"eef_velocity_max":_safe_stat(velocity,np.max,0.0),"acceleration_mean":_safe_stat(np.abs(acceleration),np.mean,0.0),"jerk_mean":_safe_stat(np.abs(jerk),np.mean,0.0),"jerk_max":_safe_stat(np.abs(jerk),np.max,0.0),"sparc_proxy":_sparc_like(velocity),"translation_norm_mean":_safe_stat(trans,np.mean,0.0),"translation_norm_max":_safe_stat(trans,np.max,0.0),"rotation_norm_mean":_safe_stat(rot,np.mean,0.0),"rotation_norm_max":_safe_stat(rot,np.max,0.0),"action_norm_mean":_safe_stat(total,np.mean,0.0),"action_norm_max":_safe_stat(total,np.max,0.0),"idle_fraction":_safe_stat((total<1e-3).astype(float),np.mean,0.0),"action_sign_flip_fraction":float(np.mean(np.sign(actions[1:,:6])!=np.sign(actions[:-1,:6]))) if n>1 else 0.0,"gripper_changes":int(np.sum(np.abs(np.diff(np.sign(actions[:,6])))>0)) if n>1 else 0,"replan_count":int(len(arrays.get("action_chunk",[]))),"latency_mean_s":_safe_stat(np.asarray(arrays.get("latency_s",[]))[np.isfinite(np.asarray(arrays.get("latency_s",[])))],np.mean),"latency_p95_s":_safe_stat(np.asarray(arrays.get("latency_s",[]))[np.isfinite(np.asarray(arrays.get("latency_s",[])))],lambda x:np.percentile(x,95))}
    for dim,name in enumerate(("x","y","z","roll","pitch","yaw","gripper")):
        values=actions[:,dim] if n else np.array([]); row[f"action_{name}_mean"]=_safe_stat(values,np.mean,0.0); row[f"action_{name}_std"]=_safe_stat(values,np.std,0.0); row[f"action_{name}_saturation_fraction"]=_safe_stat((np.abs(values)>=.99).astype(float),np.mean,0.0)
    for key,label in (("privileged__eef_object_distance","eef_object_min_distance"),("privileged__object_target_distance","object_target_final_distance")):
        values=np.asarray(arrays.get(key,[]),dtype=float).reshape(-1); row[label]=float(np.nanmin(values)) if label.endswith("min_distance") and values.size else (float(values[-1]) if values.size else float("nan"))
    row.update(chunk_disagreement(arrays)); return row
