"""Local/example-task rollout recorder.  This is not the official evaluator."""
from __future__ import annotations
import argparse, os, time, json
# The remote host may expose CUDA but not EGL's PLATFORM_DEVICE extension.
# Diagnostics use LIBERO's software offscreen renderer by default; this is
# isolated to this observer and never changes the official evaluator.
os.environ.setdefault("MUJOCO_GL", "osmesa")
from pathlib import Path
import numpy as np
from pipeline.config import EvalConfig, PerturbationConfig
from pipeline.environment import EnvironmentManager
from pipeline.remote_policy import RemotePolicyClient
from .recorder import EpisodeTrace,RunRecorder
from .video import render_overlay_video

def _adapter_image(image, *, flip=True, size=256):
    value=np.asarray(image)
    if flip: value=value[::-1,::-1]
    y=np.linspace(0,value.shape[0]-1,size).round().astype(int);x=np.linspace(0,value.shape[1]-1,size).round().astype(int)
    return np.ascontiguousarray(value[y][:,x].transpose(2,0,1).astype(np.float32)/255.)
def _privileged(obs, initial, interest):
    result={}; eef=np.asarray(obs.get("robot0_eef_pos",np.zeros(3)))
    positions={k[:-4]:np.asarray(v) for k,v in obs.items() if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0")}
    if positions:
        distances=[np.linalg.norm(x-eef) for x in positions.values()]; result["eef_object_distance"]=min(distances)
        displacement=[np.sum(np.abs(x-initial.get(k,x))) for k,x in positions.items() if k not in interest]; result["collision"]=any(x>.001 for x in displacement)
    return result
def _policy_events(path: Path, start: int) -> list[dict]:
    if not path.is_file(): return []
    lines=path.read_text(encoding="utf-8").splitlines()[start:]
    return [json.loads(x) for x in lines if x.strip()]
def run_rollouts(server_url, output, n_episodes=1, max_steps=300, max_tasks=1, seed=42, record_video=False):
    config=EvalConfig(n_eval_episodes=n_episodes,max_steps_per_episode=max_steps,max_tasks=max_tasks,seed=seed); manager=EnvironmentManager(config); client=RemotePolicyClient(server_url,timeout_sec=10);client.wait_for_server()
    recorder=RunRecorder(output,metadata={"server_url":server_url,"track":"track1","mode":"diagnostic local example rollout","policy_diagnostics":"set PARC_DIAGNOSTICS=1 on policy server to save chunks/internal timing"})
    debug_file=Path(output)/"policy_debug"/"policy_events.jsonl"
    tasks=manager.get_task_infos("libero_t1")[:max_tasks]
    episode=0
    for task in tasks:
        env=manager.create_env(task); states=manager.get_perturbed_init_states(task,PerturbationConfig(),n_episodes); interest=manager.get_obj_of_interest(task)
        try:
            for index,state in enumerate(states):
                env.reset();env.sim.set_state_from_flattened(state);env.sim.forward();obs=None
                for _ in range(10):obs,_,_,_=env.step(np.zeros(env.robots[0].action_dim))
                initial={k[:-4]:np.asarray(v).copy() for k,v in obs.items() if k.endswith("_pos") and not k.startswith("robot0")}
                trace=EpisodeTrace(task.name,task.language,seed+episode,episode);debug_start=len(debug_file.read_text().splitlines()) if debug_file.exists() else 0;client.reset(task.language,seed+episode);success=False;collided=False
                for step in range(max_steps):
                    front=_adapter_image(obs["agentview_image"]);wrist=_adapter_image(obs["robot0_eye_in_hand_image"])
                    started=time.perf_counter();action=client.get_action(obs);latency=time.perf_counter()-started
                    next_obs,reward,done,info=env.step(action);privileged=_privileged(next_obs,initial,interest);collided=collided or bool(privileged.get("collision",False))
                    trace.add_step(action=action,observation=obs,latency_s=latency,timestamp_s=step,transformed_front=front,transformed_wrist=wrist,privileged=privileged)
                    obs=next_obs
                    if done: success=not collided;break
                debug=_policy_events(debug_file,debug_start)
                for event in debug:
                    if event.get("replan") and event.get("chunk") is not None: trace.add_chunk(np.asarray(event["chunk"],np.float32),step=int(event["step"]),chunk_id=int(event["chunk_id"]))
                ep_path=recorder.save_episode(trace,success=success,collided=collided,reason="done" if done else "max_steps")
                if debug:
                    numeric=("step","inference_s","adapter_s","queue_before","queue_after")
                    data={k:np.asarray([np.nan if x.get(k) is None else x.get(k) for x in debug],dtype=float) for k in numeric}
                    data["replan"]=np.asarray([bool(x.get("replan")) for x in debug],dtype=bool)
                    np.savez_compressed(ep_path/"policy_debug.npz", **data)
                if record_video: render_overlay_video(trace.arrays(),trace.events,ep_path/"combined.mp4")
                episode+=1
        finally: env.close()
    recorder.close();return Path(output)
def main():
    p=argparse.ArgumentParser();p.add_argument("--server-url",default="http://127.0.0.1:8000");p.add_argument("--track",default="track1",choices=["track1"]);p.add_argument("--n-episodes",type=int,default=10);p.add_argument("--max-steps",type=int,default=300);p.add_argument("--max-tasks",type=int,default=1);p.add_argument("--seed",type=int,default=42);p.add_argument("--output",required=True);p.add_argument("--record-video",action="store_true");a=p.parse_args();print(run_rollouts(a.server_url,a.output,a.n_episodes,a.max_steps,a.max_tasks,a.seed,a.record_video))
if __name__=="__main__":main()
