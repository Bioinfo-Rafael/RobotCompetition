from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .recorder import EpisodeTrace,RunRecorder

def _episode(kind,idx,rng):
    n=48; trace=EpisodeTrace(task=f"synthetic_{kind}",instruction="diagnostic fixture",seed=idx,episode_id=idx); pos=np.zeros(3)
    for t in range(n):
        action=np.zeros(7,dtype=np.float32)
        if kind=="success": action[:3]=[.01,0,.003]; action[6]=-1 if 14<t<31 else .4; pos+=action[:3]
        elif kind=="stuck": action[:3]=[.0001,0,0]
        elif kind=="oscillation": action[0]=.04*(-1)**t; pos+=action[:3]
        elif kind=="collision": action[:3]=[.03,0,0]; pos+=action[:3]
        else: action[:3]=[.006,0,0]; action[6]=-1 if t>24 else .5; pos+=action[:3]
        front=np.zeros((48,48,3),np.uint8);front[:,:,0]=t*5;front[15:28,15:28,1]=180
        wrist=np.rot90(front,2).copy(); privileged={"eef_object_distance":max(.01,.4-np.linalg.norm(pos)),"object_target_distance":max(.01,.5-np.linalg.norm(pos)),"collision":kind=="collision" and t>=28,"object_moved":kind in {"success","collision"} and t>=18,"grasp_proxy":kind=="success" and t>=20}
        trace.add_step(action=action,observation={"robot0_joint_pos":np.zeros(7),"robot0_eef_pos":pos,"robot0_eef_quat":np.array([0,0,0,1]),"robot0_gripper_qpos":np.array([action[6],0]),"agentview_image":front,"robot0_eye_in_hand_image":wrist},latency_s=.01+.001*t, timestamp_s=t*.05,transformed_front=np.moveaxis(np.rot90(front,2).astype(np.float32)/255,2,0),transformed_wrist=np.moveaxis(wrist.astype(np.float32)/255,2,0),privileged=privileged)
        if t%10==0: trace.add_chunk(np.tile(action,(12,1)),step=t)
    return trace,kind=="success",kind=="collision"
def create_demo(output):
 recorder=RunRecorder(output,metadata={"source":"synthetic fixture","warning":"not a benchmark result"});rng=np.random.default_rng(1)
 for i,k in enumerate(("success","stuck","oscillation","collision","failed_grasp")):
  trace,success,collision=_episode(k,i,rng);recorder.save_episode(trace,success=success,collided=collision)
 recorder.close();return Path(output)
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",default="examples/diagnostics_demo");a=p.parse_args();print(create_demo(a.output))
if __name__=="__main__":main()
