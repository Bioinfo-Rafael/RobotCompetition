from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .recorder import load_episode
def main():
 p=argparse.ArgumentParser(description="Inspect raw-to-adapter fixture fields");p.add_argument("episode");p.add_argument("--output",default=None);a=p.parse_args();meta,x,_=load_episode(a.episode); report={k:{"shape":list(v.shape),"dtype":str(v.dtype),"min":float(np.min(v)) if v.size else None,"max":float(np.max(v)) if v.size else None} for k,v in x.items() if k in {"front","wrist","front_adapter","wrist_adapter","eef_pos","eef_quat","gripper_qpos"}};report["constructed_8d_state"]="EEF xyz + axis-angle + two gripper positions; inspect actual policy normalizer separately";out=Path(a.output or Path(a.episode)/"adapter_sanity.json");out.write_text(json.dumps(report,indent=2));print(out)
if __name__=="__main__":main()
