from __future__ import annotations
import argparse, html
from pathlib import Path
import numpy as np
from .recorder import load_episode
def _stats(x):
 x=np.asarray(x,float).reshape(-1);return {"mean":float(np.mean(x)),"std":float(np.std(x)),"min":float(np.min(x)),"max":float(np.max(x)),"p01":float(np.percentile(x,1)),"p99":float(np.percentile(x,99))}
def main():
 p=argparse.ArgumentParser(description="Compare rollout trace with an optional NPZ training fixture");p.add_argument("run");p.add_argument("--training-npz",required=True,help="NPZ with compatible front/wrist/state/actions arrays");a=p.parse_args();run=Path(a.run); train=np.load(a.training_npz); collected={}
 for ep in run.glob("episode_*"):
  _,arrays,_=load_episode(ep)
  for k,v in arrays.items():collected.setdefault(k,[]).append(v)
 rows=[]
 for key in ("front","wrist","eef_pos","actions"):
  if key in train and key in collected:
   ev=np.concatenate(collected[key]);tr=np.asarray(train[key]);outside=np.mean((ev<tr.min())|(ev>tr.max()));rows.append((key,_stats(tr),_stats(ev),float(outside)))
 body="<h1>Distribution shift</h1><p>Descriptive comparison only; verify field semantics before concluding a mismatch.</p><table><tr><th>field</th><th>train</th><th>eval</th><th>eval outside train range</th></tr>"+"".join(f"<tr><td>{k}</td><td>{html.escape(str(x))}</td><td>{html.escape(str(y))}</td><td>{z:.2%}</td></tr>" for k,x,y,z in rows)+"</table>"
 out=run/"analysis"/"distribution_shift_report.html";out.write_text("<!doctype html><meta charset=utf-8>"+body);print(out)
if __name__=="__main__":main()
