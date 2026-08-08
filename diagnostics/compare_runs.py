from __future__ import annotations
import argparse,csv,html
from pathlib import Path
import numpy as np
from .analyze import analyze_run

METRICS=("success","collided","steps","jerk_mean","sparc_proxy","trajectory_length","rotation_norm_mean","latency_p95_s","chunk_disagreement_mae")
def _load(run):
    run=Path(run); f=run/"analysis"/"episode_features.csv"
    if not f.exists(): analyze_run(run)
    with f.open() as h:return list(csv.DictReader(h))
def _value(row,key):
    try:return float(row.get(key,"nan"))
    except:return float("nan")
def _bootstrap(x,seed=0):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return (np.nan,np.nan)
    rng=np.random.default_rng(seed); means=[rng.choice(x,len(x),replace=True).mean() for _ in range(1000)]
    return tuple(np.percentile(means,[2.5,97.5]))
def compare_runs(runs):
    paths=[Path(x) for x in runs]; data=[_load(x) for x in paths]; reference=data[0]; rows=[]
    refmap={(x.get("task"),x.get("seed")):x for x in reference}
    for name,other in zip(paths[1:],data[1:]):
        omap={(x.get("task"),x.get("seed")):x for x in other}
        for metric in METRICS:
            pairs=[(_value(omap[k],metric)-_value(refmap[k],metric)) for k in refmap.keys()&omap.keys() if np.isfinite(_value(omap[k],metric)) and np.isfinite(_value(refmap[k],metric))]
            vals=[_value(x,metric) for x in other]; base=[_value(x,metric) for x in reference]
            delta=np.asarray(pairs if pairs else [np.nanmean(vals)-np.nanmean(base)]); lo,hi=_bootstrap(delta)
            wins=sum(x>0 for x in delta);losses=sum(x<0 for x in delta); ties=len(delta)-wins-losses
            rows.append({"baseline":paths[0].name,"candidate":name.name,"metric":metric,"paired_n":len(pairs),"baseline_mean":np.nanmean(base),"candidate_mean":np.nanmean(vals),"delta_mean":np.nanmean(delta),"delta_median":np.nanmedian(delta),"bootstrap_ci_low":lo,"bootstrap_ci_high":hi,"win":wins,"tie":ties,"loss":losses})
    output=paths[0]/"analysis"; output.mkdir(exist_ok=True)
    keys=list(rows[0]) if rows else []; 
    with (output/"run_comparison.csv").open("w",newline="") as h: w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(rows)
    table="<table><tr>"+"".join(f"<th>{html.escape(k)}</th>" for k in keys)+"</tr>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in x.values())+"</tr>" for x in rows)+"</table>"
    (output/"run_comparison.html").write_text("<!doctype html><meta charset=utf-8><h1>Run comparison</h1><p>Paired task/seed rows are preferred. Bootstrap intervals are descriptive, not significance claims.</p>"+table)
    return rows
def main():
 p=argparse.ArgumentParser();p.add_argument("runs",nargs="+");a=p.parse_args();print(f"compared {len(a.runs)} runs, {len(compare_runs(a.runs))} metric rows")
if __name__=="__main__":main()
