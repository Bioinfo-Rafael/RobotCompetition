from __future__ import annotations
import argparse, csv, html, json, math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import numpy as np
from .analyze import analyze_run


def _read(path: Path) -> list[dict[str,Any]]:
    with path.open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
def _number(row,key):
    try: return float(row.get(key,"nan"))
    except ValueError: return float("nan")
def _stat(values):
    values=np.asarray([x for x in values if np.isfinite(x)],float)
    if not len(values): return "n/a"
    return f"mean {values.mean():.3g}, median {np.median(values):.3g}, std {values.std():.3g}, IQR {np.percentile(values,75)-np.percentile(values,25):.3g}, [{values.min():.3g}, {values.max():.3g}]"
def _table(headers, rows): return "<table><tr>"+"".join(f"<th>{html.escape(str(h))}</th>" for h in headers)+"</tr>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(x))}</td>" for x in r)+"</tr>" for r in rows)+"</table>"


def build_report(run: str|Path) -> Path:
    run=Path(run); features=run/"analysis"/"episode_features.csv"
    if not features.exists(): analyze_run(run)
    rows=_read(features); n=len(rows); success=sum(int(x.get("success",0)) for x in rows); collision=sum(int(x.get("collided",0)) for x in rows)
    taxonomy=Counter(x.get("failure_primary","Unknown") for x in rows if not int(x.get("success",0)))
    task=defaultdict(list); seed=defaultdict(list)
    for row in rows: task[row.get("task","unknown")].append(row); seed[row.get("seed","unknown")].append(row)
    summary=[("Episodes",n),("Success Rate",f"{success/max(n,1):.1%}"),("Collision Rate",f"{collision/max(n,1):.1%}"),("Mean Steps",_stat([_number(x,"steps") for x in rows])),("Mean Jerk",_stat([_number(x,"jerk_mean") for x in rows])),("Mean Trajectory",_stat([_number(x,"trajectory_length") for x in rows])),("p95 latency",_stat([_number(x,"latency_p95_s") for x in rows]))]
    breakdown=lambda groups: [(k,f"{sum(int(x.get('success',0)) for x in v)/max(len(v),1):.1%}",len(v),_stat([_number(x,'jerk_mean') for x in v])) for k,v in sorted(groups.items())]
    figures="".join(f'<li><a href="figures/{p.name}">{p.name}</a></li>' for p in sorted((run/"analysis"/"figures").glob("*.png")))
    worst=[]
    for metric in ("jerk_mean","trajectory_length","latency_p95_s","chunk_disagreement_mae","gripper_changes"):
        valid=[x for x in rows if np.isfinite(_number(x,metric))]
        if valid:
            x=max(valid,key=lambda r:_number(r,metric)); worst.append((metric,x.get("episode_path"),f"{_number(x,metric):.4g}"))
    atlas=[]
    for row in rows:
        if int(row.get("success",0)): continue
        ep=row.get("episode_path",""); base=f"../{ep}"; atlas.append(f"<article><h3>{html.escape(ep)} — {html.escape(row.get('failure_tags','Unknown'))}</h3><p>task={html.escape(row.get('task',''))}, seed={html.escape(row.get('seed',''))}, steps={row.get('steps')}</p><a href='{base}/figures/contact_sheet.png'><img src='{base}/figures/contact_sheet.png' width='340'></a> <a href='{base}/figures/actions_by_dimension.png'>actions</a> <a href='{base}/figures/eef_trajectory_2d.png'>trajectory</a> <a href='{base}/combined.mp4'>video</a></article>")
    style="body{font-family:system-ui;margin:2rem;max-width:1200px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:.35rem;text-align:left}article{border-top:1px solid #ccc;padding:1rem 0}img{border:1px solid #ddd}"
    body=f"<h1>PARC failure diagnostics</h1><p>Passive local analysis. Privileged simulator fields, when present, are diagnostic-only and were never policy input.</p><h2>Run summary</h2>{_table(['Metric','Value'],summary)}<h2>Failure taxonomy</h2>{_table(['Failure type','Count'],sorted(taxonomy.items()))}<h2>Task breakdown</h2>{_table(['Task','Success rate','Episodes','Jerk'],breakdown(task))}<h2>Seed breakdown</h2>{_table(['Seed','Success rate','Episodes','Jerk'],breakdown(seed))}<h2>Worst episodes</h2>{_table(['Metric','Episode','Value'],worst)}<h2>Run figures</h2><ul>{figures}</ul><h2>Failure Atlas</h2>{''.join(atlas) or '<p>No failed episodes.</p>'}"
    output=run/"analysis"/"report.html"; output.write_text(f"<!doctype html><meta charset='utf-8'><style>{style}</style>{body}",encoding="utf-8")
    (run/"analysis"/"failure_atlas.html").write_text(f"<!doctype html><meta charset='utf-8'><style>{style}</style><h1>Failure Atlas</h1>{''.join(atlas) or '<p>No failed episodes.</p>'}",encoding="utf-8")
    return output
def main():
    p=argparse.ArgumentParser();p.add_argument("run");a=p.parse_args();print(build_report(a.run))
if __name__=="__main__":main()
