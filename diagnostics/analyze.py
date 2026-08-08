"""Extract features, failure taxonomy, and visualisations from a saved run."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from typing import Any
import numpy as np
from .events import detect_events
from .episode_features import extract_episode_features
from .plotting.plots import episode_figures, run_figures
from .recorder import load_episode


def _write_csv(path: Path, rows: list[dict[str,Any]]) -> None:
    keys=sorted({k for row in rows for k in row})
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def analyze_run(run: str | Path, *, figures: bool = True) -> list[dict[str,Any]]:
    run=Path(run); analysis=run/"analysis"; analysis.mkdir(exist_ok=True); rows=[]; taxonomy=[]
    for ep in sorted(run.glob("episode_*")):
        try: meta,arrays,saved_events=load_episode(ep)
        except ValueError as exc:
            (analysis/"corrupt_traces.txt").open("a").write(str(exc)+"\n"); continue
        detected=detect_events(arrays,meta); known={(x.get("type"),x.get("step")) for x in saved_events}; events=saved_events+[x for x in detected if (x.get("type"),x.get("step")) not in known]
        (ep/"events.jsonl").write_text("".join(json.dumps(x)+"\n" for x in events))
        row=extract_episode_features(meta,arrays,events); row["episode_path"]=ep.name; rows.append(row)
        taxonomy.append({"episode_id":row["episode_id"],"task":row["task"],"success":row["success"],"exclusive_class":row["failure_primary"],"multi_label":row["failure_tags"]})
        if figures: episode_figures(arrays,events,ep/"figures")
    _write_csv(analysis/"episode_features.csv",rows); _write_csv(analysis/"failure_taxonomy.csv",taxonomy)
    if figures: run_figures(rows,analysis/"figures")
    return rows


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--no-figures",action="store_true"); a=p.parse_args(); rows=analyze_run(a.run,figures=not a.no_figures); print(f"analyzed {len(rows)} episode(s): {Path(a.run)/'analysis'}")
if __name__=="__main__": main()
