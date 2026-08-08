"""Optional passive policy instrumentation; disabled unless PARC_DIAGNOSTICS=1.

This development-package copy mirrors the submission package so root-level
tests can import ``submissions.smolvla_baseline.policy_server`` unchanged.
"""
from __future__ import annotations
import json, os, time
from pathlib import Path
import numpy as np

class PolicyDiagnostics:
    def __init__(self):
        self.enabled=os.environ.get("PARC_DIAGNOSTICS") == "1"; self.step=0; self.chunk_id=0
        self.path=Path(os.environ.get("PARC_DIAGNOSTICS_DIR","diagnostic_runs/policy_debug")) / "policy_events.jsonl"
        if self.enabled:self.path.parent.mkdir(parents=True,exist_ok=True)
    def reset(self):self.step=0;self.chunk_id=0
    def record(self, *, replan, chunk, inference_s, queue_before, queue_after, action, adapter_s=None):
        if not self.enabled:self.step+=1;return
        row={"step":self.step,"replan":replan,"chunk_id":self.chunk_id if replan else None,"chunk_length":int(len(chunk)) if chunk is not None else None,"inference_s":inference_s,"adapter_s":adapter_s,"queue_before":queue_before,"queue_after":queue_after,"action":np.asarray(action,dtype=float).tolist(),"timestamp_s":time.time()}
        if chunk is not None:row["chunk"]=np.asarray(chunk,dtype=float).tolist();self.chunk_id+=1
        with self.path.open("a",encoding="utf-8") as h:h.write(json.dumps(row)+"\n")
        self.step+=1
