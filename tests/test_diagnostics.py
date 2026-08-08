from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import pytest

from diagnostics.analyze import analyze_run
from diagnostics.build_report import build_report
from diagnostics.compare_runs import compare_runs
from diagnostics.events import detect_events
from diagnostics.episode_features import chunk_disagreement, extract_episode_features
from diagnostics.recorder import EpisodeTrace, RunRecorder, load_episode
from diagnostics.synthetic import create_demo


def test_trace_roundtrip_and_missing_privileged(tmp_path: Path) -> None:
    trace=EpisodeTrace("task","instruction",1,0)
    trace.add_step(action=np.zeros(7),observation={"robot0_joint_pos":np.zeros(7),"robot0_eef_pos":np.zeros(3),"robot0_eef_quat":np.array([0,0,0,1]),"robot0_gripper_qpos":np.zeros(2)})
    run=RunRecorder(tmp_path/"run");path=run.save_episode(trace,success=False,collided=False);run.close()
    meta,arrays,events=load_episode(path);assert meta["task"]=="task";assert arrays["actions"].shape==(1,7);assert not events
    assert "eef_object_min_distance" in extract_episode_features(meta,arrays)


def test_event_detectors_cover_stuck_oscillation_gripper_and_collision() -> None:
    stuck={"actions":np.zeros((15,7)),"eef_pos":np.zeros((15,3))};assert "stuck" in {x["type"] for x in detect_events(stuck,{})}
    a=np.zeros((12,7));a[:,0]=[.04*(-1)**x for x in range(12)];a[:,6]=[1,-1]*6
    events=detect_events({"actions":a,"eef_pos":np.zeros((12,3)),"privileged__collision":np.array([0]*8+[1]*4)},{});tags={x["type"] for x in events};assert {"oscillation","gripper_chatter","collision"}<=tags


def test_chunk_disagreement() -> None:
    arrays={"action_chunk":np.array([np.zeros((4,7)),np.ones((4,7))]),"chunk_step":np.array([0,2])}
    assert chunk_disagreement(arrays)["chunk_disagreement_mae"]==pytest.approx(1.0)


def test_demo_analysis_report_and_comparison(tmp_path: Path) -> None:
    left=create_demo(tmp_path/"left");right=create_demo(tmp_path/"right")
    rows=analyze_run(left);assert len(rows)==5
    assert (left/"analysis"/"failure_taxonomy.csv").exists();assert (left/"episode_000"/"figures"/"contact_sheet.png").exists()
    report=build_report(left);assert "Failure Atlas" in report.read_text();assert (left/"analysis"/"failure_atlas.html").exists()
    comparison=compare_runs([left,right]);assert comparison and (left/"analysis"/"run_comparison.html").exists()


def test_corrupted_trace_is_recorded_not_fatal(tmp_path: Path) -> None:
    root=tmp_path/"broken";root.mkdir();(root/"episode_000").mkdir();(root/"episode_000"/"metadata.json").write_text("{")
    assert analyze_run(root)==[];assert (root/"analysis"/"corrupt_traces.txt").exists()
