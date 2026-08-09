from __future__ import annotations
import csv
import os
from pathlib import Path
import numpy as np
import pytest

import diagnostics.run_rollouts as run_rollouts_module
from diagnostics.analyze import analyze_run
from diagnostics.build_report import build_report
from diagnostics.compare_runs import compare_runs
from diagnostics.events import detect_events
from diagnostics.episode_features import chunk_disagreement, extract_episode_features
from diagnostics.plotting.plots import run_figures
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


def test_run_figures_handles_single_episode(tmp_path: Path) -> None:
    made = run_figures(
        [{"task": "task", "seed": 42, "success": 0, "collided": 0, "steps": 10}],
        tmp_path,
    )
    assert "task_seed_success_heatmap.png" in made
    assert "correlation_pearson.png" not in made


def test_renderer_environment_is_configured_before_runtime_imports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("LIBGL_DRIVERS_PATH", raising=False)
    monkeypatch.delenv("MAGICK_HOME", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/keep/me")
    seen=[]
    def fake_load_runtime_dependencies():
        seen.append((os.environ.get("MUJOCO_GL",""),os.environ.get("PYOPENGL_PLATFORM",""),os.environ.get("LD_LIBRARY_PATH","")))
        raise RuntimeError("stop after environment setup")
    monkeypatch.setattr(run_rollouts_module, "_load_runtime_dependencies", fake_load_runtime_dependencies)
    monkeypatch.setattr(run_rollouts_module, "_run_renderer_probe", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="stop after environment setup"):
        run_rollouts_module.run_rollouts("http://127.0.0.1:8010", tmp_path/"run", no_render_probe=True)
    assert seen==[("osmesa","osmesa","/keep/me")]


def test_renderer_environment_preserves_existing_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/system/lib")
    monkeypatch.setenv("NO_PROXY", "example.com")
    monkeypatch.delenv("no_proxy", raising=False)
    environment=run_rollouts_module._configure_renderer_environment("auto")
    assert environment.mujo_co_gl=="egl"
    assert environment.pyopengl_platform=="egl"
    assert os.environ["LD_LIBRARY_PATH"]=="/system/lib"
    assert os.environ["NO_PROXY"]=="example.com"
    assert os.environ["no_proxy"]=="example.com"


def test_renderer_failure_message_includes_search_paths_and_next_command() -> None:
    environment=run_rollouts_module.RendererEnvironment(render_backend="osmesa",mujo_co_gl="osmesa",pyopengl_platform="osmesa",libgl_drivers_path="/tmp/dri",magick_home="/tmp/magick",no_proxy="127.0.0.1,localhost",no_proxy_lower="127.0.0.1,localhost")
    message=run_rollouts_module._build_renderer_failure_message(render_backend="osmesa",environment=environment,libraries={"libOSMesa.so":["/tmp/libOSMesa.so"],"swrast_dri.so":["/tmp/swrast_dri.so"],"libMagickWand.so":["/tmp/libMagickWand.so"]},error=RuntimeError("Cannot initialize an EGL device display."),next_command=run_rollouts_module._next_command(render_backend="egl",server_url="http://127.0.0.1:8010",output="diagnostic_runs/renderer_smoke",n_episodes=1,max_steps=10,max_tasks=1,seed=42,track="track1",record_video=False))
    assert "MUJOCO_GL=osmesa" in message
    assert "PYOPENGL_PLATFORM=osmesa" in message
    assert "/tmp/libOSMesa.so" in message
    assert "/tmp/swrast_dri.so" in message
    assert "Next command:" in message
    assert "--render-backend egl" in message
    assert "NO_PROXY=127.0.0.1,localhost" in message
