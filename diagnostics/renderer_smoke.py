"""Fail-fast renderer and LIBERO initialization smoke test."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def _stage(message: str) -> None:
    print(f"[renderer-smoke] {message}", file=sys.stderr, flush=True)


def _loaded_osmesa() -> list[str]:
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return []
    return sorted(
        {
            line.split()[-1]
            for line in maps.read_text(encoding="utf-8", errors="replace").splitlines()
            if "libOSMesa" in line and line.split()[-1].startswith("/")
        }
    )


def _ldd(path: str | None) -> str:
    if not path or not Path(path).exists():
        return "<library path unavailable>"
    completed = subprocess.run(
        ["ldd", path], check=False, capture_output=True, text=True
    )
    return (completed.stdout or completed.stderr).strip()


def _diagnostics() -> dict[str, object]:
    return {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "LIBERO_ROOT": os.environ.get("LIBERO_ROOT"),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
        "LIBGL_ALWAYS_SOFTWARE": os.environ.get("LIBGL_ALWAYS_SOFTWARE"),
        "GALLIUM_DRIVER": os.environ.get("GALLIUM_DRIVER"),
        "PARC_OSMESA_PREFIX": os.environ.get("PARC_OSMESA_PREFIX"),
        "LD_PRELOAD": os.environ.get("LD_PRELOAD"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "LIBGL_DRIVERS_PATH": os.environ.get("LIBGL_DRIVERS_PATH"),
        "MAGICK_HOME": os.environ.get("MAGICK_HOME"),
        "loaded_osmesa": _loaded_osmesa(),
    }


def run_smoke(*, initialize_libero: bool = True) -> dict[str, object]:
    result = _diagnostics()

    _stage("importing PyOpenGL")
    from OpenGL import platform as opengl_platform

    if opengl_platform.PLATFORM.GL is None:
        raise RuntimeError("PyOpenGL selected a platform but did not load a GL library")
    result["pyopengl_platform"] = type(opengl_platform.PLATFORM).__name__

    _stage("importing MuJoCo")
    import mujoco
    import numpy as np

    result["mujoco_version"] = mujoco.__version__
    _stage("creating a 64x64 OSMesa context")
    context = mujoco.GLContext(64, 64)
    try:
        context.make_current()
    finally:
        context.free()
    result["gl_context"] = "MuJoCo GLContext 64x64 OK"
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 2"/>
        <camera name="smoke" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.89"/>
        <geom type="sphere" size="0.1" rgba="0.2 0.6 0.9 1"/>
      </worldbody>
    </mujoco>
    """
    _stage("rendering a 64x64 MuJoCo frame")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, height=64, width=64) as renderer:
        renderer.update_scene(data, camera="smoke")
        pixels = renderer.render()
    if pixels.shape != (64, 64, 3) or not np.isfinite(pixels).all():
        raise RuntimeError(f"unexpected renderer output: {pixels.shape}")
    result["renderer_shape"] = list(pixels.shape)
    result["renderer_mean"] = float(pixels.mean())

    result["loaded_osmesa"] = _loaded_osmesa()

    _stage("importing LIBERO")
    from libero.libero import benchmark as libero_benchmark

    result["libero_benchmarks_before_registration"] = sorted(
        libero_benchmark.get_benchmark_dict()
    )
    if initialize_libero:
        _stage("creating and resetting one LIBERO environment")
        from pipeline.config import EvalConfig
        from pipeline.environment import EnvironmentManager

        manager = EnvironmentManager(EvalConfig(n_eval_episodes=1, max_tasks=1))
        task = manager.get_task_infos("libero_t1")[0]
        environment = manager.create_env(task)
        try:
            observation = environment.reset()
            result["libero_task"] = task.name
            result["libero_observation"] = type(observation).__name__
        finally:
            environment.close()

    _stage("all checks passed")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-libero-env",
        action="store_true",
        help="check imports and MuJoCo rendering without constructing a LIBERO task",
    )
    arguments = parser.parse_args()
    try:
        result = run_smoke(initialize_libero=not arguments.skip_libero_env)
    except Exception as error:
        details = _diagnostics()
        details["error"] = f"{type(error).__name__}: {error}"
        details["osmesa_ldd"] = _ldd(os.environ.get("LD_PRELOAD"))
        print(json.dumps(details, indent=2, default=str), file=sys.stderr)
        raise
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
