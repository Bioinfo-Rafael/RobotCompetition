"""Local/example-task rollout recorder. This is not the official evaluator."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import sysconfig
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .recorder import EpisodeTrace, RunRecorder
from .video import render_overlay_video

LOGGER = logging.getLogger(__name__)
DEFAULT_TRACK = "track1"
DEFAULT_LOCAL_PROXY = "127.0.0.1,localhost"


class RendererProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class RendererEnvironment:
    render_backend: str
    mujo_co_gl: str
    pyopengl_platform: str
    libgl_drivers_path: str | None
    magick_home: str | None
    no_proxy: str | None
    no_proxy_lower: str | None


def _setdefault_env(name: str, value: str | None) -> None:
    if value is not None and not os.environ.get(name):
        os.environ[name] = value


def _normalize_backend(render_backend: str) -> str:
    backend = render_backend.lower().strip()
    if backend not in {"auto", "osmesa", "egl"}:
        raise ValueError(f"unsupported render backend: {render_backend}")
    return backend


def _candidate_paths() -> list[Path]:
    roots: list[Path] = []
    for key in ("PARC_OSMESA_PREFIX", "EVAL_PREFIX", "CONDA_PREFIX", "VIRTUAL_ENV"):
        value = os.environ.get(key)
        if value:
            roots.append(Path(value))
    repo_root = Path(__file__).resolve().parents[1]
    roots.extend(
        [
            repo_root,
            Path(sys.prefix),
            Path(sys.base_prefix),
            repo_root / "venv",
            repo_root / ".venv",
            Path("/usr"),
            Path("/usr/local"),
        ]
    )
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root.resolve() if root.exists() else root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _glob_existing(patterns: Iterable[Path]) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in pattern.parent.glob(pattern.name):
            value = str(match)
            if value not in seen:
                seen.add(value)
                results.append(value)
    return results


def _search_libraries() -> dict[str, list[str]]:
    lib_roots: list[Path] = []
    dri_roots: list[Path] = []
    multiarch = sysconfig.get_config_var("MULTIARCH")
    for root in _candidate_paths():
        lib_roots.extend([root / "lib", root / "lib64", root])
        if multiarch:
            lib_roots.append(root / "lib" / multiarch)
        dri_roots.extend(
            [
                root / "lib" / "dri",
                root / "lib64" / "dri",
                root / "lib" / "x86_64-linux-gnu" / "dri",
                root / "usr" / "lib" / "dri",
                root / "usr" / "lib64" / "dri",
                Path("/usr/lib/dri"),
                Path("/usr/lib64/dri"),
                Path("/usr/lib/x86_64-linux-gnu/dri"),
                Path("/usr/local/lib/dri"),
            ]
        )
        if multiarch:
            dri_roots.append(root / "lib" / multiarch / "dri")

    lib_osmesa = _glob_existing([path / "libOSMesa.so*" for path in lib_roots if path.exists()])
    swrast = _glob_existing([path / "swrast_dri.so" for path in dri_roots if path.exists()])
    magick = _glob_existing([path / "libMagickWand*.so*" for path in lib_roots if path.exists()])
    return {
        "libOSMesa.so": lib_osmesa,
        "swrast_dri.so": swrast,
        "libMagickWand.so": magick,
    }


def _pick_default_libgl_drivers_path() -> str | None:
    for root in _candidate_paths():
        for candidate in (
            root / "lib" / "dri",
            root / "lib64" / "dri",
            root / "lib" / "x86_64-linux-gnu" / "dri",
            Path("/usr/lib/dri"),
            Path("/usr/lib64/dri"),
            Path("/usr/lib/x86_64-linux-gnu/dri"),
            Path("/usr/local/lib/dri"),
        ):
            if candidate.is_dir() and any(candidate.glob("swrast_dri.so")):
                return str(candidate)
    return None


def _pick_default_magick_home() -> str | None:
    multiarch = sysconfig.get_config_var("MULTIARCH")
    for root in _candidate_paths():
        candidates = [root / "lib", root]
        if multiarch:
            candidates.append(root / "lib" / multiarch)
        for candidate in candidates:
            if candidate.exists() and any(candidate.glob("libMagickWand*.so*")):
                return str(root)
    for candidate in (Path("/usr"), Path("/usr/local"), Path("/opt/conda")):
        if any(candidate.glob("lib*/libMagickWand*.so*")):
            return str(candidate)
    return None


def _configure_renderer_environment(render_backend: str) -> RendererEnvironment:
    backend = _normalize_backend(render_backend)
    default_backend = "osmesa" if backend == "auto" else backend

    existing_mujoco = os.environ.get("MUJOCO_GL")
    existing_pyopengl = os.environ.get("PYOPENGL_PLATFORM")

    if existing_mujoco:
        _setdefault_env("PYOPENGL_PLATFORM", existing_mujoco.lower())
    elif existing_pyopengl:
        _setdefault_env("MUJOCO_GL", existing_pyopengl.lower())
    else:
        _setdefault_env("MUJOCO_GL", default_backend)
        _setdefault_env("PYOPENGL_PLATFORM", default_backend)

    _setdefault_env("LIBGL_DRIVERS_PATH", _pick_default_libgl_drivers_path())
    _setdefault_env("MAGICK_HOME", _pick_default_magick_home())
    _setdefault_env("NO_PROXY", DEFAULT_LOCAL_PROXY)
    _setdefault_env("no_proxy", os.environ.get("NO_PROXY", DEFAULT_LOCAL_PROXY))
    if not os.environ.get("NO_PROXY") and os.environ.get("no_proxy"):
        os.environ["NO_PROXY"] = os.environ["no_proxy"]

    return RendererEnvironment(
        render_backend=backend,
        mujo_co_gl=os.environ.get("MUJOCO_GL", ""),
        pyopengl_platform=os.environ.get("PYOPENGL_PLATFORM", ""),
        libgl_drivers_path=os.environ.get("LIBGL_DRIVERS_PATH"),
        magick_home=os.environ.get("MAGICK_HOME"),
        no_proxy=os.environ.get("NO_PROXY"),
        no_proxy_lower=os.environ.get("no_proxy"),
    )


def _load_runtime_dependencies():
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager
    from pipeline.remote_policy import RemotePolicyClient

    return EvalConfig, PerturbationConfig, EnvironmentManager, RemotePolicyClient


def _adapter_image(image, *, flip: bool = True, size: int = 256):
    value = np.asarray(image)
    if flip:
        value = value[::-1, ::-1]
    y = np.linspace(0, value.shape[0] - 1, size).round().astype(int)
    x = np.linspace(0, value.shape[1] - 1, size).round().astype(int)
    return np.ascontiguousarray(value[y][:, x].transpose(2, 0, 1).astype(np.float32) / 255.0)


def _privileged(obs, initial, interest):
    result = {}
    eef = np.asarray(obs.get("robot0_eef_pos", np.zeros(3)))
    positions = {
        key[:-4]: np.asarray(value)
        for key, value in obs.items()
        if key.endswith("_pos") and not key.startswith("robot0") and "_to_" not in key
    }
    if positions:
        target_names = sorted(set(positions).intersection(interest))
        target_positions = [positions[name] for name in target_names]
        distance_positions = target_positions or list(positions.values())
        result["eef_object_distance"] = min(
            np.linalg.norm(value - eef) for value in distance_positions
        )

        if target_names:
            # Track the first declared object of interest deterministically. Track 1
            # tasks currently declare one manipulated object; retaining xyz allows
            # transport and post-grasp drop hypotheses to be checked offline.
            target_name = target_names[0]
            target_position = positions[target_name]
            target_initial = initial.get(target_name, target_position)
            target_displacement = float(np.linalg.norm(target_position - target_initial))
            result["target_object_position"] = target_position
            result["target_object_displacement"] = target_displacement
            result["object_moved"] = target_displacement > 0.005

        non_target_displacements = [
            float(np.sum(np.abs(value - initial.get(key, value))))
            for key, value in positions.items()
            if key not in interest
        ]
        non_target_max = max(non_target_displacements, default=0.0)
        result["non_target_max_displacement"] = non_target_max
        result["collision"] = non_target_max > 0.001
    return result


def _policy_events(path: Path, start: int) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[start:]
    return [json.loads(line) for line in lines if line.strip()]


def _format_sequence(value: str | None) -> str:
    return value if value else "<unset>"


def _next_command(
    *,
    render_backend: str,
    server_url: str,
    output: str,
    n_episodes: int,
    max_steps: int,
    max_tasks: int,
    seed: int,
    track: str,
    record_video: bool,
) -> str:
    lines = [
        "NO_PROXY=127.0.0.1,localhost \\",
        "no_proxy=127.0.0.1,localhost \\",
        "python -m diagnostics.run_rollouts \\",
        f"  --server-url {server_url} \\",
        f"  --track {track} \\",
        f"  --n-episodes {n_episodes} \\",
        f"  --max-tasks {max_tasks} \\",
        f"  --max-steps {max_steps} \\",
        f"  --seed {seed} \\",
        f"  --output {output} \\",
        f"  --render-backend {render_backend}",
    ]
    if record_video:
        lines[-1] += " --record-video"
    return "\n".join(lines)


def _build_renderer_failure_message(
    *,
    render_backend: str,
    environment: RendererEnvironment,
    libraries: dict[str, list[str]],
    error: BaseException,
    next_command: str,
) -> str:
    failure_lines = [
        "Renderer probe failed before LIBERO rollout.",
        f"Selected backend: {render_backend}",
        f"MUJOCO_GL={_format_sequence(environment.mujo_co_gl)}",
        f"PYOPENGL_PLATFORM={_format_sequence(environment.pyopengl_platform)}",
        f"LD_PRELOAD={_format_sequence(os.environ.get('LD_PRELOAD'))}",
        f"LD_LIBRARY_PATH={_format_sequence(os.environ.get('LD_LIBRARY_PATH'))}",
        f"LIBGL_DRIVERS_PATH={_format_sequence(environment.libgl_drivers_path)}",
        f"MAGICK_HOME={_format_sequence(environment.magick_home)}",
        f"NO_PROXY={_format_sequence(environment.no_proxy)}",
        f"no_proxy={_format_sequence(environment.no_proxy_lower)}",
        f"libOSMesa.so search: {libraries['libOSMesa.so'] or ['<none>']}",
        f"swrast_dri.so search: {libraries['swrast_dri.so'] or ['<none>']}",
        f"ImageMagick search: {libraries['libMagickWand.so'] or ['<none>']}",
        f"Failure reason: {type(error).__name__}: {error}",
    ]
    if render_backend == "egl" or "EGL" in str(error).upper():
        failure_lines.append(
            "EGL failure reason: the host EGL stack does not provide a usable device display or PLATFORM_DEVICE path."
        )
    failure_lines.extend(
        [
            "Next command:",
            next_command,
            "If OSMesa is unavailable, install or expose libOSMesa.so and swrast_dri.so in the chosen prefix.",
            "Do not fall back to synthetic diagnostics for this failure; synthetic runs are only for model-free reporting.",
        ]
    )
    return "\n".join(failure_lines)


def _probe_headless_renderer(render_backend: str) -> tuple[RendererEnvironment, dict[str, list[str]]]:
    environment = _configure_renderer_environment(render_backend)
    libraries = _search_libraries()
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <light pos="0 0 2"/>
            <camera name="probe" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.89"/>
            <geom type="sphere" size="0.1" rgba="0.2 0.6 0.9 1"/>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, height=64, width=64) as renderer:
        renderer.update_scene(data, camera="probe")
        pixels = renderer.render()
    if pixels.shape != (64, 64, 3) or not np.isfinite(pixels).all():
        raise RuntimeError(f"unexpected MuJoCo renderer output: {pixels.shape}")
    return environment, libraries


def _render_probe_main(render_backend: str) -> int:
    try:
        environment, libraries = _probe_headless_renderer(render_backend)
    except Exception as error:  # noqa: BLE001  # pragma: no cover - host diagnostics
        next_backend = "egl" if render_backend != "egl" else "osmesa"
        message = _build_renderer_failure_message(
            render_backend=render_backend,
            environment=_configure_renderer_environment(render_backend),
            libraries=_search_libraries(),
            error=error,
            next_command=_next_command(
                render_backend=next_backend,
                server_url="http://127.0.0.1:8010",
                output="diagnostic_runs/renderer_smoke",
                n_episodes=1,
                max_steps=10,
                max_tasks=1,
                seed=42,
                track=DEFAULT_TRACK,
                record_video=False,
            ),
        )
        print(message, file=sys.stderr)
        return 1

    print(
        "Renderer probe succeeded: "
        f"backend={environment.render_backend}, "
        f"MUJOCO_GL={environment.mujo_co_gl}, "
        f"PYOPENGL_PLATFORM={environment.pyopengl_platform}, "
        f"LIBGL_DRIVERS_PATH={_format_sequence(environment.libgl_drivers_path)}, "
        f"MAGICK_HOME={_format_sequence(environment.magick_home)}"
    )
    print(f"Renderer libraries: {libraries}")
    print(f"LD_LIBRARY_PATH={_format_sequence(os.environ.get('LD_LIBRARY_PATH'))}")
    return 0


def _run_renderer_probe(render_backend: str) -> None:
    command = [
        sys.executable,
        "-c",
        "from diagnostics.run_rollouts import _render_probe_main; import sys; raise SystemExit(_render_probe_main(sys.argv[1]))",
        render_backend,
    ]
    completed = subprocess.run(command, check=False, text=True, capture_output=True, env=os.environ.copy())
    if completed.stdout:
        LOGGER.info(completed.stdout.rstrip())
    if completed.returncode != 0:
        stderr = completed.stderr.rstrip() if completed.stderr else "renderer probe failed"
        raise RendererProbeError(stderr)


def run_rollouts(
    server_url,
    output,
    n_episodes=1,
    max_steps=300,
    max_tasks=1,
    seed=42,
    record_video=False,
    render_backend: str = "auto",
    no_render_probe: bool = False,
    track: str = DEFAULT_TRACK,
):
    environment = _configure_renderer_environment(render_backend)
    LOGGER.info(
        "Renderer settings: backend=%s MUJOCO_GL=%s PYOPENGL_PLATFORM=%s LIBGL_DRIVERS_PATH=%s MAGICK_HOME=%s NO_PROXY=%s no_proxy=%s",
        environment.render_backend,
        environment.mujo_co_gl,
        environment.pyopengl_platform,
        _format_sequence(environment.libgl_drivers_path),
        _format_sequence(environment.magick_home),
        _format_sequence(environment.no_proxy),
        _format_sequence(environment.no_proxy_lower),
    )

    if not no_render_probe:
        try:
            _run_renderer_probe(environment.render_backend)
        except RendererProbeError as error:
            message = _build_renderer_failure_message(
                render_backend=environment.render_backend,
                environment=environment,
                libraries=_search_libraries(),
                error=error,
                next_command=_next_command(
                    render_backend="egl" if environment.render_backend != "egl" else "osmesa",
                    server_url=server_url,
                    output=output,
                    n_episodes=n_episodes,
                    max_steps=max_steps,
                    max_tasks=max_tasks,
                    seed=seed,
                    track=track,
                    record_video=record_video,
                ),
            )
            raise RendererProbeError(message) from error

    EvalConfig, PerturbationConfig, EnvironmentManager, RemotePolicyClient = _load_runtime_dependencies()
    config = EvalConfig(n_eval_episodes=n_episodes, max_steps_per_episode=max_steps, max_tasks=max_tasks, seed=seed)
    manager = EnvironmentManager(config)
    client = RemotePolicyClient(server_url, timeout_sec=10)
    client.wait_for_server()
    recorder = RunRecorder(
        output,
        metadata={
            "server_url": server_url,
            "track": track,
            "mode": "diagnostic local example rollout",
            "policy_diagnostics": "set PARC_DIAGNOSTICS=1 on policy server to save chunks/internal timing",
        },
    )
    debug_file = Path(output) / "policy_debug" / "policy_events.jsonl"
    tasks = manager.get_task_infos("libero_t1")[:max_tasks]
    episode = 0
    for task in tasks:
        env = manager.create_env(task)
        states = manager.get_perturbed_init_states(task, PerturbationConfig(), n_episodes)
        interest = manager.get_obj_of_interest(task)
        try:
            for _index, state in enumerate(states):
                env.reset()
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                obs = None
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(env.robots[0].action_dim))
                initial = {key[:-4]: np.asarray(value).copy() for key, value in obs.items() if key.endswith("_pos") and not key.startswith("robot0")}
                trace = EpisodeTrace(task.name, task.language, seed + episode, episode)
                debug_start = len(debug_file.read_text().splitlines()) if debug_file.exists() else 0
                client.reset(task.language, seed + episode)
                success = False
                collided = False
                for step in range(max_steps):
                    front = _adapter_image(obs["agentview_image"])
                    wrist = _adapter_image(obs["robot0_eye_in_hand_image"])
                    started = time.perf_counter()
                    action = client.get_action(obs)
                    latency = time.perf_counter() - started
                    next_obs, _reward, done, _info = env.step(action)
                    privileged = _privileged(next_obs, initial, interest)
                    collided = collided or bool(privileged.get("collision", False))
                    trace.add_step(
                        action=action,
                        observation=obs,
                        latency_s=latency,
                        timestamp_s=step,
                        transformed_front=front,
                        transformed_wrist=wrist,
                        privileged=privileged,
                    )
                    obs = next_obs
                    if done:
                        success = not collided
                        break
                debug = _policy_events(debug_file, debug_start)
                for event in debug:
                    if event.get("replan") and event.get("chunk") is not None:
                        trace.add_chunk(np.asarray(event["chunk"], np.float32), step=int(event["step"]), chunk_id=int(event["chunk_id"]))
                ep_path = recorder.save_episode(trace, success=success, collided=collided, reason="done" if done else "max_steps")
                if debug:
                    numeric = ("step", "inference_s", "adapter_s", "queue_before", "queue_after")
                    data = {key: np.asarray([np.nan if row.get(key) is None else row.get(key) for row in debug], dtype=float) for key in numeric}
                    data["replan"] = np.asarray([bool(row.get("replan")) for row in debug], dtype=bool)
                    np.savez_compressed(ep_path / "policy_debug.npz", **data)
                if record_video:
                    render_overlay_video(trace.arrays(), trace.events, ep_path / "combined.mp4")
                episode += 1
        finally:
            env.close()
    recorder.close()
    return Path(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-url", default="http://127.0.0.1:8000")
    parser.add_argument("--track", default=DEFAULT_TRACK, choices=[DEFAULT_TRACK])
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-tasks", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--render-backend", choices=["auto", "osmesa", "egl"], default="auto")
    parser.add_argument("--no-render-probe", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(
        run_rollouts(
            arguments.server_url,
            arguments.output,
            arguments.n_episodes,
            arguments.max_steps,
            arguments.max_tasks,
            arguments.seed,
            arguments.record_video,
            arguments.render_backend,
            arguments.no_render_probe,
            arguments.track,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
