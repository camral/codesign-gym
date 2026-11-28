"""Held-out episode evaluation and portable configuration/design records."""

import json
import time
from pathlib import Path

import numpy as np

from . import config as settings


def load_config(path):
    data = json.loads(Path(path).read_text())
    components = {
        "morphology": settings.MorphologyConfig,
        "robot": settings.RobotSetupConfig,
        "observation": settings.ObservationConfig,
        "task": settings.TaskConfig,
        "scene": settings.SceneConfig,
        "physics": settings.PhysicsConfig,
        "objective": settings.ObjectiveConfig,
    }
    values = {}
    for name, kind in components.items():
        if name in data:
            values[name] = kind(**data[name])
    if "version" in data:
        values["version"] = data["version"]
    return settings.Config(**values)


def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def evaluate(
    env,
    policy,
    *,
    designs=None,
    seeds=None,
    trajectory=False,
    diagnostics=False,
    require_valid_initialization=False,
):
    if diagnostics and not trajectory:
        raise ValueError("diagnostics require trajectory recording")
    started = time.perf_counter()
    before = env.physics_steps
    before_initialization = env.initialization_steps
    obs, rejected, info = env.reset(seed=seeds, embodiment=designs)
    if rejected.any():
        raise ValueError(f"evaluation contains rejected designs: {info['rejection_reason']}")
    initialization = {
        key: info[key].copy()
        for key in ("initialization_failed", "initialization_contact", "numerical_error")
        if key in info
    }
    if require_valid_initialization and np.any(initialization.get("initialization_failed", False)):
        raise ValueError(f"probe initialization failed: {initialization}")
    policy.reset()
    finished = np.zeros(env.num_envs, bool)
    results = [None] * env.num_envs
    replay = []
    returns = np.zeros(env.num_envs)
    while not finished.all():
        actions = policy(obs)
        obs, reward, terminated, truncated, info = env.step(actions)
        if trajectory:
            replay.append(
                {
                    "object_pose": obs["object_pose"].copy(),
                    "actions": actions.copy(),
                    "reward": reward.copy(),
                    "terminated": terminated.copy(),
                    "truncated": truncated.copy(),
                    "first_episode": ~finished.copy(),
                    "elapsed_time": info["elapsed_time"].copy(),
                    "hold": obs["task"][:, 1].copy(),
                    "maximum_lift": info["maximum_lift"].copy(),
                    "solver_status": info["solver_status"].copy(),
                    "peak_contact_count": info["peak_contact_count"].copy(),
                }
            )
            if diagnostics:
                # Explicit privileged replay only; never added to actor inputs.
                replay[-1].update(
                    body_q=env.backend.state.body_q.numpy().copy(),
                    centerlines=np.stack(env.backend.render_geometry()),
                    object_com=env.backend.measurements()[1].copy(),
                    object_contact_forces=env.backend.object_contact_forces.copy(),
                    object_contact_loads=env.backend.object_contact_loads.copy(),
                    arm_q=obs["arm_q"].copy(),
                )
        returns[~finished] += reward[~finished]
        done = terminated | truncated
        for i in np.flatnonzero(done & ~finished):
            results[i] = {key: value[i] for key, value in info.items()} | {
                "episode_return": returns[i]
            }
        finished |= done
        policy.reset(done)
    successes = sum(bool(row["success"]) for row in results)
    n = len(results)
    # Wilson interval for independent episode outcomes; optimization seeds must also be repeated externally.
    z = 1.96
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    report = {
        "initialization": initialization,
        "manifest": env.manifest(),
        "seeds": seeds,
        "designs": env.designs,
        "episodes": results,
        "success_rate": p,
        "privileged_replay_diagnostics": diagnostics,
        "success_interval_95": [max(0, center - half), min(1, center + half)],
        "wall_seconds": time.perf_counter() - started,
        "physics_batch_steps": env.physics_steps - before,
        "initialization_batch_steps": env.initialization_steps - before_initialization,
        "model_builds": env.model_builds,
        "model_build_seconds": env.build_seconds,
    }
    return report, replay


def write_report(path, report, replay=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, default=serialize, indent=2, allow_nan=False) + "\n")
    if replay:
        np.savez_compressed(
            path.with_suffix(".npz"),
            **{k: np.stack([frame[k] for frame in replay]) for k in replay[0]},
        )
