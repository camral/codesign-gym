"""Replay identical controls/designs while changing only declared numerical settings."""

import argparse
import time
from dataclasses import replace

import numpy as np

from envs.continuum_manipulation.config import Config
from envs.continuum_manipulation.embodiment import sample_valid_embodiment
from envs.continuum_manipulation.evaluation import load_config, write_report
from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--device", default="cpu")
    p.add_argument("--points", type=int, nargs="+", default=[7, 13, 19])
    p.add_argument("--duration", type=float, default=0.2)
    p.add_argument("--output", default="continuum-refinement.json")
    p.add_argument("--dt", type=float, nargs="+")
    p.add_argument("--spacing", type=float, nargs="+")
    a = p.parse_args()
    base = load_config(a.config) if a.config else Config()
    designs = [sample_valid_embodiment(base, i) for i in range(3)]
    cases = [replace(base.physics, gauss_points=n) for n in a.points]
    cases += [replace(base.physics, dt=n) for n in (a.dt or [])]
    cases += [replace(base.physics, collision_spacing=n) for n in (a.spacing or [])]
    records = []
    for physics in cases:
        c = replace(base, physics=physics, task=replace(base.task, horizon=a.duration))
        env = ContinuumManipulationVectorEnv(c, num_envs=3, device=a.device)
        started = time.perf_counter()
        env.reset(seed=[100, 101, 102], embodiment=designs)
        actions = env.backend.commands.copy()
        # Fixed reproducible asymmetry excites bending, extension, and hinge motion.
        actions[:, : c.morphology.tendon_capacity] = np.linspace(
            0.1, 1, c.morphology.tendon_capacity
        )
        done = np.zeros(3, bool)
        while not done.all():
            _, _, terminated, truncated, info = env.step(actions)
            done |= terminated | truncated
        records.append(
            {
                "manifest": env.manifest(),
                "wall_seconds": time.perf_counter() - started,
                "centerlines": env.backend.render_geometry(),
                "object_pose": env.backend.measurements()[0],
                "metrics": info,
            }
        )
        env.close()
    reference = records[a.points.index(max(a.points))]
    for record in records:
        record["centerline_error_m"] = np.max(
            np.linalg.norm(np.asarray(record["centerlines"]) - reference["centerlines"], axis=-1),
            axis=1,
        )
        record["work_difference_J"] = (
            record["metrics"]["positive_work"] - reference["metrics"]["positive_work"]
        )
    write_report(
        a.output,
        {
            "designs": designs,
            "cases": records,
            "reference_gauss_points": max(a.points),
            "interpretation": "A reproducible refinement fixture; benchmark tolerances and a grasp baseline remain to validate.",
        },
    )
    print(a.output)


if __name__ == "__main__":
    main()
