"""Run three structurally different continuum robots in one packed GVS batch."""

import argparse
import importlib.metadata
import json

import numpy as np

from envs.continuum_manipulation.backend import ContinuumSoftRobotBatch
from envs.continuum_manipulation.morphology import demo_designs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.001)
    args = parser.parse_args()
    batch = ContinuumSoftRobotBatch(demo_designs(), device=args.device, dt=args.dt)
    initial = batch.snapshot()
    batch.set_tensions([[0.4, 0.1], [0.3, 0.1, 0.2], [0.2, 0.1, 0.3, 0.1]])
    batch.step(args.steps)
    final = batch.snapshot()
    print(
        json.dumps(
            {
                "device": str(batch.model.device),
                "worlds": batch.model.world_count,
                "coordinate_counts": np.diff(batch.coordinate_offsets).tolist(),
                "actuator_counts": np.diff(batch.actuator_offsets).tolist(),
                "simulated_seconds": final["time"].tolist(),
                "initial_tip_positions": initial["tip_pose"][:, :3].tolist(),
                "final_tip_positions": final["tip_pose"][:, :3].tolist(),
                "max_abs_coordinates": [float(np.abs(q).max()) for q in final["q"]],
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "newton",
                        "newton-cosserat",
                        "soromox",
                        "warp-lang",
                        "jax",
                        "mujoco",
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
