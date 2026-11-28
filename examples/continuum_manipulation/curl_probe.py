"""Unassisted curling/contact probe; not a successful grasp controller."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from envs.continuum_manipulation.config import Config
from envs.continuum_manipulation.embodiment import base_embodiment
from envs.continuum_manipulation.evaluation import evaluate, write_report
from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv


class Curl:
    def __init__(self, lift_attempt=False):
        self.lift_attempt = lift_attempt

    def reset(self, mask=None):
        if mask is None:
            self.time = np.zeros(3)
        else:
            self.time[mask] = 0

    def __call__(self, observation):
        actions = np.zeros((3, 19))
        t = self.time
        actions[:, 3] = np.minimum(t / 0.6, 1) * np.array([12, 10, 14])
        actions[:, 7] = np.clip((t - 0.6) / 0.6, 0, 1) * np.array([9, 12, 8])
        actions[:, 11] = np.clip((t - 1) / 0.6, 0, 1) * np.array([12, 8, 14])
        if self.lift_attempt:
            actions[:, 3] *= 1 - 0.7 * np.clip((t - 2.5) / 1.0, 0, 1)
            actions[:, 7] = np.clip((t - 0.6) / 0.6, 0, 1) * np.array([18, 24, 30])
            actions[:, 11] = np.clip((t - 1) / 0.6, 0, 1) * np.array([24, 30, 18])
        self.time += 0.02
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="continuum-curl-probe.json")
    parser.add_argument(
        "--lift-attempt",
        action="store_true",
        help="Try stronger closing forces followed by proximal relaxation; still unvalidated.",
    )
    args = parser.parse_args()
    config = Config()
    config = replace(config, task=replace(config.task, horizon=6.0 if args.lift_attempt else 4.0))
    env = ContinuumManipulationVectorEnv(config, num_envs=3, device=args.device)
    designs = []
    for scale in (1.0, 0.8, 1.2):
        design = base_embodiment(config)
        design["segment_length"][1::2] = [0.2, 0.15, 0.15]
        design["soft_young_modulus"][1::2] *= scale
        designs.append(design)
    report, replay = evaluate(
        env, Curl(args.lift_attempt), designs=designs, seeds=[6000, 6001, 6002], trajectory=True
    )
    write_report(args.output, report, replay)
    Image.fromarray(env.render()).save(Path(args.output).with_suffix(".png"))
    print(
        [
            (row["success"], row["numerical_error"], row["maximum_hold"])
            for row in report["episodes"]
        ]
    )
    env.close()


if __name__ == "__main__":
    main()
