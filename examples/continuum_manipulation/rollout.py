"""Reset heterogeneous designs and step the environment with example tendon commands."""

import argparse

import numpy as np

import codesign_gym
from envs.continuum_manipulation.config import Config
from envs.continuum_manipulation.embodiment import base_embodiment
from envs.continuum_manipulation.evaluation import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", help="Benchmark configuration JSON")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    config = load_config(args.config) if args.config else Config()
    designs = [
        base_embodiment(config, num_segments=n)
        for n in range(1, min(3, config.morphology.max_segments) + 1)
    ]
    env, _ = codesign_gym.make_vec(
        "ContinuumManipulation-LiftFixedState", len(designs), config=config, device=args.device
    )
    try:
        obs, rejected, info = env.reset(seed=42, embodiment=designs)
        if rejected.any():
            raise ValueError(info["rejection_reason"])
        for _ in range(args.steps):
            # Supply your co-design algorithm's policy(obs) here.
            actions = np.zeros(env.action_space.shape)
            actions[:, : config.morphology.tendon_capacity] = 0.1
            actions *= obs["action_mask"]
            obs, reward, terminated, truncated, info = env.step(actions)
            if info["numerical_error"].any():
                raise RuntimeError(info["numerical_failure_reason"])
        print(f"Stepped {len(designs)} heterogeneous designs for {args.steps} control steps.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
