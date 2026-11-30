"""Optional example: evaluate a reservoir-policy checkpoint on declared seeds.

This CLI belongs to the policy-search example. For your own controller, use the
public environment interface or envs.continuum_manipulation.evaluation.evaluate.
Without --checkpoint it runs the example policy's untrained initialization.
"""

import argparse
from dataclasses import replace

from PIL import Image
from policy import ReservoirPolicy

import codesign_gym
from envs.continuum_manipulation.config import (
    Config,
    ObservationConfig,
    RobotSetupConfig,
)
from envs.continuum_manipulation.embodiment import sample_valid_embodiment
from envs.continuum_manipulation.evaluation import evaluate, load_config, write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--output", default="continuum-evaluation.json")
    p.add_argument("--sensors", action="store_true")
    p.add_argument("--franka-assets")
    p.add_argument("--random-designs", action="store_true")
    p.add_argument("--duration", type=float)
    p.add_argument("--image")
    args = p.parse_args()
    c = load_config(args.config) if args.config else Config()
    if args.sensors:
        c = replace(c, observation=ObservationConfig(mode="pose_sensors"))
    if args.franka_assets:
        c = replace(c, robot=RobotSetupConfig(True, args.franka_assets))
    if args.duration:
        c = replace(c, task=replace(c.task, horizon=args.duration))
    env, _ = codesign_gym.make_vec(
        "ContinuumManipulation-LiftFixedState",
        args.lanes,
        config=c,
        device=args.device,
        render_mode="rgb_array",
    )
    policy = ReservoirPolicy(
        env.single_observation_space,
        env.single_action_space.shape[0],
        c.morphology.tendon_capacity,
        count=args.lanes,
        recurrent=args.sensors,
    )
    if args.checkpoint:
        policy.load(args.checkpoint)
    designs = (
        [sample_valid_embodiment(c, args.seed + i) for i in range(args.lanes)]
        if args.random_designs
        else None
    )
    report, replay = evaluate(
        env,
        policy,
        designs=designs,
        seeds=list(range(args.seed, args.seed + args.lanes)),
        trajectory=True,
    )
    write_report(args.output, report, replay)
    if args.image:
        Image.fromarray(env.render()).save(args.image)
    print(f"Success: {report['success_rate']:.1%}; results: {args.output}")
    env.close()


if __name__ == "__main__":
    main()
