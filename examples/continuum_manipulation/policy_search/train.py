"""Optional example: fixed-embodiment cross-entropy policy search.

This illustrates one external training procedure. It does not optimize morphology
or train the hand-tuned controllers used in the grasp regression videos.
"""

import argparse

import numpy as np
from policy import ReservoirPolicy

import codesign_gym
from envs.continuum_manipulation.config import Config
from envs.continuum_manipulation.evaluation import evaluate, load_config, write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--device", default="cpu")
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--output", default="continuum-policy.npz")
    a = p.parse_args()
    if a.population < 4 or a.iterations < 1:
        p.error("population >=4 and iterations >=1 are required")
    c = load_config(a.config) if a.config else Config()
    env, _ = codesign_gym.make_vec(
        "ContinuumManipulation-LiftFixedState", a.population, config=c, device=a.device
    )
    policy = ReservoirPolicy(
        env.single_observation_space,
        env.single_action_space.shape[0],
        c.morphology.tendon_capacity,
        count=a.population,
        recurrent=a.recurrent,
        seed=a.seed,
    )
    rng = np.random.default_rng(a.seed)
    mean = policy.readout[0].copy()
    std = np.full_like(mean, 0.2)
    best = -np.inf
    total_steps = 0
    for iteration in range(a.iterations):
        policy.readout[:] = mean + rng.normal(size=policy.readout.shape) * std
        # Common scene seed controls variance within each generation; evaluation uses disjoint seeds.
        report, _ = evaluate(env, policy, seeds=[a.seed + iteration] * a.population)
        scores = np.array([r["episode_return"] for r in report["episodes"]])
        elite = np.argsort(scores)[-max(2, a.population // 4) :]
        mean = policy.readout[elite].mean(0)
        std = np.maximum(policy.readout[elite].std(0), 0.02)
        total_steps += report["physics_batch_steps"] * a.population
        winner = int(np.argmax(scores))
        if scores[winner] > best:
            best = scores[winner]
            policy.save(a.output, winner)
        report["training"] = {
            "iteration": iteration,
            "seed": a.seed,
            "recurrent": a.recurrent,
            "total_lane_physics_steps": total_steps,
        }
        write_report(a.output + f".iteration-{iteration}.json", report)
        print(
            f"Iteration {iteration}: success={report['success_rate']:.1%}, best score={best:.4f}",
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    main()
