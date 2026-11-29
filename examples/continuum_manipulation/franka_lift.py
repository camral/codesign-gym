"""Lift a bunny with a tendon-driven continuum robot mounted on a Franka arm.

This controller uses permitted configuration observations. Its proximal soft
modules lower the grasping section while keeping the rigid wrist above the
table. Success is measured by the environment's unchanged lift/hold predicate.
"""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from envs.continuum_manipulation.config import Config, MorphologyConfig, RobotSetupConfig
from envs.continuum_manipulation.embodiment import base_embodiment
from envs.continuum_manipulation.evaluation import evaluate, write_report
from envs.continuum_manipulation.rendering import render_replay
from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

# Newton IK solutions for the pinned Franka USD. The flange points along +y:
# initial position (0.48, -0.13, 0.16), lifted position (0.48, -0.13, 0.37).
HOME = np.array(
    [
        0.2073907554,
        0.8242798448,
        -0.7732657194,
        -2.0083885193,
        1.4333988428,
        0.9366129637,
        -2.8173751831,
    ]
)
LIFT = np.array(
    [
        0.4022752047,
        0.3302581608,
        -0.9997043014,
        -2.0981576443,
        1.3528832197,
        0.9765651226,
        -2.4300632477,
    ]
)
SCALES = np.array([1.0, 0.9, 0.8])
# The hollow-payload designs vary grasping radius, length, and stiffness.
HOLLOW_SCALES = np.array([1.0, 1.0, 0.9])
HOLLOW_RADII = np.array([0.008, 0.010, 0.011])
HOLLOW_LENGTHS = np.array([0.10, 0.12, 0.12])
# Start above the 19 cm bunny, approach at 0.16 m, then lift to 0.55 m.
HOLLOW_APPROACH = HOME.tolist()
HOLLOW_HOME = [
    0.29379654,
    0.55860704,
    -0.88466656,
    -2.0885255,
    1.3771958,
    0.9468172,
    -2.6396575,
]
HOLLOW_LIFT = [
    0.5322937369,
    -0.03381550685,
    -1.0516757965,
    -1.9630497694,
    1.3381309509,
    1.1015404463,
    -1.9943231344,
]


def smooth(value):
    x = np.clip(value, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def designs(config, *, payload="hollow-tpu"):
    result = []
    hollow = payload == "hollow-tpu"
    scales = HOLLOW_SCALES if hollow else SCALES
    radii = HOLLOW_RADII if hollow else np.full(3, 0.008)
    lengths = HOLLOW_LENGTHS if hollow else np.full(3, 0.10)
    for scale, radius, length in zip(scales, radii, lengths):
        d = base_embodiment(config)
        d["segment_radius_start"][1::2] = radius
        d["segment_radius_end"][1::2] = radius
        d["segment_length"][1::2] = length
        d["soft_young_modulus"][1::2] = 2e6 * scale
        d["segment_length"][[1, 3]] = 0.08
        d["segment_radius_start"][[1, 3]] = 0.012
        d["segment_radius_end"][[1, 3]] = 0.012
        d["soft_young_modulus"][[1, 3]] = 5e6 * scale
        for key in ("tendon_route_start", "tendon_route_end"):
            d[key][:8] *= 1.4
        result.append(d)
    return result


class FrankaLift:
    def __init__(
        self,
        env,
        wrap_force=22.0,
        hold_force=30.0,
        *,
        home=HOME,
        approach=None,
        lift=LIFT,
        lift_duration=2.0,
    ):
        self.env, self.wrap_force, self.hold_force = env, wrap_force, hold_force
        self.home, self.lift = np.asarray(home), np.asarray(lift)
        self.approach = self.home if approach is None else np.asarray(approach)
        self.lift_duration = lift_duration

    def reset(self, mask=None):
        if mask is None:
            self.time = np.zeros(self.env.num_envs)
            self.integral = np.zeros((self.env.num_envs, 7))
            self.proximal_scales = np.array(
                [np.asarray(d["soft_young_modulus"])[[1, 3]] / 5e6 for d in self.env.designs]
            )
            # For these circular, untapered sections and 6 mm tendon offsets,
            # equal free curvature requires tension proportional to E*r^4.
            self.distal_gain = np.array(
                [
                    np.asarray(d["soft_young_modulus"])[[5, 7, 9]]
                    / 2e6
                    * (np.asarray(d["segment_radius_start"])[[5, 7, 9]] / 0.008) ** 4
                    for d in self.env.designs
                ]
            )
            self.wrap = np.broadcast_to(self.wrap_force, (self.env.num_envs,))[:, None]
            self.hold = np.broadcast_to(self.hold_force, (self.env.num_envs,))[:, None]
            # Imported joint bounds are fixed calibration metadata.
            b = self.env.backend
            self.lower = b.model.joint_limit_lower.numpy()[b.arm_v[0]]
            self.upper = b.model.joint_limit_upper.numpy()[b.arm_v[0]]
        else:
            self.time[mask] = 0
            self.integral[mask] = 0

    def __call__(self, obs):
        t = self.time
        dt = self.env.config.physics.control_dt
        target = (
            self.home
            + smooth((t[:, None] - 0.5) / 1.5) * (self.approach - self.home)
            + smooth((t[:, None] - 5.0) / self.lift_duration) * (self.lift - self.approach)
        )
        self.integral = np.clip(self.integral + dt * 2 * (target - obs["arm_q"]), -0.2, 0.2)
        action = np.zeros((self.env.num_envs, self.env.single_action_space.shape[0]))
        action[:, -7:] = np.clip(
            2 * (target + self.integral - self.lower) / (self.upper - self.lower) - 1, -1, 1
        )
        action[:, [8, 12, 16]] = (
            smooth((t[:, None] - 1.5) / 2) * self.wrap
            + smooth((t[:, None] - 3.5) / 0.75) * (self.hold - self.wrap)
        ) * self.distal_gain
        action[:, [11, 15, 19]] = (
            smooth(t[:, None] / 0.3) * np.array([3.0, 1.0, 0.0]) * self.distal_gain
        )
        for segment, angle in ((0, -1.2), (1, 1.2)):
            desired = angle * smooth(t / 1.5)
            bend = obs["q_soft"][:, 2 * segment + 1, 3]
            rate = obs["qd_soft"][:, 2 * segment + 1, 3]
            # EI * curvature / route radius plus strain feedback; commands
            # remain ideal forces. No strain or object pose is prescribed.
            effort = (
                5e6 * np.pi * 0.012**4 / 4 / 0.08 / 0.0084 * desired
                + 60 * (desired - bend)
                - 2 * rate
            ) * self.proximal_scales[:, segment]
            action[:, 4 * segment + 3] = np.maximum(effort, 0)
            action[:, 4 * segment + 1] = np.maximum(-effort, 0)
            bend = obs["q_soft"][:, 2 * segment + 1, 6]
            rate = obs["qd_soft"][:, 2 * segment + 1, 6]
            effort = (-60 * bend - 2 * rate) * self.proximal_scales[:, segment]
            action[:, 4 * segment] = np.maximum(effort, 0)
            action[:, 4 * segment + 2] = np.maximum(-effort, 0)
        if round(t[0] / dt) % 25 == 0:
            print(
                f"controller_t={t[0]:.2f}s elapsed={self.env.tasks.time.tolist()} "
                f"hold={obs['task'][:, 1].tolist()} failed={self.env.tasks.failed.tolist()}",
                flush=True,
            )
        self.time += dt
        return action


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--franka-assets", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument(
        "--gauss-points", type=int, default=17, help="Quadrature points per segment (at least 5)"
    )
    parser.add_argument("--spacing", type=float, default=0.015)
    parser.add_argument("--wrap-force", type=float, default=22.0)
    parser.add_argument(
        "--hold-force",
        type=float,
        default=None,
        help="Override reference hold tension before stiffness/radius scaling",
    )
    parser.add_argument("--seed", type=int, default=6000)
    parser.add_argument("--payload", choices=("hollow-tpu", "lightweight"), default="hollow-tpu")
    parser.add_argument("--home-joints", type=float, nargs=7)
    parser.add_argument("--lift-joints", type=float, nargs=7)
    parser.add_argument("--approach-joints", type=float, nargs=7)
    parser.add_argument("--lift-duration", type=float)
    parser.add_argument("--object-height", type=float)
    parser.add_argument("--shell-thickness", type=float, default=None)
    parser.add_argument("--material-density", type=float, default=1220.0)
    parser.add_argument("--shell-spacing", type=float, default=0.000125)
    parser.add_argument("--output", default="continuum-franka-lift.json")
    parser.add_argument(
        "--image", action="store_true", help="Render terminal states with Newton RTX"
    )
    args = parser.parse_args(argv)
    hollow = args.payload == "hollow-tpu"
    if args.home_joints is None:
        args.home_joints = HOLLOW_HOME if hollow else HOME.tolist()
    if args.lift_joints is None:
        args.lift_joints = HOLLOW_LIFT if hollow else LIFT.tolist()
    if args.approach_joints is None:
        args.approach_joints = HOLLOW_APPROACH if hollow else args.home_joints
    if args.lift_duration is None:
        args.lift_duration = 3.0 if hollow else 2.0
    if args.lift_duration <= 0:
        parser.error("--lift-duration must be positive")
    if args.hold_force is None:
        args.hold_force = [26.0, 30.0, 30.0] if hollow else 30.0
    if args.object_height is None:
        args.object_height = 0.19 if hollow else 0.12
    if args.shell_thickness is None and hollow:
        args.shell_thickness = 0.002
    return args


def main():
    args = parse_args()
    c = Config(
        morphology=MorphologyConfig(soft_modules=5, tendon_capacity=20),
        robot=RobotSetupConfig(True, args.franka_assets, tuple(args.home_joints)),
    )
    c = replace(
        c,
        scene=replace(
            c.scene,
            object_pose=(0.54, 0.0, 0.0),
            object_height=args.object_height,
            object_mass=None if args.shell_thickness is not None else c.scene.object_mass,
            object_shell_thickness=args.shell_thickness,
            object_density=args.material_density,
            object_shell_spacing=args.shell_spacing,
        ),
        physics=replace(
            c.physics, dt=args.dt, gauss_points=args.gauss_points, collision_spacing=args.spacing
        ),
    )
    env = ContinuumManipulationVectorEnv(c, num_envs=3, device=args.device)
    report, replay = evaluate(
        env,
        FrankaLift(
            env,
            args.wrap_force,
            args.hold_force,
            home=args.home_joints,
            approach=args.approach_joints,
            lift=args.lift_joints,
            lift_duration=args.lift_duration,
        ),
        designs=designs(c, payload=args.payload),
        seeds=list(range(args.seed, args.seed + 3)),
        trajectory=True,
        diagnostics=True,
        require_valid_initialization=True,
    )
    report["controller"] = {
        "name": "franka_s_bend_wrap",
        "payload": args.payload,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wrap_force": args.wrap_force,
        "hold_force": args.hold_force,
        "home": args.home_joints,
        "approach": args.approach_joints,
        "lift": args.lift_joints,
        "lift_duration": args.lift_duration,
        "stiffness_scales": HOLLOW_SCALES if args.payload == "hollow-tpu" else SCALES,
    }
    bodies = env.backend.object_bodies
    report["object_dynamics"] = {
        "mass_kg": env.backend.model.body_mass.numpy()[bodies],
        "com_m": env.backend.model.body_com.numpy()[bodies],
        "inertia_about_com_kg_m2": env.backend.model.body_inertia.numpy()[bodies],
    }
    write_report(args.output, report, replay)
    if args.image:
        Image.fromarray(render_replay(env.backend, replay)).save(
            Path(args.output).with_suffix(".png")
        )
    print(
        [(r["success"], r["maximum_lift"], r["maximum_hold"]) for r in report["episodes"]],
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
