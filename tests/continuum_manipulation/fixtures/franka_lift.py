"""Hand-tuned regression fixture: reproduce the recorded physical lift checks.

The calibrated policy targets the fixture geometries and initial scenes. It uses
permitted configuration observations and the environment's lift/hold predicate.
Policy development for co-design runs belongs to the external algorithm.
"""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from envs.continuum_manipulation.config import (
    Config,
    MorphologyConfig,
    PhysicsConfig,
    RobotSetupConfig,
)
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


# CPU Newton IK calibration for the pinned Franka USD: 21 equally spaced
# flange heights from 0.16 to 0.55 m at x=0.48, y=-0.13, fixed orientation.
# Interpolate these joint targets; the arm still moves under its bounded PD drive.
VERTICAL_LIFT = np.array(
    [
        [
            0.20739075541496277,
            0.8242798447608948,
            -0.7732657194137573,
            -2.0083885192871094,
            1.4333988428115845,
            0.9366129636764526,
            -2.8173751831054688,
        ],
        [
            0.22037798166275024,
            0.7760487198829651,
            -0.7910507321357727,
            -2.0279223918914795,
            1.420806646347046,
            0.9375004768371582,
            -2.7905704975128174,
        ],
        [
            0.23358258605003357,
            0.7277858853340149,
            -0.8088991045951843,
            -2.045180082321167,
            1.408955693244934,
            0.9392859935760498,
            -2.7615585327148438,
        ],
        [
            0.24705955386161804,
            0.6795170903205872,
            -0.8267373442649841,
            -2.060176372528076,
            1.3978906869888306,
            0.9419939517974854,
            -2.730400562286377,
        ],
        [
            0.2608463168144226,
            0.6312936544418335,
            -0.8444787263870239,
            -2.072904109954834,
            1.38765287399292,
            0.9456299543380737,
            -2.6971595287323,
        ],
        [
            0.2749842703342438,
            0.5831736326217651,
            -0.8620361089706421,
            -2.0833654403686523,
            1.3782689571380615,
            0.9502094388008118,
            -2.6619269847869873,
        ],
        [
            0.2895061671733856,
            0.5352284908294678,
            -0.879317045211792,
            -2.091557025909424,
            1.3697530031204224,
            0.9557424783706665,
            -2.624807834625244,
        ],
        [
            0.30443450808525085,
            0.4875452220439911,
            -0.896220326423645,
            -2.097475528717041,
            1.3621095418930054,
            0.9622336626052856,
            -2.585926055908203,
        ],
        [
            0.3197796642780304,
            0.44022437930107117,
            -0.9126408100128174,
            -2.1011133193969727,
            1.3553293943405151,
            0.9696772694587708,
            -2.545417547225952,
        ],
        [
            0.33553892374038696,
            0.3933854103088379,
            -0.9284676909446716,
            -2.102463722229004,
            1.349396824836731,
            0.9780564904212952,
            -2.503434181213379,
        ],
        [
            0.3516952097415924,
            0.34716537594795227,
            -0.9435901045799255,
            -2.101517677307129,
            1.3442881107330322,
            0.9873355627059937,
            -2.460139513015747,
        ],
        [
            0.36821892857551575,
            0.30172404646873474,
            -0.957902729511261,
            -2.098266839981079,
            1.3399778604507446,
            0.9974560141563416,
            -2.4157092571258545,
        ],
        [
            0.3850705921649933,
            0.2572464942932129,
            -0.9713136553764343,
            -2.0927016735076904,
            1.336443543434143,
            1.0083292722702026,
            -2.3703246116638184,
        ],
        [
            0.4022116959095001,
            0.2139400690793991,
            -0.9837588667869568,
            -2.084815740585327,
            1.3336706161499023,
            1.019842267036438,
            -2.3241705894470215,
        ],
        [
            0.4195966124534607,
            0.1720668375492096,
            -0.9952121376991272,
            -2.0745842456817627,
            1.3316681385040283,
            1.0318148136138916,
            -2.277440071105957,
        ],
        [
            0.4372185468673706,
            0.1318901926279068,
            -1.0057154893875122,
            -2.061997890472412,
            1.3304556608200073,
            1.0440601110458374,
            -2.2303178310394287,
        ],
        [
            0.4551062285900116,
            0.09370120614767075,
            -1.015390396118164,
            -2.0470378398895264,
            1.3300771713256836,
            1.056353211402893,
            -2.1829798221588135,
        ],
        [
            0.47335073351860046,
            0.05778809264302254,
            -1.0244555473327637,
            -2.0296854972839355,
            1.330590009689331,
            1.0684603452682495,
            -2.1355879306793213,
        ],
        [
            0.4921181797981262,
            0.024420669302344322,
            -1.0332313776016235,
            -2.0099196434020996,
            1.332062005996704,
            1.0801544189453125,
            -2.088280439376831,
        ],
        [
            0.5116569995880127,
            -0.006173280533403158,
            -1.0421366691589355,
            -1.9877173900604248,
            1.3345566987991333,
            1.0912370681762695,
            -2.041166305541992,
        ],
        [
            0.5322937369346619,
            -0.03381550684571266,
            -1.051675796508789,
            -1.9630497694015503,
            1.3381309509277344,
            1.101540446281433,
            -1.9943231344223022,
        ],
    ]
)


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
        d = base_embodiment(config, num_segments=5)
        d["segment_radius_start"][:5] = radius
        d["segment_radius_end"][:5] = radius
        d["segment_length"][:5] = length
        d["soft_young_modulus"][:5] = 2e6 * scale
        d["segment_length"][[0, 1]] = 0.08
        d["segment_radius_start"][[0, 1]] = 0.012
        d["segment_radius_end"][[0, 1]] = 0.012
        d["soft_young_modulus"][[0, 1]] = 5e6 * scale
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
        lift_waypoints=None,
    ):
        self.env, self.wrap_force, self.hold_force = env, wrap_force, hold_force
        self.home, self.lift = np.asarray(home), np.asarray(lift)
        self.approach = self.home if approach is None else np.asarray(approach)
        self.lift_duration = lift_duration
        self.lift_waypoints = lift_waypoints

    def reset(self, mask=None):
        if mask is None:
            self.time = np.zeros(self.env.num_envs)
            self.integral = np.zeros((self.env.num_envs, 7))
            self.proximal_scales = np.array(
                [np.asarray(d["soft_young_modulus"])[[0, 1]] / 5e6 for d in self.env.designs]
            )
            # For these circular, untapered sections and 6 mm tendon offsets,
            # equal free curvature requires tension proportional to E*r^4.
            self.distal_gain = np.array(
                [
                    np.asarray(d["soft_young_modulus"])[[2, 3, 4]]
                    / 2e6
                    * (np.asarray(d["segment_radius_start"])[[2, 3, 4]] / 0.008) ** 4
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

    def arm_target(self, t):
        target = (
            self.home
            + smooth((t[:, None] - 0.5) / 1.5) * (self.approach - self.home)
            + smooth((t[:, None] - 5.0) / self.lift_duration) * (self.lift - self.approach)
        )
        if self.lift_waypoints is not None:
            lifting = t >= 5.0
            fraction = smooth((t[lifting] - 5.0) / self.lift_duration)
            target[lifting] = np.stack(
                [
                    np.interp(
                        fraction,
                        np.linspace(0, 1, len(self.lift_waypoints)),
                        self.lift_waypoints[:, joint],
                    )
                    for joint in range(7)
                ],
                axis=-1,
            )
        return target

    def closing_force(self, t):
        return smooth((t[:, None] - 1.5) / 2) * self.wrap + smooth((t[:, None] - 3.5) / 0.75) * (
            self.hold - self.wrap
        )

    def __call__(self, obs):
        t = self.time
        dt = self.env.config.physics.control_dt
        target = self.arm_target(t)
        self.integral = np.clip(self.integral + dt * 2 * (target - obs["arm_q"]), -0.2, 0.2)
        action = np.zeros((self.env.num_envs, self.env.single_action_space.shape[0]))
        action[:, -7:] = np.clip(
            2 * (target + self.integral - self.lower) / (self.upper - self.lower) - 1, -1, 1
        )
        action[:, [8, 12, 16]] = self.closing_force(t) * self.distal_gain
        action[:, [11, 15, 19]] = (
            smooth(t[:, None] / 0.3) * np.array([3.0, 1.0, 0.0]) * self.distal_gain
        )
        for segment, angle in ((0, -1.2), (1, 1.2)):
            desired = angle * smooth(t / 1.5)
            bend = obs["q_soft"][:, segment, 3]
            rate = obs["qd_soft"][:, segment, 3]
            # EI * curvature / route radius plus strain feedback; commands
            # remain ideal forces. No strain or object pose is prescribed.
            effort = (
                5e6 * np.pi * 0.012**4 / 4 / 0.08 / 0.0084 * desired
                + 60 * (desired - bend)
                - 2 * rate
            ) * self.proximal_scales[:, segment]
            action[:, 4 * segment + 3] = np.maximum(effort, 0)
            action[:, 4 * segment + 1] = np.maximum(-effort, 0)
            bend = obs["q_soft"][:, segment, 6]
            rate = obs["qd_soft"][:, segment, 6]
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


class PreparedFrankaLift(FrankaLift):
    """Form an open grasp above the object, descend, close, then lift vertically."""

    def __init__(self, *args, opening_force=6.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.opening_force = opening_force

    def arm_target(self, t):
        fraction = 1 - smooth((t - 2.0) / 3.5) + smooth((t - 8.0) / self.lift_duration)
        return np.stack(
            [
                np.interp(fraction, np.linspace(0, 1, len(VERTICAL_LIFT)), VERTICAL_LIFT[:, j])
                for j in range(7)
            ],
            axis=-1,
        )

    def closing_force(self, t):
        return (
            smooth(t[:, None] / 1.5) * self.opening_force
            + smooth((t[:, None] - 5.5) / 1.0) * (self.wrap - self.opening_force)
            + smooth((t[:, None] - 6.5) / 0.75) * (self.hold - self.wrap)
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--franka-assets", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--spacing", type=float, default=PhysicsConfig().collision_spacing)
    parser.add_argument("--contact-capacity", type=int, default=PhysicsConfig().contact_capacity)
    parser.add_argument("--wrap-force", type=float, default=22.0)
    parser.add_argument(
        "--opening-force",
        type=float,
        default=6.0,
        help="Prepared-path opening tension before stiffness/radius scaling",
    )
    parser.add_argument(
        "--hold-force",
        type=float,
        default=None,
        help="Override reference hold tension before stiffness/radius scaling",
    )
    parser.add_argument("--lift-path", choices=("joint", "vertical", "prepared"), default="joint")
    parser.add_argument(
        "--design-indices", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2]
    )
    parser.add_argument(
        "--position-jitter", type=float, default=0.0, help="Initial x/y half-width in metres"
    )
    parser.add_argument(
        "--yaw-jitter", type=float, default=0.0, help="Initial yaw half-width in degrees"
    )
    parser.add_argument(
        "--hold-duration",
        type=float,
        default=2.5,
        help="Required continuous supported hold in seconds",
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
    if args.lift_path in ("vertical", "prepared") and (
        not hollow or args.approach_joints is not None or args.lift_joints is not None
    ):
        parser.error("the calibrated vertical path requires the hollow TPU approach/lift poses")
    if args.lift_path == "prepared" and args.home_joints is not None:
        parser.error("the prepared path requires its calibrated raised home pose")
    if not np.isfinite(args.opening_force) or args.opening_force < 0:
        parser.error("--opening-force must be finite and nonnegative")
    if args.position_jitter < 0 or args.yaw_jitter < 0 or args.hold_duration <= 0:
        parser.error("jitter must be nonnegative and hold duration positive")
    if args.home_joints is None:
        args.home_joints = (
            HOLLOW_LIFT
            if args.lift_path == "prepared"
            else (HOLLOW_HOME if hollow else HOME.tolist())
        )
    if args.lift_joints is None:
        args.lift_joints = HOLLOW_LIFT if hollow else LIFT.tolist()
    if args.approach_joints is None:
        args.approach_joints = HOLLOW_APPROACH if hollow else args.home_joints
    if args.lift_duration is None:
        args.lift_duration = (
            4.0 if args.lift_path in ("vertical", "prepared") else (3.0 if hollow else 2.0)
        )
    if args.lift_duration <= 0:
        parser.error("--lift-duration must be positive")
    if args.hold_force is None:
        args.hold_force = [
            (
                [35.0] * 3
                if args.lift_path == "prepared"
                else ([26.0, 30.0, 30.0] if hollow else [30.0] * 3)
            )[i]
            for i in args.design_indices
        ]
    if args.object_height is None:
        args.object_height = 0.19 if hollow else 0.12
    if args.shell_thickness is None and hollow:
        args.shell_thickness = 0.002
    return args


def main():
    args = parse_args()
    c = Config(
        morphology=MorphologyConfig(max_segments=5, tendon_capacity=20),
        robot=RobotSetupConfig(True, args.franka_assets, tuple(args.home_joints)),
    )
    c = replace(
        c,
        task=replace(
            c.task,
            hold_duration=args.hold_duration,
            varied_start=bool(args.position_jitter or args.yaw_jitter),
        ),
        scene=replace(
            c.scene,
            start_half_width=(
                args.position_jitter,
                args.position_jitter,
                np.deg2rad(args.yaw_jitter),
            ),
            object_pose=(0.54, 0.0, 0.0),
            object_height=args.object_height,
            object_mass=None if args.shell_thickness is not None else 0.05,
            object_shell_thickness=args.shell_thickness,
            object_density=args.material_density,
            object_shell_spacing=args.shell_spacing,
        ),
        physics=replace(
            c.physics,
            dt=args.dt,
            collision_spacing=args.spacing,
            contact_capacity=args.contact_capacity,
        ),
    )
    env = ContinuumManipulationVectorEnv(c, num_envs=len(args.design_indices), device=args.device)
    report, replay = evaluate(
        env,
        (PreparedFrankaLift if args.lift_path == "prepared" else FrankaLift)(
            env,
            args.wrap_force,
            args.hold_force,
            home=args.home_joints,
            approach=args.approach_joints,
            lift=args.lift_joints,
            lift_duration=args.lift_duration,
            lift_waypoints=VERTICAL_LIFT if args.lift_path in ("vertical", "prepared") else None,
            **({"opening_force": args.opening_force} if args.lift_path == "prepared" else {}),
        ),
        designs=[designs(c, payload=args.payload)[i] for i in args.design_indices],
        seeds=list(range(args.seed, args.seed + len(args.design_indices))),
        trajectory=True,
        diagnostics=True,
        require_valid_initialization=True,
    )
    report["controller"] = {
        "name": "franka_prepared_wrap" if args.lift_path == "prepared" else "franka_s_bend_wrap",
        "opening_force": args.opening_force if args.lift_path == "prepared" else None,
        "payload": args.payload,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wrap_force": args.wrap_force,
        "hold_force": args.hold_force,
        "home": args.home_joints,
        "approach": args.approach_joints,
        "lift": args.lift_joints,
        "lift_duration": args.lift_duration,
        "lift_path": args.lift_path,
        "lift_waypoints": VERTICAL_LIFT if args.lift_path in ("vertical", "prepared") else None,
        "design_indices": args.design_indices,
        "stiffness_scales": (HOLLOW_SCALES if args.payload == "hollow-tpu" else SCALES)[
            args.design_indices
        ],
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
