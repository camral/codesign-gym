"""Immutable, serializable settings for the manipulation benchmarks."""

import hashlib
import importlib.metadata
import json
import math
from dataclasses import asdict, dataclass, field

GAUSS_POINTS = 17


@dataclass(frozen=True)
class MorphologyConfig:
    max_segments: int = 16  # Shared capacity for soft and rigid GVS segments.
    tendon_capacity: int = 32
    sensor_capacity: int = 128
    max_length: float | None = None
    max_soft_length: float | None = None
    max_rigid_length: float | None = None
    min_radius: float = 0.0  # Active dimensions must still be strictly positive.
    max_radius: float | None = None
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float | None = None
    min_modulus: float = 1e5
    max_modulus: float = 5e6
    density: float = 1000.0  # Base-design / low-level compiler default, kg/m³.
    poisson_ratio: float = 0.45
    material_damping: float = 1000.0  # Base design / low-level compiler default, Pa s.
    joint_stiffness: float = 0.02  # Starting value for sampled passive joints, N m/rad.
    joint_damping: float = 0.002  # Starting value for sampled passive joints, N m s/rad.
    min_tendon_reference_length: float = 0.01


@dataclass(frozen=True)
class RobotSetupConfig:
    arm_enabled: bool = False
    asset_directory: str | None = None
    home_joint_positions: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ObservationConfig:
    mode: str = "configuration"
    history: int = 1
    position_noise: float = 0.0
    rotation_noise: float = 0.0
    latency_steps: int = 0
    dropout: float = 0.0


@dataclass(frozen=True)
class TaskConfig:
    kind: str = "lift"
    varied_start: bool = False
    horizon: float = 15.0
    lift_height: float = 0.10
    hold_duration: float = 2.5
    placement_duration: float = 1.0
    position_tolerance: float = 0.03
    orientation_tolerance: float | None = None
    linear_velocity_tolerance: float = 0.02
    angular_velocity_tolerance: float = 0.1
    minimum_goal_distance: float = 0.10


@dataclass(frozen=True)
class SceneConfig:
    object_kind: str = "bunny"
    object_faces: int = 1000
    object_height: float = 0.19
    object_mass: float | None = None  # kg; None when derived from a shell
    object_shell_thickness: float | None = 0.002  # inward wall thickness in metres
    object_density: float = 1220.0  # kg/m³; TPU 95A assumption for shell mode
    object_shell_spacing: float = 0.000125  # mass-property integration only
    object_pose: tuple[float, float, float] = (0.24, 0.0, 0.0)  # x, y (m), yaw (rad)
    start_half_width: tuple[float, float, float] = (0.04, 0.08, math.pi)
    goal_pose: tuple[float, float, float] = (0.24, 0.18, 0.0)
    goal_half_width: tuple[float, float, float] = (0.04, 0.04, math.pi)
    table_half_extents: tuple[float, float] = (0.8, 0.65)
    table_center: tuple[float, float] = (0.25, 0.0)
    friction: float = 0.8  # provisional coefficient, pending material-pair calibration
    settle_time: float = 0.1


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 0.001
    control_dt: float = 0.02
    gauss_points: int = GAUSS_POINTS  # Fixed benchmark resolution; recorded in manifests.
    deterministic_contacts: bool = True
    collision_spacing: float = 0.005
    contact_stiffness: float = 100000.0
    contact_dissipation: float = 5.0  # s/m, Hunt–Crossley convention
    contact_capacity: int = 8192

    def __post_init__(self):
        if type(self.gauss_points) is not int or self.gauss_points != GAUSS_POINTS:
            raise ValueError("continuum manipulation uses exactly 17 Gaussian points per segment")


@dataclass(frozen=True)
class ObjectiveConfig:
    time_weight: float = 0.1
    work_weight: float = 0.01
    work_reference: float = 1.0
    shaping_weight: float = 1.0
    failure_score: float = -1.0


@dataclass(frozen=True)
class Config:
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    robot: RobotSetupConfig = field(default_factory=RobotSetupConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    version: str = "development-7"

    def __post_init__(self):
        m, p, o, t, s = (
            self.morphology,
            self.physics,
            self.observation,
            self.task,
            self.scene,
        )

        def finite(value):
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return all(finite(v) for v in value)
            return not isinstance(value, (int, float)) or math.isfinite(value)

        if not finite(asdict(self)):
            raise ValueError("configuration contains a nonfinite value")
        if s.object_shell_thickness is None:
            if s.object_mass is None or s.object_mass <= 0:
                raise ValueError("object_mass must be positive without a shell")
        elif (
            s.object_kind != "bunny"
            or s.object_mass is not None
            or s.object_shell_thickness <= 0
            or s.object_density <= 0
            or not 0 < s.object_shell_spacing <= s.object_shell_thickness / 2
        ):
            raise ValueError(
                "bunny shell requires object_mass=None, positive density/thickness, "
                "and spacing at most half the wall thickness"
            )
        if self.robot.home_joint_positions is not None and (
            not self.robot.arm_enabled or len(self.robot.home_joint_positions) != 7
        ):
            raise ValueError("a custom home requires an enabled Franka and seven joint positions")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < low
            for v, low in (
                (s.object_faces, 0),
                (m.max_segments, 1),
                (m.tendon_capacity, 1),
                (m.sensor_capacity, 0),
                (p.contact_capacity, 1),
                (o.history, 1),
                (o.latency_steps, 0),
            )
        ):
            raise ValueError("invalid integer configuration")
        if not isinstance(p.deterministic_contacts, bool):
            raise ValueError("deterministic_contacts must be a bool")
        if (
            min(
                p.dt,
                p.control_dt,
                p.collision_spacing,
                p.contact_stiffness,
                m.min_modulus,
                m.density,
                t.horizon,
                t.lift_height,
                t.hold_duration,
                t.placement_duration,
                s.object_height,
                self.objective.work_reference,
            )
            <= 0
        ):
            raise ValueError("physical scales must be positive")
        if not math.isclose(p.control_dt / p.dt, round(p.control_dt / p.dt)) or p.control_dt < p.dt:
            raise ValueError("control_dt must be an integer multiple of dt")
        if o.mode not in ("configuration", "pose_sensors") or t.kind not in (
            "lift",
            "pick_place",
        ):
            raise ValueError("unknown observation or task mode")
        if s.object_kind not in ("bunny", "cylinder"):
            raise ValueError("object_kind must be bunny or cylinder")
        if not (0 <= o.dropout <= 1 and -1 < m.poisson_ratio < 0.5):
            raise ValueError("invalid dropout or Poisson ratio")
        if (
            min(
                o.position_noise,
                o.rotation_noise,
                m.material_damping,
                m.joint_stiffness,
                m.joint_damping,
                m.min_tendon_reference_length,
                m.min_radius,
                m.min_aspect_ratio,
                p.contact_dissipation,
                s.friction,
                s.settle_time,
                self.objective.time_weight,
                self.objective.work_weight,
                self.objective.shaping_weight,
            )
            < 0
        ):
            raise ValueError("noise, damping, weights, and durations must be nonnegative")
        for upper in (
            m.max_length,
            m.max_soft_length,
            m.max_rigid_length,
            m.max_radius,
            m.max_aspect_ratio,
        ):
            if upper is not None and upper <= 0:
                raise ValueError("optional morphology upper bounds must be positive or None")
        if (
            (m.max_radius is not None and m.max_radius < m.min_radius)
            or (m.max_aspect_ratio is not None and m.max_aspect_ratio < m.min_aspect_ratio)
            or m.max_modulus < m.min_modulus
        ):
            raise ValueError("inverted morphology bounds")

        if (
            min(
                t.position_tolerance,
                t.linear_velocity_tolerance,
                t.angular_velocity_tolerance,
            )
            <= 0
            or t.minimum_goal_distance < 0
        ):
            raise ValueError("geometry and task tolerances must be positive")
        if t.orientation_tolerance is not None and not 0 < t.orientation_tolerance <= math.pi:
            raise ValueError("orientation_tolerance must be in (0, pi]")
        for value in (
            s.object_pose,
            s.start_half_width,
            s.goal_pose,
            s.goal_half_width,
        ):
            if len(value) != 3:
                raise ValueError("scene poses and half widths require x, y, yaw entries")
        if len(s.table_half_extents) != 2 or len(s.table_center) != 2:
            raise ValueError("table coordinates require two entries")
        if min(*s.table_half_extents) <= 0 or min(*s.start_half_width, *s.goal_half_width) < 0:
            raise ValueError("invalid scene extents")
        if (
            self.objective.failure_score > 0
            or self.objective.time_weight + self.objective.work_weight
            >= 1 - self.objective.failure_score
        ):
            raise ValueError("successful evaluation scores must exceed the failure score")

    def manifest(self):
        result = asdict(self)
        result["dependencies"] = {}
        for name in (
            "newton",
            "newton-cosserat",
            "soromox",
            "warp-lang",
            "jax",
            "mujoco",
            "pymeshlab",
        ):
            dist = importlib.metadata.distribution(name)
            result["dependencies"][name] = {"version": dist.version}
            direct = dist.read_text("direct_url.json")
            if direct:
                result["dependencies"][name]["source"] = json.loads(direct)
        result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return result
