"""Small serial designs for the first heterogeneous GVS integration."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """A tapered segment; connection describes its proximal joint."""

    length: float
    radius_start: float = 0.01
    radius_end: float = 0.008
    young_modulus: float = 2e6
    rigid: bool = False
    connection: str = "fixed"


@dataclass(frozen=True)
class Tendon:
    """Constant material-frame offset, spanning [start, end) segment indices.

    These indices also identify the start and end boundaries. A tendon ending
    at a hinge is anchored upstream; a tendon starting there is downstream.
    """

    start: int
    end: int
    offset: tuple[float, float]
    end_offset: tuple[float, float] | None = None


@dataclass(frozen=True)
class Design:
    segments: tuple[Segment, ...]
    tendons: tuple[Tendon, ...]

    def validate(self) -> None:
        if not self.segments or all(s.rigid for s in self.segments):
            raise ValueError("a design needs at least one soft segment")
        if self.segments[0].connection != "fixed":
            raise ValueError("the root mount must be fixed")
        for s in self.segments:
            if s.connection not in ("fixed", "revolute_x", "revolute_y", "revolute_z"):
                raise ValueError("unsupported connection")
            if any(
                not math.isfinite(v) or v <= 0
                for v in (s.length, s.radius_start, s.radius_end, s.young_modulus)
            ):
                raise ValueError("segment dimensions and modulus must be finite and positive")
        if not self.tendons:
            raise ValueError("this fixture requires at least one tendon")
        for t in self.tendons:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (t.start, t.end)):
                raise ValueError("tendon boundaries must be integers")
            if not 0 <= t.start < t.end <= len(self.segments):
                raise ValueError("invalid tendon boundaries")
            if any(s.connection != "fixed" for s in self.segments[t.start + 1 : t.end]):
                raise ValueError("tendons may not cross a revolute connection")
            if len(t.offset) != 2 or not all(math.isfinite(v) for v in t.offset):
                raise ValueError("tendon offset must contain two finite values")
            end = t.offset if t.end_offset is None else t.end_offset
            if len(end) != 2 or not all(math.isfinite(v) for v in end):
                raise ValueError("invalid tendon end offset")
            total = sum(s.length for s in self.segments[t.start : t.end])
            distance = 0.0
            for segment in self.segments[t.start : t.end]:
                for x, radius in (
                    (distance, segment.radius_start),
                    (distance + segment.length, segment.radius_end),
                ):
                    point = tuple(u + (v - u) * x / total for u, v in zip(t.offset, end))
                    if math.hypot(*point) >= radius:
                        raise ValueError("tendon route must lie inside every traversed section")
                distance += segment.length


def make_robot(
    design: Design,
    *,
    gauss_points: int = 13,
    material=None,
    floating_base=False,
    base_pose=None,
):
    """Compile six-strain, degree-two soft segments and undeformable inserts.

    Material parameters are feasibility defaults: density 1000 kg/m³,
    Poisson ratio 0.45, damping 1000 Pa s, and passive hinge stiffness/damping
    0.02 N m/rad and 0.002 N m s/rad. There are no joint hard stops yet.
    """
    design.validate()
    if isinstance(gauss_points, bool) or not isinstance(gauss_points, int) or gauss_points < 3:
        raise ValueError("gauss_points must be an integer >= 3")
    import jax

    # SoRoMoX's Warp dynamics use float64 model coefficients.
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from soromox.actuation import ThreadlikeActuator, ThreadlikeRouting
    from soromox.systems import (
        GVS,
        GVSSegment,
        JointSpec,
        LinearProfile,
        LinkSpec,
        StrainBasisSpec,
    )

    from .config import MorphologyConfig

    material = material or MorphologyConfig()
    segments = tuple(
        GVSSegment(
            link=LinkSpec.circular(
                length=s.length,
                radius=LinearProfile(base=s.radius_start, tip=s.radius_end),
                density=material.density,
                young_modulus=s.young_modulus,
                shear_modulus=s.young_modulus / (2 * (1 + material.poisson_ratio)),
                material_damping_coefficient=material.material_damping,
                reference_strain=[0, 0, 0, 1, 0, 0],
            ),
            joint=(
                JointSpec.fixed()
                if s.connection == "fixed"
                else JointSpec.revolute(
                    axis=s.connection[-1],
                    stiffness=[[material.joint_stiffness]],
                    damping=[[material.joint_damping]],
                )
            ),
            basis=StrainBasisSpec(
                type="legendre", strain_selector=[not s.rigid] * 6, basis_order=[2] * 6
            ),
            num_gauss_points=gauss_points,
        )
        for s in design.segments
    )

    def routing(t):
        end = t.offset if t.end_offset is None else t.end_offset
        start_s = sum(s.length for s in design.segments[: t.start])
        span = sum(s.length for s in design.segments[t.start : t.end])
        slope = jnp.asarray([0.0, *((b - a) / span for a, b in zip(t.offset, end))])
        return ThreadlikeRouting.linear(
            intercept=jnp.asarray([0.0, *t.offset]) - slope * start_s,
            slope=slope,
            start_segment_index=t.start,
            end_segment_index=t.end - 1,
        )

    actuators = tuple(ThreadlikeActuator.tendons(routing(t)) for t in design.tendons)
    return GVS.from_segments(
        segments,
        actuators=actuators,
        backend="warp",
        gravity=jnp.array([0.0, 0.0, -9.81]),
        base_pose=jnp.asarray(
            base_pose
            if base_pose is not None
            else [0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0, 0.0, 0.0]
        ),
        floating_base=floating_base,
        scale_rotational_basis_by_length=True,
    )


def demo_designs() -> tuple[Design, ...]:
    """18-, 36-, and 37-coordinate robots with 2, 3, and 4 tendons."""
    return (
        Design((Segment(0.08),), (Tendon(0, 1, (0.004, 0)), Tendon(0, 1, (-0.004, 0)))),
        Design(
            (Segment(0.06), Segment(0.05, young_modulus=1e6)),
            (
                Tendon(0, 2, (0.004, 0)),
                Tendon(0, 2, (-0.004, 0)),
                Tendon(1, 2, (0, 0.004)),
            ),
        ),
        Design(
            (
                Segment(0.05),
                Segment(0.02, rigid=True),
                Segment(0.04, connection="revolute_y"),
            ),
            (
                Tendon(0, 2, (0.004, 0)),
                Tendon(0, 2, (-0.004, 0)),
                Tendon(2, 3, (0, 0.004)),
                Tendon(2, 3, (0, -0.004)),
            ),
        ),
    )
