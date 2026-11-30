"""Bounded cache of immutable SoRoMoX source models, separate from lane state."""

import math
from functools import lru_cache

import jax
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

from .config import GAUSS_POINTS, MorphologyConfig
from .morphology import Design


@lru_cache(maxsize=32)
def compile_robot(design, gauss_points, material, floating_base, base_pose, device):
    # Device belongs in the key because SoRoMoX coefficients are device-resident.
    return make_robot(
        design,
        gauss_points=gauss_points,
        material=material,
        floating_base=floating_base,
        base_pose=base_pose,
    )


def make_robot(
    design: Design,
    *,
    gauss_points: int = GAUSS_POINTS,
    material=None,
    floating_base=False,
    base_pose=None,
):
    """Compile six-strain, degree-two soft segments and undeformable inserts.

    Segment density, viscosity, and hinge coefficients override material defaults.
    Gym designs specify them explicitly; low-level fixtures may use the defaults
    in MorphologyConfig. Poisson ratio remains a shared configuration parameter.
    """
    design.validate()
    if type(gauss_points) is not int or gauss_points != GAUSS_POINTS:
        raise ValueError("continuum manipulation uses exactly 17 Gaussian points per segment")

    # SoRoMoX's Warp dynamics use float64 model coefficients.
    jax.config.update("jax_enable_x64", True)
    material = material or MorphologyConfig()
    segments = tuple(
        GVSSegment(
            link=make_link(s, material),
            joint=(
                JointSpec.fixed()
                if s.connection == "fixed"
                else JointSpec.revolute(
                    axis=s.connection[-1],
                    stiffness=[
                        [
                            material.joint_stiffness
                            if s.joint_stiffness is None
                            else s.joint_stiffness
                        ]
                    ],
                    damping=[
                        [material.joint_damping if s.joint_damping is None else s.joint_damping]
                    ],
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


def make_link(segment, material):
    """Use the same tapered section for elasticity, inertia and contact geometry."""
    s = segment
    common = dict(
        length=s.length,
        density=material.density if s.density is None else s.density,
        young_modulus=s.young_modulus,
        shear_modulus=s.young_modulus / (2 * (1 + material.poisson_ratio)),
        material_damping_coefficient=(
            material.material_damping if s.material_damping is None else s.material_damping
        ),
        reference_strain=[0, 0, 0, 1, 0, 0],
    )

    def profile(scale):
        return LinearProfile(base=scale * s.radius_start, tip=scale * s.radius_end)

    if s.section == "circular":
        return LinkSpec.circular(radius=profile(1), **common)
    if s.section == "rectangular":
        return LinkSpec.rectangular(height=profile(2), width=profile(2 * s.aspect_ratio), **common)
    return LinkSpec.elliptical(semi_major=profile(1), semi_minor=profile(s.aspect_ratio), **common)
