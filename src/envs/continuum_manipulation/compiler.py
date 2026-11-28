"""Bounded cache of immutable SoRoMoX source models, separate from lane state."""

from functools import lru_cache

from .morphology import make_robot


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
