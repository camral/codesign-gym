"""Design material properties must affect physics and survive heterogeneous batching."""

from copy import deepcopy

import numpy as np
import pytest

from envs.continuum_manipulation.config import (
    Config,
    MorphologyConfig,
    ObservationConfig,
    SceneConfig,
)
from envs.continuum_manipulation.embodiment import base_embodiment, decode


def hinged_design(config):
    design = base_embodiment(config, num_segments=2)
    design["segment_kind"][1] = 2
    design["soft_young_modulus"][1] = design["soft_material_damping"][1] = 0
    design["connection_kind"][1] = 1
    design["connection_axis"][1] = 1
    # Keep four tendons entirely on the first soft link.
    for key in (
        "tendon_active",
        "tendon_start_boundary",
        "tendon_end_boundary",
        "tendon_route_start",
        "tendon_route_end",
    ):
        design[key][4:] = 0
    return design


def test_density_and_hinge_fields_validate_active_and_unused_slots():
    config = Config()
    design = hinged_design(config)
    design["segment_density"][:2] = [250, 7800]
    design["joint_stiffness"][1] = 0.3
    design["joint_damping"][1] = 0.04
    decoded = decode(design, config)
    assert [s.density for s in decoded.design.segments] == [250, 7800]
    assert decoded.design.segments[1].joint_stiffness == 0.3
    for key in ("segment_density", "joint_stiffness", "joint_damping"):
        for value in (-1, np.nan, np.inf):
            invalid = deepcopy(design)
            invalid[key][1] = value
            with pytest.raises(ValueError):
                decode(invalid, config)
        invalid = deepcopy(design)
        invalid[key][2] = 1  # Unused slot.
        with pytest.raises(ValueError, match="unused"):
            decode(invalid, config)
    for slot in (0, 1):
        invalid = deepcopy(design)
        invalid["segment_density"][slot] = 0
        with pytest.raises(ValueError, match="density"):
            decode(invalid, config)
    for key in ("joint_stiffness", "joint_damping"):
        invalid = deepcopy(design)
        invalid[key][0] = 1  # Fixed root.
        with pytest.raises(ValueError, match="fixed"):
            decode(invalid, config)
    design["joint_stiffness"][1] = design["joint_damping"][1] = 0
    decode(design, config)  # A freely passive hinge is admissible.


def test_material_variables_change_inertia_mass_and_passive_joint_response():
    pytest.importorskip("soromox")
    import jax.numpy as jnp

    from envs.continuum_manipulation.compiler import make_robot
    from envs.continuum_manipulation.metrics import material_metrics

    config = Config(morphology=MorphologyConfig(max_segments=2))
    original = hinged_design(config)
    original["segment_density"][:2] = [600, 2700]
    original["joint_stiffness"][1] = 0.02
    original["joint_damping"][1] = 0.002
    variants = [deepcopy(original) for _ in range(3)]
    variants[1]["segment_density"] *= 2
    variants[2]["joint_stiffness"][1] = 0.12
    variants[2]["joint_damping"][1] = 0.032
    decoded = [decode(v, config) for v in variants]
    assert len({d.key for d in decoded}) == 3
    robots = [make_robot(d.design) for d in decoded]
    hinge = np.asarray(robots[0].active_dof_map_blocks[1, 0])[0]
    q = jnp.asarray(hinge * 0.3)
    mass = [np.asarray(r.inertia_matrix(q)) for r in robots]
    elastic = [np.asarray(r.elastic_force(q)) for r in robots]
    damping = [np.asarray(r.damping_matrix(q)) for r in robots]
    np.testing.assert_allclose(mass[1], 2 * mass[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mass[2], mass[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(elastic[1], elastic[0], atol=1e-12)
    np.testing.assert_allclose(damping[1], damping[0], atol=1e-12)
    np.testing.assert_allclose(elastic[2] - elastic[0], 0.1 * 0.3 * hinge, atol=1e-12)
    np.testing.assert_allclose(damping[2] - damping[0], 0.03 * np.outer(hinge, hinge), atol=1e-12)
    for d in decoded:
        expected_mass = sum(s.volume * s.density for s in d.design.segments)
        assert material_metrics(d.design, 999)["backbone_mass"] == pytest.approx(expected_mass)


def test_128_sensors_in_heterogeneous_batch_and_partial_reset():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    config = Config(
        morphology=MorphologyConfig(max_segments=2, tendon_capacity=8),
        observation=ObservationConfig(mode="pose_sensors"),
        scene=SceneConfig(
            object_kind="cylinder",
            object_height=0.12,
            object_mass=0.05,
            object_shell_thickness=None,
            settle_time=0,
        ),
    )
    assert config.morphology.sensor_capacity == 128
    designs = [base_embodiment(config, num_segments=n) for n in (1, 2)]
    for lane, design in enumerate(designs):
        design["sensor_active"][:] = 1
        design["sensor_segment"][:] = lane
        design["sensor_fraction"][:] = (np.arange(128) + 0.37) / 128
        design["segment_density"][: lane + 1] = 700 + 400 * lane
    env = ContinuumManipulationVectorEnv(config, num_envs=2, device="cpu")
    try:
        obs, rejected, _ = env.reset(seed=10, embodiment=designs)
        assert not rejected.any()
        assert env.backend.gvs.instance_count == 2
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs["sensor_mask"].sum(axis=(1, 2)), [128, 128])
        # Straight undeformed robot: independent analytic locations, including slot 127.
        poses = env.backend.sensor_poses()
        for lane, design in enumerate(designs):
            delta = design["segment_length"][lane] * np.diff(design["sensor_fraction"])
            np.testing.assert_allclose(np.diff(poses[lane][:, 2]), delta, atol=1e-9)
        actions = np.zeros(env.action_space.shape)
        before, _, _, _, info = env.step(actions)
        assert not info["numerical_error"].any()
        changed = deepcopy(designs[0])
        changed["segment_density"][0] = 2000
        obs, rejected, _ = env.reset(
            options={"reset_mask": np.array([True, False])}, embodiment=[changed, None]
        )
        assert not rejected.any()
        for key in obs:
            np.testing.assert_array_equal(obs[key][1], before[key][1])
    finally:
        env.close()
