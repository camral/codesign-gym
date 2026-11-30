"""Physical design variation, optional bounds, and heterogeneous coordinate maps."""

import os
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from envs.continuum_manipulation.config import (
    Config,
    MorphologyConfig,
    ObservationConfig,
    SceneConfig,
)
from envs.continuum_manipulation.embodiment import (
    SEGMENT_FIELDS,
    TENDON_FIELDS,
    base_embodiment,
    decode,
    sample_valid_embodiment,
)


def sparse_design(config, soft_slots, tendon_count=1):
    design = base_embodiment(config)
    template = {key: design[key][0] for key in SEGMENT_FIELDS}
    for key in SEGMENT_FIELDS:
        design[key][:] = 0
        design[key][soft_slots] = template[key]
    for key in TENDON_FIELDS:
        design[key][:] = 0
    design["tendon_active"][:tendon_count] = 1
    design["tendon_end_boundary"][:tendon_count] = 1
    for key in ("sensor_active", "sensor_segment", "sensor_fraction"):
        design[key][:] = 0
    return design


def test_geometry_has_no_default_upper_caps_and_explicit_bounds_still_work():
    config = Config()
    design = sparse_design(config, [1])
    design["segment_length"][1] = 2.0
    design["segment_radius_start"][1] = 0.001
    design["segment_radius_end"][1] = 0.1
    design["section_kind"][1] = 2
    design["section_aspect_ratio"][1] = 10
    # Long rigid section and very elongated soft section are structurally valid.
    design["segment_kind"][2] = 2
    design["segment_density"][2] = config.morphology.density
    design["segment_length"][2] = 1.0
    design["segment_radius_start"][2] = design["segment_radius_end"][2] = 0.1
    design["section_aspect_ratio"][2] = 1
    decode(design, config)
    for bounds in (
        {"max_length": 0.9},
        {"max_soft_length": 0.3},
        {"max_rigid_length": 0.1},
        {"min_radius": 0.004},
        {"max_radius": 0.025},
        {"max_aspect_ratio": 4},
    ):
        with pytest.raises(ValueError):
            decode(design, replace(config, morphology=replace(config.morphology, **bounds)))
    design["section_aspect_ratio"][1] = 0.1
    decode(design, config)
    with pytest.raises(ValueError, match="aspect ratio"):
        decode(
            design, replace(config, morphology=replace(config.morphology, min_aspect_ratio=0.25))
        )
    for key in ("segment_radius_start", "section_aspect_ratio"):
        bad = deepcopy(design)
        bad[key][1] = 0
        with pytest.raises(ValueError):
            decode(bad, config)


def test_variable_soft_count_sparse_slots_and_larger_tendon_capacity():
    config = Config(observation=ObservationConfig(mode="pose_sensors"))
    assert config.morphology.tendon_capacity == 32
    for slots in ([0], [15], [1, 5], [1, 3, 5], list(range(16))):
        design = sparse_design(config, slots, 32)
        design["sensor_active"][0] = 1
        design["sensor_segment"][0] = slots[-1]
        design["sensor_fraction"][0] = 1
        decoded = decode(design, config)
        assert decoded.slots == tuple(slots)
        assert len(decoded.design.tendons) == 32
        assert decoded.sensors == ((0, len(slots) - 1, 1),)
    with pytest.raises(ValueError, match="at least one soft"):
        decode(sparse_design(config, []), config)
    design = sparse_design(config, [5])
    design["soft_material_damping"][1] = 1000
    with pytest.raises(ValueError, match="unused"):
        decode(design, config)
    larger = Config(morphology=MorphologyConfig(max_segments=24, tendon_capacity=64))
    assert len(decode(sparse_design(larger, [1, 11], 64), larger).design.tendons) == 64


def test_shared_segment_capacity_allows_any_soft_rigid_order():
    config = Config()
    assert config.morphology.max_segments == 16
    design = sparse_design(config, list(range(16)))
    # Two consecutive proximal rigid links, then soft/rigid links in either parity.
    rigid = [0, 1, 4, 5, 9, 10, 11, 15]
    design["segment_kind"][rigid] = 2
    design["soft_young_modulus"][rigid] = 0
    design["soft_material_damping"][rigid] = 0
    design["tendon_start_boundary"][0] = 2
    design["tendon_end_boundary"][0] = 3
    decoded = decode(design, config)
    assert len(decoded.design.segments) == 16
    assert sum(s.rigid for s in decoded.design.segments) == 8
    design["segment_kind"][:] = 2
    design["soft_young_modulus"][:] = design["soft_material_damping"][:] = 0
    with pytest.raises(ValueError, match="at least one soft"):
        decode(design, config)
    with pytest.raises(ValueError, match="max_segments"):
        base_embodiment(config, num_segments=17)
    # The cap controls segment arrays and observation padding, not a soft/rigid quota.
    from envs.continuum_manipulation.observations import observation_space

    assert design["segment_kind"].shape == (16,)
    assert observation_space(config)["q_soft"].shape == (16, 18)
    larger = Config(morphology=MorphologyConfig(max_segments=24))
    assert len(decode(base_embodiment(larger, num_segments=24), larger).design.segments) == 24
    assert observation_space(larger)["q_soft"].shape == (24, 18)


def test_minimum_tendon_path_length_includes_transverse_motion_and_whole_span():
    config = Config()
    assert config.morphology.min_tendon_reference_length == 0.01
    design = sparse_design(config, [1])
    for length in (0.009, 0.01, 0.011):
        design["segment_length"][1] = length
        if length < 0.01:
            with pytest.raises(ValueError, match="below configured minimum"):
                decode(design, config)
        else:
            decode(design, config)
    design["segment_length"][1] = 0.008
    design["tendon_route_start"][0] = [-0.004, 0]
    design["tendon_route_end"][0] = [0.004, 0]
    decode(design, config)  # sqrt(8² + 8²) mm > 10 mm.
    design = sparse_design(config, [1, 5])
    design["segment_length"][[1, 5]] = [0.001, 0.009]
    design["tendon_end_boundary"][0] = 2
    decode(design, config)
    config = replace(
        config, morphology=replace(config.morphology, min_tendon_reference_length=0.02)
    )
    with pytest.raises(ValueError, match="below configured minimum"):
        decode(design, config)

    short_config = Config(morphology=MorphologyConfig(max_soft_length=0.005))
    short = decode(base_embodiment(short_config), short_config)
    assert all(s.length == 0.005 for s in short.design.segments)
    assert all(t.start == 0 and t.end == 3 for t in short.design.tendons)


def test_sampler_varies_counts_and_damping_and_meets_minimum_paths():
    config = Config(observation=ObservationConfig(mode="pose_sensors"))
    counts, soft_counts, tendons, damping = set(), set(), set(), set()
    for seed in range(100):
        design = sample_valid_embodiment(config, seed)
        decoded = decode(design, config)
        counts.add(len(decoded.design.segments))
        soft_counts.add(sum(not s.rigid for s in decoded.design.segments))
        tendons.add(len(decoded.design.tendons))
        damping.update(s.material_damping for s in decoded.design.segments if not s.rigid)
    assert counts == set(range(1, 17))
    assert min(soft_counts) == 1 and max(soft_counts) > 3
    assert max(tendons) == 32 and min(tendons) == 1
    assert len(damping) > 100


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, 1j])
def test_invalid_damping_is_rejected(value):
    config = Config()
    design = base_embodiment(config)
    design["soft_material_damping"] = design["soft_material_damping"].astype(type(value))
    design["soft_material_damping"][1] = value
    with pytest.raises(ValueError):
        decode(design, config)


def test_material_damping_changes_physical_damping_without_changing_mass_or_elasticity():
    pytest.importorskip("soromox")
    import jax.numpy as jnp

    from envs.continuum_manipulation.compiler import make_robot

    config = Config(morphology=MorphologyConfig(max_segments=1))
    robots = []
    keys = []
    for damping in (0, 1000, 2000):
        design = base_embodiment(config)
        design["soft_material_damping"][0] = damping
        decoded = decode(design, config)
        keys.append(decoded.key)
        robots.append(make_robot(decoded.design))
    assert len(set(keys)) == 3
    q = jnp.zeros(18)
    matrices = [np.asarray(robot.damping_matrix(q)) for robot in robots]
    np.testing.assert_allclose(matrices[0], 0, atol=1e-12)
    assert np.trace(matrices[1]) > 0
    np.testing.assert_allclose(matrices[2], 2 * matrices[1], rtol=1e-10, atol=1e-12)
    for robot in robots[1:]:
        np.testing.assert_allclose(robot.inertia_matrix(q), robots[0].inertia_matrix(q))
        np.testing.assert_allclose(robot.elastic_force(q + 0.01), robots[0].elastic_force(q + 0.01))


def test_public_heterogeneous_batch_varies_soft_count_and_resets_one_lane():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    config = Config(
        scene=SceneConfig(
            object_kind="cylinder",
            object_height=0.12,
            object_mass=0.05,
            object_shell_thickness=None,
            settle_time=0,
        )
    )
    env = ContinuumManipulationVectorEnv(
        config, num_envs=3, device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    )
    try:
        designs = [
            sparse_design(config, slots, count)
            for slots, count in (([15], 1), ([0, 7], 4), (list(range(16)), 32))
        ]
        designs[2]["segment_length"][:] = 0.03
        designs[2]["connection_kind"][1:] = 1
        designs[2]["joint_stiffness"][1:] = config.morphology.joint_stiffness
        designs[2]["joint_damping"][1:] = config.morphology.joint_damping
        obs, rejected, _ = env.reset(seed=1, embodiment=designs)
        assert not rejected.any()
        assert env.backend.gvs.instance_count == 3
        np.testing.assert_array_equal(np.diff(env.backend.q_offsets), [18, 36, 303])
        np.testing.assert_array_equal(np.diff(env.backend.u_offsets), [1, 4, 32])
        np.testing.assert_array_equal(obs["soft_mask"].sum(axis=(1, 2)), [18, 36, 288])
        np.testing.assert_array_equal(obs["joint_mask"].sum(axis=1), [0, 0, 15])
        commands = np.zeros((3, 39))
        commands[:, :32] = 0.05
        before, _, _, _, info = env.step(commands)
        assert not info["numerical_error"].any()
        np.testing.assert_allclose(env.backend.control.gvs.u.numpy(), 0.05)
        changed = sparse_design(config, [2, 3])
        changed["soft_material_damping"][[2, 3]] = [0, 2000]
        for slot in (0, 1, 4):
            changed["segment_kind"][slot] = 2
            changed["segment_density"][slot] = config.morphology.density
            changed["segment_length"][slot] = 0.01
            changed["segment_radius_start"][slot] = 0.01
            changed["segment_radius_end"][slot] = 0.01
            changed["section_aspect_ratio"][slot] = 1
        changed["tendon_start_boundary"][0] = 2
        changed["tendon_end_boundary"][0] = 3
        obs, rejected, _ = env.reset(
            options={"reset_mask": np.array([True, False, False])}, embodiment=[changed, None, None]
        )
        assert not rejected.any()
        np.testing.assert_array_equal(np.diff(env.backend.q_offsets), [36, 36, 303])
        for key in obs:
            np.testing.assert_array_equal(obs[key][1:], before[key][1:])
        _, _, _, _, info = env.step(commands)
        assert not info["numerical_error"].any()
    finally:
        env.close()
