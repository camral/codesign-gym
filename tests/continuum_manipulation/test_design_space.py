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
    for slot in range(1, config.morphology.slots, 2):
        if slot not in soft_slots:
            for key in SEGMENT_FIELDS:
                design[key][slot] = 0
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
    for slots in ([1], [5], [1, 5], [1, 3, 5]):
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
    larger = Config(morphology=MorphologyConfig(soft_modules=6, tendon_capacity=64))
    assert len(decode(sparse_design(larger, [1, 11], 64), larger).design.tendons) == 64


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
    counts, tendons, damping = set(), set(), set()
    for seed in range(100):
        design = sample_valid_embodiment(config, seed)
        decoded = decode(design, config)
        counts.add(sum(not s.rigid for s in decoded.design.segments))
        tendons.add(len(decoded.design.tendons))
        damping.update(s.material_damping for s in decoded.design.segments if not s.rigid)
    assert counts == {1, 2, 3}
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

    config = Config(morphology=MorphologyConfig(soft_modules=1))
    robots = []
    keys = []
    for damping in (0, 1000, 2000):
        design = base_embodiment(config)
        design["soft_material_damping"][1] = damping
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

    config = Config(scene=SceneConfig(object_kind="cylinder", settle_time=0))
    env = ContinuumManipulationVectorEnv(
        config, num_envs=3, device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    )
    try:
        designs = [
            sparse_design(config, slots, count)
            for slots, count in (([5], 1), ([1, 5], 4), ([1, 3, 5], 32))
        ]
        obs, rejected, _ = env.reset(seed=1, embodiment=designs)
        assert not rejected.any()
        assert env.backend.gvs.instance_count == 3
        np.testing.assert_array_equal(np.diff(env.backend.q_offsets), [18, 36, 54])
        np.testing.assert_array_equal(np.diff(env.backend.u_offsets), [1, 4, 32])
        np.testing.assert_array_equal(obs["soft_mask"].sum(axis=(1, 2)), [18, 36, 54])
        commands = np.zeros((3, 39))
        commands[:, :32] = 0.05
        before, _, _, _, info = env.step(commands)
        assert not info["numerical_error"].any()
        np.testing.assert_allclose(env.backend.control.gvs.u.numpy(), 0.05)
        changed = sparse_design(config, [1, 3])
        changed["soft_material_damping"][[1, 3]] = [0, 2000]
        obs, rejected, _ = env.reset(
            options={"reset_mask": np.array([True, False, False])}, embodiment=[changed, None, None]
        )
        assert not rejected.any()
        np.testing.assert_array_equal(np.diff(env.backend.q_offsets), [36, 36, 54])
        for key in obs:
            np.testing.assert_array_equal(obs[key][1:], before[key][1:])
        _, _, _, _, info = env.step(commands)
        assert not info["numerical_error"].any()
    finally:
        env.close()
