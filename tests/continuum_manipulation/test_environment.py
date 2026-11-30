"""Design, task, information, and real contact/lifecycle regression tests."""

import os
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from envs.continuum_manipulation.config import (
    Config,
    MorphologyConfig,
    ObservationConfig,
    PhysicsConfig,
    SceneConfig,
    TaskConfig,
)
from envs.continuum_manipulation.embodiment import (
    base_embodiment,
    decode,
    sample_valid_embodiment,
)
from envs.continuum_manipulation.metrics import Metrics
from envs.continuum_manipulation.observations import SensorBuffer
from envs.continuum_manipulation.tasks import TaskState


def small_config(**kwargs):
    return Config(
        morphology=MorphologyConfig(max_segments=1, tendon_capacity=4),
        scene=SceneConfig(
            object_kind="cylinder",
            object_height=0.12,
            object_mass=0.05,
            object_shell_thickness=None,
            settle_time=0.01,
        ),
        task=TaskConfig(horizon=0.04),
        **kwargs,
    )


@pytest.mark.parametrize("points", [3, 5, 13, 16, 18, 25, 33, 17.0, True])
def test_quadrature_is_fixed_at_17(points):
    with pytest.raises(ValueError, match="exactly 17 Gaussian points"):
        Config(physics=PhysicsConfig(gauss_points=points))


def test_fixed_quadrature_in_saved_configuration_and_compiler(tmp_path):
    import json
    from dataclasses import asdict

    from envs.continuum_manipulation.evaluation import load_config

    path = tmp_path / "config.json"
    path.write_text(json.dumps(asdict(Config())))
    assert load_config(path).physics.gauss_points == 17
    path.write_text(json.dumps({"physics": {"gauss_points": 25}}))
    with pytest.raises(ValueError, match="exactly 17 Gaussian points"):
        load_config(path)
    with pytest.raises(ValueError, match="exactly 17 Gaussian points"):
        replace(PhysicsConfig(), gauss_points=13)

    pytest.importorskip("soromox")
    from envs.continuum_manipulation.compiler import make_robot
    from envs.continuum_manipulation.morphology import demo_designs

    with pytest.raises(ValueError, match="exactly 17 Gaussian points"):
        make_robot(demo_designs()[0], gauss_points=25)


def test_schema_and_unbounded_force_interface():
    c = Config(observation=ObservationConfig(mode="pose_sensors"))
    for seed in range(25):
        decode(sample_valid_embodiment(c, seed), c)
    e = base_embodiment(c)
    e["segment_length"][0] = 1e-8
    e["tendon_end_boundary"][:4] = 3  # Tendons span beyond the tiny segment to meet 1 cm.
    decode(e, c)  # No arbitrary minimum segment length.
    e["tendon_end_boundary"][0] = 3
    e["connection_kind"][1] = 1
    with pytest.raises(ValueError, match="cross a revolute"):
        decode(e, c)
    e = base_embodiment(c)
    e["segment_length"][3] = 0.01
    with pytest.raises(ValueError, match="unused"):
        decode(e, c)
    e = base_embodiment(c)
    e["sensor_active"][:] = 0
    e["sensor_segment"][:] = 0
    e["sensor_fraction"][:] = 0
    assert decode(e, c).sensors == ()


@pytest.mark.parametrize(
    "key,index",
    [
        ("segment_radius_start", 1),
        ("tendon_route_start", (0, 0)),
        ("sensor_fraction", 0),
        ("segment_length", 3),  # An unused field must not lose its imaginary part either.
    ],
)
def test_complex_design_values_are_rejected_without_casting(key, index):
    config = Config(observation=ObservationConfig(mode="pose_sensors"))
    design = base_embodiment(config)
    design[key] = design[key].astype(complex)
    design[key][index] += 0.002j
    with pytest.raises(ValueError, match=f"finite real values: {key}"):
        decode(design, config)
    assert design[key][index].imag == 0.002


def advance(task, *, steps=1, height=0.2, table=False, robot=True, valid=True, error=0, speed=0):
    for _ in range(steps):
        task.advance(
            0.1,
            np.array([True]),
            height=np.array([height]),
            table_support=np.array([table]),
            robot_support=np.array([robot]),
            workspace=np.array([True]),
            position_error=np.array([error]),
            orientation_error=np.zeros(1),
            linear_speed=np.array([speed]),
            angular_speed=np.zeros(1),
            valid=np.array([valid]),
        )


def test_hold_throw_interruption_release_and_numerical_failure():
    t = TaskState(1, TaskConfig(hold_duration=0.3, placement_duration=0.2, kind="pick_place"))
    t.reset(np.array([True]), np.array([0.05]))
    advance(t, steps=4, robot=False)  # Throw cannot qualify.
    assert not t.lift_confirmed[0]
    assert t.maximum_lift[0] == pytest.approx(0.15)
    advance(t, steps=2)
    advance(t, height=0.05)
    advance(t, steps=2)
    assert not t.lift_confirmed[0]
    advance(t)
    assert t.lift_confirmed[0]
    advance(t, steps=3, table=True)
    assert not t.success[0]  # Still grasped.
    advance(t, steps=3, table=True, robot=False, speed=1)
    assert not t.success[0]
    advance(t, steps=2, table=True, robot=False)
    assert t.success[0]
    t.reset(np.array([True]), np.array([0.05]))
    assert t.maximum_lift[0] == 0
    advance(t, valid=False)
    assert t.numerical_error[0] and t.done()[1][0] and not t.success[0]


def test_work_is_positive_per_actuator_and_failure_has_full_time():
    metrics = Metrics(1)
    metrics.advance(0, [2, -2], 0.5, np.array([4]), 3)
    assert metrics.positive_work[0] == metrics.absorbed_work[0] == 1
    task = TaskState(1, TaskConfig())
    assert task.completion_time[0] == task.config.horizon
    assert metrics.score(task, Config().objective)[0] == -1


@pytest.mark.parametrize("horizon", [15, 15.0])
def test_completion_time_preserves_fractional_seconds(horizon):
    task = TaskState(2, TaskConfig(horizon=horizon))
    task.reset(np.ones(2, bool), np.zeros(2))
    for _ in range(2500):
        task.advance(
            0.001,
            np.ones(2, bool),
            height=np.full(2, 0.1),
            table_support=np.zeros(2, bool),
            robot_support=np.array([True, False]),
            workspace=np.ones(2, bool),
            position_error=np.zeros(2),
            orientation_error=np.zeros(2),
            linear_speed=np.zeros(2),
            angular_speed=np.zeros(2),
            valid=np.ones(2, bool),
        )
    assert task.success.tolist() == [True, False]
    np.testing.assert_allclose(task.completion_time, [2.5, 15])
    np.testing.assert_allclose(Metrics(2).score(task, Config().objective), [1 - 0.1 * 2.5 / 15, -1])
    task.reset(np.array([True, False]), np.zeros(2))
    np.testing.assert_array_equal(task.completion_time, [15, 15])


def test_sensor_history_delay_and_reset_isolation():
    c = small_config(observation=ObservationConfig(mode="pose_sensors", history=2, latency_steps=1))
    d = [decode(base_embodiment(c), c)] * 2
    b = SensorBuffer(2, c)
    rngs = [np.random.default_rng(1), np.random.default_rng(2)]
    measurement = [np.array([[0.1, 0, 0, 0, 0, 0, 1]])] * 2
    b.update(measurement, d, np.array([0.0, 0.0]), rngs, np.ones(2, bool))
    assert not b.read(np.zeros(2))["sensor_mask"].any()
    b.update(measurement, d, np.array([0.02, 0.02]), rngs, np.ones(2, bool))
    assert b.read(np.full(2, 0.02))["sensor_age"][0, 0, 0] == 0.02
    saved = b.poses[1].copy()
    b.reset(np.array([True, False]))
    np.testing.assert_array_equal(b.poses[1], saved)
    assert not b.valid[0].any()


@pytest.mark.parametrize("mode", ["configuration", "pose_sensors"])
def test_contact_batch_reset_topology_and_autoreset(mode, monkeypatch):
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    c = small_config(observation=ObservationConfig(mode=mode))
    device = os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    env = ContinuumManipulationVectorEnv(c, num_envs=2, device=device)
    ref = ContinuumManipulationVectorEnv(c, num_envs=1, device=device)
    obs, rejected, _ = env.reset(seed=[4, 5])
    ref.reset(seed=[5])
    assert not rejected.any() and env.observation_space.contains(obs)
    assert env.backend.gvs.instance_count == 2
    assert env.backend.solver._pipeline.deterministic
    actions = np.zeros((2, 11))
    actions[:, :4] = [0.2, 0.1, 0.1, 0.1]
    env.step(actions)
    # Identical worlds must remain aligned through the first table contact.
    np.testing.assert_allclose(
        env._last_observation["object_pose"][0],
        env._last_observation["object_pose"][1],
        atol=1e-10,
        rtol=0,
    )
    ref.step(actions[1:])
    before = deepcopy(env._last_observation)
    changed = sample_valid_embodiment(c, 2)
    import envs.continuum_manipulation.vector_env as runtime

    def failed_build(*args, **kwargs):
        raise RuntimeError("model construction failed")

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "ManipulationBatch", failed_build)
        with pytest.raises(RuntimeError, match="model construction"):
            env.reset(options={"reset_mask": np.array([True, False])}, embodiment=[changed, None])
    assert env.ready.tolist() == [False, True]
    obs, rejected, _ = env.reset(
        options={"reset_mask": np.array([True, False])}, embodiment=[changed, None]
    )
    assert not rejected.any()
    for k in obs:
        np.testing.assert_array_equal(obs[k][1], before[k][1])
    actual = env.step(actions)
    expected = ref.step(actions[1:])
    for k in actual[0]:
        np.testing.assert_allclose(actual[0][k][1], expected[0][k][0], atol=1e-5, rtol=1e-5)
    assert actual[3][1]
    reset = env.step(actions)
    assert reset[1][1] == 0 and not reset[2][1] and not reset[3][1]
    if mode == "pose_sensors":
        assert not any(k.startswith(("q_", "qd_", "base_")) for k in reset[0])
        assert "q" not in reset[4]
    invalid = deepcopy(changed)
    invalid["segment_length"][0] = -1
    _, rejected, _ = env.reset(
        options={"reset_mask": np.array([True, False])}, embodiment=[invalid, None]
    )
    assert rejected.tolist() == [True, False]
    with pytest.raises(RuntimeError):
        env.step(actions)
    env.close()
    ref.close()


def test_joint_boundary_sensors_and_tendon_virtual_work():
    pytest.importorskip("newton_cosserat")
    import jax.numpy as jnp

    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    c = small_config(observation=ObservationConfig(mode="pose_sensors"))
    c = replace(c, morphology=replace(c.morphology, max_segments=2))
    e = base_embodiment(c, num_segments=1)
    e["segment_kind"][1] = 2
    e["segment_density"][1] = c.morphology.density
    e["section_aspect_ratio"][1] = 1
    e["segment_length"][1] = 0.03
    e["segment_radius_start"][1] = e["segment_radius_end"][1] = 0.01
    e["connection_kind"][1] = 1
    e["connection_axis"][1] = 1
    e["joint_stiffness"][1] = c.morphology.joint_stiffness
    e["joint_damping"][1] = c.morphology.joint_damping
    e["sensor_active"][:] = 0
    e["sensor_segment"][:] = 0
    e["sensor_fraction"][:] = 0
    e["sensor_active"][:3] = 1
    e["sensor_segment"][:3] = [0, 1, 0]
    e["sensor_fraction"][:3] = [1, 0, 0.37]
    e["tendon_route_end"][0] = [0.001, 0.004]
    b = ManipulationBatch([decode(e, c)], c, os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"))
    robot = b.robots[0]
    q = np.zeros(robot.num_coordinates)
    jointmap = np.asarray(robot.active_dof_map_blocks[1, 0])
    q += jointmap[0] * 0.4
    b.state.gvs.q.assign(q)
    actual = b.sensor_poses()[0]
    from scipy.spatial.transform import Rotation

    angle = (
        Rotation.from_quat(actual[0, 3:]).inv() * Rotation.from_quat(actual[1, 3:])
    ).magnitude()
    assert angle == pytest.approx(0.4, abs=1e-8)
    np.testing.assert_allclose(actual[0, :3], actual[1, :3], atol=1e-10)
    independent = np.asarray(
        robot.forward_kinematics(jnp.asarray(q), jnp.asarray(0.037), backend="jax")
    )
    np.testing.assert_allclose(actual[2, :3], independent[:3, 3], atol=1e-9)
    b.control.gvs.u.assign(np.ones(4))
    b.gvs.actuation.evaluate(b.state.gvs.q, b.control.gvs.u, cache_geometry=True)
    matrix = b.gvs.actuation._views["restart_matrix"][0].numpy()[0]
    # Excite all strains and the hinge; include a route whose offsets vary along its span.
    direction = np.random.default_rng(0).normal(size=q.size) * 0.1
    delta = 1e-5
    actuators = robot.actuators
    for i, actuator in enumerate(actuators):
        plus = actuator.path_lengths(robot, jnp.asarray(q + delta * direction))
        minus = actuator.path_lengths(robot, jnp.asarray(q - delta * direction))
        derivative = float((plus - minus)[0] / (2 * delta))
        assert matrix[:, i] @ direction == pytest.approx(-derivative, abs=1e-7)


def test_franka_attachment_and_homogeneous_rigid_participant():
    asset_directory = os.environ.get("CONTINUUM_FRANKA_ASSETS")
    if not asset_directory:
        pytest.skip("set CONTINUUM_FRANKA_ASSETS to a prepared USD cache")
    pytest.importorskip("newton_cosserat")
    import warp as wp

    from envs.continuum_manipulation.arm_catalog import HOME
    from envs.continuum_manipulation.config import RobotSetupConfig
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    home = HOME.copy()
    home[0] = 0.1
    c = small_config(robot=RobotSetupConfig(True, asset_directory, tuple(home)))
    env = ContinuumManipulationVectorEnv(
        c, num_envs=2, device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    )
    env.reset(seed=1, embodiment=[base_embodiment(c), sample_valid_embodiment(c, 2)])
    b = env.backend
    np.testing.assert_allclose(b.initial["joint_q"][b.arm_q[0]], home, atol=1e-6)
    assert len(b.arm_q[0]) == len(b.arm_q[1]) == 7
    action = b.commands.copy()
    action[:, :4] = [0.2, 0.1, 0.1, 0.1]
    _, _, _, _, info = env.step(action)
    assert not info["numerical_error"].any()
    bodies = b.state.body_q.numpy()
    q = b.state.gvs.q.numpy()
    for i in range(2):
        ids = np.flatnonzero(b.body_world == i)[:7]
        tool = wp.transform(bodies[ids[-1], :3], bodies[ids[-1], 3:]) * wp.transform(
            (0, 0, 0.107), wp.quat_identity()
        )
        base = q[b.q_offsets[i] : b.q_offsets[i] + 7]
        np.testing.assert_allclose(base[4:7], list(wp.transform_get_translation(tool)), atol=2e-3)
    reference = ContinuumManipulationVectorEnv(c, num_envs=2, device=env.device)
    reference.reset(seed=1, embodiment=deepcopy(env.designs))
    reference.step(action)
    env.reset(
        options={"reset_mask": np.array([True, False])},
        embodiment=[sample_valid_embodiment(c, 9), None],
    )
    actual = env.step(action)[0]
    expected = reference.step(action)[0]
    for key in actual:
        np.testing.assert_allclose(actual[key][1], expected[key][1], atol=2e-5, rtol=2e-5)
    reference.close()
    env.close()


def test_five_segment_endpoint_uses_compiled_model_arclength():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    c = replace(
        small_config(),
        morphology=MorphologyConfig(max_segments=5, tendon_capacity=20),
        observation=ObservationConfig(mode="pose_sensors"),
    )
    design = base_embodiment(c, num_segments=5)
    design["segment_length"][:5] = [0.08, 0.08, 0.1, 0.1, 0.1]
    design["sensor_segment"][0] = 4
    design["sensor_fraction"][0] = 1
    # Python and the source model sum these lengths differently at the last
    # bit. Passing the Python sum previously rejected the endpoint as outside.
    batch = ManipulationBatch(
        [decode(design, c)], c, os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    )
    curve = batch.render_geometry()[0]
    np.testing.assert_allclose(curve[-1] - curve[0], [0, 0, 0.46], atol=1e-8)
    np.testing.assert_allclose(batch.sensor_poses()[0][0, :3], curve[-1], atol=1e-10)


def test_franka_drives_settle_without_spurious_mount_or_shoulder_loads():
    asset_directory = os.environ.get("CONTINUUM_FRANKA_ASSETS")
    if not asset_directory:
        pytest.skip("set CONTINUUM_FRANKA_ASSETS to a prepared USD cache")
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.arm_catalog import EFFORT
    from envs.continuum_manipulation.config import RobotSetupConfig
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    # Horizontal tool pose above the table. The authored shoulder housings
    # overlap here unless the arm's link1/link3 exclusion is respected.
    home = (0.4143483, 0.7235586, -0.7035399, -2.1727879, 1.5871783, 1.1047231, -2.7959652)
    c = small_config(robot=RobotSetupConfig(True, asset_directory, home))
    c = replace(
        c,
        scene=replace(c.scene, object_pose=(0.7, 0.4, 0.0), settle_time=0),
        task=replace(c.task, horizon=0.5),
    )
    env = ContinuumManipulationVectorEnv(c, device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"))
    env.reset(seed=1)
    b = env.backend
    action = b.commands.copy()
    for _ in range(25):
        obs, _, _, _, info = env.step(action)
        assert not info["numerical_error"].any()
        assert np.all(np.abs(b.last_arm_torques) <= EFFORT + 1e-4)
    assert not info["arm_saturation_time"].any()
    assert np.max(np.abs(obs["arm_q"][0] - home)) < 0.12
    assert np.max(np.abs(obs["arm_qd"][0])) < 0.05
    assert info["absorbed_work"][0] < 5
    env.close()


def test_loaded_robot_contact_and_overflow_are_explicit(monkeypatch):
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    c = small_config()
    c = replace(
        c,
        scene=replace(c.scene, object_height=0.03, object_pose=(0.021, 0, 0.0), settle_time=0),
    )
    b = ManipulationBatch(
        [decode(base_embodiment(c), c)],
        c,
        os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"),
    )
    _, valid = b.step(np.array([True]))
    _, _, load = b.contacts()
    assert valid[0] and b.robot_contacts[0] and load[0] > 0 and np.isfinite(b.slip_speed).all()
    np.testing.assert_allclose(b.object_contact_loads.sum(axis=1), load)
    assert b.object_contact_loads[0, 1] > 0
    original_step = b.solver.step

    def overflow_after_successful_solve(*args, **kwargs):
        original_step(*args, **kwargs)
        contacts = b.solver.contacts
        contacts.rigid_contact_count.assign([contacts.rigid_contact_shape0.shape[0] + 1])

    before = b.capture()
    with monkeypatch.context() as patch:
        patch.setattr(b.solver, "step", overflow_after_successful_solve)
        _, valid = b.step(np.array([True]))
    assert b.last_status[0] == 0 and not valid[0]
    assert b.failure_reason[0] == "contact_capacity_exceeded"
    np.testing.assert_array_equal(b.capture()["q"], before["q"])
    from envs.continuum_manipulation.vector_env import ContinuumManipulationVectorEnv

    c = replace(
        c,
        scene=replace(c.scene, settle_time=0.03, object_pose=(0.24, 0, 0.0)),
        physics=replace(c.physics, contact_capacity=1),
    )
    env = ContinuumManipulationVectorEnv(c, device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"))
    env.reset(seed=1)
    _, _, _, truncated, info = env.step(np.zeros((1, 11)))
    assert truncated[0] and info["numerical_error"][0] and info["evaluation_score"][0] == -1
    assert info["numerical_failure_reason"][0] == "contact_capacity_exceeded"


def test_public_presets_and_single_adapter():
    import codesign_gym

    for task in ("LiftFixed", "LiftVaried", "PickPlace"):
        for mode in ("State", "Sensors"):
            env, _ = codesign_gym.make_vec("ContinuumManipulation-" + task + mode, 1)
            assert env.config.observation.mode == (
                "configuration" if mode == "State" else "pose_sensors"
            )
            assert env.config.task.kind == ("pick_place" if task == "PickPlace" else "lift")
            assert env.config.task.varied_start == (task != "LiftFixed")
            assert env.config.physics.collision_spacing == 0.005
            assert env.config.scene.object_height == 0.19
            assert env.config.scene.object_mass is None
            assert env.config.scene.object_shell_thickness == 0.002
            assert env.config.scene.object_density == 1220
            env.close()
    pytest.importorskip("newton_cosserat")
    env, design = codesign_gym.make(
        "ContinuumManipulation-LiftFixedState",
        config=small_config(),
        device=os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"),
    )
    obs, rejected, _ = env.reset(seed=10, embodiment=design)
    assert not rejected and obs["object_pose"].shape == (7,)
    assert len(env.step(np.zeros(11))) == 5
    env.close()


@pytest.mark.parametrize("spacing", [0.005, 0.002])
def test_refined_capsules_filter_mount_overlap_and_retain_distal_table_contact(spacing):
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    c = replace(small_config(), physics=PhysicsConfig(collision_spacing=spacing))
    design = base_embodiment(c)
    design["segment_length"][0] = 0.04
    design["segment_radius_start"][0] = design["segment_radius_end"][0] = 0.01
    batch = ManipulationBatch([decode(design, c)], c, "cpu")
    shapes = batch.mappings[0].collision_shape_indices.ravel()
    count = len(shapes)
    table = batch.table_shapes[0]
    pairs = batch.model.shape_collision_filter_pairs
    for index, shape in enumerate(shapes):
        filtered = tuple(sorted((table, int(shape)))) in pairs
        assert filtered == (index * 0.04 / count <= 0.01 + 1e-12)
    _, valid = batch.step(np.ones(1, bool))
    assert valid.all()
    result = batch.solver.contact_results
    count = int(result.row_count.numpy()[0])
    a, b = result.batch.shape0.numpy()[0, :count], result.batch.shape1.numpy()[0, :count]
    table_rod = ((a == table) & np.isin(b, shapes)) | ((b == table) & np.isin(a, shapes))
    forces = np.linalg.norm(result.row_force.numpy()[0, :count], axis=1)
    assert np.max(forces[table_rod], initial=0) < 1e-6
