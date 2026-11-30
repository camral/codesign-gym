"""Check the calibrated lift regression fixture."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).parent / "fixtures/franka_lift.py"
    spec = importlib.util.spec_from_file_location("franka_lift_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_designs_keep_their_force_calibration(example):
    args = example.parse_args(
        ["--franka-assets", "unused", "--design-indices", "2", "0", "2", "--lift-path", "vertical"]
    )
    assert args.hold_force == [30.0, 26.0, 30.0]
    assert args.lift_duration == 4.0
    assert args.spacing == 0.005
    with pytest.raises(SystemExit):
        example.parse_args(["--franka-assets", "unused", "--gauss-points", "25"])
    with pytest.raises(SystemExit):
        example.parse_args(
            ["--franka-assets", "unused", "--payload", "lightweight", "--lift-path", "vertical"]
        )
    prepared = example.parse_args(
        ["--franka-assets", "unused", "--design-indices", "1", "2", "--lift-path", "prepared"]
    )
    assert prepared.hold_force == [35.0, 35.0]
    assert prepared.opening_force == 6.0
    assert prepared.lift_duration == 4.0
    np.testing.assert_array_equal(prepared.home_joints, example.HOLLOW_LIFT)
    with pytest.raises(SystemExit):
        example.parse_args(
            ["--franka-assets", "unused", "--lift-path", "prepared", "--home-joints"] + ["0"] * 7
        )
    with pytest.raises(SystemExit):
        example.parse_args(["--franka-assets", "unused", "--opening-force", "-1"])


def test_five_segment_grasp_fixture_and_feedback_use_compact_slots(example):
    from envs.continuum_manipulation.config import Config, MorphologyConfig
    from envs.continuum_manipulation.embodiment import decode

    config = Config(morphology=MorphologyConfig(max_segments=5, tendon_capacity=20))
    designs = example.designs(config)
    for design in designs:
        decoded = decode(design, config)
        assert decoded.slots == (0, 1, 2, 3, 4)
        np.testing.assert_allclose(design["segment_length"][:2], 0.08)
        np.testing.assert_allclose(design["segment_radius_start"][:2], 0.012)
        assert len(decoded.design.tendons) == 20
    env = SimpleNamespace(
        config=config,
        num_envs=3,
        designs=designs,
        single_action_space=SimpleNamespace(shape=(27,)),
        backend=SimpleNamespace(
            arm_v=[np.arange(7)],
            model=SimpleNamespace(
                joint_limit_lower=SimpleNamespace(numpy=lambda: np.full(7, -3.0)),
                joint_limit_upper=SimpleNamespace(numpy=lambda: np.full(7, 3.0)),
            ),
        ),
    )
    policy = example.FrankaLift(env)
    obs = {
        "arm_q": np.zeros((3, 7)),
        "q_soft": np.zeros((3, 5, 18)),
        "qd_soft": np.zeros((3, 5, 18)),
    }
    policy.reset()
    policy.time[:] = 0.4
    reference = policy(obs)
    for segment in (0, 1):
        policy.reset()
        policy.time[:] = 0.4
        obs["q_soft"][:] = 0
        obs["q_soft"][:, segment, 3] = 0.3
        actions = policy(obs)
        assert np.isfinite(actions).all()
        assert (
            np.linalg.norm(
                actions[:, 4 * segment : 4 * segment + 4]
                - reference[:, 4 * segment : 4 * segment + 4]
            )
            > 0
        )
        other = np.r_[np.arange(4 * segment), np.arange(4 * segment + 4, 27)]
        np.testing.assert_allclose(actions[:, other], reference[:, other])


def test_vertical_waypoints_preserve_flange_pose_between_samples(example):
    assets = os.environ.get("CONTINUUM_FRANKA_ASSETS")
    if not assets:
        pytest.skip("set CONTINUUM_FRANKA_ASSETS to a prepared USD cache")
    import newton
    from scipy.spatial.transform import Rotation

    from envs.continuum_manipulation.arm_catalog import franka_builder

    builder, tool, _ = franka_builder(assets)
    model = builder.finalize(device="cpu")
    state = model.state()
    waypoints = example.VERTICAL_LIFT
    fractions = np.linspace(0, 1, len(waypoints))
    poses = []
    for fraction in np.linspace(0, 1, 201):
        joints = np.array([np.interp(fraction, fractions, waypoints[:, j]) for j in range(7)])
        assert np.all(joints >= model.joint_limit_lower.numpy())
        assert np.all(joints <= model.joint_limit_upper.numpy())
        state.joint_q.assign(joints)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        body = state.body_q.numpy()[tool]
        rotation = Rotation.from_quat(body[3:])
        poses.append(np.r_[body[:3] + rotation.apply([0, 0, 0.107]), body[3:]])
    poses = np.array(poses)
    assert np.max(np.linalg.norm(poses[:, :2] - [0.48, -0.13], axis=1)) < 0.0002
    assert np.all(np.diff(poses[:, 2]) > 0)
    np.testing.assert_allclose(poses[[0, -1], 2], [0.16, 0.55], atol=2e-6)
    relative = Rotation.from_quat(poses[0, 3:]).inv() * Rotation.from_quat(poses[:, 3:])
    assert np.rad2deg(relative.magnitude()).max() < 0.02
