"""Geometry, pose sampling, and packed observation/contact regressions."""

import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from envs.continuum_manipulation.config import Config, MorphologyConfig, SceneConfig, TaskConfig
from envs.continuum_manipulation.embodiment import base_embodiment, decode
from envs.continuum_manipulation.metrics import material_metrics


def test_scene_poses_and_independent_goal_yaw():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.scene import sample_scene

    config = Config(
        scene=SceneConfig(
            object_pose=(0.2, 0.1, 0.7),
            goal_pose=(0.2, 0.4, -0.9),
            start_half_width=(0, 0, 0),
            goal_half_width=(0, 0, 0),
        ),
        task=TaskConfig(kind="pick_place", varied_start=True),
    )
    start, goal = sample_scene(np.random.default_rng(1), config)
    np.testing.assert_allclose(start, [0.2, 0.1, 0.7])
    np.testing.assert_allclose(goal, [0.2, 0.4, -0.9])
    random_yaw = replace(
        config,
        scene=replace(config.scene, start_half_width=(0, 0, 0.1), goal_half_width=(0, 0, 0.2)),
    )
    samples = [sample_scene(np.random.default_rng(seed), random_yaw) for seed in range(20)]
    assert all(abs(a[2] - 0.7) <= 0.1 and abs(b[2] + 0.9) <= 0.2 for a, b in samples)
    assert np.std([b[2] - a[2] for a, b in samples]) > 0.05
    with pytest.raises(ValueError, match="x, y, yaw"):
        replace(config, scene=replace(config.scene, object_pose=(0.2, 0.1)))


def test_non_circular_volume_and_route_validation():
    c = Config(morphology=MorphologyConfig(max_segments=1))
    design = base_embodiment(c)
    design["section_kind"][0] = 1
    design["section_aspect_ratio"][0] = 0.8
    rectangle = decode(design, c).design
    segment = rectangle.segments[0]
    # Independent Simpson integration is exact for this quadratic tapered area.
    a, b, length = segment.radius_start, segment.radius_end, segment.length
    volume = length / 6 * 4 * 0.8 * (a * a + 4 * ((a + b) / 2) ** 2 + b * b)
    assert material_metrics(rectangle, c.morphology.density)["backbone_mass"] == pytest.approx(
        volume * c.morphology.density
    )
    # A rectangle's corner lies outside an ellipse with the same half extents.
    design["tendon_route_start"][0] = (0.009, 0.007)
    design["tendon_route_end"][0] = (0.009, 0.007)
    decode(design, c)
    design["section_kind"][0] = 2
    with pytest.raises(ValueError, match="section"):
        decode(design, c)


def test_mixed_sections_and_cached_coordinate_maps():
    pytest.importorskip("newton_cosserat")
    import newton

    from envs.continuum_manipulation.observations import ConfigurationMap
    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    c = Config(
        morphology=MorphologyConfig(max_segments=2),
        scene=SceneConfig(
            object_kind="cylinder",
            object_height=0.12,
            object_mass=0.05,
            object_shell_thickness=None,
            settle_time=0,
        ),
    )
    designs = []
    for kind in range(3):
        e = base_embodiment(c)
        e["section_kind"][[0, 1]] = kind
        e["section_aspect_ratio"][[0, 1]] = (1, 0.8, 1.2)[kind]
        if kind:
            e["connection_kind"][1] = 1
            e["connection_axis"][1] = kind - 1
            e["joint_stiffness"][1] = c.morphology.joint_stiffness
            e["joint_damping"][1] = c.morphology.joint_damping
        designs.append(decode(e, c))
    batch = ManipulationBatch(designs, c, os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"))
    shape_types = batch.model.shape_type.numpy()
    for mapping, expected in zip(
        batch.mappings, (newton.GeoType.CAPSULE, newton.GeoType.BOX, newton.GeoType.CONVEX_MESH)
    ):
        assert np.all(shape_types[mapping.collision_shape_indices.ravel()] == expected)
    assert batch.gvs.instance_count == 3
    q = np.linspace(-0.02, 0.02, int(batch.q_offsets[-1]))
    v = np.linspace(-0.03, 0.03, int(batch.v_offsets[-1]))
    batch.state.gvs.q.assign(q)
    batch.state.gvs.qd.assign(v)
    data = ConfigurationMap(batch, c.morphology.max_segments).read()
    for lane, (d, robot) in enumerate(zip(designs, batch.robots)):
        qi = q[batch.q_offsets[lane] : batch.q_offsets[lane + 1]]
        vi = v[batch.v_offsets[lane] : batch.v_offsets[lane + 1]]
        maps = np.asarray(robot.active_dof_map_blocks)
        for j, slot in enumerate(d.slots):
            np.testing.assert_allclose(data["q_soft"][lane, slot], maps[j, 1] @ qi)
            np.testing.assert_allclose(data["qd_soft"][lane, slot], maps[j, 1] @ vi)
            if d.design.segments[j].connection != "fixed":
                assert data["q_joint"][lane, slot] == pytest.approx((maps[j, 0] @ qi)[0])
    batch.restore(batch.initial, np.ones(3, bool))
    actions = np.zeros_like(batch.commands)
    actions[:, :8] = 0.1
    batch.set_actions(actions)
    np.testing.assert_allclose(batch.control.gvs.u.numpy(), 0.1)
    for _ in range(3):
        _, valid = batch.step(np.ones(3, bool))
        assert valid.all(), (batch.failure_reason.tolist(), batch.peak_contact_count.tolist())
        batch.contacts()


def test_contact_reduction_sign_sources_padding_and_slip():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.runtime_batch import ManipulationBatch

    def array(value):
        value = np.asarray(value)
        return SimpleNamespace(numpy=lambda: value)

    # Body 0 = object, 1 = backbone, 2 = arm; shape 0 = static table.
    shapes = [-1, 0, 1, 2]
    force = np.array([[[0, 0, 2], [0, 0, -3], [0, 0, 4], [99, 99, 99], [7, 7, 7]]], float)
    endpoint0 = SimpleNamespace(
        columns=array(np.full((1, 5, 1), -1)),
        jacobian=array(np.zeros((1, 5, 3, 1))),
        bias=array(np.zeros((1, 5, 3))),
    )
    endpoint1 = SimpleNamespace(
        columns=array(np.full((1, 5, 1), 0)),
        jacobian=array(np.tile([[[[1], [0], [0]]]], (1, 5, 1, 1))),
        bias=array(np.zeros((1, 5, 3))),
    )
    contacts = SimpleNamespace(
        row_force=array(force),
        row_count=array([4]),
        batch=SimpleNamespace(
            shape0=array([[0, 1, 3, -1, 2]]),
            shape1=array([[1, 2, 1, 1, 1]]),
            endpoint0=endpoint0,
            endpoint1=endpoint1,
            normal=array(np.tile([0, 0, 1], (1, 5, 1))),
        ),
    )
    batch = SimpleNamespace(
        count=1,
        object_bodies=[0],
        table_shapes=[0],
        shape_body=np.array(shapes),
        is_backbone=np.array([False, True, False, False]),
        model=SimpleNamespace(body_count=3),
        solver=SimpleNamespace(
            contact_results=contacts, sap=SimpleNamespace(velocity=array([[0.2]]))
        ),
    )
    table, robot, load = ManipulationBatch.contacts(batch)
    assert table[0] and robot[0] and batch.robot_contacts[0]
    np.testing.assert_allclose(load, [9])
    np.testing.assert_allclose(batch.object_contact_loads, [[2, 3, 4]])
    np.testing.assert_allclose(batch.object_contact_forces[0, :, 2], [2, 3, 4])
    np.testing.assert_allclose(batch.slip_speed, [0.2])


def test_native_renderer_reuses_viewer_and_rebuilds_on_model_change(monkeypatch):
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation import rendering

    viewers = []

    class Viewer:
        def __init__(self, **kwargs):
            self.settings = kwargs["render_settings"]
            self.closed = False
            self.frames = []
            self.models = []
            viewers.append(self)

        def set_model(self, model):
            self.model = model
            self.models.append(model)

        def set_world_offsets(self, value):
            pass

        def set_visible_worlds(self, worlds):
            self.worlds = worlds

        def set_camera(self, *args, **kwargs):
            pass

        def begin_frame(self, time):
            self.time = time

        def log_state(self, state):
            self.frames.append(state)

        def end_frame(self):
            pass

        def get_frame(self):
            return SimpleNamespace(numpy=lambda: np.zeros((2, 3, 3), dtype=np.uint8))

        def close(self):
            self.closed = True

    monkeypatch.setattr(rendering, "ViewerRTX", Viewer)
    backend = SimpleNamespace(model=SimpleNamespace(world_count=2), state=object())
    env = SimpleNamespace(
        backend=backend, render_mode="rgb_array", tasks=SimpleNamespace(time=np.array([1.2, 1.3]))
    )
    assert rendering.render(env).shape == (2, 3, 3)
    settings = viewers[0].settings
    assert settings["omni:rtx:quality"] == ("int", 100)
    assert settings["omni:rtx:quality:minSpp"] == ("int", 192)
    assert settings["omni:rtx:pt:samplesPerPixel"] == ("uint", 128)
    assert settings["omni:rtx:pt:samplesPerIteration"] == ("int", 32)
    assert settings["omni:rtx:pt:denoising:enabled"] == ("bool", True)
    assert settings["omni:rtx:pt:denoising:optix:temporal"] == ("bool", False)
    rendering.render(env)
    assert len(viewers) == 1 and viewers[0].frames == [backend.state, backend.state]
    backend.model = SimpleNamespace(world_count=2)
    rendering.render(env)
    assert viewers[0].closed and len(viewers) == 2
    assert viewers[1].frames == [backend.state]
    env._renderer.frame(backend.state, lane=1)
    assert viewers[1].worlds == [1] and len(viewers[1].models) == 2
    env._renderer.frame(backend.state, lane=1)
    assert len(viewers[1].models) == 2
    env._renderer.frame(backend.state, lane=0)
    assert viewers[1].worlds == [0] and len(viewers[1].models) == 3
    with pytest.raises(ValueError, match="lane"):
        env._renderer.frame(backend.state, lane=2)
    env._renderer.close()
