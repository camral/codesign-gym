"""Verify the Co-Design Gym adapter, using real heterogeneous GVS dynamics."""

import os
from dataclasses import replace

import numpy as np
import pytest

from envs.continuum_manipulation.morphology import Design, Segment, Tendon, demo_designs


def test_tendon_boundaries_and_joint_crossings():
    design = demo_designs()[2]
    design.validate()  # Both upstream and downstream boundary anchors are valid.
    with pytest.raises(ValueError, match="cross a revolute"):
        replace(design, tendons=(Tendon(0, 3, (0.004, 0)),)).validate()
    with pytest.raises(ValueError, match="inside"):
        replace(design, tendons=(Tendon(0, 1, (0.02, 0)),)).validate()
    with pytest.raises(ValueError, match="root"):
        Design((Segment(0.05, connection="revolute_y"),), (Tendon(0, 1, (0.004, 0)),)).validate()


def test_native_batch_matches_independent_worlds_and_partial_reset():
    pytest.importorskip("newton_cosserat")
    from envs.continuum_manipulation.backend import ContinuumSoftRobotBatch

    device = os.environ.get("CONTINUUM_TEST_DEVICE", "cpu")
    designs = demo_designs()
    batch = ContinuumSoftRobotBatch(designs, device=device)
    refs = [ContinuumSoftRobotBatch([d], device=device) for d in designs]
    np.testing.assert_array_equal(np.diff(batch.coordinate_offsets), [18, 36, 37])
    np.testing.assert_array_equal(np.diff(batch.actuator_offsets), [2, 3, 4])
    assert batch.model.world_count == batch.solver.instance_count == 3
    assert batch.state.gvs.q.ndim == 1
    assert batch.state.gvs.q.size == 91  # Packed, not padded to 3 * 37.
    initial = batch.snapshot()
    np.testing.assert_allclose(
        initial["tip_pose"][:, :3], [[0, 0, 0.08], [0, 0, 0.11], [0, 0, 0.11]], atol=1e-7
    )
    tensions = [[0.4, 0.1], [0.3, 0.1, 0.2], [0.2, 0.1, 0.3, 0.1]]
    batch.set_tensions(tensions)
    for ref, command in zip(refs, tensions):
        ref.set_tensions([command])

    def compare():
        actual = batch.snapshot()
        for i, ref in enumerate(refs):
            expected = ref.snapshot()
            for field in ("q", "qd", "tip_pose", "time"):
                np.testing.assert_allclose(
                    actual[field][i], expected[field][0], rtol=1e-7, atol=2e-9
                )
        return actual

    for _ in range(2):
        batch.step(10)
        for ref in refs:
            ref.step(10)
        final = compare()
    assert all(np.linalg.norm(q) > 1e-7 for q in final["q"])
    hinge_coordinates = np.asarray(batch.robots[2].active_dof_map_blocks[2, 0]) @ final["q"][2]
    assert np.linalg.norm(hinge_coordinates) > 1e-9
    assert np.max(np.abs(final["tip_pose"][:, :2])) > 1e-6
    commands = batch.control.gvs.u.numpy().copy()
    for invalid in ([[0.1], *tensions[1:]], [[-1, 0], *tensions[1:]], [[np.nan, 0], *tensions[1:]]):
        with pytest.raises(ValueError):
            batch.set_tensions(invalid)
        np.testing.assert_array_equal(batch.control.gvs.u.numpy(), commands)
    with pytest.raises(ValueError):
        batch.reset([1, 0, 0])

    batch.reset([False, True, False])
    refs[1].reset()
    reset = compare()
    for i in (0, 2):
        for field in ("q", "qd", "tip_pose", "time"):
            np.testing.assert_array_equal(reset[field][i], final[field][i])
    np.testing.assert_array_equal(reset["q"][1], initial["q"][1])
    np.testing.assert_array_equal(batch.control.gvs.u.numpy()[2:5], 0)
    batch.step(10)
    for ref in refs:
        ref.step(10)
    compare()
