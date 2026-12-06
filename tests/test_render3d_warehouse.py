"""filament_3d render mode for Warehouse: the state -> scene mapping (no GPU), the 2D fallback, and render smoke tests (skipped
without a Filament context)."""

import warnings

import numpy as np
import pytest

pytest.importorskip("jumanji")

import codesign_gym as cg
from core import render3d
from envs.robot_warehouse import render3d as wh3d

GOALS = np.array([[1, 3], [2, 3]])          # (col, row) like the generator's goals


def _racks(prims):
    """Goods blocks (one per rack)."""
    return [p for p in prims if p.t == "box" and np.allclose(p._s, np.array(wh3d.RACK_GOODS[0]) * wh3d.S)]


def _bots(prims):
    return [p for p in prims if p.t == "cyl" and np.isclose(p._s[0], 0.38 * wh3d.S)]


def test_racks_on_shelf_cells_with_requested_colour():
    shelf_rc = np.array([[0, 0], [1, 2], [3, 1]])
    prims = wh3d.build(4, 4, GOALS, shelf_rc, np.array([True, False, True]), np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool))
    racks = _racks(prims)
    assert len(racks) == 3
    want = np.array([wh3d.cell_xy(r, c, 4) for r, c in shelf_rc]) * wh3d.S
    np.testing.assert_allclose([p.pos[:2] for p in racks], want)
    assert [tuple(p.rgba) == wh3d.C_REQ for p in racks] == [True, False, True]


def test_goal_cells_and_grid_lines():
    prims = wh3d.build(5, 7, GOALS, np.zeros((0, 2)), np.zeros(0, bool), np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool))
    goals = [p for p in prims if tuple(p.rgba) == wh3d.C_GOAL]
    np.testing.assert_allclose(sorted(tuple(p.pos[:2]) for p in goals), sorted(tuple(wh3d.cell_xy(r, c, 5) * wh3d.S) for c, r in GOALS))
    assert sum(tuple(p.rgba) == wh3d.C_LINE for p in prims) == (5 + 1) + (7 + 1)


def test_robots_colour_heading_and_carried_rack_lifted():
    agent_rc, carry = np.array([[1, 1], [2, 3]]), np.array([True, False])
    prims = wh3d.build(4, 4, GOALS, np.array([[1, 1], [0, 3]]), np.array([True, True]), agent_rc, np.array([1, 0]), carry)
    bots = _bots(prims)
    assert [tuple(p.rgba) for p in bots] == [wh3d.C_CARRY, wh3d.C_BOT]
    np.testing.assert_allclose([p.pos[:2] for p in bots], np.array([wh3d.cell_xy(r, c, 4) for r, c in agent_rc]) * wh3d.S)
    racks = _racks(prims)
    assert racks[0].pos[2] - racks[1].pos[2] == pytest.approx(wh3d.LIFT * wh3d.S)   # the rack on the carrying robot is lifted
    bars = [p for p in prims if p.t == "box" and np.allclose(p._s, np.array([0.16, 0.04, 0.012]) * wh3d.S)]
    assert bars[0].pos[0] > bots[0].pos[0] and np.isclose(bars[1].pos[1] - bots[1].pos[1], 0.19 * wh3d.S)   # right, up


@pytest.mark.parametrize("env_id", ["Warehouse-Small", "Warehouse-Medium", "Warehouse-Congested"])
def test_pool_fits_a_full_layout(env_id):
    env, _ = cg.make_vec(env_id, num_envs=1)
    g = env._gen
    h, w = g.grid_size
    n = g.max_shelves
    rc = np.array([[i // w, i % w] for i in range(n)])
    prims = wh3d.build(h, w, np.asarray(g.goals), rc, np.ones(n, bool), rc[: env.num_agents], np.zeros(env.num_agents), np.ones(env.num_agents, bool))
    pool = wh3d.pool_counts(h, w, len(np.asarray(g.goals)), n, env.num_agents)
    assert all(sum(p.t == t for p in prims) <= pool[t] for t in pool)


def test_mode_is_registered():
    env, _ = cg.make_vec("Warehouse-Small", num_envs=1, render_mode="filament_3d")
    assert "filament_3d" in env.metadata["render_modes"]


def test_fallback_to_2d_with_one_warning(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env, _ = cg.make_vec("Warehouse-Small", num_envs=2, render_mode="filament_3d")
    env.reset(seed=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        frames = env.render()
        env.render(env_idx=1)
    assert sum(issubclass(x.category, RuntimeWarning) and "filament_3d" in str(x.message) for x in w) == 1
    assert len(frames) == 2 and frames[0].ndim == 3 and frames[0].shape != (720, 1280, 3)


needs_filament = pytest.mark.skipif(not render3d.filament_available(), reason="no Filament context (mujoco.mjrf + Vulkan/OpenGL)")


@needs_filament
def test_filament_frames_shape_not_blank_repeatable():
    env, _ = cg.make_vec("Warehouse-Small", num_envs=2, render_mode="filament_3d")
    env.reset(seed=0)
    env.step(env.action_space.sample())
    a = env.render()
    b = env.render(env_idx=1)
    assert len(a) == 2 and a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8 and a[0].std() > 5.0
    diff = np.abs(a[1].astype(int) - b.astype(int))
    assert diff.mean() < 1.0 and (diff > 8).mean() < 0.002  # same state -> same frame up to Filament's per-frame AO/dither noise
    env.close()


@needs_filament
def test_filament_new_layout_shows_next_frame():
    env, base = cg.make_vec("Warehouse-Small", num_envs=1, render_mode="filament_3d")
    env.reset(seed=0)
    f0 = env.render(env_idx=0)
    full = np.ones_like(np.asarray(base))
    env.reset(seed=0, embodiment=full)
    f1 = env.render(env_idx=0)
    assert np.abs(f1.astype(int) - f0.astype(int)).mean() > 1.0
    env.close()
