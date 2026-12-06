"""filament_3d render mode for Racing: walls from the occupancy map, the design -> car mapping (no GPU), the 2D fallback, and render
smoke tests (skipped without a Filament context)."""

import warnings

import numpy as np
import pytest

import codesign_gym as cg
from core import render3d
from envs.f1tenth import render3d as r3


def _unwrap(env):
    t = env
    while not hasattr(t, "_scenes3d"):
        t = t.env
    return t


def test_simplify_keeps_corners_drops_collinear():
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2]], float)
    np.testing.assert_allclose(r3._simplify(pts, 1e-6), [[0, 0], [3, 0], [3, 2]])


def test_walls_cover_the_occupied_cells():
    wall = np.zeros((40, 60), bool)
    wall[20, 10:50] = True                                           # one straight wall, 40 cells along x at row 20
    res, ox, oy = 0.05, -1.0, 2.0
    P = r3.wall_prims(wall, res, ox, oy)
    assert 2 <= len(P) <= 8                                          # a contour on each side, a few segments each
    xs = [p.pos[0] for p in P]
    ys = [p.pos[1] for p in P]
    assert min(xs) > ox + 8 * res and max(xs) < ox + 52 * res
    assert all(abs(y - (oy + 20 * res)) < 3 * res for y in ys)        # boxes reach into the wall from each outline
    assert all(abs(p._s[2] - r3.WALL_HEIGHT / 2) < 1e-9 and abs(p.pos[2] - r3.WALL_HEIGHT / 2) < 1e-9 for p in P)
    ext = [p.pos[0] + p.R[0, 0] * p._s[0] for p in P] + [p.pos[0] - p.R[0, 0] * p._s[0] for p in P]
    assert min(ext) < ox + 10.5 * res and max(ext) > ox + 48.5 * res   # walls reach both ends of the occupied run


def test_design_cues_are_monotone_over_the_bounds():
    assert r3.tyre_half_width(1) > r3.tyre_half_width(0)
    assert np.all(r3.engine_half(1) > r3.engine_half(0))
    assert r3.ballast_x(0) == -r3.BALLAST_RANGE and r3.ballast_x(1) == r3.BALLAST_RANGE
    assert r3.grip_rgba(0) != r3.grip_rgba(1)
    lo, hi = np.zeros(5), np.full(5, 2.0)
    np.testing.assert_allclose(r3.design_u([-1, 0, 1, 2, 3], lo, hi), [0, 0, 0.5, 1, 1])


def test_car_prims_follow_design_and_pose():
    u = np.array([0.0, 1.0, 0.0, 0.5, 1.0])
    psi = 0.7
    P = r3.car_prims(3.0, -2.0, psi, 0.0, u)
    tyres = [p for p in P if p.t == "cyl" and abs(p._s[0] - r3.WHEEL_R) < 1e-9]
    widths = sorted(round(p._s[1], 6) for p in tyres)
    assert widths == sorted([round(r3.tyre_half_width(1.0), 6)] * 2 + [round(r3.tyre_half_width(0.0), 6)] * 2)
    body = P[0]
    assert tuple(body.rgba) == r3.grip_rgba(0.0)
    np.testing.assert_allclose(body.pos[:2], [3.0, -2.0], atol=1e-9)
    ballast = [p for p in P if tuple(p.rgba) == r3.C_BALLAST]
    assert len(ballast) == 2
    fwd = np.array([np.cos(psi), np.sin(psi)])
    for b in ballast:
        np.testing.assert_allclose((b.pos[:2] - [3.0, -2.0]) @ fwd, r3.ballast_x(1.0), atol=1e-9)


def test_mode_is_registered():
    env, _ = cg.make_vec("Racing-Levine", num_envs=1, render_mode="filament_3d")
    assert "filament_3d" in env.metadata["render_modes"]


def test_fallback_to_2d_with_one_warning(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env, _ = cg.make_vec("Racing-Levine", num_envs=2, render_mode="filament_3d")
    env.reset(seed=0)
    ref, _ = cg.make_vec("Racing-Levine", num_envs=1, render_mode="rgb_array")
    ref.reset(seed=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        frames = env.render()
        env.render(env_idx=1)
    assert sum(issubclass(x.category, RuntimeWarning) and "filament_3d" in str(x.message) for x in w) == 1
    assert len(frames) == 2 and frames[0].shape == ref.render(env_idx=0).shape


needs_filament = pytest.mark.skipif(not render3d.filament_available(), reason="no Filament context (mujoco.mjrf + Vulkan/OpenGL)")


@needs_filament
def test_filament_frames_shape_not_blank():
    env, _ = cg.make_vec("Racing-Levine", num_envs=2, render_mode="filament_3d")
    env.reset(seed=3)
    for _ in range(3):
        env.step(np.zeros((2, 2), np.float32))
    a = env.render()
    b = env.render(env_idx=1)
    assert len(a) == 2 and a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8
    assert a[0].std() > 5.0
    diff = np.abs(a[1].astype(int) - b.astype(int))
    assert diff.mean() < 1.0 and (diff > 8).mean() < 0.002


@needs_filament
def test_filament_new_design_shows_next_frame():
    env, base = cg.make_vec("Racing-Levine", num_envs=1, render_mode="filament_3d")
    env.reset(seed=0)
    f0 = env.render(env_idx=0)
    hi = np.asarray(env.embodiment_space.high)[None]
    env.step(np.zeros((1, 2), np.float32), embodiment=hi)            # transition-level design change
    f1 = env.render(env_idx=0)
    assert np.abs(f1.astype(int) - f0.astype(int)).mean() > 0.5
    assert len(_unwrap(env)._scenes3d) == 1
