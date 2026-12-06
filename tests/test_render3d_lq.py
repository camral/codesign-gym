"""filament_3d render mode for LQStructure: the state -> scene mapping (no GPU), the 2D fallback, and render smoke tests (skipped
without a Filament context)."""

import warnings

import numpy as np
import pytest

import codesign_gym as cg
from core import render3d
from envs.lq_structure import render3d as lq3d
from envs.lq_structure.config import make_config


def _emb(n, act, sen, m=1.0, k=2.0, c=0.5):
    return dict(masses=np.full(n, m), stiffness=np.full(n, k), damping=np.full(n, c), actuators=np.array(act), sensors=np.array(sen))


def _blocks(prims):
    """The mass blocks: cubic boxes above the rail deck."""
    return [p for p in prims if p.t == "box" and np.allclose(p._s, p._s[0]) and p.pos[2] > lq3d.Z_BLK]


def test_block_positions_follow_state_and_size_follows_mass():
    cfg = make_config("lqr", n=4)
    q = np.array([0.5, -1.0, 0.0, 3.0])
    emb = _emb(4, [1, 1, 1, 1], [1, 1, 1, 1], m=0.5)
    emb["masses"] = np.array([0.5, 1.0, 1.5, 2.0])
    blocks = _blocks(lq3d.build(q, emb, cfg))
    assert len(blocks) == 4
    want = lq3d.SPACING * np.arange(1, 5) + lq3d.DISP_SCALE * np.clip(q, -lq3d.Q_CLIP, lq3d.Q_CLIP)
    np.testing.assert_allclose([b.pos[0] for b in blocks], want)
    np.testing.assert_allclose([2 * b._s[0] for b in blocks], 0.30 * emb["masses"] ** (1 / 3))


def test_actuated_red_and_sensed_domes():
    cfg = make_config("lqg", n=5)
    emb = _emb(5, [1, 0, 1, 0, 0], [0, 0, 0, 1, 1])
    blocks = _blocks(lq3d.build(np.zeros(5), emb, cfg))
    red = [tuple(b.rgba) == lq3d.C_RED for b in blocks]
    assert red == [True, False, True, False, False]
    domes = [p for p in lq3d.build(np.zeros(5), emb, cfg) if p.t == "sph" and tuple(p.rgba) == lq3d.C_TEAL and abs(p._s[0] - 0.024) < 1e-9]
    assert len(domes) == 2


def test_stiffer_springs_thicker_fewer_turns_and_damper_bore():
    cfg = make_config("lqr", n=2)
    lo, hi = cfg.stiffness_low, cfg.stiffness_high
    assert lq3d.wire_radius(hi, cfg) > lq3d.wire_radius(lo, cfg)
    assert lq3d.coil_turns(hi, cfg) < lq3d.coil_turns(lo, cfg) == lq3d.MAX_TURNS
    assert lq3d.damper_bore(cfg.damping_high, cfg) > lq3d.damper_bore(cfg.damping_low, cfg)


def test_force_arrows_only_on_actuated_and_sizes_fixed():
    cfg = make_config("qp", n=3)
    emb = _emb(3, [0, 1, 1], [1, 1, 1])
    f = lq3d.forces_per_mass(np.array([0.5, -0.2]), emb["actuators"])
    np.testing.assert_allclose(f, [0.0, 0.5, -0.2])
    sizes = {tuple(p._s) for p in lq3d.build(np.zeros(3), emb, cfg, f) if tuple(p.rgba) == lq3d.C_ARROW}
    sizes_big = {tuple(p._s) for p in lq3d.build(np.zeros(3), emb, cfg, 3 * f) if tuple(p.rgba) == lq3d.C_ARROW}
    assert sizes == sizes_big                     # arrow length = segment count, so the renderer is not rebuilt per frame
    count = lambda P: sum(tuple(p.rgba) == lq3d.C_ARROW for p in P)
    assert count(lq3d.build(np.zeros(3), emb, cfg, f)) == count(lq3d.build(np.zeros(3), emb, cfg, 0.1 * f))   # same prim count too


def test_pool_is_large_enough_at_the_extremes():
    for n in (2, 6, 10):
        cfg = make_config("qp", n=n)
        emb = _emb(n, [1] * n, [1] * n, k=cfg.stiffness_low)
        prims = lq3d.build(np.full(n, 9.0), emb, cfg, np.full(n, 99.0))
        cnt = {t: sum(p.t == t for p in prims) for t in ("box", "cyl", "cap", "sph")}
        pool = lq3d.pool_counts(n)
        assert all(cnt[t] <= pool[t] for t in cnt), (n, cnt, pool)


def test_mode_is_registered():
    venv, _ = cg.make_vec("LQStructure-LQR", num_envs=1, n=3, render_mode="filament_3d")
    assert "filament_3d" in venv.metadata["render_modes"]


def test_fallback_to_2d_with_one_warning(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    venv, _ = cg.make_vec("LQStructure-LQR", num_envs=2, n=3, render_mode="filament_3d")
    venv.reset(seed=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        frames = venv.render()
        venv.render()
    assert sum(issubclass(x.category, RuntimeWarning) and "filament_3d" in str(x.message) for x in w) == 1
    assert len(frames) == 2 and frames[0].shape == (640, 1280, 3)


def test_single_env_fallback(monkeypatch):
    from envs.lq_structure.env import LQStructureEnv

    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env = LQStructureEnv(make_config("lqr", n=3), render_mode="filament_3d")
    env.reset(seed=0)
    with pytest.warns(RuntimeWarning, match="filament_3d"):
        frame = env.render()
    assert frame.shape == (640, 1280, 3)


needs_filament = pytest.mark.skipif(not render3d.filament_available(), reason="no Filament context (mujoco.mjrf + Vulkan/OpenGL)")


@needs_filament
def test_filament_frames_shape_not_blank_deterministic():
    venv, _ = cg.make_vec("LQStructure-LQG", num_envs=2, n=6, render_mode="filament_3d")
    venv.reset(seed=3)
    for _ in range(3):
        venv.step(np.zeros((2, venv.single_action_space.shape[0])))
    a = venv.render()
    b = venv.render(env_idx=1)
    assert len(a) == 2 and a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8
    assert a[0].std() > 5.0
    diff = np.abs(a[1].astype(int) - b.astype(int))
    assert diff.mean() < 1.0 and (diff > 8).mean() < 0.002  # same state -> same frame up to Filament's per-frame AO/dither noise


@needs_filament
def test_single_env_filament_frame():
    from envs.lq_structure.env import LQStructureEnv

    env = LQStructureEnv(make_config("lqg", n=4), render_mode="filament_3d")
    env.reset(seed=1)
    frame = env.render()
    assert frame.shape == (720, 1280, 3) and frame.std() > 5.0
    env.close()


@needs_filament
def test_filament_new_design_shows_next_frame():
    venv, _ = cg.make_vec("LQStructure-QP", num_envs=1, n=4, render_mode="filament_3d")
    venv.reset(seed=0)
    f0 = venv.render(env_idx=0)
    emb = {k: np.asarray(v).copy() for k, v in venv.base_embodiment.items()}
    emb["stiffness"] = np.full(4, venv.cfg.stiffness_high)
    emb["damping"] = np.full(4, venv.cfg.damping_high)
    venv.reset(seed=0, embodiment=emb)
    f1 = venv.render(env_idx=0)
    assert np.abs(f1.astype(int) - f0.astype(int)).mean() > 1.0
