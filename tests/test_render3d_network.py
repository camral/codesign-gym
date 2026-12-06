"""filament_3d render mode for Network (mobile_env): the state -> scene mapping (no GPU), the 2D fallback, and render smoke tests
(skipped without a Filament context)."""

import math
import warnings

import numpy as np
import pytest

import codesign_gym as cg
from core import render3d
from envs.mobile_env import render3d as net3d
from envs.mobile_env.config import make_config
from envs.mobile_env.env import MobileEnvCoDesign


DES_A = [(110, 130, 33), (65, 80, 33), (120, 30, 33)]                    # valid Network-Urban designs (3 big cells / 8 small cells)
DES_B = [(35, 115, 24), (115, 116, 24), (42, 38, 24), (118, 40, 24), (75, 74, 24), (8, 92, 24), (75, 141, 24), (143, 100, 24)]


def _design(cfg, rows):
    st = np.zeros((cfg.max_bs, 3), np.float32)
    st[:, 2] = cfg.tx_min
    st[: len(rows)] = rows
    return {"num_bs": len(rows), "stations": st}


def _env(setup="Network-Urban", n=1, mode=None):
    env, _ = cg.make_vec(setup, num_envs=n, render_mode=mode)
    return env


def _state(env, rows):
    d = _design(env.cfg, rows)
    assert env.validate_embodiment(d).all()
    env.reset(seed=0, embodiment=d)
    env.step(np.zeros((env.num_envs, env.cfg.num_ues), np.int64))
    return net3d.lane_state(env.engine, 0)


def test_coverage_radius_matches_engine_snr_threshold():
    env = _env()
    E, cfg = env.engine, env.cfg
    import torch

    for tx in (cfg.tx_min, cfg.tx_max):
        r = float(net3d.coverage_radius(E, tx))
        pts = torch.tensor([[[r * 0.99, 0.0], [r * 1.01, 0.0]]], dtype=torch.float32, device=E.device)
        rx = E.compute_rx_power(pts, torch.zeros((1, 1, 2), device=E.device), torch.tensor([[float(tx)]], device=E.device), torch.tensor([[True]], device=E.device))
        snr = (rx[0, :, 0] / cfg.noise).cpu().numpy()
        assert snr[0] > cfg.snr_tr > snr[1]
    assert net3d.coverage_radius(E, cfg.tx_max) > net3d.coverage_radius(E, cfg.tx_min)


def test_towers_and_domes_at_design_positions():
    env = _env()
    cfg = env.cfg
    rows = DES_A
    st = _state(env, rows)
    sc = net3d.NetworkScene3D.__new__(net3d.NetworkScene3D)
    sc.cfg, sc.L = cfg, float(max(cfg.width, cfg.height))
    sc.S, sc.k_fig, sc.k_tow = 1.5 / sc.L, sc.L / 150.0, cfg.bs_height / 25.0
    prims = sc.dynamic_prims(st, lambda tx: net3d.coverage_radius(env.engine, tx))
    domes = [p for p in prims if p.t == "sph" and np.allclose(p.rgba[:3], net3d.C_DOME[:3])]
    assert len(domes) == 3
    np.testing.assert_allclose([d.pos[:2] / sc.S for d in domes], np.array(rows)[:, :2], atol=1e-4)
    r = net3d.coverage_radius(env.engine, np.array(rows)[:, 2])
    np.testing.assert_allclose([d._s[0] / sc.S for d in domes], np.minimum(r, net3d.DOME_CAP * sc.L), rtol=1e-5)
    discs = [p for p in prims if p.t == "cyl" and np.allclose(p.rgba[:3], net3d.C_DISC[:3])]
    np.testing.assert_allclose([d._s[0] / sc.S for d in discs], np.minimum(r, net3d.DISC_CAP * sc.L), rtol=1e-5)
    beacons = [p for p in prims if tuple(p.rgba) == net3d.C_BEACON]
    np.testing.assert_allclose([b.pos[2] / sc.S for b in beacons], net3d.Z0 + 28.2 * sc.k_tow)


def test_users_coloured_by_utility_and_fixed_link_dots():
    env = _env()
    cfg = env.cfg
    st = _state(env, DES_B)
    st["util"] = np.linspace(-1, 1, cfg.num_ues).astype(np.float32)
    sc = net3d.NetworkScene3D.__new__(net3d.NetworkScene3D)
    sc.cfg, sc.L = cfg, float(max(cfg.width, cfg.height))
    sc.S, sc.k_fig, sc.k_tow = 1.5 / sc.L, sc.L / 150.0, cfg.bs_height / 25.0
    prims = sc.dynamic_prims(st, lambda tx: net3d.coverage_radius(env.engine, tx))
    bodies = [p for p in prims if p.t == "cap"]
    assert len(bodies) == cfg.num_ues
    np.testing.assert_allclose([b.pos[:2] / sc.S for b in bodies], st["ue_pos"], atol=1e-4)
    assert bodies[0].rgba[0] > bodies[0].rgba[1] and bodies[-1].rgba[1] > bodies[-1].rgba[0]     # red at -1, green at +1
    dots = [p for p in prims if p.mat == "glow"]
    assert len(dots) == net3d.KD * cfg.num_ues                    # every user always has KD dots: pool sizes never change per frame
    st2 = dict(st, conn=np.zeros_like(st["conn"]))
    dots2 = [p for p in sc.dynamic_prims(st2, lambda tx: net3d.coverage_radius(env.engine, tx)) if p.mat == "glow"]
    assert [tuple(d._s) for d in dots2] == [tuple(d._s) for d in dots]


def test_rate_scale_matches_2d():
    assert net3d.rate_norm(0.01) == 0.0 and net3d.rate_norm(100.0) == 1.0 and math.isclose(net3d.rate_norm(1.0), 0.5)


@pytest.mark.parametrize("env_id", ["Network-Urban", "Network-Suburban", "Network-Motorway"])
def test_static_scene_builds_for_every_preset(env_id):
    env = _env(env_id)
    sc = net3d.NetworkScene3D.__new__(net3d.NetworkScene3D)
    cfg = env.cfg
    sc.cfg, sc.L = cfg, float(max(cfg.width, cfg.height))
    sc.S, sc.k_fig, sc.k_tow = 1.5 / sc.L, sc.L / 150.0, cfg.bs_height / 25.0
    P = sc._static_prims()
    assert len(P) > 5
    xy = np.array([p.pos[:2] / sc.S for p in P])
    assert (xy >= -1).all() and (xy[:, 0] <= cfg.width + 1).all() and (xy[:, 1] <= cfg.height + 1).all()


def test_mode_is_registered():
    env = _env(mode="filament_3d")
    assert "filament_3d" in env.metadata["render_modes"]


def test_fallback_to_2d_with_one_warning(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env = _env(n=2, mode="filament_3d")
    env.reset(seed=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        frames = env.render()
        env.render()
    assert sum(issubclass(x.category, RuntimeWarning) and "filament_3d" in str(x.message) for x in w) == 1
    assert len(frames) == 2 and frames[0].ndim == 3


def test_single_env_fallback(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env = MobileEnvCoDesign(make_config("dense_urban"), render_mode="filament_3d")
    env.reset(seed=0)
    with pytest.warns(RuntimeWarning, match="filament_3d"):
        frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3


needs_filament = pytest.mark.skipif(not render3d.filament_available(), reason="no Filament context (mujoco.mjrf + Vulkan/OpenGL)")


@needs_filament
def test_filament_frames_shape_not_blank_deterministic():
    env = _env(n=2, mode="filament_3d")
    env.reset(seed=3)
    env.step(np.ones((2, env.cfg.num_ues), np.int64))
    a = env.render()
    b = env.render(env_idx=1)
    assert len(a) == 2 and a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8
    assert a[0].std() > 5.0
    diff = np.abs(a[1].astype(int) - b.astype(int))
    assert diff.mean() < 1.0 and (diff > 8).mean() < 0.002


@needs_filament
def test_filament_new_design_shows_next_frame():
    env = _env(mode="filament_3d")
    cfg = env.cfg
    env.reset(seed=0, embodiment=_design(cfg, DES_A))
    f0 = env.render(env_idx=0)
    env.reset(seed=0, embodiment=_design(cfg, DES_B))
    f1 = env.render(env_idx=0)
    assert np.abs(f1.astype(int) - f0.astype(int)).mean() > 1.0


@needs_filament
def test_single_env_filament_frame():
    env = MobileEnvCoDesign(make_config("suburban"), render_mode="filament_3d")
    env.reset(seed=1)
    frame = env.render()
    assert frame.shape == (720, 1280, 3) and frame.std() > 5.0
    env.close()
