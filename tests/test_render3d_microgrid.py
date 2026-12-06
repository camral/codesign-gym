"""filament_3d render mode for Microgrid: the state -> scene mapping (no GPU), the 2D fallback, and render smoke tests (skipped
without a Filament context)."""

import warnings

import numpy as np
import pytest

import codesign_gym as cg
from core import render3d
from envs.microgrid import render3d as mg3d

BOUNDS = {"pv_capacity_kw": (0.0, 1800.0), "battery_capacity_kwh": (0.0, 3600.0), "genset_rating_kw": (0.0, 1440.0)}
BLD = ["office", "hospital", "school", "restaurant"]


def _hist(pv=400.0, bat=-100.0, gen=0.0, grid=50.0, soc=0.5, hours=3):
    return [dict(pv=pv, battery=bat, genset=gen, grid=grid, soc=soc) for _ in range(hours)]


def _state(hist=None, cf=0.6, bld=BLD, off_grid=False):
    dem = np.tile(np.linspace(100, 300, len(bld)), (3, 1))
    return mg3d.state_from(hist or _hist(), cf, bld, dem, dem.max(0) * 1.5, 1200.0, off_grid)


def _design(pv, kwh, kw):
    return {"pv_capacity_kw": pv, "battery_capacity_kwh": kwh, "genset_rating_kw": kw}


def _count(prims, rgba, t="box"):
    return sum(p.t == t and np.allclose(p.rgba, rgba) for p in prims)


def test_unit_counts_follow_design_over_bounds():
    assert mg3d.n_panels(1800.0, 1800.0) == mg3d.N_PANELS and mg3d.n_panels(0.0, 1800.0) == 0 and mg3d.n_panels(900.0, 1800.0) == 18
    assert mg3d.n_containers(3600.0, 3600.0) == mg3d.N_CONTAINERS and mg3d.n_containers(1.0, 3600.0) == 1
    assert mg3d.n_gensets(1440.0, 1440.0) == mg3d.N_GENSETS and mg3d.n_gensets(0.0, 1440.0) == 0
    prims = mg3d.build(_design(900.0, 900.0, 720.0), BOUNDS, _state())
    assert _count(prims, mg3d.C["white"]) == mg3d.n_containers(900.0, 3600.0)                         # container bodies
    assert sum(p.t == "cyl" and np.allclose(p._s, [0.018, 0.11, 0]) for p in prims) == 18             # one post per panel
    assert sum(p.t == "box" and np.allclose(p._s, [0.42, 0.24, 0.21]) for p in prims) == 2            # genset housings


def test_soc_lights_led_segments():
    full = mg3d.build(_design(0, 3600.0, 0), BOUNDS, _state(_hist(soc=1.0)))
    half = mg3d.build(_design(0, 3600.0, 0), BOUNDS, _state(_hist(soc=0.5)))
    lit = lambda P: _count(P, mg3d.C["battery"])
    assert lit(full) == 8 * mg3d.N_CONTAINERS + 4 and lit(half) == 4 * mg3d.N_CONTAINERS + 4          # + the pad's 4 battery-green edges


def test_genset_colour_follows_production():
    on = mg3d.build(_design(0, 0, 1440.0), BOUNDS, _state(_hist(gen=300.0)))
    off = mg3d.build(_design(0, 0, 1440.0), BOUNDS, _state(_hist(gen=0.0)))
    assert _count(on, mg3d.C["genset"]) > _count(off, mg3d.C["genset"])
    assert _count(off, mg3d.C["idle"]) == mg3d.N_GENSETS


def test_beads_fixed_size_and_count_and_hidden_without_flow():
    a = mg3d.build(_design(900, 900, 720), BOUNDS, _state(_hist(pv=800.0)))
    b = mg3d.build(_design(900, 900, 720), BOUNDS, _state(_hist(pv=0.0)))
    assert [(p.t, tuple(p._s)) for p in a] == [(p.t, tuple(p._s)) for p in b]                         # same sizes -> no renderer rebuild
    pv_beads = lambda P: [p for p in P if p.t == "sph" and np.allclose(p.rgba, mg3d.C["solar"])]
    assert all(p.pos[2] > 0 for p in pv_beads(a)) and all(p.pos[2] < -10 for p in pv_beads(b))


def test_off_grid_has_no_pylon_and_single_building_spot():
    st = _state(bld=["hotel"], off_grid=True)
    prims = mg3d.build(_design(450, 900, 360), BOUNDS, st, off_grid=True)
    assert _count(prims, mg3d.C["grid"], "cyl") == 0 and [k for k, *_ in st["net"]] == ["pv", "bat", "gen", "b_one"]


def test_window_glow_follows_building_demand():
    st = _state()
    assert [nm for nm, _ in st["bldg"]] == sorted(BLD, key=lambda n: -mg3d.HEIGHT[n])
    assert all(0.0 <= f <= 1.0 for _, f in st["bldg"])


def test_pool_is_large_enough_at_the_extremes():
    hi = _design(1800.0, 3600.0, 1440.0)
    for bld in (BLD, ["hotel"]):
        prims = mg3d.build(hi, BOUNDS, _state(bld=bld))
        cnt = {t: sum(p.t == t for p in prims) for t in ("box", "cyl", "sph", "ell", "cap")}
        pool = mg3d.pool_counts(len(bld))
        assert all(cnt[t] <= pool.get(t, 0) for t in cnt), (cnt, pool)


def test_mode_is_registered():
    venv, _ = cg.make_vec("Microgrid-Campus", num_envs=1, render_mode="filament_3d")
    assert "filament_3d" in venv.metadata["render_modes"]


def test_fallback_to_2d_with_one_warning(monkeypatch):
    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    venv, _ = cg.make_vec("Microgrid-Random", num_envs=2, render_mode="filament_3d")
    venv.reset(seed=0)
    venv.step(venv.action_space.sample())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        frames = venv.render()
        venv.render()
    assert sum(issubclass(x.category, RuntimeWarning) and "filament_3d" in str(x.message) for x in w) == 1
    assert len(frames) == 2 and frames[0].ndim == 3 and frames[0].shape[2] == 3


def test_single_env_fallback(monkeypatch):
    from envs.microgrid.env import MicrogridCodesignEnv

    monkeypatch.setattr(render3d, "filament_available", lambda: False)
    env = MicrogridCodesignEnv(render_mode="filament_3d")
    env.reset(seed=0)
    env.step(env.action_space.sample())
    with pytest.warns(RuntimeWarning, match="filament_3d"):
        frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3


needs_filament = pytest.mark.skipif(not render3d.filament_available(), reason="no Filament context (mujoco.mjrf + Vulkan/OpenGL)")


@needs_filament
def test_filament_frames_shape_not_blank_deterministic():
    venv, _ = cg.make_vec("Microgrid-Campus", num_envs=2, render_mode="filament_3d")
    venv.reset(seed=3)
    for _ in range(3):
        venv.step(np.zeros((2, venv.single_action_space.shape[0]), np.float32))
    a = venv.render()
    b = venv.render()
    assert len(a) == 2 and a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8 and a[0].std() > 5.0
    diff = np.abs(a[1].astype(int) - b[1].astype(int))
    assert diff.mean() < 1.0 and (diff > 8).mean() < 0.002  # same state -> same frame up to Filament's per-frame AO/dither noise


@needs_filament
def test_filament_new_design_shows_next_frame():
    venv, _ = cg.make_vec("Microgrid-OffGridCampus", num_envs=1, render_mode="filament_3d")
    hi = {k: float(sp.high.flat[0]) for k, sp in venv.embodiment_space.spaces.items()}
    venv.reset(seed=0)
    venv.step(np.zeros((1, venv.single_action_space.shape[0]), np.float32))
    f0 = venv.render()[0]
    venv.reset(seed=0, embodiment=hi)
    venv.step(np.zeros((1, venv.single_action_space.shape[0]), np.float32))
    f1 = venv.render()[0]
    assert np.abs(f1.astype(int) - f0.astype(int)).mean() > 1.0


@needs_filament
def test_single_env_filament_frame():
    from envs.microgrid.env import MicrogridCodesignEnv

    env = MicrogridCodesignEnv(render_mode="filament_3d", n_buildings=2, off_grid=True)
    env.reset(seed=1)
    env.step(env.action_space.sample())
    frame = env.render()
    assert frame.shape == (720, 1280, 3) and frame.std() > 5.0
    env.close()
