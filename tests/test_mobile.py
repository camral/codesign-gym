"""Tests for the mobile-env placement-and-connection co-design environment (single env).

These construct :class:`MobileEnvCoDesign` directly to poke internals (padding,
action masking, MComCore rebuild). The batched + central API is covered in
test_mobile_vector.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("mobile_env")

from core.codesign_env import CoDesignEnv
from envs.mobile_env import embodiment as E
from envs.mobile_env.config import PRESETS, make_config
from envs.mobile_env.env import MobileEnvCoDesign

SETUPS = list(PRESETS)
EMB_KEYS = {"num_bs", "stations"}


def single(setup="dense_urban", **kw):
    """Build a single MobileEnvCoDesign for a preset, plus its base embodiment."""
    cfg = make_config(setup)
    env = MobileEnvCoDesign(cfg, **kw)
    return env, env.base_embodiment


def design(cfg, positions, tx=None):
    """Build a valid embodiment with the given active BS positions."""
    tx = cfg.seed_tx if tx is None else tx
    stations = np.zeros((cfg.max_bs, 3), dtype=np.float32)
    stations[:, 2] = cfg.tx_min
    for i, (x, y) in enumerate(positions):
        stations[i] = (x, y, tx)
    return {"num_bs": len(positions), "stations": stations}


# --- base class + embodiment module -----------------------------------------------

def test_subclasses_codesign_env():
    env, _ = single()
    assert isinstance(env, CoDesignEnv)


def test_space_and_base_valid():
    cfg = make_config("dense_urban")
    base = E.base_embodiment(cfg)
    assert set(base) == EMB_KEYS
    assert E.validate_embodiment(base, cfg)
    # base embodiment lies inside the declared embodiment_space
    assert E.make_embodiment_space(cfg).contains(base)


@pytest.mark.parametrize("setup", SETUPS)
def test_base_embodiment_num_bs_in_budget(setup):
    cfg = make_config(setup)
    base = E.base_embodiment(cfg)
    assert cfg.min_bs <= base["num_bs"] <= cfg.max_bs


def test_validate_rejects_bad_designs():
    cfg = make_config("dense_urban")  # min_bs=3, max_bs=8, map 150x150, tx 23-33
    assert E.validate_embodiment(design(cfg, [(10, 10), (20, 20), (30, 30)]), cfg)
    # too few base stations (below min_bs)
    assert not E.validate_embodiment(design(cfg, [(10, 10)]), cfg)
    # station off the map
    assert not E.validate_embodiment(design(cfg, [(10, 10), (20, 20), (999, 20)]), cfg)
    # tx power out of range
    assert not E.validate_embodiment(design(cfg, [(10, 10), (20, 20), (30, 30)], tx=100), cfg)
    # missing key
    assert not E.validate_embodiment({"num_bs": 3}, cfg)


def _line_positions(cfg, n):
    """``n`` distinct on-map positions for a design of ``n`` active stations."""
    return [(5.0 + 3.0 * i, 5.0) for i in range(n)]


@pytest.mark.parametrize("setup", SETUPS)
def test_tx_budget_rejects_full_fleet_at_max(setup):
    cfg = make_config(setup)
    budget = E.tx_budget_watts(cfg)
    # budget is a fraction (<1) of the whole fleet at tx_max, so all max_bs
    # stations at tx_max must exceed it and be rejected.
    assert cfg.tx_budget_fraction < 1.0
    full = design(cfg, _line_positions(cfg, cfg.max_bs), tx=cfg.tx_max)
    assert not E.validate_embodiment(full, cfg)
    # the seed deployment stays within budget
    assert E.validate_embodiment(E.base_embodiment(cfg), cfg)
    # a scarce deployment can afford tx_max: min_bs stations fit under budget
    lean = design(cfg, _line_positions(cfg, cfg.min_bs), tx=cfg.tx_max)
    assert E.validate_embodiment(lean, cfg)


def test_tx_budget_boundary():
    cfg = make_config("dense_urban")
    budget = E.tx_budget_watts(cfg)  # max_bs * W(tx_max) * 0.8
    # tx that spreads the budget evenly across all max_bs stations
    tx_edge = 10.0 * np.log10((budget / cfg.max_bs) * 1000.0)  # W -> dBm
    # a hair under the even-split budget -> valid; a hair over -> rejected
    # (0.2 dB ~ 4.7% power, comfortably clear of float32 rounding)
    under = design(cfg, _line_positions(cfg, cfg.max_bs), tx=tx_edge - 0.2)
    assert E.validate_embodiment(under, cfg)
    over = design(cfg, _line_positions(cfg, cfg.max_bs), tx=tx_edge + 0.2)
    assert not E.validate_embodiment(over, cfg)


# --- reset / step -----------------------------------------------------------------

@pytest.mark.parametrize("setup", SETUPS)
def test_reset_step_rollout(setup):
    env, base = single(setup)
    obs, rejected, info = env.reset(seed=0)
    assert rejected is False
    assert env.observation_space.contains(obs)
    assert info["num_bs"] == base["num_bs"]
    assert info["action_mask"].shape == (env.num_ues, env.max_bs + 1)
    trunc = False
    for _ in range(env.cfg.ep_max_time + 5):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
        if trunc:
            break
    assert trunc and not term


def test_determinism_with_seed():
    env, _ = single("dense_urban")
    o1, _, _ = env.reset(seed=42)
    a = env.action_space.sample()
    r1 = [env.step(a)[1] for _ in range(5)]
    o2, _, _ = env.reset(seed=42)
    r2 = [env.step(a)[1] for _ in range(5)]
    assert np.allclose(o1, o2) and np.allclose(r1, r2)


# --- padding / masking ------------------------------------------------------------

def test_variable_num_bs_padding_and_mask():
    env, _ = single("dense_urban")  # num_ues=15, max_bs=8
    emb = design(env.cfg, [(10, 10), (20, 20), (30, 30), (40, 40)])  # num_bs=4
    obs, rejected, info = env.reset(seed=1, embodiment=emb)
    assert rejected is False
    # padded obs shape uses max_bs, not the active count
    assert obs.shape == (env.num_ues * (2 * env.max_bs + 1),)
    mask = info["action_mask"]
    # NOOP + 4 real stations valid; the 4 padded station columns are not
    assert mask[:, 0].all()
    assert mask[:, 1:5].all()
    assert not mask[:, 5:].any()


def test_sanitize_action_maps_padded_to_noop():
    # Choosing a non-existent (padded) station must not crash mobile-env's indexing.
    env, _ = single("dense_urban")
    emb = design(env.cfg, [(10, 10), (20, 20), (30, 30)])  # num_bs=3
    env.reset(seed=0, embodiment=emb)
    bad = np.full(env.num_ues, env.max_bs, dtype=int)  # all pick the last padded slot
    obs, r, term, trunc, info = env.step(bad)
    assert np.isfinite(r)
    assert env.observation_space.contains(obs)


# --- embodiment_rejected path -----------------------------------------------------

def test_rejected_embodiment_then_step_raises():
    env, _ = single("dense_urban")
    bad = design(env.cfg, [(10, 10)])  # below min_bs
    obs, rejected, info = env.reset(embodiment=bad)
    assert rejected is True
    with pytest.raises(RuntimeError):
        env.step(env.action_space.sample())


# --- transition-level embodiment (unsupported) ------------------------------------

def test_step_embodiment_is_ignored_with_warning():
    env, base = single("dense_urban")
    env.reset(seed=0, embodiment=base)
    other = design(env.cfg, [(11, 11), (22, 22), (33, 33), (44, 44), (55, 55)])
    with pytest.warns(UserWarning):
        _, _, _, _, info = env.step(env.action_space.sample(), embodiment=other)
    # design unchanged mid-episode
    assert info["num_bs"] == base["num_bs"]


def test_eval_env_freezes_embodiment_with_warning():
    # CoDesignEnv nulls the step embodiment when is_eval_env, warning that this is an
    # evaluation environment (the eval reason takes priority over the env's own).
    env, base = single("dense_urban", is_eval_env=True)
    env.reset(seed=0, embodiment=base)
    other = design(env.cfg, [(11, 11), (22, 22), (33, 33), (44, 44), (55, 55)])
    with pytest.warns(UserWarning, match="not permitted"):
        _, _, _, _, info = env.step(env.action_space.sample(), embodiment=other)
    assert info["num_bs"] == base["num_bs"]


# --- rendering --------------------------------------------------------------------

def test_render_mode_validation():
    with pytest.raises(ValueError):
        single("dense_urban", render_mode="bogus")


def test_render_rgb_with_overlay():
    env, _ = single("dense_urban", render_mode="rgb_array")
    assert env.render() is None                     # no underlying env yet
    env.reset(seed=0)
    env.step(env.action_space.sample())
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    # Pure white scientific canvas margins + rendered right-hand metrics panel
    assert frame[5:20, 5:20].min() > 240
    assert frame[:, -200:].min() < 150
    env.close()


def test_render_supports_station_on_map_boundary():
    env, _ = single("dense_urban", render_mode="rgb_array")
    emb = design(env.cfg, [(0, 20), (50, 50), (100, 100)])
    env.reset(seed=0, embodiment=emb)
    env.step(env.action_space.sample())
    frame = env.render()
    assert frame.ndim == 3 and np.isfinite(frame).all()
    env.close()


def test_overlay_lines_report_design():
    env, _ = single("dense_urban")
    emb = design(env.cfg, [(10, 10), (20, 20), (30, 30), (40, 40)], tx=27)
    env.reset(seed=0, embodiment=emb)
    lines = env._overlay_lines()
    assert "4/8 BS" in lines[0]
    assert "27" in lines[1]                         # per-BS tx power reported
    assert "4 live + 4 padded" in lines[3]


# --- tighter embodiment space & new physics / priors ------------------------------

@pytest.mark.parametrize("setup", SETUPS)
def test_tighter_embodiment_space(setup):
    cfg = make_config(setup)
    space = E.make_embodiment_space(cfg)
    assert space["num_bs"].start == cfg.min_bs
    assert space["num_bs"].n == cfg.max_bs - cfg.min_bs + 1
    for _ in range(20):
        sample = space.sample()
        assert cfg.min_bs <= int(sample["num_bs"]) <= cfg.max_bs


def test_channel_and_utility_parity_with_mobile_env():
    """With interference=0, handover_overhead=0, shadowing=0, and uniform prior,
    channel SNR, data rate, and BoundedLogUtility match mobile-env formulas."""
    from mobile_env.core.channels import OkumuraHata
    from mobile_env.core.entities import BaseStation, UserEquipment
    from mobile_env.core.utilities import BoundedLogUtility

    cfg = make_config(
        "dense_urban",
        interference_factor=0.0,
        handover_overhead=0.0,
        building_shadowing_db=0.0,
        spatial_prior="uniform",
        velocity=0.0,
    )
    env = MobileEnvCoDesign(cfg)
    env.reset(seed=0)
    # Snap UEs to integer coordinates so mobile-env's Point(int(x), int(y)) matches exactly.
    env.engine.ue_pos = env.engine.ue_pos.round()
    env.engine.last_sinr = env.engine.compute_sinr()

    # Compare pre-step SNR and step reward against mobile-env classes
    ch = OkumuraHata()
    util_fn = BoundedLogUtility(-20, 20, (10, 0, 10))
    ue_pos = env.engine.ue_pos[0].cpu().numpy()
    bs_pos = env.engine.bs_pos[0, : env._num_bs].cpu().numpy()
    bs_tx = env.engine.bs_tx[0, : env._num_bs].cpu().numpy()

    bs_objs = [BaseStation(i, (float(bs_pos[i, 0]), float(bs_pos[i, 1])), cfg.bw, cfg.freq, float(bs_tx[i]), cfg.bs_height) for i in range(env._num_bs)]
    ue_objs = [UserEquipment(u, cfg.velocity, cfg.snr_tr, cfg.noise, cfg.ue_height) for u in range(env.num_ues)]
    for u, obj in enumerate(ue_objs):
        obj.x, obj.y = float(ue_pos[u, 0]), float(ue_pos[u, 1])

    ref_snrs = np.array([[ch.snr(bs, ue) for bs in bs_objs] for ue in ue_objs], dtype=np.float32)
    got_snrs = env.engine.last_sinr[0, :, : env._num_bs].cpu().numpy()
    np.testing.assert_allclose(got_snrs, ref_snrs, rtol=1e-4)

    # Connect every UE to its strongest BS
    actions = 1 + ref_snrs.argmax(axis=1)
    _, reward, _, _, _ = env.step(actions)

    # Compute expected ResourceFair + BoundedLogUtility reward (only in-range UEs connect)
    in_range = np.array([ref_snrs[u, actions[u] - 1] > cfg.snr_tr for u in range(env.num_ues)])
    counts = np.bincount((actions - 1)[in_range], minlength=env._num_bs)
    expected_utils = []
    for u, ue in enumerate(ue_objs):
        b = actions[u] - 1
        snr = ref_snrs[u, b]
        rate = ch.datarate(bs_objs[b], ue, snr) / counts[b] if snr > cfg.snr_tr else 0.0
        expected_utils.append(util_fn.scale(util_fn.utility(rate)))
    assert np.isclose(reward, float(np.mean(expected_utils)), atol=1e-4)


def test_sinr_interference_reduces_sinr():
    cfg = make_config("dense_urban", interference_factor=0.25, building_shadowing_db=0.0, velocity=0.0)
    env = MobileEnvCoDesign(cfg)
    emb_low = design(cfg, [(50, 75), (70, 75), (120, 120)], tx=23.0)
    emb_low["stations"][0, 2] = 30.0  # serving BS at 30 dBm

    env.reset(seed=0, embodiment=emb_low)
    env.engine.ue_pos[0, 0] = env.engine.ue_pos.new_tensor([55.0, 75.0])
    sinr_low = float(env.engine.compute_sinr()[0, 0, 0].item())

    # Crank neighboring interferer BS 1 from 23 dBm -> 33 dBm
    emb_high = design(cfg, [(50, 75), (70, 75), (120, 120)], tx=33.0)
    emb_high["stations"][0, 2] = 30.0
    env.reset(seed=0, embodiment=emb_high)
    env.engine.ue_pos[0, 0] = env.engine.ue_pos.new_tensor([55.0, 75.0])
    sinr_high = float(env.engine.compute_sinr()[0, 0, 0].item())

    assert sinr_high < sinr_low * 0.6


def test_handover_overhead_applies_on_new_connection():
    cfg = make_config("dense_urban", handover_overhead=0.25, velocity=0.0)
    env = MobileEnvCoDesign(cfg)
    env.reset(seed=0)
    # Place UE 0 close to BS 0 so it is guaranteed in range
    env.engine.ue_pos[0, 0] = env.engine.bs_pos[0, 0] + env.engine.ue_pos.new_tensor([5.0, 5.0])
    act = np.zeros(env.num_ues, dtype=int)
    act[0] = 1
    env.step(act)
    rate_handover = float(env.engine.last_rates[0, 0, 0].item())
    # Hold connection on step 2 (NOOP) -> steady-state rate
    env.step(np.zeros(env.num_ues, dtype=int))
    rate_steady = float(env.engine.last_rates[0, 0, 0].item())
    assert rate_steady > 0.0
    assert np.isclose(rate_handover, rate_steady * 0.75, rtol=1e-4)


def test_motorway_ues_stay_inside_corridor():
    from envs.mobile_env.geometry import _point_to_polyline_dist, get_scenario_geometry

    env, _ = single("rural_highway")
    env.reset(seed=0)
    paths = get_scenario_geometry(env.cfg).mobility_paths
    for _ in range(25):
        pos = env.engine.ue_pos[0].cpu().numpy()
        # Every vehicle must lie on at least one motorway or interchange ramp corridor
        on_any = np.zeros(len(pos), dtype=bool)
        for mp in paths:
            d = _point_to_polyline_dist(pos, mp.points)
            on_any |= d <= mp.half_width + 1.0
        assert on_any.all()
        env.step(np.zeros(env.num_ues, dtype=int))


def test_urban_building_shadowing_attenuates_nlos():
    cfg_los = make_config("dense_urban", building_shadowing_db=0.0)
    cfg_nlos = make_config("dense_urban", building_shadowing_db=6.0)
    e_los = MobileEnvCoDesign(cfg_los)
    e_nlos = MobileEnvCoDesign(cfg_nlos)
    # Place BS 0 on one side of building (78, 98, 98, 114) and UE 0 on the other
    emb = design(cfg_nlos, [(75, 106), (20, 20), (120, 30)])
    _, rej_l, _ = e_los.reset(seed=0, embodiment=emb)
    _, rej_n, _ = e_nlos.reset(seed=0, embodiment=emb)
    assert not rej_l and not rej_n
    e_los.engine.ue_pos[0, 0] = e_los.engine.ue_pos.new_tensor([106.0, 106.0])
    e_nlos.engine.ue_pos[0, 0] = e_nlos.engine.ue_pos.new_tensor([106.0, 106.0])
    rx_los = float(e_los.engine.compute_rx_power(e_los.engine.ue_pos, e_los.engine.bs_pos, e_los.engine.bs_tx, e_los.engine.bs_active)[0, 0, 0].item())
    rx_nlos = float(e_nlos.engine.compute_rx_power(e_nlos.engine.ue_pos, e_nlos.engine.bs_pos, e_nlos.engine.bs_tx, e_nlos.engine.bs_active)[0, 0, 0].item())
    # 6 dB attenuation -> factor 10^(-0.6)
    assert np.isclose(rx_nlos / rx_los, 10.0 ** (-0.6), rtol=1e-4)


def test_validate_rejects_no_build_zones():
    # Urban: building interior and SE canal rejected
    cfg_u = make_config("dense_urban")
    assert not E.validate_embodiment(design(cfg_u, [(32, 74), (110, 130), (120, 30)]), cfg_u)  # in tall building
    assert not E.validate_embodiment(design(cfg_u, [(134, 13), (110, 130), (120, 30)]), cfg_u)  # in SE canal

    # Suburban: park pond and house footprint rejected
    cfg_s = make_config("suburban")
    assert not E.validate_embodiment(design(cfg_s, [(38, 162), (95, 240), (105, 60)]), cfg_s)  # in pond
    assert not E.validate_embodiment(design(cfg_s, [(34, 270), (95, 240), (105, 60)]), cfg_s)  # in house

    # Motorway: expressway carriageway, cloverleaf loop, and river rejected
    cfg_m = make_config("rural_highway")
    assert not E.validate_embodiment(design(cfg_m, [(200, 198)]), cfg_m)  # on motorway junction
    assert not E.validate_embodiment(design(cfg_m, [(168, 254)]), cfg_m)  # on NW cloverleaf loop
    assert not E.validate_embodiment(design(cfg_m, [(180, 290)]), cfg_m)  # in river


def test_renderer_caches_background():
    env, _ = single("suburban", render_mode="rgb_array")
    env.reset(seed=0)
    _ = env.render()
    key1, bg1 = env._renderer._bg_cache[0]
    env.step(env.action_space.sample())
    _ = env.render()
    key2, bg2 = env._renderer._bg_cache[0]
    assert key1 == key2 and bg1 is bg2
    env.close()
