"""Tests for codesign_gym.utils.check_env and the public base-class re-exports."""

from __future__ import annotations

import re

import numpy as np
import pytest
from gymnasium import spaces

import codesign_gym as cg
from codesign_gym.utils import check_env
from core.codesign_env import CoDesignEnv
from core.codesign_vec_env import CoDesignVecEnv


def test_base_classes_are_reexported():
    assert cg.CoDesignVecEnv is CoDesignVecEnv and cg.CoDesignEnv is CoDesignEnv
    assert {"CoDesignEnv", "CoDesignVecEnv"} <= set(cg.__all__)


class Toy(cg.CoDesignVecEnv):
    """A contract-following toy: a 1-D state nudged by the action, scaled by the design."""

    metadata = {**cg.CoDesignVecEnv.metadata, "supports_transition_embodiment": False, "supports_partial_reset": True}

    def __init__(self, num_envs):
        super().__init__(num_envs, spaces.Box(-np.inf, np.inf, (1,)), spaces.Box(-1, 1, (1,)),
                         spaces.Box(0.5, 2.0, (1,), np.float64), np.array([1.0]))
        self.x = np.zeros((num_envs, 1))
        self.gain = np.ones(num_envs)
        self.rng = None

    def _designs(self, embodiment):
        if embodiment is None:
            return [self.base_embodiment] * self.num_envs
        if isinstance(embodiment, list):
            return [self.base_embodiment if d is None else d for d in embodiment] if len(embodiment) == self.num_envs else None
        return [embodiment] * self.num_envs

    def _validate_embodiment(self, embodiment):
        designs = self._designs(embodiment)
        if designs is None:
            return np.zeros(self.num_envs, bool)
        out = []
        for d in designs:
            try:
                out.append(bool(self.embodiment_space.contains(np.asarray(d, np.float64))))
            except (TypeError, ValueError):
                out.append(False)
        return np.array(out)

    def _reset(self, *, seed=None, options=None, embodiment=None):
        mask = np.asarray((options or {}).get("reset_mask", np.ones(self.num_envs, bool)), bool)
        if seed is not None or self.rng is None:
            self.rng = np.random.default_rng(seed)
        rejected = mask & ~self._validate_embodiment(embodiment)
        self.x[mask] = self.rng.uniform(-1, 1, (int(mask.sum()), 1))
        return self.x.astype(np.float32), rejected, {}

    def _step(self, actions, embodiment=None):
        if self.rng is None:
            raise RuntimeError("call reset() before step()")
        self.x += 0.1 * self.gain[:, None] * np.asarray(actions)
        reward = -np.abs(self.x[:, 0])
        return self.x.astype(np.float32), reward, np.zeros(self.num_envs, bool), np.zeros(self.num_envs, bool), {}


@pytest.mark.parametrize("num_envs", [1, 3])
def test_toy_passes(num_envs):
    check_env(Toy(num_envs))


class NoRaiseBeforeReset(Toy):
    def _step(self, actions, embodiment=None):
        if self.rng is None:
            self.rng = np.random.default_rng(0)
        return super()._step(actions, embodiment)


class ValidateRaises(Toy):
    def _validate_embodiment(self, embodiment):
        return np.array([self.embodiment_space.contains(np.asarray(d, np.float64)) for d in self._designs(embodiment)])


class TwoTupleReset(Toy):
    def reset(self, **kwargs):
        obs, _, info = super().reset(**kwargs)
        return obs, info


class ScalarReward(Toy):
    def _step(self, actions, embodiment=None):
        obs, reward, terminated, truncated, info = super()._step(actions, embodiment)
        return obs, float(reward.sum()), terminated, truncated, info


class Unseeded(Toy):
    def _reset(self, *, seed=None, options=None, embodiment=None):
        return super()._reset(seed=None if seed is None else int(np.random.SeedSequence().entropy % 2 ** 31),
                              options=options, embodiment=embodiment)


class RoundOff(Toy):
    """GPU-like round-off: the same seed differs by ~1e-15 between runs."""

    def _reset(self, *, seed=None, options=None, embodiment=None):
        obs, rejected, info = super()._reset(seed=seed, options=options, embodiment=embodiment)
        return obs.astype(np.float64) + np.random.default_rng().uniform(-1e-15, 1e-15, obs.shape), rejected, info


class Drifts(Toy):
    """Same seed, observations off by 1e-3: a real reproducibility bug."""

    def _reset(self, *, seed=None, options=None, embodiment=None):
        obs, rejected, info = super()._reset(seed=seed, options=options, embodiment=embodiment)
        return obs.astype(np.float64) + np.random.default_rng().uniform(-1e-3, 1e-3, obs.shape), rejected, info


def test_round_off_passes():
    check_env(RoundOff(3))


class PartialResetsAll(Toy):
    def _reset(self, *, seed=None, options=None, embodiment=None):
        return super()._reset(seed=seed, options=None, embodiment=embodiment)


class RejectsNoneList(Toy):
    def _reset(self, *, seed=None, options=None, embodiment=None):
        obs, rejected, info = super()._reset(seed=seed, options=options, embodiment=embodiment)
        if isinstance(embodiment, list):
            rejected[:] = True
        return obs, rejected, info


@pytest.mark.parametrize("cls, message", [
    (NoRaiseBeforeReset, "before the first reset"),
    (ValidateRaises, "validate_embodiment(a string) raised"),
    (TwoTupleReset, "must return (obs, embodiment_rejected, info)"),
    (ScalarReward, "reward must have shape"),
    (Unseeded, "reset(seed=s) twice"),
    (Drifts, "reset(seed=s) twice"),
    (PartialResetsAll, "partial reset of copy 0 changed"),
    (RejectsNoneList, "reset(embodiment=[None] * num_envs) rejected"),
])
def test_broken_envs_fail(cls, message):
    with pytest.raises(AssertionError, match=re.escape(message)):
        check_env(cls(3))


def test_partial_reset_skipped_when_unsupported():
    class NoPartial(PartialResetsAll):
        metadata = {**Toy.metadata, "supports_partial_reset": False}
    check_env(NoPartial(3))


@pytest.mark.parametrize("env_id", ["LQStructure-LQR", "LQStructure-QP"])
def test_lq_passes(env_id):
    for module in ("torch", "control", "cvxpy"):
        pytest.importorskip(module, reason="needs the lq extra: pip install 'codesign-gym[lq]'")
    env, _ = cg.make_vec(env_id, num_envs=3)
    check_env(env)
