"""
Authors: Aviraj Newatia

Contract checker for co-design vector environments, the counterpart of Gymnasium's ``check_env``.

:func:`check_env` runs a fresh vector environment (as returned by a ``build_vec``, before any ``reset``) through the
co-design API contract and raises an ``AssertionError`` naming the first broken rule. Use it in a third-party
environment's tests; it checks the API, not the physics or the task.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

_NOT_A_DESIGN = "not a design"
# Reproducibility tolerance: GPU envs sum in parallel in a run-dependent order, so the same seed can differ by round-off
# (about 1e-15 in float64 on Soft Walker's CUDA path). Floats must agree to these; integers and bools exactly.
RTOL, ATOL = 1e-6, 1e-9


def _to_numpy(x: Any) -> Any:
    """Convert torch / JAX / NumPy values (and dicts, tuples, lists of them) to NumPy for comparison."""
    if isinstance(x, dict):
        return {k: _to_numpy(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_to_numpy(v) for v in x)
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _leaves(x: Any) -> list[np.ndarray]:
    if isinstance(x, dict):
        return [leaf for k in sorted(x) for leaf in _leaves(x[k])]
    if isinstance(x, (tuple, list)):
        return [leaf for v in x for leaf in _leaves(v)]
    return [np.asarray(x)]


def _equal(a: Any, b: Any) -> bool:
    la, lb = _leaves(_to_numpy(a)), _leaves(_to_numpy(b))
    return len(la) == len(lb) and all(x.shape == y.shape and _leaf_equal(x, y) for x, y in zip(la, lb))


def _leaf_equal(x: np.ndarray, y: np.ndarray) -> bool:
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        return bool(np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True))
    return bool(np.array_equal(x, y))


def _lane(x: Any, i: int) -> Any:
    if isinstance(x, dict):
        return {k: _lane(v, i) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_lane(v, i) for v in x)
    return x[i]


def _per_env_bools(value: Any, num_envs: int, what: str) -> np.ndarray:
    arr = _to_numpy(value)
    assert isinstance(arr, np.ndarray) and arr.shape == (num_envs,), \
        f"{what} must have shape ({num_envs},) (one per copy), got {getattr(arr, 'shape', type(arr).__name__)}"
    assert arr.dtype == np.bool_, f"{what} must be boolean, got dtype {arr.dtype}"
    return arr


def _check_reset(result: Any, num_envs: int, what: str) -> tuple[Any, np.ndarray, dict]:
    assert isinstance(result, tuple) and len(result) == 3, f"{what} must return (obs, embodiment_rejected, info)"
    obs, rejected, info = result
    rejected = _per_env_bools(rejected, num_envs, f"embodiment_rejected from {what}")
    assert isinstance(info, dict), f"info from {what} must be a dict, got {type(info).__name__}"
    return obs, rejected, info


def _check_step(result: Any, num_envs: int) -> tuple[Any, np.ndarray, dict]:
    assert isinstance(result, tuple) and len(result) == 5, "step() must return (obs, reward, terminated, truncated, info)"
    obs, reward, terminated, truncated, info = result
    reward = _to_numpy(reward)
    assert reward.shape == (num_envs,), f"reward must have shape ({num_envs},), got {reward.shape}"
    _per_env_bools(terminated, num_envs, "terminated")
    _per_env_bools(truncated, num_envs, "truncated")
    assert isinstance(info, dict), f"info from step() must be a dict, got {type(info).__name__}"
    return obs, reward, info


def _rollout(env: Any, seed: int, actions: list[Any]) -> tuple[Any, list[Any]]:
    obs, rejected, _ = _check_reset(env.reset(seed=seed), env.num_envs, "reset(seed=...)")
    assert not rejected.any(), "reset() with the base design rejected a copy"
    out = []
    for action in actions:
        step_obs, reward, *_ = _check_step(env.step(action), env.num_envs)
        out.append((step_obs, reward))
    return obs, out


def check_env(env: Any, *, seed: int = 0, num_steps: int = 5) -> None:
    """Check that a fresh co-design vector environment follows the codesign_gym API contract.

    Pass the vector environment returned by your ``build_vec`` (or ``make_vec``'s ``env``) before calling ``reset``.
    It is reset and stepped ``num_steps`` times with sampled actions, several times over; the base design must be valid.
    Raises ``AssertionError`` naming the first rule that fails. Checked:

    - the attributes ``num_envs``, ``single_observation_space``, ``single_action_space``, ``embodiment_space`` and
      ``base_embodiment``, with the base design inside ``embodiment_space``;
    - ``step`` before the first ``reset`` raises ``RuntimeError``;
    - ``validate_embodiment`` returns one bool per copy, never raises (also not on garbage), and accepts the base design;
    - ``reset`` returns ``(obs, embodiment_rejected, info)`` with one bool per copy, and accepts ``embodiment=None``,
      the base design and a per-copy list of ``None``;
    - ``step`` returns the Gymnasium 5-tuple with one reward, ``terminated`` and ``truncated`` per copy, and accepts
      ``embodiment=None``;
    - the same seed gives the same observations and rewards (floats to ``RTOL`` = 1e-6 / ``ATOL`` = 1e-9, so GPU
      round-off from parallel sums passes; integers and bools exactly);
    - ``reset(options={"reset_mask": mask})`` leaves the unmasked copies alone (skipped when ``metadata`` sets
      ``supports_partial_reset`` to False or the autoreset mode is ``DISABLED``).
    """
    for attr in ("num_envs", "single_observation_space", "single_action_space", "embodiment_space", "base_embodiment"):
        assert hasattr(env, attr), f"the environment has no {attr!r} attribute"
    n = int(env.num_envs)
    assert n >= 1, "num_envs must be >= 1"
    assert isinstance(env.embodiment_space, gym.spaces.Space), "embodiment_space must be a gymnasium Space"
    assert env.embodiment_space.contains(env.base_embodiment), "base_embodiment is not inside embodiment_space"

    # Step before reset.
    action_rng = np.random.default_rng(seed)
    env.action_space.seed(int(action_rng.integers(2 ** 31)))
    try:
        env.step(env.action_space.sample())
    except RuntimeError:
        pass
    else:
        raise AssertionError("step() before the first reset() must raise RuntimeError")

    # validate_embodiment: one bool per copy, never raises.
    for design, label, expected in ((env.base_embodiment, "the base design", True), ([None] * n, "a list of None", None),
                                    (_NOT_A_DESIGN, "a string", False), ([env.base_embodiment] * (n + 1), "a batch one too long", None)):
        try:
            valid = env.validate_embodiment(design)
        except Exception as error:  # noqa: BLE001 - the contract is that it never raises
            raise AssertionError(f"validate_embodiment({label}) raised {type(error).__name__}: {error}; it must return "
                                 "False for an impossible design instead") from error
        valid = _per_env_bools(valid, n, f"validate_embodiment({label})")
        if expected is True:
            assert valid.all(), "validate_embodiment rejected the base design"
        elif expected is False:
            assert not valid.any(), f"validate_embodiment accepted {label}"

    # Reset with each form of the base design, then step with embodiment=None.
    for kwargs, label in (({}, "reset()"), ({"embodiment": env.base_embodiment}, "reset(embodiment=base)"),
                          ({"embodiment": [None] * n}, "reset(embodiment=[None] * num_envs)")):
        _, rejected, _ = _check_reset(env.reset(seed=seed, **kwargs), n, label)
        assert not rejected.any(), f"{label} rejected the base design"
    _check_step(env.step(env.action_space.sample(), embodiment=None), n)

    # Seed reproducibility.
    actions = [env.action_space.sample() for _ in range(num_steps)]
    first, second = _rollout(env, seed, actions), _rollout(env, seed, actions)
    assert _equal(first[0], second[0]), "reset(seed=s) twice gave different observations"
    for t, (a, b) in enumerate(zip(first[1], second[1])):
        assert _equal(a[0], b[0]), f"the same seed and actions gave different observations at step {t}"
        assert _equal(a[1], b[1]), f"the same seed and actions gave different rewards at step {t}"

    # Partial reset.
    no_partial = env.metadata.get("supports_partial_reset") is False \
        or env.metadata.get("autoreset_mode") == gym.vector.AutoresetMode.DISABLED
    if n >= 2 and not no_partial:
        _, steps = _rollout(env, seed, actions)
        before = steps[-1][0] if steps else None
        mask = np.zeros(n, dtype=bool)
        mask[0] = True
        obs, rejected, _ = _check_reset(env.reset(options={"reset_mask": mask}), n, "reset(options={'reset_mask': mask})")
        assert not rejected[1:].any(), "a partial reset rejected a copy outside the mask"
        if before is not None:
            for i in range(1, n):
                assert _equal(_lane(obs, i), _lane(before, i)), f"a partial reset of copy 0 changed the observation of copy {i}"
        _check_step(env.step(env.action_space.sample()), n)
