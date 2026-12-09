# Adding an environment

New environments live in **their own repository and package**, the way third-party environments work in Gymnasium. Your
package depends on `codesign-gym`, subclasses its base class, and adds its ids to the registry when it is imported. Users
install your package next to `codesign-gym` and use the same API:

```python
import codesign_gym as cg
import codesign_point_mass  # notest  (your package: importing it registers its ids)

env, base = cg.make_vec("PointMass-v0", num_envs=8)
```

The environments bundled in this repository are the core benchmark. Pull requests here are for the core API, the docs and the
bundled environments; a new environment goes in its own repository and is listed on [Third-party environments](third-party-environments.md).

## 1. Start from the template

The [environment template](https://github.com/camral/codesign-gym-env-template) is a working package with one environment
(`PointMass-v0`) and its tests. Create your repository from it, then rename the package, the distribution name and the ids
(its README lists what to rename).

```text
pyproject.toml                # depends on codesign-gym
src/codesign_point_mass/
  __init__.py                 # registers the ids on import
  registration.py             # build_vec: the builder codesign_gym calls
  vector_env.py               # the environment (a CoDesignVecEnv)
tests/
  test_point_mass.py          # check_env plus your own tests
```

Depend on the core install. If you reuse a bundled family's stack, depend on its extra instead (for example
`codesign-gym[mujoco]`):

```toml
dependencies = ["codesign-gym @ git+https://github.com/camral/codesign-gym"]
```

## 2. Write the vector environment

Subclass {class}`codesign_gym.CoDesignVecEnv <core.codesign_vec_env.CoDesignVecEnv>`. It supplies the public `reset`, `step` and `validate_embodiment`; you implement
three hooks with your own vectorisation (NumPy, JAX `vmap`, batched simulator worlds, processes):

- `_reset(seed, options, embodiment)` returns `(obs, embodiment_rejected, info)`,
- `_step(actions, embodiment)` returns `(obs, rewards, terminations, truncations, info)`,
- `_validate_embodiment(embodiment)` returns one bool per copy.

This environment pushes a point mass to the origin. The design is the mass: heavier is slower to move but costs more. It is the
template's `vector_env.py`:

```python
import numpy as np
from gymnasium import spaces

from codesign_gym import CoDesignVecEnv
from codesign_gym.utils import check_env


class PointMassVectorEnv(CoDesignVecEnv):
    # The mass cannot change mid-episode: the base class drops a design passed to step() and warns.
    metadata = {**CoDesignVecEnv.metadata, "supports_transition_embodiment": False, "supports_partial_reset": True}

    def __init__(self, num_envs, *, is_eval_env=False, horizon=100):
        super().__init__(
            num_envs,
            single_observation_space=spaces.Box(-np.inf, np.inf, (2,), np.float64),   # position, velocity
            single_action_space=spaces.Box(-1.0, 1.0, (1,), np.float64),             # force
            embodiment_space=spaces.Box(0.1, 10.0, (1,), np.float64),                # mass
            base_embodiment=np.array([1.0]),
            is_eval_env=is_eval_env,
        )
        self.horizon = int(horizon)
        self.mass = np.ones(num_envs)
        self.state = np.zeros((num_envs, 2))
        self.t = np.zeros(num_envs, dtype=int)
        self.ended = np.zeros(num_envs, dtype=bool)      # copies that autoreset on the next step
        self.rejected = np.zeros(num_envs, dtype=bool)   # copies whose last design was rejected
        self.rng = None                                  # None until the first reset

    # ------------------------------------------------------------------ designs
    def _designs(self, embodiment):
        """One design per copy, or None for a batch of the wrong size. None (or a None entry) is the base design."""
        if embodiment is None:
            return [self.base_embodiment] * self.num_envs
        if isinstance(embodiment, (list, tuple)):
            if len(embodiment) != self.num_envs:
                return None
            return [self.base_embodiment if d is None else d for d in embodiment]
        return [embodiment] * self.num_envs

    def _validate_embodiment(self, embodiment):
        # Structural only: reject impossible designs (wrong shape, out of bounds, not numbers), never bad ones. Never raise.
        designs = self._designs(embodiment)
        if designs is None:
            return np.zeros(self.num_envs, dtype=bool)
        valid = []
        for d in designs:
            try:
                d = np.asarray(d, dtype=np.float64)
            except (TypeError, ValueError):
                valid.append(False)
                continue
            valid.append(bool(self.embodiment_space.contains(d)))
        return np.array(valid)

    # ------------------------------------------------------------------ reset / step
    def _spawn(self, mask):
        k = int(mask.sum())
        self.state[mask] = np.c_[self.rng.uniform(-1.0, 1.0, k), np.zeros(k)]
        self.t[mask] = 0
        self.ended[mask] = False

    def _reset(self, *, seed=None, options=None, embodiment=None):
        mask = np.ones(self.num_envs, dtype=bool)
        if options and "reset_mask" in options:
            mask = np.asarray(options["reset_mask"], dtype=bool)
            if mask.shape != (self.num_envs,):
                raise ValueError(f"reset_mask must have shape ({self.num_envs},)")
        designs = self._designs(embodiment)
        if designs is None:
            raise ValueError(f"expected one design or {self.num_envs} designs")
        if seed is not None or self.rng is None:
            self.rng = np.random.default_rng(seed)
        valid = self._validate_embodiment(embodiment)
        rejected = mask & ~valid
        for i in np.flatnonzero(mask & valid):
            self.mass[i] = float(np.asarray(designs[i], dtype=np.float64)[0])
        self.rejected[mask] = rejected[mask]
        self._spawn(mask)
        return self.state.copy(), rejected, {}

    def _step(self, actions, embodiment=None):
        if self.rng is None:
            raise RuntimeError("call reset() before step()")
        if self.rejected.any():
            raise RuntimeError(f"copies {np.flatnonzero(self.rejected).tolist()} have a rejected design; reset them first")
        restart = self.ended.copy()        # Gymnasium NEXT_STEP: a copy that ended last step restarts now
        force = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.num_envs, -1)[:, 0], -1.0, 1.0)
        self.state[:, 1] += 0.1 * force / self.mass
        self.state[:, 0] += 0.1 * self.state[:, 1]
        self.t += 1
        reward = -self.state[:, 0] ** 2 - 0.01 * self.mass
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = self.t >= self.horizon
        if restart.any():                  # the restarted copies ignore this step's action
            self._spawn(restart)
            reward[restart], truncated[restart] = 0.0, False
        self.ended = terminated | truncated
        return self.state.copy(), reward, terminated, truncated, {}


check_env(PointMassVectorEnv(4))                     # passes: see step 5
envs = PointMassVectorEnv(3)
obs, rejected, info = envs.reset(seed=0, embodiment=[np.array([0.5]), None, np.array([20.0])])
print(rejected)                                      # [False False  True]: 20 kg is out of bounds
```

Rules to follow (the full contract is in [Concepts](concepts.md) and the README):

- **Validate structure only.** Reject impossible designs (out of bounds, wrong shape), never bad ones. Low reward is the signal for
  a bad design. `validate_embodiment` never raises; `reset` marks an impossible design in `embodiment_rejected`.
- **Accept every design form.** One design (used for every copy), a batch with one row per copy, or a per-copy list where `None`
  is the base design at reset and "keep the current design" at step.
- **Keep spaces fixed.** Size observation and action spaces for the largest design, and pad and mask smaller ones.
- **Do not observe the design** unless the task needs it.
- **Reset and autoreset like Gymnasium vector envs.** `step` before the first `reset` raises `RuntimeError("call reset() before
  step()")`, stepping a rejected copy raises, `options={"reset_mask": mask}` resets only the masked copies, and a copy that ends
  restarts on the next step (`NEXT_STEP`). If your environment cannot do partial resets, set `"supports_partial_reset": False` in
  `metadata` and raise on a partial mask.
- **Set `supports_transition_embodiment`** to `False` if the design cannot change mid-episode. The base class then ignores a design
  passed to `step` and warns.

## 3. Add a builder

`registration.py` holds a `build_vec` function. It returns the vector environment, which must expose `base_embodiment`:

```python
# src/codesign_point_mass/registration.py  # notest
from .vector_env import PointMassVectorEnv


def build_vec(num_envs, *, is_eval_env=False, **cfg):
    return PointMassVectorEnv(num_envs, is_eval_env=is_eval_env, **cfg)
```

`make_vec(env_id, num_envs, **cfg)` calls it with the id's default keyword arguments, overridden by `cfg`.

## 4. Register the ids on import

In your package's `__init__.py`, add one row per id to `codesign_gym.REGISTRY`: the builder as a `"module:function"`
string and its default keyword arguments. The builder's module is imported only when the id is made, so heavy dependencies load
lazily. Several ids can share one builder with a keyword such as `{"setup": "hard"}`:

```python
# src/codesign_point_mass/__init__.py  # notest
from codesign_gym import REGISTRY

ENV_IDS = {
    "PointMass-v0":      ("codesign_point_mass.registration:build_vec", {}),
    "PointMass-Long-v0": ("codesign_point_mass.registration:build_vec", {"horizon": 400}),
}

for _env_id, _entry in ENV_IDS.items():
    if REGISTRY.get(_env_id, _entry) != _entry:
        raise ValueError(f"{_env_id!r} is already registered by another package; pick another id")
    REGISTRY[_env_id] = _entry
```

Ids are global, so pick unique ones (a lab or project prefix helps, for example `MyLab-Gripper-v0`). After `import
codesign_point_mass`, `make`, `make_vec` and `list_envs` work with your ids like the bundled ones.

## 5. Test

{func}`codesign_gym.utils.check_env` is the counterpart of Gymnasium's `check_env`. Pass it a fresh vector environment (before
any `reset`); it raises an `AssertionError` naming the first rule your environment breaks. Add your own tests for the task:

```python
# tests/test_point_mass.py  # notest
import codesign_gym as cg
from codesign_gym.utils import check_env

import codesign_point_mass  # registers the ids


def test_api_contract():
    env, _ = cg.make_vec("PointMass-v0", num_envs=4)
    check_env(env)
```

## 6. Document and list it

- Write a README for your repository: what the task is, the design space (layout, bounds, how to build a design), observations,
  actions and reward, install steps, and how to cite it. Add a licence.
- List the environment on [Third-party environments](third-party-environments.md): open a pull request here adding one row.

## Optional: a 3D view (`filament_3d`)

Environments without a MuJoCo scene can add the `filament_3d` render mode (see [Rendering](tutorials/rendering.md#3d-frames-filament_3d)).
Copy [`src/envs/lq_structure/render3d.py`](https://github.com/camral/codesign-gym/blob/main/src/envs/lq_structure/render3d.py) (it needs the `render3d` extra):

- A `build(...)` function turns the env's own state and design into a list of {class}`core.render3d.Prim` (boxes, cylinders,
  capsules, spheres, ellipsoids with a colour and a finish), and `pool_counts(...)` gives the most of each type a frame can use.
- Keep the number of prims and their sizes fixed while the design is fixed: Filament bakes them into the renderer, so a change
  rebuilds it. Place unused prims at `core.render3d.FAR` instead of leaving them out (a force arrow, for example, is a fixed set of
  segments, some parked).
- In the env, add `"filament_3d"` to `metadata["render_modes"]`, make one scene per copy on its first render, and when
  `core.render3d.filament_available()` is false call `warn_fallback(...)` once and return the 2D frames.
- List every display-only choice (scales, proportions, colours, camera) in the env README, and test the state-to-prim mapping
  without a GPU plus a render smoke test skipped without Filament (see `tests/test_render3d_lq.py`).

## For maintainers: bundled environments

The environments in this repository follow the same steps, inside the repository instead of a separate package:

- the package is `src/envs/<name>/` (builder in `registration.py`), and its row goes in `REGISTRY` in `src/codesign_gym/registry.py`;
- an optional dependency set becomes an extra in `pyproject.toml`, mapped in `EXTRAS` in the same file;
- tests go under `tests/`; the README in `src/envs/<name>/README.md` is included in `docs/envs/<name>/` (copy `docs/envs/lq_structure/`),
  and the folder is added to `ENV_SECTIONS` in `docs/conf.py`.
