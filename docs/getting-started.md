# Getting started

## Install

You need Python 3.12 or later. We recommend [uv](https://docs.astral.sh/uv/); Conda works with `pip` inside the Conda environment (see [CONTRIBUTING.md](https://github.com/camral/codesign-gym/blob/main/CONTRIBUTING.md)), but some optional installs may not.

```bash
git clone https://github.com/camral/codesign-gym
pip install -e './codesign-gym[all]'
```

`pip install -e ./codesign-gym` alone installs only the core API. Each environment family is an extra; install only the ones you need, e.g. `pip install -e './codesign-gym[lq,racing]'`. `make()` names the extra when one is missing.

| Extra | Environments |
|---|---|
| `lq` | LQ Structure (`LQStructure-*`) |
| `microgrid` | Microgrid (`Microgrid-*`) |
| `network` | Wireless Network (`Network-*`) |
| `warehouse` | Warehouse (`Warehouse-*`) |
| `racing` | Racing (`Racing-*`) |
| `mujoco` | Ball Catcher, Solar Panel Cleaner, Truck Unloading Line and the seven Gym MuJoCo ports (`*-v4`) |
| `nerograsp` | NeroGrasp (`NeroGrasp-*`) |
| `hand` | Shape-shifting Hand (`RotateInHand-*`, `HandPickUp-*`) |
| `softwalker` | Soft Walker (`SoftWalker-*`) |
| `pokemon` | Pokémon (`Pokenv-*`); also needs Node.js 22 or later and `codesign-gym-install-showdown` |
| `render3d` | `render_mode="filament_3d"` (LQ Structure, Microgrid, Wireless Network, Warehouse, Racing). |
| `dev` | Tests: then run `pytest` |
| `tutorial` | The notebooks in `notebooks/` |
| `all` | All of the above |

The `hand` extra installs a [pinned MuJoCo Warp 4.0.1 fork](https://github.com/y-tsvetkov/mujoco_warp/commit/3831db998ac7df24f01ce6312862c28d027ad901) with the small-heightfield contact and GJK witness fixes. It replaces MuJoCo Warp for every MuJoCo environment in that Python environment.
With uv, add `--no-sources` whenever `hand` (or `all`) is in the extras: the fork's own `pyproject.toml` points uv at a MuJoCo development index that has no `mujoco-core` 4.0.1, and pip ignores that setting.
For JAX on an NVIDIA GPU (Racing, Warehouse), run `codesign-gym-install-jax-gpu`. For Pokémon, see [Pokémon](envs/pokenv/index.md).

Check the install:

```python
from codesign_gym import list_envs

print(len(list_envs()), "environments")
print(list_envs()[:5])
```

## Your first episode

Every environment is created with {func}`codesign_gym.make` (one copy) or {func}`codesign_gym.make_vec` (many copies).
Both return the environment and its **base design**, the default design the environment starts from.

```python
from codesign_gym import make

env, base = make("LQStructure-LQR")
print(env.embodiment_space)        # the space of all designs
print(base["masses"])              # the base design is a member of it

obs, rejected, info = env.reset(seed=0, embodiment=base)
episode_return = 0.0
terminated = truncated = False
while not (terminated or truncated):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    episode_return += reward
print("return", episode_return)
env.close()
```

Two things differ from plain Gymnasium:

- `reset` takes an `embodiment` and returns **three** values: `(obs, rejected, info)`. `rejected` is `True` when the design is impossible (see [Rejection](concepts.md#rejection)).
- `make` returns `(env, base)`, not just `env`.

## Try a design

A design is a member of `env.embodiment_space`. Here, the LQ chain gets heavier masses and stiffer springs:

```python
import numpy as np
from codesign_gym import make

env, base = make("LQStructure-LQR")
design = {**base, "masses": np.full(6, 1.8), "stiffness": np.full(6, 4.0)}
print(env.validate_embodiment(design))      # True: inside the bounds

obs, rejected, info = env.reset(seed=0, embodiment=design)
print(rejected)                             # False
env.close()
```

An impossible design, such as a mass outside its bounds, is rejected:

```python
import numpy as np
from codesign_gym import make

env, base = make("LQStructure-LQR")
too_heavy = {**base, "masses": np.full(6, 10.0)}
print(env.validate_embodiment(too_heavy))   # False
env.close()
```

## Next steps

- [Concepts](concepts.md) explains designs, rejection, vector environments, seeds and autoreset.
- [Tutorials](tutorials/index.md) build a full co-design loop.
- [Environments](envs/index.md) lists every environment with its design space and examples.
