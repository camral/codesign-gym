# Codesign Gym

Benchmarks for **co-design**: optimizing an agent's design (its body, layout or team) together with its control policy.
The API is [Gymnasium](https://gymnasium.farama.org) with one addition, the design, which the API calls the *embodiment*.

**Documentation: [codesign-gym.readthedocs.io](https://codesign-gym.readthedocs.io)**

## Install

You need Python 3.12 or later. We recommend [uv](https://docs.astral.sh/uv/).

```bash 
git clone https://github.com/camral/codesign-gym
cd codesign-gym
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --no-sources -e '.[all]'      # every environment
```

To install only some environments, name their extras instead, e.g. `'.[lq,racing]'`. The extras, and the extra steps for
Pokémon and JAX on a GPU, are listed in [Getting started](https://codesign-gym.readthedocs.io/en/latest/getting-started.html).

## Quick start

```python
from codesign_gym import make

env, base = make("LQStructure-LQR")          # base = the default design
design = env.embodiment_space.sample()
obs, rejected, info = env.reset(seed=0, embodiment=design)
if not rejected:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

`make_vec(env_id, num_envs)` gives many copies at once. The [API page](https://codesign-gym.readthedocs.io/en/latest/api.html)
explains the rest.

## Environments

| | Environments |
|---|---|
| **Native** (made for co-design) | [Ball Catcher](https://codesign-gym.readthedocs.io/en/latest/envs/ball_catcher/index.html), [Solar Panel Cleaner](https://codesign-gym.readthedocs.io/en/latest/envs/panel_cleaner/index.html), [Truck Unloading Line](https://codesign-gym.readthedocs.io/en/latest/envs/truck_unload/index.html), [NeroGrasp](https://codesign-gym.readthedocs.io/en/latest/envs/nerograsp/index.html), [Shape-shifting Hand](https://codesign-gym.readthedocs.io/en/latest/envs/rotate_in_hand/index.html), [Soft Walker](https://codesign-gym.readthedocs.io/en/latest/envs/soft_walker/index.html) |
| **Reframed** (known tasks with a hidden design problem) | [LQ Structure](https://codesign-gym.readthedocs.io/en/latest/envs/lq_structure/index.html), [Microgrid](https://codesign-gym.readthedocs.io/en/latest/envs/microgrid/index.html), [Wireless Network](https://codesign-gym.readthedocs.io/en/latest/envs/mobile_env/index.html), [Racing](https://codesign-gym.readthedocs.io/en/latest/envs/f1tenth/index.html), [Warehouse](https://codesign-gym.readthedocs.io/en/latest/envs/robot_warehouse/index.html), [Pokémon](https://codesign-gym.readthedocs.io/en/latest/envs/pokenv/index.html) |
| **Extended** (classic tasks with a body you can change) | [Gym MuJoCo ports](https://codesign-gym.readthedocs.io/en/latest/envs/gym_mujoco/index.html): HalfCheetah, Swimmer, Hopper, Walker2d, Ant, Humanoid, HumanoidStandup |

`list_envs()` prints all 92 ids.

## More

- [Notebooks](notebooks/): an end-to-end RL tutorial, the Shape-shifting Hand and NeroGrasp-Tools.
- [Baselines](https://github.com/camral/codesign-baselines): the co-design methods from the paper.
- [Contributing](CONTRIBUTING.md) and [contributors](CONTRIBUTORS.md).

## Citation

```bibtex
@misc{newatia2026codesigngym,
  title  = {Co-Design Gym: A Unified Benchmark for Embodiment-Policy Co-Optimization},
  author = {Newatia, Aviraj and Tsvetkov, Yordan and Pleiss, Leonard and Spielberg, Andrew and Antonova, Rika},
  year   = {2026},
  eprint = {2610.02366},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2610.02366}
}
```
