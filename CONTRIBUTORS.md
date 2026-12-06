# Contributors

Some code reached this repository through integrations from other CamRAL repositories, so the commit history does not always show
who designed and built an environment. Authorship is recorded here instead.

<sup>1</sup> University of Cambridge · <sup>2</sup> Technical University of Munich · <sup>3</sup> Carnegie Mellon University · <sup>4</sup> MorphoAI

## API

**Design and implementation:** Aviraj Newatia<sup>1</sup> and Leonard Pleiss<sup>2</sup>.
The API aims to be a minimal co-design extension of Gymnasium for the ML community.

## Environments

| Environment | Origin | Contributors |
|---|---|---|
| **Ball Catcher** | From scratch | Built by Yordan Tsvetkov<sup>1</sup>, Rika Antonova<sup>1</sup>, Leonard Pleiss<sup>2</sup>; integrated by Leonard Pleiss<sup>2</sup>, Aviraj Newatia<sup>1</sup> |
| **Solar Panel Cleaner** | From scratch | Built by Yordan Tsvetkov<sup>1</sup>, Rika Antonova<sup>1</sup>; integrated by Aviraj Newatia<sup>1</sup> |
| **Truck Unloading Line** | From scratch | Built by Yordan Tsvetkov<sup>1</sup>; integrated by Aviraj Newatia<sup>1</sup> |
| **NeroGrasp** (incl. NeroGrasp-Tools) | From scratch | Aviraj Newatia<sup>1</sup>, Rika Antonova<sup>1</sup> (earlier contributions from Austin Yang) |
| **Shape-shifting Hand** (Rotate, Pick Up) | From scratch | Built by Yordan Tsvetkov<sup>1</sup>; integrated by Aviraj Newatia<sup>1</sup> |
| **Soft Walker** | From scratch (differentiable JAX soft-body engine with a native Warp backend) | Built by Andrew Spielberg<sup>3,4</sup>; integrated by Aviraj Newatia<sup>1</sup> |
| **LQ Structure** | From scratch | Aviraj Newatia<sup>1</sup> |
| **Microgrid** | Built on [python-microgrid (pymgrid)](https://github.com/Total-RD/pymgrid) | Aviraj Newatia<sup>1</sup> |
| **Wireless Network** | Built on [mobile-env](https://github.com/stefanbschneider/mobile-env) | Aviraj Newatia<sup>1</sup> |
| **Racing** | Built on [f1tenth_gym_jax](https://github.com/f1tenth/f1tenth_gym_jax) (vendored, see below) | Aviraj Newatia<sup>1</sup> |
| **Warehouse** | Built on [Jumanji](https://github.com/instadeepai/jumanji) | Aviraj Newatia<sup>1</sup> |
| **Pokémon** | Built on [Pokémon Showdown](https://pokemonshowdown.com) and [poke-env](https://github.com/hsahovic/poke-env) | Aviraj Newatia<sup>1</sup> (visuals from Pokémon Showdown) |
| **Gym MuJoCo ports** (Ant, HalfCheetah, Hopper, Humanoid, HumanoidStandup, Swimmer, Walker2d) | Ported to MuJoCo Warp with a co-design body | Aviraj Newatia<sup>1</sup> |

## Tutorials

| Material | Contributors |
|---|---|
| Notebooks in `notebooks/` | Yordan Tsvetkov<sup>1</sup>, Ruth Lu<sup>1</sup> |

## Third-party code

These files are copied or adapted from other projects and keep their original licences.

| Path | Source | Licence |
|---|---|---|
| `src/envs/f1tenth/_vendor/f1tenth_gym_jax/` | [f1tenth_gym_jax](https://github.com/f1tenth/f1tenth_gym_jax) `1b4eb3f`, whole package (see `_vendor/UPSTREAM.md`) | MIT |
| `src/envs/f1tenth/_vendor/jax_pf/` | [jax_pf](https://github.com/hzheng40/jax_pf) `1b1417d`, ray marcher | MIT |
| `src/envs/f1tenth/assets/maps/Spielberg/` | f1tenth_gym_jax `maps/Spielberg/` | MIT |
| `src/envs/f1tenth/assets/maps/levine/` | [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros) (centre line added here; see `SOURCE.md`) | MIT |
| `src/envs/{ant,half_cheetah,hopper,humanoid,humanoid_standup,swimmer,walker2d}/assets/robot.xml` | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) MuJoCo assets, re-authored for co-design | MIT |
| `src/core/render3d/_showcase.py` | Google robotics toolkit showcase turntable script, trimmed (header kept) | Apache-2.0 |
| `src/envs/soft_walker/engine/warp_native/krylov.py` | [NVIDIA Warp](https://github.com/NVIDIA/warp) 1.16 GMRES (see `src/envs/soft_walker/NOTICE.md`) | Apache-2.0 |
| `notebooks/helpers/ppo_mujoco.py` | [CleanRL](https://github.com/vwxyzjn/cleanrl) `ppo_continuous_action.py` | MIT |
