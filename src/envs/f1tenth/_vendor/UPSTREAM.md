# Vendored packages

Racing (`envs.f1tenth`) runs on copies of two MIT-licensed packages, kept here so the `racing` extra installs from PyPI alone.
Their published requirements (`jax<0.8` and `jax<0.7`, `flax<0.11`, `pillow<12`, and a `jax-pf` dependency that is not on PyPI)
cannot be installed next to codesign-gym's JAX. The code itself runs unchanged on JAX 0.10 / flax 0.12: Racing rollouts matched
JAX 0.7.2 / flax 0.10.7 to float32 rounding.

| Package | Upstream | Commit | Copied |
|---|---|---|---|
| `f1tenth_gym_jax` | https://github.com/f1tenth/f1tenth_gym_jax | `1b4eb3f5161756bb925987753b965b549097742f` (2026-05-28) | the whole `f1tenth_gym_jax/` package |
| `jax_pf` | https://github.com/hzheng40/jax_pf | `1b1417d7d2afbf24a9c6594195c2e872a6b4460a` (2025-07-09) | `src/jax_pf/__init__.py`, `src/jax_pf/ray_marching.py` |

The Spielberg map (upstream `maps/Spielberg/`, which its wheel installs as a top-level `maps/` directory) is in
`../assets/maps/Spielberg/`; the env points the loader at `../assets/maps` through `F1TENTH_GYM_JAX_MAP_DIR`.

Local changes: `f1tenth_gym_jax/envs/f110_env.py` imports `get_scan` from the vendored `jax_pf` (relative import) instead of
the installed package; and the three 2D `jnp.cross` calls (`envs/collision_models.py`, `envs/f110_env.py` x2) are written out as
`a[0] * b[1] - a[1] * b[0]`, the value JAX used to return, because JAX 0.12 removed 2D `jnp.cross`. Nothing else is modified. Each package's LICENSE is kept beside it.
