# API reference

## Entry points

```{eval-rst}
.. autofunction:: codesign_gym.make
.. autofunction:: codesign_gym.make_vec
.. autofunction:: codesign_gym.list_envs
```

`codesign_gym.REGISTRY` maps each environment id to its builder (`"module:function"`) and default keyword arguments.

## Environment classes

`make_vec` returns a subclass of {class}`core.codesign_vec_env.CoDesignVecEnv`. `make` wraps it in {class}`codesign_gym.SingleEnv`, which removes the batch axis.
Both base classes are also importable from the public package, as `codesign_gym.CoDesignVecEnv` and `codesign_gym.CoDesignEnv`;
environments in other packages should import them from there.

```{eval-rst}
.. autoclass:: codesign_gym.SingleEnv
   :members: reset, step, validate_embodiment, render, close

.. autoclass:: core.codesign_vec_env.CoDesignVecEnv
   :members: reset, step, validate_embodiment

.. autoclass:: core.codesign_env.CoDesignEnv
   :members: reset, step, validate_embodiment
```

## Checking an environment

For environment authors ([Adding an environment](adding-an-environment.md)): the counterpart of Gymnasium's `check_env`.

```{eval-rst}
.. autofunction:: codesign_gym.utils.check_env
```

## 3D rendering helpers

The `filament_3d` render mode ([Rendering](tutorials/rendering.md#3d-frames-filament_3d)) is built on `core.render3d`: an env's
`render3d.py` turns its state into a list of {class}`core.render3d.Prim` each frame, and a {class}`core.render3d.PrimScene` renders them.

```{eval-rst}
.. autofunction:: core.render3d.filament_available

.. autoclass:: core.render3d.Prim

.. autoclass:: core.render3d.PrimScene
   :members: render, close
```

## Return values

| Call | Returns |
|---|---|
| `make(env_id, **kwargs)` | `(env, base_embodiment)` |
| `make_vec(env_id, num_envs, **kwargs)` | `(env, base_embodiment)` |
| `env.reset(seed=None, options=None, embodiment=None)` | `(obs, embodiment_rejected, info)` |
| `env.step(action, embodiment=None)` | `(obs, reward, terminated, truncated, info)` |
| `env.validate_embodiment(design)` | `bool` (`make`) or one bool per copy (`make_vec`) |
