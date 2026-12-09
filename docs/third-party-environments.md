# Third-party environments

Co-design environments that live in their own repositories and plug into `codesign-gym`, like Gymnasium's
[third-party environments](https://gymnasium.farama.org/environments/third_party_environments/). Each one is a separate package:
install it next to `codesign-gym`, import it to register its ids, then use `make` / `make_vec` as usual.

```python
import codesign_gym as cg
import their_package  # notest  (registers the package's ids)

env, base = cg.make_vec("TheirEnv-v0", num_envs=8)
```

These packages are maintained by their authors, not by the `codesign-gym` maintainers. They are listed here when they pass
{func}`codesign_gym.utils.check_env`.

| Environment | Ids | Design | Control | Repository |
|---|---|---|---|---|
| *None yet: add yours* | | | | |

## Add yours

1. Build the environment as its own package: follow [Adding an environment](adding-an-environment.md), starting from the
   [environment template](https://github.com/camral/codesign-gym-env-template).
2. Make sure its tests run {func}`codesign_gym.utils.check_env`, and its README covers the design space, observations, actions,
   reward and install steps.
3. Open a pull request on [codesign-gym](https://github.com/camral/codesign-gym) adding one row to the table above.
