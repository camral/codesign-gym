# Contributing

Thanks for helping. This page covers setup, tests, style and how to send a change.

## New environments go in their own repository

Like Gymnasium's [third-party environments](https://gymnasium.farama.org/environments/third_party_environments/), a new
environment lives in its own repository and package. It depends on `codesign-gym`, subclasses `codesign_gym.CoDesignVecEnv`,
adds its ids to `codesign_gym.REGISTRY` when imported, and is tested with `codesign_gym.utils.check_env`. Users install it next
to `codesign-gym` and use the same `make` / `make_vec` API. You keep ownership of it: its code, dependencies, releases and issues.

1. Start from the [environment template](https://github.com/camral/codesign-gym-env-template) and follow
   [docs/adding-an-environment.md](docs/adding-an-environment.md).
2. To list it in the docs, open a pull request here that adds one row to
   [docs/third-party-environments.md](docs/third-party-environments.md).

Pull requests to this repository are for the core API, the docs, and the environments already bundled here. The rest of this
page is about those.

## 1. Set up

Use Python 3.12 or newer. Pick one of the two options.

With `uv` (recommended):

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install --no-sources -e '.[all]'
```

With Conda:

```bash
conda create -n cgym python=3.12
conda activate cgym
pip install -e '.[all]'
```

Use `pip` inside the Conda environment, not `conda install`, for this package and its dependencies. If an optional install
fails under Conda, try `uv`.

`all` installs every environment family plus `dev` (pytest) and `tutorial`; to work on one family, install its extra with `dev`,
e.g. `'.[racing,dev]'`. With uv, `--no-sources` is needed whenever `hand` (or `all`) is included. Pokémon also needs Node.js 22+
and `codesign-gym-install-showdown`, and JAX on an NVIDIA GPU (Racing, Warehouse) `codesign-gym-install-jax-gpu`. See
[Getting started](docs/getting-started.md).

## 2. Make a branch

```bash
git checkout main
git pull
git checkout -b my-change
```

Keep one topic per branch.

## 3. Make the change

- Follow the style of the file you are editing.
- Keep lines under 150 characters.
- Do not run autoformatters (black, ruff format, isort). The exception is `src/envs/soft_walker/`, which is formatted with ruff.
- Do not add large files (videos, checkpoints, datasets) to git.

Rules for environments:

- `validate_embodiment` rejects only impossible designs (out of bounds, wrong shape). A bad design is still valid; it just scores badly.
- In the MuJoCo "offsettable" environments, the policy does not observe the design. Keep it that way.
- Do not loosen the tolerances in `tests/test_gym_fidelity.py`. If it fails, something in the physics changed.
- Do not edit the Soft Walker engine (`src/envs/soft_walker/engine/`). Report problems to its maintainer instead.
- Vendored code keeps its licence header.

A new environment goes in its own repository (see the top of this page). Maintainers adding one to the bundled set follow the
maintainers' section of [docs/adding-an-environment.md](docs/adding-an-environment.md) and add it to [CONTRIBUTORS.md](CONTRIBUTORS.md).

## 4. Keep the API contract

Every environment follows the same contract. New code must keep it, and changes to it need a maintainer's agreement.
The README is the full reference.

- **Creating.** `make(env_id, ...)` and `make_vec(env_id, num_envs, ...)` both return `(env, base_embodiment)`.
- **Design space.** `env.embodiment_space` gives the design bounds, like `action_space` does for actions.
- **Reset.** `reset(seed=None, options=None, embodiment=None)` returns `(obs, embodiment_rejected, info)`.
  `embodiment_rejected` has one bool per copy. Stepping a copy whose design was rejected raises an error.
- **Step.** `step(action, embodiment=None)` returns `(obs, reward, terminated, truncated, info)`. Passing `embodiment`
  changes the design mid-episode where the environment supports it. With `is_eval_env=True`, it is ignored.
- **Validation.** `validate_embodiment(design)` returns one bool per copy and never raises. `reset` and `step` raise on an
  invalid design.
- **Before reset.** Calling `step` before the first `reset` raises `RuntimeError("call reset() before step()")`.
- **Designs.** A design argument can be one design (used for every copy), a batch with one row per copy, or a list per copy
  where `None` means "base design" at reset and "keep the current design" at step.
- **Seeds.** `reset(seed=...)` takes an int or one seed per copy. The same seed gives the same result.
- **Partial resets.** `reset(options={"reset_mask": mask})` resets only the copies where `mask` is true.
- **Autoreset.** A copy that ends is reset on the next step (Gymnasium `NEXT_STEP`). Pokémon (`SAME_STEP`) and NeroGrasp
  (no autoreset) are documented exceptions.
- **Spaces.** Observation and action spaces are fixed per preset, sized for the largest design (padded, never resized).
- **Rendering.** `render()` returns one frame per copy, or one frame with `render(env_idx=i)`.

## 5. Test

Every change needs a test. Run the tests for the code you touched, then the fast suite:

```bash
pytest tests/test_lq_vector.py      # one file
pytest -m "not slow"                # everything except the slow tests
```

- MuJoCo tests on a machine without a display need `MUJOCO_GL=egl`.
- Run the full suite (`pytest`) on a GPU machine before a large change.
- Tests that need a GPU, Vulkan or an optional install skip themselves when it is missing.

## 6. Update the docs

If you change behaviour, update the docs in the same branch:

- the environment's `README.md` (in `src/envs/<name>/`) and its pages in `docs/envs/<name>/`;
- the general pages in `docs/` if the API changes.

Check that the docs build without warnings and that their examples run:

```bash
uv pip install -r docs/requirements.txt
python -m sphinx -W -b html docs docs/_build/html
python docs/check_examples.py docs/envs/<name>/*.md
```

## 7. Send it

```bash
git add <files>
git commit -m "Short summary of the change"
git push -u origin my-change
```

Open a pull request against `main`. In the description, say what changed, why, and how you tested it. Wait for a review before merging.

## Questions

Ask in the pull request, or contact the people listed for that environment in [CONTRIBUTORS.md](CONTRIBUTORS.md).
