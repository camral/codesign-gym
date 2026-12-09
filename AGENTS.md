# AGENTS.md

Instructions for coding agents working in this repository. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Project

`codesign-gym` is a Gymnasium-like package for co-design: an agent's design (the "embodiment") is optimised together with its
control policy. Read `README.md` for the API contract. Code lives in `src/`:

- `src/codesign_gym/`: the public API (`make`, `make_vec`, `list_envs`) and the registry (`registry.py`).
- `src/core/`: base classes (`CoDesignEnv`, `CoDesignVecEnv`), seeding, design batching, and `render3d/` (the `filament_3d` render mode).
- `src/envs/<name>/`: one package per environment, with its own `README.md`.
- `tests/`: pytest suite. `docs/`: Sphinx site (Read the Docs).

## Setup

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install --no-sources -e '.[all]'      # uv (preferred)
conda create -n cgym python=3.12 && conda activate cgym && pip install -e '.[all]'         # or Conda (pip inside it)
```

Use whichever environment already exists in the checkout; do not create a second one. Each environment family is an extra (`registry.EXTRAS`;
`make()` names a missing one); `all` = every family + `dev` + `tutorial`. Install steps are in `docs/getting-started.md`.

## Commands

```bash
pytest tests/test_<area>.py               # tests for what you changed
pytest -m "not slow"                      # fast suite
pytest                                    # full suite (GPU machine)
python -m sphinx -W -b html docs docs/_build/html   # docs must build with no warnings
python docs/check_examples.py docs/envs/<name>/*.md # docs examples must run
```

Headless MuJoCo needs `MUJOCO_GL=egl`.

## Rules

1. Work on a branch, never directly on `main`. One topic per branch.
2. Every change comes with tests. Run them and report the real result, including failures.
3. If you change behaviour, update the environment's `README.md` and `docs/` in the same change.
4. Match the surrounding style. Lines up to 150 characters. Do not run autoformatters, except in `src/envs/soft_walker/` (ruff).
5. Keep changes small and on topic. No unrelated refactors or renames.
6. Do not commit secrets, large binaries, videos, checkpoints or generated files (`docs/_build`, `docs/_generated`).
7. Do not add AI attribution lines (for example `Co-Authored-By` an AI tool, or "Generated with ...") to commits or pull requests.
8. Ask a maintainer before you change a public API, a default, a dependency pin, physics/solver settings, or test tolerances.

## API contract (do not break)

- `make` / `make_vec` return `(env, base_embodiment)`; designs are bounded by `env.embodiment_space`.
- Vectorised `reset(seed, options, embodiment)` returns `(obs, embodiment_rejected, info)` (one bool per copy).
  `step(action, embodiment=None)` returns the Gymnasium 5-tuple; with `is_eval_env=True` the embodiment is dropped.
- `validate_embodiment` returns one bool per copy and never raises; `reset` / `step` raise on an invalid design; stepping a
  rejected copy raises; `step` before the first `reset` raises `RuntimeError("call reset() before step()")`.
- Design arguments: one design (broadcast), a per-copy batch, or a per-copy list where `None` = base design at reset / keep at step.
- Seeds: int or one per copy, reproducible. Partial reset: `options={"reset_mask": mask}`.
- Autoreset is Gymnasium `NEXT_STEP` (exceptions: Pokémon `SAME_STEP`, NeroGrasp disabled).
- Spaces are fixed per preset at the largest design size (padded, never resized).
- `render()` returns a tuple of frames, or one frame with `render(env_idx=i)` where supported.

## Environment rules

- `validate_embodiment` rejects only impossible designs (out of bounds, wrong shape, duplicates). Never reject a design for being bad.
- Each environment vectorises itself. Do not wrap environments in Gymnasium's Sync/Async vector envs.
- In the MuJoCo "offsettable" environments the policy does not observe the design. Keep it that way.
- `tests/test_gym_fidelity.py` tolerances are fixed. A failure means the physics changed; do not loosen them.
- Do not edit `src/envs/soft_walker/engine/` (maintained separately).
- Vendored code keeps its licence header (for example `src/core/render3d/_showcase.py`).
- New environments live in their own repository, not here (like Gymnasium's third-party environments): start from the template
  (github.com/camral/codesign-gym-env-template), follow `docs/adding-an-environment.md`, subclass `codesign_gym.CoDesignVecEnv`,
  register ids in `codesign_gym.REGISTRY` on import, test with `codesign_gym.utils.check_env`, and list it via a PR adding a row
  to `docs/third-party-environments.md`. Only add an environment to `src/envs/` (plus `registry.py` and `CONTRIBUTORS.md`) when a
  maintainer asks for a bundled one.

## Finishing

Before you say a change is done: tests pass, docs build, and the diff contains only what the task needs. Open a pull request
against `main` describing what changed, why, and how it was tested. Do not merge it yourself.
