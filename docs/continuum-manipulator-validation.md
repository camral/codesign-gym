# Continuum implementation validation — 28 November 2026

This records implementation checks, not a benchmark release or a claim that the
baseline solves manipulation. The implementation uses Newton `b3528c6`, Newton
Cosserat `ef57498` (PR #94), SoRoMoX 0.6.0, Warp 1.19, JAX 0.10, MuJoCo 4.0.1,
and PyMeshLab 2025.7.post1. Tests ran with Python 3.12 on Linux; CUDA checks used
an NVIDIA RTX 5090. Panda assets were cached from NVIDIA's Isaac 6.2 USD bundle.

## Automated checks

- CPU continuum suite: 12 passed, including the asset-backed Panda check.
- CUDA continuum suite: 12 passed, including heterogeneous contact stepping,
  sensor observations, variable tendon counts, passive hinges, topology-changing
  partial resets, and Panda attachment/continuation.
- Targeted existing package tests: 51 passed, 2 skipped across seeding,
  embodiment batching, removed-keyword validation, and construction/factory
  behavior. One SolarCleaner check first encountered the sandbox's read-only
  Warp compiler cache and passed when rerun with cache access.
- Ruff and whitespace checks pass. The wheel builds and includes 19 continuum
  package files, including its README.

Reproduce the continuum tests:

```bash
JAX_PLATFORMS=cpu CONTINUUM_PANDA_ASSETS=/path/to/panda-cache \
  pytest tests/continuum_manipulation -q
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  CONTINUUM_TEST_DEVICE=cuda:0 CONTINUUM_PANDA_ASSETS=/path/to/panda-cache \
  pytest tests/continuum_manipulation -q
```

The loaded robot/object test exercises actual contact forces and slip readback.
Overflow is tested as an explicit numerical truncation with a failure score.
Task predicate tests separately cover throws, interrupted holds, unreleased
placements, moving objects, successful release, and numerical failure. These
predicate tests do not constitute a demonstrated physical grasp.

## Physical rollouts

Three heterogeneous three-module bunny scenes completed a 0.2-second sensor-mode
rollout on CPU without numerical errors. The initial original-mesh experiment
exceeded a 256-row allocation. Raising capacity allowed the resting scenes, but
loaded rod/bunny contact later exceeded 1024 rows per world. The default now uses
a deterministic 1000-face quadric simplification with topology, boundary, and
normal preservation; the actual mesh hash is saved with results.

The reproducible `examples/continuum_manipulation/curl_probe.py` then ran three
all-strain robots for four seconds on CUDA, with module lengths 0.20/0.15/0.15 m,
three stiffness scales, and smooth ideal tendon commands up to 14 N. All three
completed without numerical failure. Peak aggregate object contact loads were
approximately 31.3, 39.7, and 28.6 N; positive actuator work was approximately
0.427, 0.377, and 0.424 J. **None achieved a qualifying lift or hold.** The probe
uses no object assistance, prescribed backbone pose, or extra fixture.

A second six-second probe (`curl_probe.py --lift-attempt`) used distal commands
up to 30 N followed by proximal relaxation to attempt lifting. It produced no
qualifying hold; one of three designs reported numerical failure. This is further
evidence that controller design and the tested force/geometry range need calibration.

The simplified collision mesh is an explicit approximation. Its grasp-relevant
accuracy still needs comparison with finer meshes and contact sampling.

## Tooling and numerical fixture

The policy-search example completed two short generations with four policies and
wrote reloadable checkpoints and per-generation reports. This was a tooling
check, not controller-training evidence.

The refinement example replayed identical short cylinder scenes and commands at
7, 13, and 19 Gaussian points. Against 19 points, the maximum sampled-centerline
difference was below 0.09 micrometres at 7 points and below 0.007 micrometres at 13
points; the largest positive-work differences were below 2.3e-8 J and 1.8e-9 J,
respectively. The fixture lasted 0.04 seconds after 0.01 seconds of initialization.
It does not establish long-horizon or grasp-loaded convergence and does not
justify changing the default quadrature count yet.

## Remaining acceptance work

- Demonstrate an unassisted 2.5-second supported lift and a released, settled
  pick-and-place rollout with a reproducible controller.
- Calibrate geometry/stiffness ranges, contact parameters, collision-mesh
  resolution, timestep, and quadrature on those successful rollouts.
- Run held-out scene evaluations, repeated optimization/training seeds, and the
  planned morphology/sensing ablations under equal simulation budgets.
- Profile larger heterogeneous populations and reduce host diagnostic transfers
  before making throughput claims.

The API, simulation integration, tasks, observations, and experiment runners are
available for that work. M0's successful-grasp gate and M6's calibrated benchmark
release remain open.
