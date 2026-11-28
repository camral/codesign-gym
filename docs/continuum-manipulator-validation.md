# Continuum implementation validation — 28 November 2026

This records implementation checks and a successful fixed-scene lift fixture.
Benchmark-wide calibration remains open. The implementation uses Newton `b3528c6`, Newton
Cosserat `ef57498` (PR #94), SoRoMoX 0.6.0, Warp 1.19, JAX 0.10, MuJoCo 4.0.1,
and PyMeshLab 2025.7.post1. Tests ran with Python 3.12 on Linux; CUDA checks used
an NVIDIA RTX 5090. Panda assets were cached from NVIDIA's Isaac 6.2 USD bundle.

## Automated checks

- CPU continuum suite: 13 passed, followed by two targeted passes covering the
  added five-module endpoint regression and maximum-lift reporting (14 unique tests).
- CUDA continuum suite: 14 passed, including heterogeneous contact stepping,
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

### Probe diagnosis and arm corrections

Instrumenting the stronger curl reproduced its failure at approximately 1.469 s
in the softest lane, with the public contact count clamped at the 1024-row limit.
Failed solves now recount buffered per-world contacts to distinguish capacity
overflow from nonfinite states and solver nonconvergence. The default allocation
is 2048 rows per world. Reports include the failure reason, peak contact count,
and maximum COM rise; replay frames identify the first episode so autoresets
cannot be mistaken for continuation of the failed rollout.

The Panda probes exposed two overlapping collision interfaces. The coarse
link1/link3 shoulder housings generated about 2.46 kN at 44 mm penetration. This
pair is excluded in the MoveIt Panda collision configuration and is now excluded
here. The terminal-link capsule also extends 13 mm beyond the flange; rod
proxies within that mount overlap are filtered according to their physical
intervals. Other nonadjacent arm and arm/rod pairs remain active.

Explicit host-side PD efforts produced rapid distal-joint torque oscillation.
Panda drives now use the coupler's native implicit actuator rows with the same
gains and effort limits. Mechanical work uses the actual bounded drive impulses.
In the isolated 0.5-second horizontal-tool regression, all joints settled below
0.05 rad/s, no drive saturated, and absorbed work was approximately 3.05 J.
The custom home pose is stored in configuration and checked against USD limits;
the initial robot/object contact rejection remains active.

After these corrections, a three-world downward-approach probe completed nine
seconds without numerical errors. Maximum lifts were 1.13, 1.07, and 2.60 cm,
with zero qualifying hold in every lane. Peak contact counts were 831, 830,
and 849. The rigid wrist reached the table before the loop could grasp low
enough; these runs do not establish a successful controller.

A five-module design also exposed an endpoint rounding mismatch between a
Python sum and the compiled model's arclength. Coupling and diagnostic samples
now use the compiled model's segment lengths, with a construction regression.

### Successful Panda-mounted lift and hold

`examples/continuum_manipulation/panda_lift_probe.py` supplies a fixed-scene
configuration-feedback controller. Five soft modules have lengths
0.08/0.08/0.10/0.10/0.10 m and radii 0.012/0.012/0.008/0.008/0.008 m.
The reference Young's moduli are 5/5/2/2/2 MPa, scaled by 1.0, 0.9, and 0.8
across three worlds in one heterogeneous GVS batch. All six strains remain
active at degree two with 13 Gaussian points. Twenty explicit threadlike
tendons terminate at module boundaries.

The controller bends the first two modules into an S over 1.5 s, closes the
distal loop from 1.5–3.5 s, and raises the Panda wrist from 4.5–6.0 s. Proximal
strain feedback produces ideal tendon forces; distal closing commands use
22 N times each world's stiffness scale. Peak proximal tensions reach about
149 N. The arm uses its unchanged torque limits. The bunny remains 12 cm tall
and 50 g, with friction 0.8 and the 1000-face collision mesh. Initialization
starts with a straight, ungrasped backbone and rejects robot/object contact.

The initial 2 ms tuning run and the public example at the original 1 ms timestep
both achieved success in all three lanes, using seeds 6000–6002. The 1 ms run
reported:

| Stiffness scale | Maximum COM lift | Successful completion | Continuous hold | Positive mechanical work |
|---|---|---|---|---|
| 1.0 | 20.69 cm | 7.846 s | 2.5 s | 25.86 J |
| 0.9 | 20.67 cm | 7.845 s | 2.5 s | 26.14 J |
| 0.8 | 19.00 cm | 8.584 s | 2.5 s | 25.59 J |

No lane had a numerical failure. Peak contact counts were 1296, 1295, and 1290,
above the old 1024-row allocation. The softest lane had one interrupted hold
before achieving the complete 2.5-second interval. Recorded qualifying samples
showed zero table and arm contact force; support came from the soft backbone.
The success predicate ran at every physics step with the unchanged 10 cm COM
threshold and 2.5-second duration. There is no object weld, retention spring,
object pose command, or prescribed backbone motion.

The example writes dependency/asset/configuration records, designs, controller
metadata, raw metrics, and a privileged trajectory. An opt-in acceptance test
runs it in a fresh process and checks success plus aggregate contact loads by
source, so opposing forces cannot conceal an arm/table contact. This fixture
establishes a working arm-mounted grasp; trajectory, contact-resolution, and
benchmark-wide convergence remain open. The two timesteps produce different
transient grasp trajectories despite matching success outcomes.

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

- Extend the demonstrated Panda-mounted fixed-scene lift to standalone and
  varied-scene robots, pose-sensor control, and released, settled pick-and-place.
- Calibrate geometry/stiffness ranges, contact parameters, collision-mesh
  resolution, timestep, and quadrature on those successful rollouts.
- Run held-out scene evaluations, repeated optimization/training seeds, and the
  planned morphology/sensing ablations under equal simulation budgets.
- Profile larger heterogeneous populations and reduce host diagnostic transfers
  before making throughput claims.

The API, simulation integration, tasks, observations, and experiment runners are
available for that work. M0's arm-mounted grasp fixture is demonstrated;
M6's calibrated benchmark release remains open.
