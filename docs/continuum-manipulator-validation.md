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
- Full CUDA physical acceptance: passed twice in separate fresh processes,
  each covering three heterogeneous designs at the default 1 ms timestep.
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

## PR review regression checks

The `development-2` revision adds explicit `(x, y, yaw)` scene poses and solid
circular, rectangular, and elliptical cross sections. Cross-section family,
tapered primary dimensions, and aspect ratio are embodiment fields. A mixed
three-world regression checks native capsule/box/convex-mesh creation, passive
joint coordinate maps, and stepping. Independent checks cover tapered material
volume, tendon containment, and independent initial/goal yaw sampling.

CPU and CUDA regression suites each passed 18 tests with the full lift test
skipped for a separate run. Subsequent CPU checks passed the added native-viewer
lifecycle test, both observation-mode partial-reset tests after caching sensor
locations, and an elliptical section with aspect ratio greater than one. That
brings the unique CPU regression count to 19. Targeted existing-package checks
passed 63 tests with 2 skips. Ruff, formatting, whitespace, and wheel packaging
checks passed. The wheel exposes `continuum-manipulation`,
`continuum-manipulation-cuda13`, and `continuum-manipulation-rtx` extras. Importing
`codesign_gym` still leaves SoRoMoX and Newton Cosserat unloaded.

Mixed section types exposed a MuJoCo participant shape-layout mismatch. Giving
the arm participant its explicit arm-shape set fixes this while all scene and
backbone contacts remain in the shared Cosserat coupler. The asset-backed arm
attachment and changed-topology continuation checks pass with this change.

Vectorized contact readback matches the previous implementation within 1e-12
on a deterministic synthetic fixture, including force directions, source loads,
support flags, and slip. For 128 contact rows per world, a ten-repeat CPU
microbenchmark measured 1.092 ms versus 0.073 ms for one world and 17.461 ms versus
0.413 ms for sixteen worlds. These measure contact-summary work on host arrays,
not complete simulation throughput or GPU-transfer costs. Sensor random draws
are now batched per lane; their sequence changes from the previous manifest,
while lane isolation and seeded reproducibility are retained.

Rendering now uses Newton ViewerRTX and native body poses. A real headless
960×540 RGB frame was rendered on the RTX 5090, and all captured physics state
arrays were unchanged afterward. A lifecycle regression checks viewer reuse and
recreation after model changes and scene rebuilding when selecting another
world. The latter avoids stale visible geometry in the pinned RTX fast path.
The renderer uses 32 path-tracing samples per frame with denoising and DLSS
disabled. All three successful terminal grasp states were also rendered and
visually checked from their recorded native body poses using the revised adapter. Interactive window
presentation has not been separately exercised in this review run.

The full CUDA lift acceptance test also passed after the review changes in a
fresh process (412.64 seconds wall time). All three designs completed the
10 cm lift and 2.5-second continuous hold with zero drops and numerical failures.
Maximum COM rises were 21.13/21.12/20.75 cm; completion times were
8.531/8.541/8.563 s, with positive work 28.65/27.61/26.78 J. The test confirmed zero
aggregate table/arm contact load in recorded holding samples. This repeats the
fixed-scene fixture using the revised observation maps and contact readback.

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
distal loop from 1.5–3.5 s, tightens it from 3.5–4.25 s, and raises the Panda
wrist from 5–7 s. Proximal strain feedback produces ideal tendon forces; distal
commands rise from 22 N during closing to 30 N during tightening, multiplied
by each world's stiffness scale. The episode uses the planned 15 s horizon.
Peak proximal tensions reach about 150 N. The arm uses its unchanged torque limits. The bunny remains 12 cm tall
and 50 g, with friction 0.8 and the 1000-face collision mesh. Initialization
starts with a straight, ungrasped backbone and rejects robot/object contact.

Before adding the tightening phase, the 22 N controller passed once at 2 ms
and once at 1 ms, using seeds 6000–6002. However, a fresh-process repeat passed
only one of three lanes. One bunny slipped out, and another had reached only
2.43 s of continuous hold when the shortened 9 s probe ended. This motivated
the tighter grip and slower lift; restoring the planned 15 s horizon alone
would not repair the dropped grasp.

The revised controller passed all three lanes at 2 ms without an interrupted
hold or numerical failure. Completion times were 8.532/8.554/8.620 s and maximum
COM lifts were 21.02/20.64/20.16 cm. Peak contact counts were 1341/1335/1317.

The public fresh-process acceptance test then passed at the default **1 ms**
timestep, using the same seeds. It reported:

| Stiffness scale | Maximum COM lift | Successful completion | Continuous hold | Positive mechanical work |
|---|---|---|---|---|
| 1.0 | 21.31 cm | 8.530 s | 2.5 s | 28.63 J |
| 0.9 | 21.03 cm | 8.542 s | 2.5 s | 27.89 J |
| 0.8 | 20.78 cm | 8.548 s | 2.5 s | 26.62 J |

No lane dropped the object, saturated an arm drive, or had a numerical failure.
Peak contact counts were 1350/1317/1309, above the old 1024-row allocation.
Recorded qualifying samples showed zero aggregate table and arm contact load;
support came from the soft backbone. The success predicate ran at every physics
step with the unchanged 10 cm COM threshold and 2.5-second duration. There is no
object weld, retention spring, object pose command, or prescribed backbone motion.

An unchanged fresh-process repeat also passed all three lanes with zero drops
and numerical failures. Maximum lifts were 20.44/20.94/20.73 cm, completion times
8.558/8.551/8.558 s, and peak contact counts 1298/1307/1307. Controller metadata
and source hash, configuration/dependency/asset manifest, seeds, and designs
matched the first run. Both acceptance runs verified zero aggregate table/arm
load in recorded holding samples. Their success outcomes reproduce; their
contact trajectories and work values are not bitwise identical. These are
repeated runs of one fixture, not independent held-out scene trials.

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
