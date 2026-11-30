# Grasp demonstrations with a hand-tuned policy

`franka_lift.py` is a hand-tuned controller and scene fixture for simulator
regression checks. Its calibrated geometries, initial poses and trajectories
produce the grasp demonstrations below. It is maintained with the tests,
independently of the environment and the optional policy-search example.
The co-design algorithm supplies its own policy and training procedure for
benchmark evaluations.

For the public reset/step workflow, start with
[`rollout.py`](../../../examples/continuum_manipulation/rollout.py).
The optional [`policy_search/`](../../../examples/continuum_manipulation/policy_search/README.md)
illustrates fixed-embodiment training; it does not produce these hand-tuned
controllers. Fixture outcomes establish only the recorded simulator checks.

## Scene and policy

The fixture mounts the continuum robot on a Franka Emika Robot and uses
configuration observations, ideal tendon forces and bounded arm drives.
The payload is a **19 cm hollow TPU bunny with a 2 mm wall**, density
1,220 kg/m³ and mass 205.13 g. Mass, center of mass and full inertia come from
the same shell integration. The bunny uses rigid-body dynamics; TPU deformation
is not simulated. Contact friction is 0.8, an uncalibrated material parameter.

The object starts at x/y = (0.54, 0) m and yaw = 0, with optional perturbations.
The fixture selects calibrated Franka home/approach/lift poses and five soft
backbone segments with twenty tendons. These are fixture-specific settings.
The registered environments' default scene and base embodiment are documented
in the [environment README](../../../src/envs/continuum_manipulation/README.md).

Every fixture design has two 8 cm proximal segments of radius 12 mm, followed
by three grasping segments. Grasping-section lengths, radii and stiffnesses
vary between designs as shown in the results table. The policy uses proximal
strain feedback and scales distal closing tension with `E*r^4` at fixed 6 mm
tendon offsets. The contact grasp engages the bunny's head/ears. Commands apply
tendon forces and arm joint targets; no object-assistance force or prescribed
backbone/object motion is used.

The policy supports three approach/lift sequences:

| `--lift-path` | Behavior |
|---|---|
| `joint` (default; labeled direct below) | Approach a lower wrist pose, close, then interpolate joint targets to lift over three seconds. Reference holding tensions are 26, 30 and 30 N for design indices 0, 1 and 2, before stiffness/radius scaling. |
| `vertical` | Use the direct approach, followed by a four-second lift interpolating 21 calibrated Franka joint targets along a vertical flange path. |
| `prepared` | Form an open grasp above the object, descend over 3.5 seconds, close, then lift vertically over four seconds. Reference opening/wrapping/holding tensions are 6/22/35 N before stiffness/radius scaling. |

All joint targets are executed through the arm's bounded drives. These sequences
are calibrated for particular geometries and scenes; they are not general
solutions for arbitrary co-designs.

## Recorded outcomes

The CUDA simulations at physics commit `3c4f4c5` use 17 Gaussian integration
points per segment, 1 ms physics steps, and an 8192-row contact buffer per world.
The **5 mm collision-proxy spacing** specifies the maximum reference-length
interval represented by each short backbone collision shape. This is a
simulation-resolution setting, distinct from the robots' physical radii.

| Grasping section | Direct approach: maximum lift / hold | Prepared approach: maximum lift / hold |
|---|---|---|
| 8 mm radius, 2.0 MPa; 46 cm backbone | **22.1 cm / 2.5 s** | Not run |
| 10 mm radius, 2.0 MPa; 52 cm backbone | **27.1 cm / 2.5 s** | **26.9 cm / 2.5 s** |
| 11 mm radius, 1.8 MPa; 52 cm backbone | 1.3 cm / 0 s; failed pickup | 1.7 cm / 0 s; failed pickup |

The direct run evaluates all three designs in one native heterogeneous batch.
The prepared run uses design indices 1 and 2 with seeds 7400/7401, initial x/y
offsets within ±2 mm, and yaw within ±2 degrees. All five episodes completed
without numerical errors.

Every saved hold sample had backbone support and zero table or rigid-arm load.
Peak backbone loads in those samples were 4.80 N and 12.93 N for the direct
successes and 10.53 N for the prepared success. These are replay samples at
50 Hz, not bounds on physics-rate peak forces. The success predicate checks
continuous upward robot contact without table support at 1 kHz.

The policy fails to pick up the design with an 11 mm grasping-section radius
using either tested approach. In its prepared trial, the last recorded backbone
contact is at 9.62 s while the table still supports the bunny. Its center of mass
finishes about 15 cm sideways from its start, with zero qualifying hold time.
This is a controller/task failure for an accepted morphology. It does not
establish that another policy cannot succeed.

The [reports, replay data, verification and rendering provenance](https://github.com/mstoelzle/codesign-gym/releases/tag/continuum-grasp-5mm)
include three hand-tuned policy videos:

- [8 mm grasping-section radius: direct-approach success](https://github.com/mstoelzle/codesign-gym/releases/download/continuum-grasp-5mm/grasp-morphology-1.mp4).
- [10 mm grasping-section radius: prepared-approach success](https://github.com/mstoelzle/codesign-gym/releases/download/continuum-grasp-5mm/grasp-morphology-2.mp4).
- [11 mm grasping-section radius: prepared-approach failed pickup](https://github.com/mstoelzle/codesign-gym/releases/download/continuum-grasp-5mm/grasp-morphology-3.mp4).

## Reproduce the demonstrations

Prepare the Franka assets as described in the environment README, then run
from the repository root:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 \
  --spacing 0.005 --contact-capacity 8192 --output nominal.json

JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 \
  --spacing 0.005 --contact-capacity 8192 \
  --lift-path prepared --design-indices 1 2 \
  --position-jitter 0.002 --yaw-jitter 2 --seed 7400 --output prepared.json
```

Design indices are zero-based. `--seed` sets the first lane's seed; subsequent
lanes use consecutive seeds. Repeated design indices allow independent pose
draws for the same morphology. `--position-jitter` specifies an x/y half-width
in metres, and `--yaw-jitter` specifies a yaw half-width in degrees. Reports
record the selected designs, seeds, policy parameters and task settings.

`--approach-joints`, `--lift-joints`, `--lift-duration`, `--wrap-force` and
`--hold-force` expose calibration parameters; `--opening-force` controls the
prepared opening. The vertical/prepared paths require their calibrated
approach/lift poses, and the prepared path also requires its calibrated home.
`--hold-duration` changes the required continuous hold from its 2.5 s default.
These overrides define additional experiments; their outcomes are not implied
by the table. `--payload lightweight` selects a separate 12 cm, 50 g fixture
with three stiffness variants. The table and linked videos use the hollow TPU
payload exclusively.

## Acceptance and limitations

The opt-in physical acceptance test requires the direct 8 mm and 10 mm designs
to lift and hold, records the 11 mm design's outcome without requiring failure,
and checks every lane for numerical errors. It verifies the payload, resolution,
geometry variation, hold duration and saved contact loads. Its assertions pass
against the recorded three-lane report and replay.

```bash
CONTINUUM_LIFT_ACCEPTANCE=1 CONTINUUM_FRANKA_ASSETS=/path/to/franka-cache \
  CONTINUUM_TEST_DEVICE=cuda:0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m pytest tests/continuum_manipulation/test_lift_acceptance.py -q
```

A qualifying lift requires a 10 cm COM rise, upward robot support and no table
support continuously for 2.5 seconds. The supported object can swing; the task
does not require a fixed object pose or impose a contact-load limit. The ideal
tendon and rigid-payload models do not establish suitable loads for a physical
hollow TPU print.

The automatic self-collision exclusion length is 58 mm for these fixtures and
depends on collision-proxy spacing and section size. These demonstrations do
not isolate sensitivity to that filtering choice. Their limited set of poses
and geometries does not establish broad robustness. Successful standalone lifts,
sensor-based grasp control and physical pick-and-place execution have not been
demonstrated by these fixtures.
