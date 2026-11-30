# Recorded lift regression fixtures

`franka_lift.py` is a hand-tuned controller and scene fixture for simulator
regression checks. Its calibrated geometries, initial poses and trajectories
produce the grasp videos below. It is maintained with the tests, independently
of the environment and the optional policy-search example. It is not trained by
that example and is not a general controller for submitted co-designs.

For the public reset/step workflow, start with
[`rollout.py`](../../../examples/continuum_manipulation/rollout.py).
For an optional training illustration, see
[`policy_search/`](../../../examples/continuum_manipulation/policy_search/README.md).
The co-design algorithm supplies the policy and training procedure for benchmark
runs; fixture outcomes establish only the recorded simulator checks.

## Current 5 mm validation

Fresh CUDA runs at commit `3c4f4c5` use the current defaults: 5 mm collision
spacing, 8192 contact rows per world, 17 Gaussian points, and 1 ms physics steps.
The controller parameters, 19 cm hollow TPU payload, and friction are unchanged.

| Grasping section | Direct approach: maximum lift / hold | Prepared approach: maximum lift / hold |
|---|---|---|
| 8 mm radius, 2.0 MPa; 46 cm backbone | **22.1 cm / 2.5 s** | Not run |
| 10 mm radius, 2.0 MPa; 52 cm backbone | **27.1 cm / 2.5 s** | **26.9 cm / 2.5 s** |
| 11 mm radius, 1.8 MPa; 52 cm backbone | 1.3 cm / 0 s; failed pickup | 1.7 cm / 0 s; failed pickup |

The direct run evaluates all three designs in one heterogeneous batch. The
prepared run uses indices 1 and 2 with seeds 7400/7401, initial x/y offsets within
±2 mm, and yaw within ±2 degrees. All five episodes completed without numerical
errors. Every saved hold sample had backbone support and zero table or rigid-arm
load; recorded peak backbone loads during those holds were
4.80 N and 12.93 N for the direct successes, and 10.53 N for the prepared success.
These are replay samples at 50 Hz. The 1 kHz success predicate checks continuous
upward robot contact without table support.

The 11 mm result does **not** reproduce at the new default. In its prepared
trial, the last recorded backbone contact is at 9.62 s while the table still
supports the object. The bunny's center of mass finishes about 15 cm sideways
from its start. It never satisfies the 10 cm lift threshold. This is a pickup
failure, with zero qualifying hold time and no numerical error. No controller
retuning was performed for these runs.

Reproduce the current validation using defaults:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 --output nominal.json

JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 \
  --lift-path prepared --design-indices 1 2 \
  --position-jitter 0.002 --yaw-jitter 2 --seed 7400 --output prepared.json
```

The opt-in physical acceptance test now uses the 5 mm default and requires the
8 mm and 10 mm successes. It retains the third lane as a diagnostic outcome,
without requiring it to fail, and checks all lanes for numerical errors. The
fresh report and replay pass those assertions. This limited sample does not
establish broad morphology or pose robustness.

## Historical 15 mm validation

These calibrated scripts preserve the recorded simulator validation runs.
They are test fixtures for maintainers. The co-design algorithm supplies
the policy used in benchmark evaluations. These recorded grasps used **15 mm**
collision spacing and a 2048-row contact buffer; reproduction commands pin
those historical settings explicitly.
The current environment and script default is **5 mm**. The historical videos
and success rates below do not validate the new resolution; the current results
are recorded above.

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 --spacing 0.015 --contact-capacity 2048 --output results/lift.json
```

The fixture runs three geometries in one heterogeneous batch using configuration
observations, ideal tendon forces, and bounded Franka drives. The default payload
is a 19 cm hollow TPU bunny with a 2 mm wall and density 1,220 kg/m³. Its mass is
205.13 g; mass, center of mass, and inertia come from the same shell integration.
The bunny uses rigid-body dynamics. Contact friction is 0.8, pending material-pair
calibration.

| Design | Total backbone length | Grasping-section radius | Grasping-section Young's modulus |
|---|---:|---:|---:|
| 1 | 46 cm | 8 mm | 2.0 MPa |
| 2 | 52 cm | 10 mm | 2.0 MPa |
| 3 | 52 cm | 11 mm | 1.8 MPa |

All designs have two 8 cm proximal segments of radius 12 mm, followed by three
grasping segments. The arm starts above the bunny, approaches a lower wrist pose,
and lifts over three seconds. Closing tension scales with `E*r^4` for the fixed
6 mm tendon offsets; the reference hold tensions are 26, 30, and 30 N. The
controller measures proximal strains for feedback. It never prescribes backbone
or object motion. The demonstrated contact grasp engages the bunny's head/ears.

At 17 Gaussian points and 1 ms physics steps, all three designs completed lifts
of approximately 22–28 cm and continuous 2.5-second holds. Recorded hold contact
loads came entirely from the continuum backbone, with zero table or rigid-arm
load and no numerical errors. The opt-in acceptance test runs this fixture
in a fresh process and checks the payload, resolution, geometry variation, hold,
and recorded contact loads.

The earlier controller was sensitive to contact ordering and grasp placement.
Deterministic point-contact ordering now removes the observed divergence between
identically initialized worlds. The revised approach, lift clearance, and
geometry-dependent tensions improve the grasp margin. These demonstrations cover
a fixed arm-mounted scene; standalone lifting, broad pose variation, sensor
control, and pick-and-place controllers remain to be demonstrated.

`--payload lightweight` retains the earlier 12 cm, 50 g fixture and its three
stiffness variants. `--approach-joints`, `--lift-joints`, `--lift-duration`,
`--wrap-force`, and `--hold-force` expose the controller's calibration parameters.

The thicker designs also support a calibrated vertical lift:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 --spacing 0.015 --contact-capacity 2048 \
  --lift-path vertical --design-indices 1 2 --hold-duration 5 \
  --output results/vertical-lift.json
```

Design indices are zero-based. This path uses 21 calibrated Franka joint targets
and takes four seconds to lift. Forward kinematics between the targets bounds
horizontal flange motion to 0.12 mm and orientation drift to 0.013 degrees;
interpolating only the endpoint joint angles produces 45 mm and 4.23 degrees.
The measured arm follows these targets through its bounded drives. The default
task still requires a 2.5-second hold; `--hold-duration 5` requests a stronger
validation run that extends beyond the end of arm motion.

In a fresh run of this command, the two designs lifted the bunny 25.6 and
25.7 cm and each completed the five-second hold without numerical errors.
Recorded table and rigid-arm support loads were zero throughout the holds.
The object can swing while supported; this criterion does not require a fixed
object pose.

Use `--position-jitter 0.002 --yaw-jitter 2` to sample independent initial x/y
offsets within ±2 mm and yaw within ±2 degrees. `--seed` sets the first lane's
seed, and subsequent lanes use consecutive seeds. Repeating design indices
tests multiple draws of the same morphology in the heterogeneous batch. The
report records the selected designs, seeds, path, and task settings.

The direct approach can move the bunny roughly 10 cm sideways while the proximal
shape is forming, before distal wrapping begins. Raising the later holding
tension cannot recover a missed acquisition. The `prepared` path addresses this
by forming an open grasp at a raised wrist pose, descending over 3.5 seconds,
closing, and then lifting vertically over four seconds:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tests/continuum_manipulation/fixtures/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 --spacing 0.015 --contact-capacity 2048 \
  --lift-path prepared --design-indices 1 2 1 2 1 2 \
  --position-jitter 0.002 --yaw-jitter 2 --seed 7400 \
  --output results/prepared-lift.json
```

Its reference opening, wrapping, and holding tensions are 6, 22, and 35 N before
the same stiffness/radius scaling. `--opening-force` changes the prepared opening.
This controller is intended for the two thicker example geometries. It uses the
same configuration feedback, ideal tendons, and bounded arm drives; it applies
no object assistance. In the six fresh poses above, all six grasps lifted the
bunny 26–31 cm and completed uninterrupted 2.5-second holds, with zero table or
rigid-arm support during the holds and no numerical errors. The approach also
recovered three previously failed calibration poses. These are small local
perturbations, so validate new geometries and wider pose distributions separately.
Success does not impose a contact-load limit: one fresh case had a transient
aggregate backbone contact load of 215 N during its hold. The rigid payload and
ideal tendon model do not establish safe loads for a physical hollow TPU print.

