# Continuum manipulation

A native Co-Design Gym family for a serial tendon robot manipulating
an object on a table. Every environment batch uses **one heterogeneous GVS solver**
and one shared Cosserat contact coupler. Designs may differ in geometry, material,
rigid inserts, passive hinges, tendon counts/routes, and sensor layouts.

The implementation exposes the complete Gym task interface and includes a
Panda-mounted, five-module controller that lifts the bunny and holds it for
2.5 seconds in a heterogeneous batch. This is a fixed-scene fixture; the learned
policy baselines and the broader design/task space still need validation.
Numerical defaults retain the `experimental-1` manifest version because
benchmark-wide accuracy, performance, and generalization calibration remain open.
See the [implementation plan](../../../docs/continuum-manipulator-plan.md).

## Installation

Python 3.11–3.13:

```bash
uv pip install -e '.[continuum,dev]'
JAX_PLATFORMS=cpu python examples/continuum_manipulation/evaluate.py --duration .2
```

The extra pins Newton Cosserat's [compatibility PR #94](https://github.com/phi-lab-research/newton-cosserat/pull/94)
by immutable commit, alongside Newton development revision `b3528c6`, SoRoMoX 0.6,
Warp 1.19+, and JAX 0.10+. The Cosserat SSH dependency requires repository access.
USD import dependencies are included. For CUDA 13:

```bash
uv pip install -e '.[continuum-cuda13,dev]'
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python examples/continuum_manipulation/evaluate.py --device cuda:0 --random-designs --sensors
```

JAX and Warp must use the same device. Both standalone and Panda-mounted scenes
use Warp on CPU or CUDA; the arm uses **MuJoCo Warp**, including on CPU.

## Presets and configuration

| ID | Task distribution | Robot observations |
|---|---|---|
| `ContinuumManipulation-LiftFixedState` | Fixed initial object pose | Configuration |
| `ContinuumManipulation-LiftVariedState` | Varied object pose | Configuration |
| `ContinuumManipulation-PickPlaceState` | Varied object pose and placement goal | Configuration |
| `ContinuumManipulation-LiftFixedSensors` | Fixed initial object pose | Centerline pose sensors |
| `ContinuumManipulation-LiftVariedSensors` | Varied object pose | Centerline pose sensors |
| `ContinuumManipulation-PickPlaceSensors` | Varied object pose and placement goal | Centerline pose sensors |

```python
import codesign_gym
from envs.continuum_manipulation.embodiment import sample_valid_embodiment

env, base = codesign_gym.make_vec("ContinuumManipulation-LiftFixedSensors", 3)
designs = [
    base,
    sample_valid_embodiment(env.config, 10),
    sample_valid_embodiment(env.config, 20),
]
obs, rejected, info = env.reset(seed=[100, 101, 102], embodiment=designs)
actions = env.action_space.sample() * obs["action_mask"]
obs, reward, terminated, truncated, info = env.step(actions)
env.close()
```

`codesign_gym.make` supplies the existing single-environment adapter. `Config`
contains immutable morphology, robot setup, observation, task, scene, physics,
and objective settings. Supply `config=Config(...)` for a custom combination;
an explicit configuration takes precedence over the named preset. Use
`dataclasses.replace` to change nested settings. Arm presence is fixed for the
whole batch and is absent from the embodiment dictionary.

### Panda setup

The single supported arm is Franka Panda, imported from NVIDIA's Isaac 6.2 USD
with `Physics=mujoco` and primitive colliders. The hand is removed. Prepare assets
explicitly; reset never downloads them:

```bash
python -m envs.continuum_manipulation.assets --directory /path/to/panda-cache
python examples/continuum_manipulation/evaluate.py --panda-assets /path/to/panda-cache
```

All 12 referenced files receive SHA-256 hashes in `panda-manifest.json`; loading
verifies them, and experiment manifests retain their hashes. NVIDIA asset terms
apply. Assets are downloaded by the user and are not redistributed here. Keep the
cache manifest and files together to reproduce a run. The source URL is recorded
in `assets.py`; a new download is not assumed to reproduce an old mutable URL.

Programmatic setup uses `RobotSetupConfig(arm_enabled=True,
asset_directory="/path/to/panda-cache")`. Each world has the same seven rigid arm
joints, while its GVS topology remains heterogeneous. The flange is 0.107 m along
Panda link 7's local z-axis. Joint order is `panda_joint1` through `panda_joint7`.
Home, torque limits, and PD gains are explicit in `arm_catalog.py`; there is no
additional gravity compensation. `RobotSetupConfig.home_joint_positions` can
declare a different seven-joint home pose, checked against the USD limits and
recorded in the experiment manifest. Reset still rejects initial robot/object
contact. Position drives use the contact coupler's implicit, torque-limited
actuator constraints. Work accounting reads their applied impulses.

The Panda's link1/link3 shoulder-housing pair is excluded following the
[MoveIt Panda collision configuration](https://github.com/moveit/moveit_resources/blob/ros2/panda_moveit_config/config/panda.srdf).
At the wrist, only rod proxies overlapping the authored terminal-link capsule
are excluded. Other nonadjacent arm links and arm/rod contacts remain active.
Arm USD import, attachment, partial resets, and drive settling are covered by
the optional asset-backed tests.

## Embodiment and actions

The default has three mandatory soft modules and four optional rigid insertion
slots. Odd segment slots are soft; even slots are rigid or unused. Every soft
segment has all six strains with degree-two Legendre bases (18 coordinates).
Rigid inserts preserve mass, inertia, and geometry with no strain variations.
Connections are fixed or passive revolute about material x/y/z. Passive hinges
have configured stiffness/damping and no hard stops or independent motor.

The flat dictionary describes segment kinds, lengths, radii, soft Young's
moduli, connection kinds/axes, tendon activity/boundaries/route offsets, and
sensor activity/segment/fraction. Unused fields must be zero. Active lengths
must be positive; there is no arbitrary minimum segment length. Optional
`min_tendon_reference_length` applies to the complete undeformed route.
`sample_valid_embodiment` varies rigid inserts, joints, tendon counts and sensor
counts as well as geometry. Independent `Dict.sample()` can violate coupled
constraints and should not be used as a valid-design generator.

Tendons use explicit linear **ThreadlikeRouting** paths inside the section.
A tendon may span fixed connections but cannot cross a revolute joint. It may
end upstream or begin downstream at that joint. Motors, guides, packaging,
motor mass, dynamics, bandwidth, slew limits, and maximum force are omitted.

The flat action vector has `tendon_capacity + 7` channels. Active tendon channels
are finite nonnegative tensions in newtons, unbounded above. Arm channels lie in
`[-1,1]` and map linearly to the imported position limits through torque-limited
PD drives. Inactive channels are ignored and masked to zero. Invalid active
commands raise before changing state. Very large forces can cause an explicitly
reported numerical failure; they are never silently clipped.

## Contact, observations, and lifecycle

Contacts are discrete points with Hunt–Crossley normal response and separable
friction. Defaults are 1 ms physics, 50 Hz control, 13 Gaussian points, 15 mm rod
collision spacing, and 2048 contact rows per world. Near-overlapping rod proxies,
adjacent links, and mount interfaces are filtered; distant self-contact remains.
The pinned Newton bunny is scaled to 12 cm and 50 g. Its collision mesh uses
quadric decimation to a target of 1000 faces, preserving topology, boundaries,
and normals; the algorithm version and resulting geometry hash are recorded.
`SceneConfig.object_faces=0` retains the original mesh and needs a larger contact
allocation. The simplified mesh is also used for rendering and inertia.
An analytic cylinder is available for debugging. Gravity, mass, and inertia are
physical. Hardware acquisition costs are absent from every objective.

State observations pad soft coordinates/velocities, passive joints, floating
base state, and arm encoders with separate masks. Sensor observations contain
only installed material-frame poses, masks, sample ages, and mounting metadata.
Sensors use arbitrary reference abscissae independent of collision points.
At a joint, fraction 1 reads the upstream segment; fraction 0 reads the downstream
segment, using the floating-point one-sided limit. Sensor history, latency,
position/rotation noise, and dropout are optional and reset independently per
lane. Noise rotations stay on SO(3), with quaternion sign continuity.

Both settings include object pose/velocity, goal pose, task timing/tolerances,
previous commands, arm encoders, and action masks. Quaternions use xyzw. Object
pose refers to the mesh/body origin; goal position and task heights refer to the
object COM. Sensor mode omits all soft and internal hinge coordinates and
velocities, including from standard `info`. Rendering is an explicit diagnostic
view of simulation state and never advances dynamics.

Reset settles gravity with zero tendon forces and a Panda home controller. An
initial robot/object contact is a physical initialization failure, so initialization
cannot supply a free grasp. Initialization work is reported separately. Task
sampling is independent of design reach. A rejected design leaves that lane
unready; stepping requires valid resets for every lane.

`options={"reset_mask": boolean_array}` resets selected lanes. Topology changes
rebuild packed storage and transfer unaffected physical state and commands;
timers, random streams, sensor buffers, and returned observations remain intact.
NEXT_STEP autoreset preserves each lane's design and returns zero reward on its
reset step. The terminal observation is returned on the terminating step.

## Tasks and metrics

Lift requires a 10 cm COM rise, no table support, and upward robot contact force
for 2.5 continuous seconds. Conditions are checked at every physics step. A throw
or interrupted hold does not succeed. Pick-and-place first requires that lift,
then placement within 3 cm, release from robot contact, table support, and low
linear/angular speed for one second. Orientation tolerance is optional.
Numerical errors and capacity overflow truncate with a failure score. `info`
reports the solver status, failure reason, peak contact count, and maximum COM
lift, including for unsuccessful episodes. Falling
out of the table workspace is a physical termination.

Metrics include success, full-horizon failure time, continuous hold, drops,
positive/absorbed mechanical work, peak tension, object contact force/impulse,
arm torque/saturation/limit use, and integrated contact slip during a lift hold.
Slip integrates the maximum loaded robot/object tangential relative contact
speed in m/s at each physics step. Material volume, modeled backbone mass,
tendon/sensor counts, and rigid/joint counts are descriptive quantities.
Mechanical work integrates positive power separately for each actuator; it is
not electrical energy. Tendon virtual work is checked against path differences.

The evaluation score is `1 - time_weight * time/horizon - work_weight *
work/(work_reference + work)` on success, and `failure_score` otherwise. Defaults
are 0.1, 0.01, 1 J, and -1. Configuration validation keeps successful scores above
failures. Training adds bounded one-time improvements in approach, lift,
transport/hold, and release; revisiting a milestone earns nothing again.

## Evaluation, policy search, and refinement

Reproduce the unassisted Panda lift using the prepared USD cache:

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python examples/continuum_manipulation/panda_lift_probe.py \
  --panda-assets /path/to/panda-cache --device cuda:0 \
  --output results/panda-lift.json
```

Two proximal soft modules form an S-bend below the wrist; three distal modules
wrap around the bunny. The three worlds use different material stiffnesses in
one heterogeneous GVS solve. Distal closing and tightening commands are
22 N and 30 N times each world's stiffness scale. The wrist rises from 5–7 s. The
episode horizon is 15 s. The controller uses configuration observations,
ideal tendon forces, and bounded arm targets. It does not prescribe the object
or backbone pose or apply a retention force. The 10 cm lift threshold and
2.5-second continuous supported hold are unchanged. The report records designs,
configuration, asset/dependency hashes, seeds, and metrics. Its privileged replay
also records centerlines and contact forces/aggregate loads grouped as table,
backbone, and arm; these diagnostics never enter actor observations. The PNG
shows each lane's first terminal frame, before subsequent autoresets.

The fixture's timing and geometry are specific to the fixed bunny scene. The
`--dt`, `--spacing`, `--wrap-force`, and `--hold-force` options support further
checks; changing them is a new recorded experiment. This controller does not establish standalone
lifting, pose-sensor control, varied-pose grasping, or pick-and-place success.

Run the full physical acceptance check in a fresh process:

```bash
CONTINUUM_LIFT_ACCEPTANCE=1 CONTINUUM_TEST_DEVICE=cuda:0 \
  CONTINUUM_PANDA_ASSETS=/path/to/panda-cache JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  pytest tests/continuum_manipulation/test_lift_acceptance.py -q -s
```

This opt-in test takes several minutes. It checks all three designs at the
default 1 ms timestep, including continuous hold and contact-load sources.

```bash
python examples/continuum_manipulation/evaluate.py --random-designs --sensors \
  --output results/evaluation.json --image results/frame.png
python examples/continuum_manipulation/train.py --population 16 --iterations 20 \
  --recurrent --output results/policy.npz
python examples/continuum_manipulation/evaluate.py --checkpoint results/policy.npz \
  --seed 10000 --output results/held-out.json
python examples/continuum_manipulation/curl_probe.py --device cuda:0
python examples/continuum_manipulation/refine.py --points 7 13 19 \
  --dt .001 .0005 --spacing .015 .01 --output results/refinement.json
```

The evaluation, training, and refinement examples accept `--config` JSON matching
`Config` fields and `--device`; the grasp probes define their fixture explicitly.
The evaluation script saves dependency/asset hashes, designs, seeds, raw metrics,
a Wilson interval, timing, and an NPZ replay of commands and object trajectories.
The feedforward/recurrent baseline uses a fixed random feature reservoir and
cross-entropy search over its readout. Use independent training seeds and held-out
scene seeds for scientific comparisons. Neither the search nor default zero-like
controller is claimed to solve the grasp task.

Refinement replays the same designs and controls while changing quadrature,
timestep, or collision sampling. The highest quadrature count is a reference,
not ground truth. Contact-loaded grasp convergence, geometry/stiffness extremes,
and long-horizon stability still need calibration before a benchmark release.
The implementation reads diagnostics to the host each physics step and does not
claim captured-graph throughput or differentiable contact rollouts.

## Verification

See the [validation record](../../../docs/continuum-manipulator-validation.md) for measured results and remaining acceptance work.

```bash
JAX_PLATFORMS=cpu pytest tests/continuum_manipulation -q
CONTINUUM_TEST_DEVICE=cuda:0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  CONTINUUM_PANDA_ASSETS=/path/to/panda-cache pytest tests/continuum_manipulation -q
# Full physical acceptance, in a fresh process (takes several minutes):
CONTINUUM_LIFT_ACCEPTANCE=1 CONTINUUM_TEST_DEVICE=cuda:0 JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false CONTINUUM_PANDA_ASSETS=/path/to/panda-cache \
  pytest tests/continuum_manipulation/test_lift_acceptance.py -q
```

The suite covers independent-world equivalence, changed-topology partial resets,
passive hinge motion and routing rejection, off-grid and hinge-side sensors,
virtual work, per-actuator positive work, task failures/release, numerical overflow,
public presets, the single adapter, and optional Panda attachment. The earlier
`heterogeneous_batch.py` remains a small free-space simulator diagnostic.
