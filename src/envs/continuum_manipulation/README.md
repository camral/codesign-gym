# Continuum manipulation

Co-design a serial tendon robot to lift or place an object on a table. A batch
can contain different backbone geometries, materials, rigid inserts, passive
joints, tendon layouts, and pose-sensor layouts. All worlds run together using
Newton Cosserat's heterogeneous batching.

Six presets combine `LiftFixed`, `LiftVaried`, or `PickPlace` with `State` or
`Sensors`: for example, `ContinuumManipulation-LiftFixedState`.

## Install and run

Use Python 3.11–3.13 and repository access for the pinned Newton Cosserat dependency:

```bash
uv pip install -e '.[continuum-manipulation,dev]'
JAX_PLATFORMS=cpu python examples/continuum_manipulation/evaluate.py --duration .2
```

For CUDA 13, install `.[continuum-manipulation-cuda13,dev]` and run with
`JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false` and `--device cuda:0`.

```python
import numpy as np
import codesign_gym
from envs.continuum_manipulation.config import Config
from envs.continuum_manipulation.embodiment import sample_valid_embodiment

config = Config()
env, _ = codesign_gym.make_vec(
    "ContinuumManipulation-LiftFixedState", num_envs=3, config=config
)
designs = [sample_valid_embodiment(config, seed) for seed in range(3)]
obs, rejected, info = env.reset(seed=42, embodiment=designs)
actions = np.zeros(env.action_space.shape)
obs, reward, terminated, truncated, info = env.step(actions)
env.close()
```

Pass `config=Config(...)` to customize a benchmark; it takes precedence over the
preset. Use `dataclasses.replace` to change nested settings. `SceneConfig`
specifies independent object and goal poses as `(x, y, yaw)` in metres and
radians, with three-component sampling half widths. Pick-and-place samples goal
yaw independently from object yaw. Goal position and lift height refer to the
object's center of mass; observed object pose refers to its body origin.

All registered presets default to a **19 cm hollow TPU bunny with a 2 mm wall**:
`object_height=0.19`, `object_mass=None`, `object_shell_thickness=0.002`, and
`object_density=1220.0` in `SceneConfig`.
Mass, center of mass, and inertia follow the shell geometry. The object uses
rigid-body dynamics; TPU deformation is not simulated. For a solid object or
analytic cylinder, explicitly set `object_shell_thickness=None` and its positive
`object_mass`.

## Design and control

`MorphologyConfig.max_segments` sets one shared capacity for **all GVS segments**
(default **16**). A segment consists of a link and its proximal connection.
Every slot may be unused (0), soft (1), or rigid (2), in any order. Designs must
include at least one soft link. There are no dedicated rigid insertion slots or
separate soft-link quota. Active slots form a serial chain after unused slots
are removed; sensor indices refer to original slots, while tendon boundaries
index that active chain.

Soft segments activate bending, twist, extension, and shear. At degree two,
each soft segment contributes 18 strain DOFs; a rigid link contributes zero.
Each passive revolute connection adds one DOF, and the root connection is fixed.
The default capacity therefore permits up to **303 internal GVS DOFs** (16 soft
segments and 15 hinges). An arm-mounted floating GVS base adds six velocity DOFs;
the catalog rigid arm is separate from this segment budget. A separate DOF limit
is not imposed. All designs in a batch share fixed observation/action capacities,
while Newton Cosserat packs their actual active coordinates and actuators.

The base design uses three soft segments, or fewer when the configured capacity
is below three. `base_embodiment(config, num_segments=...)` selects another
all-soft starting design. Neither choice restricts the co-design search.

The embodiment dictionary controls:

- Soft/rigid segment counts, segment lengths, taper, soft stiffness, and rigid inserts.
- `soft_material_damping`: independently optimized nonnegative finite viscosity
  per soft segment, in Pa s. Zero in rigid and unused slots. The base design uses
  `MorphologyConfig.material_damping` (1000 Pa s).
- `segment_density`: independently optimized finite, positive density per active
  soft or rigid link, in kg/m³. It determines link mass and inertia in both the
  source dynamics and reported mass. The base design uses 1000 kg/m³.
- `joint_stiffness` and `joint_damping`: independently optimized finite,
  nonnegative coefficients per passive hinge, in N m/rad and N m s/rad. Both
  must be zero at fixed connections and unused slots. Zero permits a free hinge;
  tendons still cannot cross it.
- `section_kind`: circular (0), rectangular (1), or elliptical (2).
- `segment_radius_start/end`: material-y radius, semiaxis, or half-height.
  `section_aspect_ratio` gives the material-z half extent divided by that value,
  constant along each segment. Circular sections use ratio 1. Dimensions are in metres.
- Tendon count, boundary anchors, and explicit linear routes inside the section.
  Routes may cross fixed connections and end or begin at passive hinges.
- Sensor count and material locations in the `Sensors` presets. The default
  capacity is **128**, configurable through `MorphologyConfig.sensor_capacity`;
  the base design only activates one sensor per soft link. Capacity controls
  padding; only installed sensors are evaluated.

Inactive fields use zero. Use `sample_valid_embodiment` to generate valid designs;
independent dictionary sampling can violate coupled geometry constraints.

The default acceptance rules impose no upper segment or total backbone length,
no upper section dimension, and no finite aspect-ratio range. Active lengths,
radii/half-dimensions, and aspect ratios must be finite and strictly positive;
circular sections require aspect ratio one. Optional experiment bounds remain
available through `max_length`, `max_soft_length`, `max_rigid_length`,
`min_radius`, `max_radius`, `min_aspect_ratio`, and `max_aspect_ratio`; `None`
disables an upper bound. Tendon routes must remain strictly inside each traversed
section, and cannot cross passive hinges.

Every active tendon must have an undeformed path length of at least **1 cm**
(`min_tendon_reference_length=0.01`, provisional). This is the whole path,
including its transverse offset change and all traversed segments. It does not
impose a minimum segment length. Comparisons at the threshold allow relative
roundoff of 1e-12. Tendon capacity defaults to **32** and can be increased through
configuration; at least one tendon must be active. The capacity fixes padded
action/observation sizes, while Newton Cosserat packs the active actuators.

The sampler draws from finite proposal ranges (typically 5–10 cm soft segments,
1–4 cm rigid inserts, aspect ratios 0.75–1.25, and damping 0–2000 Pa s) and varies
total segment count, soft/rigid composition, and tendon count. These proposal
ranges do not restrict submitted designs. Link densities are proposed between
0.5 and 2 times the configured base density; hinge coefficients between zero
and twice their configured starting values (0.02 N m/rad and 0.002 N m s/rad).
Density, Young's modulus, and damping vary independently in this idealized
material model; a measured material catalog may restrict their combinations.
The sampler's local tendon construction can fail for custom bounds that require
tendons to span multiple segments; it reports an error rather than changing those
bounds. Structural acceptance does not establish numerical stability or the
validity of a rod approximation for every geometry.

The `development-6` schema adds `segment_density`, `joint_stiffness`, and
`joint_damping`. To migrate a saved design, copy its previous configured density
to active segment slots, and its previous hinge coefficients to revolute
connection slots; use zero elsewhere. Sensor capacity now defaults to 128;
retain the old capacity for an existing policy or pad all sensor fields and
adapt its input shape. These new design fields participate in model cache keys.

The `development-5` schema replaces `soft_modules` with `max_segments` and removes
the alternating slot layout. To retain the array shapes and slot indices of an
older saved design, replace its old `soft_modules=N` configuration with
`max_segments=2*N+1`; its existing slot positions remain valid. New reference
designs use compact slots starting at zero. If changing capacities, pad the
segment/tendon arrays consistently and adapt policies with fixed input/output
sizes. Do not silently reinterpret old sensor indices.

Version 4 already added `soft_material_damping` and raised default tendon capacity
from 12 to 32. For earlier designs, add their original damping value in active
soft slots and zero elsewhere, and retain the original configured tendon capacity
or pad all tendon fields. The default base design activates three soft segments
and twelve tendons.

Actions contain `tendon_capacity` tensions followed by seven arm channels.
Tensions are finite, nonnegative forces in newtons supplied by ideal actuators.
Arm channels range from -1 to 1 and command joint positions through bounded
position drives. `action_mask` marks active channels. Hardware cost is omitted
from the objective.

## Franka Emika Robot setup

Prepare the NVIDIA USD assets once:

```bash
python -m envs.continuum_manipulation.assets --directory /path/to/franka-cache
python examples/continuum_manipulation/evaluate.py --franka-assets /path/to/franka-cache
```

Set `RobotSetupConfig(arm_enabled=True, asset_directory="/path/to/franka-cache")`
for programmatic use. Arm presence is fixed for the whole batch; backbone designs
remain heterogeneous. The continuum robot attaches at the wrist, with the hand
removed. `home_joint_positions` accepts seven joint positions in USD joint order.
Keep the downloaded assets and their hash manifest together. NVIDIA asset terms apply.

## Observations and episodes

`State` provides padded soft and passive-joint coordinates and velocities with
masks. `Sensors` provides installed centerline poses, masks, sample ages, and
mounting locations. Sensor history, noise, latency, and dropout are configurable.
Both settings include object and goal poses, arm encoders, task timing,
previous commands, and action masks. Quaternions use `xyzw`.

Reset installs the design and settles the scene. Initial robot/object contact
is reported as an initialization failure. `options={"reset_mask": mask}` resets
selected lanes while preserving the others, including their observations and
random streams. NEXT_STEP autoreset preserves each lane's design.

Lift success requires a 10 cm rise and continuous robot support for 2.5 seconds.
Pick-and-place additionally requires release, table support, placement within
3 cm, and low speed for one second. Orientation tolerance is configurable.
`info` reports success, maximum lift/hold, drops, mechanical work, contact load,
arm effort, numerical failures, and descriptive design quantities.

The evaluation score rewards success with time and mechanical-work penalties;
failures receive `failure_score`. Training adds progress rewards. See `ObjectiveConfig`
for weights. Contact uses discrete points, Hunt–Crossley normal response, and
separable friction. Deterministic point-contact ordering is enabled by default
and recorded in the physics manifest.

`PhysicsConfig.collision_spacing=0.015` sets a maximum reference interval
length for collision proxies, with at least two proxies per segment. Circular
links use capsules spanning these intervals; rectangular and elliptical links
use the corresponding box/cylinder proxies. It is independent of the 17-point
GVS integration quadrature. There are no 15 mm gaps between isolated samples.
However, each proxy is locally straight with a sampled cross section, so tight
bends, taper, and thin links may need smaller intervals. For scale, the endpoint
normal deviation of a midpoint tangent from a circular arc of radius 20 mm is
about 1.39 mm over a 15 mm interval, versus 0.16 mm over 5 mm. This is a geometric
illustration, not a contact-convergence result. The current 15 mm default has
not been validated across the unrestricted design space. A dynamic refinement
study must also hold the physical self-collision exclusion window constant:
the current automatic window depends on spacing and section size.

## Run the lift controller

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python examples/continuum_manipulation/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 --output results/lift.json
```

The example runs three geometries in one heterogeneous batch using configuration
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
load and no numerical errors. The opt-in acceptance test runs this public example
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
  python examples/continuum_manipulation/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 \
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
  python examples/continuum_manipulation/franka_lift.py \
  --franka-assets /path/to/franka-cache --device cuda:0 \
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

## Numerical resolution

`PhysicsConfig.gauss_points` controls integration within each segment; it does
not change the strain basis or number of coordinates. The pinned simulator
requires at least five points. The default is 17. A sweep across varied
geometries, materials, joints, tendon layouts, and prescribed states supports
this setting for new co-design searches. Check
selected designs and controllers at 25–33 points before relying on task outcomes.
Use `--gauss-points` in the lift example to make these comparisons.

Keep the count fixed across candidates in a benchmark run and record it in the
manifest. Quadrature refinement does not replace timestep, collision-resolution,
controller-repeatability, or material/contact calibration checks.

## Rendering and further experiments

Rendering uses Newton's native RTX viewer with the simulator's shapes and body
poses. It requires an RTX-capable NVIDIA GPU and driver, including for CPU simulations:

```bash
uv pip install -e '.[continuum-manipulation-rtx]'
```

Use `render_mode="rgb_array"` to return an RGB frame of lane 0, or `"human"` for
an interactive window. Add `--image` to the lift example to render each design's
terminal state. Privileged replay records contain native body poses for rendering;
these are separate from policy observations. Renderer setup errors are reported
explicitly. Rendering does not advance physics.

Each captured frame accumulates 128 path-tracing samples per pixel and uses
native OptiX denoising. The renderer sets both the sample limit and minimum
accumulation, overriding ViewerRTX's interactive convergence setting. Temporal
denoising is disabled so replay seeks and lane changes do not mix image history.
Direct `Renderer` callers can adjust `samples_per_pixel` to trade capture time
for quality. See the [OVRTX path-tracing settings](https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/cameras/render_modes/path_tracing.html).

The examples directory contains three user workflows:

- `franka_lift.py`: run the scripted grasp controller and optionally render its result.
- `train.py`: search for a policy and save a checkpoint.
- `evaluate.py`: evaluate a checkpoint on declared seeds and save metrics and replay.

Training and evaluation accept `--config` JSON and `--device`. Save reports,
designs, controller parameters, asset hashes, and seeds together.
