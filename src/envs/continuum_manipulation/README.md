# Continuum manipulation

Co-design a serial tendon robot to lift or place an object on a table. A batch
can contain different backbone geometries, materials, rigid inserts, passive
joints, tendon layouts, and pose-sensor layouts. All worlds run together using
Newton Cosserat's heterogeneous batching.

Six presets combine `LiftFixed`, `LiftVaried`, or `PickPlace` with `State` or
`Sensors`: for example, `ContinuumManipulation-LiftFixedState`.

| Task preset | Object initialization | Objective |
|---|---|---|
| `LiftFixed` | Fixed pose | Lift and hold |
| `LiftVaried` | Varied pose | Lift and hold |
| `PickPlace` | Varied pose | Qualifying lift, then release at a varied goal |

The external co-design algorithm selects the embodiment and supplies its policy
and training procedure. The hand-tuned grasp demonstrations are separate simulator
regression fixtures calibrated for specific geometries and scenes.

## Install and run

Use Python 3.11–3.13 and repository access for the pinned Newton Cosserat dependency:

```bash
uv pip install -e '.[continuum-manipulation,dev]'
JAX_PLATFORMS=cpu python examples/continuum_manipulation/rollout.py --steps 10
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
object's center of mass; observed object pose refers to its body origin. Object
velocity contains COM linear velocity followed by angular velocity, both in the
world-aligned mount/table frame.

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

- Soft/rigid segment counts, segment lengths, taper, and rigid inserts.
- `soft_young_modulus`: soft Young's modulus from 0.1 to 5 MPa inclusive by
  default, configurable through `min_modulus` and `max_modulus`. Zero in rigid
  and unused slots.
- `soft_material_damping`: independently optimized nonnegative finite viscosity
  per soft segment, in Pa s. Zero in rigid and unused slots. The base design uses
  `MorphologyConfig.material_damping` (1000 Pa s).
- `segment_density`: independently optimized finite, positive density per active
  soft or rigid link, in kg/m³. It determines link mass and inertia in both the
  source dynamics and reported mass. The allowed range is `0 < density < inf`
  with no finite upper bound; unused slots require zero. The base design uses
  1000 kg/m³, and the sampler proposes 500–2000 kg/m³ at that default.
- `connection_kind`: fixed (0) or passive revolute (1); `connection_axis`
  selects local x/y/z (0/1/2) for a hinge. The root must be fixed. Fixed
  connections require axis zero; angular limits and rest geometry are not
  co-design fields.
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
  padding; only installed sensors are evaluated. Zero sensors and colocated
  sensors are valid. `sensor_segment` selects an active segment slot and
  `sensor_fraction` is a reference material arclength fraction in [0, 1], including
  endpoints. `State` presets require all sensor fields to be zero.

All fields require their declared array shapes and finite real values; integer
fields must contain integers. Inactive fields use zero. Use
`sample_valid_embodiment` to generate valid designs; independent dictionary
sampling can violate coupled geometry constraints.

The default acceptance rules impose no upper segment or total backbone length,
no upper section dimension, and no finite aspect-ratio range. Active lengths,
radii/half-dimensions, and aspect ratios must be finite and strictly positive;
circular sections require aspect ratio one. Optional experiment bounds are
available through `max_length`, `max_soft_length`, `max_rigid_length`,
`min_radius`, `max_radius`, `min_aspect_ratio`, and `max_aspect_ratio`; `None`
disables an upper bound. Tendon routes must remain strictly inside each traversed
section, and cannot cross passive hinges.

Every active tendon must have an undeformed path length of at least **1 cm**
(`min_tendon_reference_length=0.01`, configurable). This is the whole path,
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
material model without a measured material catalog constraining their combinations.
The sampler's local tendon construction can fail for custom bounds that require
tendons to span multiple segments; it reports an error rather than changing those
bounds. Structural acceptance does not establish numerical stability or the
validity of a rod approximation for every geometry.

Save the complete embodiment dictionary and benchmark configuration together.
Segment, tendon and sensor capacities determine array shapes and policy input/output
sizes. Loading a design requires matching those capacities and preserving the
segment-slot and tendon-boundary indexing conventions. Design fields participate
in model cache keys. The base design activates three soft segments and twelve
tendons at the default capacities.

Actions contain `tendon_capacity` tensions followed by seven arm channels.
Tensions are finite, nonnegative forces in newtons supplied by ideal actuators,
with no finite upper bound, hidden clipping or motor dynamics. Inactive channels
exert no force. Arm channels range from -1 to 1 and command joint positions
through bounded position drives. `action_mask` marks active channels. Hardware cost is omitted
from the objective.

## Franka Emika Robot setup

Prepare the NVIDIA USD assets once:

```bash
python -m envs.continuum_manipulation.assets --directory /path/to/franka-cache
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

Task predicates are checked at every physics step. Defaults are:

| Setting | Requirement |
|---|---|
| Lift height | COM rises at least 0.10 m above its settled initial height |
| Lift hold | Continuous upward robot support without upward table support for 2.5 s; the timer resets on any interruption |
| Placement prerequisite | Complete the qualifying 2.5 s lift |
| Placement position | COM within 0.03 m of the goal |
| Placement contact | Upward table support and no loaded robot contact |
| Placement speed | Linear speed ≤0.02 m/s and angular speed ≤0.1 rad/s |
| Placement duration | All placement conditions hold continuously for 1 s |
| Placement orientation | Unconstrained by default; optional full rotation-angle tolerance in radians |
| Episode horizon | 15 s after initialization |

Robot support can come from the backbone or rigid arm. A loaded contact has
force magnitude >1e-6 N; support additionally requires an upward component
>1e-6 N. The hand-tuned fixture reports separately check that saved holding
samples have backbone support with no table or rigid-arm load.

Fixed starts use body-origin x/y = (0.24, 0) m and yaw = 0. Varied starts add
independent uniform offsets of ±0.04 m in x, ±0.08 m in y and ±π in yaw.
Pick-and-place goals use x/y = (0.24, 0.18) m with ±0.04 m offsets in each
coordinate and independently sampled yaw ±π. Goal x/y must be at least 0.10 m
from sampled initial x/y; goal z is the settled initial COM height. Distributions
are shared across designs and do not filter for reachability.

The workspace requires COM x in [−0.55, 1.05] m, y in [−0.65, 0.65] m and
z > −0.20 m, with no upper z bound. Its x/y limits follow the configured table
center and half extents. Success or leaving the workspace terminates an episode.
Numerical failures and an unfinished episode at the horizon truncate it.
Initialization uses 0.1 s settling with zero tendon tension and Franka home
holding where present. Loaded robot/object contact during settling counts as a
physical initialization failure; solver failure counts as a numerical failure.
Structural rejection is separate from these rollout outcomes.

`info` reports success, maximum lift/hold, drops, mechanical work, contact load,
arm effort, numerical failures and descriptive design quantities. Completion
time records fractional seconds on success and the configured horizon on failure.
Positive work sums positive contributions per actuator at physics rate;
absorbed work is recorded separately. Both are mechanical work in joules.
Initialization work is reported separately from episode work.

With default `ObjectiveConfig`, successful episodes score
`1 - 0.1 * completion_time / horizon - 0.01 * positive_work / (1 J + positive_work)`;
failures score −1. Hardware cost is omitted. Training reward adds bounded
improvements in best approach, lift, hold/transport and success/release progress,
with weights 0.25, 0.35, 0.25 and 0.15, plus the score at termination/truncation.
The official score is separate from that shaped return.

## Simulation settings

Every GVS segment uses **17 Gaussian integration points** and a degree-two
Legendre strain basis. This resolution is fixed across all embodiments and
controllers and recorded in the benchmark manifest. The environment rejects
configuration overrides of the Gaussian-point count. By default, physics advances
at 1 ms intervals, with policy actions held over 20 ms control intervals.

Contact uses discrete points, Hunt–Crossley normal response, and
separable friction. Deterministic point-contact ordering is enabled by default
and recorded in the physics manifest.

`PhysicsConfig.collision_spacing=0.005` sets a **5 mm maximum reference interval**
for collision proxies, with at least two proxies per segment. Circular links use
capsules spanning these intervals; rectangular and elliptical links use the
corresponding box/cylinder proxies. Each proxy is locally straight with a sampled
cross section. Tighter bends, taper, and thinner sections may benefit from 2 mm
spacing, configurable with `PhysicsConfig(collision_spacing=0.002)`.
Finer or longer designs may also require a larger `contact_capacity`; buffer
overflow is reported as a numerical failure.

At a 20 mm bend radius, the endpoint normal deviation of a midpoint tangent is
about 0.16 mm over a 5 mm interval and 0.025 mm over 2 mm. These geometric estimates
do not establish contact convergence. A 46 cm backbone uses 92 proxies at 5 mm
and 230 at 2 mm. The independent GVS integration quadrature is fixed at 17.

The contact buffer holds 8192 rows per world by default. The standalone mount
filter covers capsule end caps touching or overlapping the table at the bolted
interface; distal table collisions are enabled. The automatic self-collision
exclusion window depends on collision spacing and section size. Assessing contact
resolution therefore requires checking both collision geometry and filtering,
along with task outcomes and computational cost.

The [hand-tuned grasp fixture report](../../../tests/continuum_manipulation/fixtures/README.md)
records unassisted lifts and 2.5-second holds for two of three tested geometries.
The geometry with an 11 mm grasping-section radius misses acquisition with both
tested approach sequences. These results apply to the calibrated policy and
scenes; they do not establish general grasping performance or reject that design.

## Supplying a controller

The co-design algorithm chooses the embodiment and develops its policy. Call
`reset(embodiment=...)` with its design, pass the returned observations to the
policy, and submit its actions through `step(actions)`.

A basic example creates three backbone designs and steps them together:

```bash
JAX_PLATFORMS=cpu python examples/continuum_manipulation/rollout.py --steps 10
```

Replace the example's constant tendon commands with your policy. The
[example directory guide](../../../examples/continuum_manipulation/README.md)
explains the public workflow and supporting material.

The optional [policy-search example](../../../examples/continuum_manipulation/policy_search/README.md)
has its own `train.py`, `evaluate.py`, and `policy.py`. It illustrates cross-entropy
search over a reservoir policy's output weights for a fixed embodiment. It is not
a joint morphology–policy optimizer, and successful grasp learning with this
trainer has not been established. Co-design algorithms choose their own policy
and training procedure. The environment never imports these example controllers.

The hand-tuned controller used in the videos lives separately at
`tests/continuum_manipulation/fixtures/franka_lift.py`, with its
[regression report](../../../tests/continuum_manipulation/fixtures/README.md).
It targets the recorded geometries and scenes and is not produced by the training
example. A failure of that controller on another design does not reject the
embodiment or establish that no controller can succeed.

## Rendering

Rendering uses Newton's native RTX viewer with the simulator's shapes and body
poses. It requires an RTX-capable NVIDIA GPU and driver, including for CPU simulations:

```bash
uv pip install -e '.[continuum-manipulation-rtx]'
```

Use `render_mode="rgb_array"` to return an RGB frame of lane 0, or `"human"` for
an interactive window. Use `--image output.png` with the optional
`policy_search/evaluate.py` to save a rendered frame. Privileged replay records
contain native body poses for rendering;
these are separate from policy observations. Renderer setup errors are reported
explicitly. Rendering does not advance physics.

Each captured frame accumulates 128 path-tracing samples per pixel and uses
native OptiX denoising. The renderer sets both the sample limit and minimum
accumulation, overriding ViewerRTX's interactive convergence setting. Temporal
denoising is disabled so replay seeks and lane changes do not mix image history.
Direct `Renderer` callers can adjust `samples_per_pixel` to trade capture time
for quality. See the [OVRTX path-tracing settings](https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/cameras/render_modes/path_tracing.html).

## Evaluation and reproducibility

Start with `examples/continuum_manipulation/rollout.py` to integrate an external
controller. The optional `policy_search/train.py` and `policy_search/evaluate.py`
CLIs accept `--config` JSON and `--device`; their outputs belong to that example
algorithm. The generic `envs.continuum_manipulation.evaluation.evaluate` helper
accepts your own callable policy with `reset(mask=None)` and records episode
metrics, manifests and optional replay. Save reports, designs, controller
parameters, asset hashes, and seeds together.

The benchmark manifest version is `development-7`. Reports include the benchmark
configuration, dependency versions and source metadata, asset hashes, device,
designs, seeds and episode metrics. Replay diagnostics are optional privileged
records for analysis and rendering.
