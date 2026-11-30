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
  source dynamics and reported mass. The allowed range is `0 < density < inf`
  with no finite upper bound; unused slots require zero. The base design uses
  1000 kg/m³, and the sampler proposes 500–2000 kg/m³ at that default.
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
python examples/continuum_manipulation/policy_search/evaluate.py --franka-assets /path/to/franka-cache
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
and 230 at 2 mm. The independent GVS integration quadrature remains fixed at 17.

The `development-7` manifest records the new 5 mm default and a contact-buffer
capacity of 8192 rows per world. Finer geometry increases the number of candidate
contacts; the previous 2048-row capacity overflowed in the mixed-section check.
The standalone mount filter covers capsule end caps touching or overlapping
the table at the bolted interface, while distal table collisions remain enabled.
Fresh 5 mm grasp checks reproduce the 8 mm and 10 mm fixture morphologies,
but the 11 mm morphology misses acquisition with both tested approaches. The
[fixture report](../../../tests/continuum_manipulation/fixtures/README.md) records
all five outcomes and distinguishes the older 15 mm recordings. Changing
collision spacing also changes the automatic self-collision exclusion window,
which depends on spacing and section size. Validation of new contact settings
must account for that change and measure task outcomes and computational cost.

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

## Numerical resolution

Every GVS segment uses **17 Gaussian integration points** and a degree-two
Legendre strain basis. This resolution is fixed across all embodiments and
controllers and recorded in the benchmark manifest. The environment rejects
configuration overrides of the Gaussian-point count.

## Rendering

Rendering uses Newton's native RTX viewer with the simulator's shapes and body
poses. It requires an RTX-capable NVIDIA GPU and driver, including for CPU simulations:

```bash
uv pip install -e '.[continuum-manipulation-rtx]'
```

Use `render_mode="rgb_array"` to return an RGB frame of lane 0, or `"human"` for
an interactive window. Use `--image output.png` with the optional `policy_search/evaluate.py` to save
a rendered frame. Privileged replay records contain native body poses for rendering;
these are separate from policy observations. Renderer setup errors are reported
explicitly. Rendering does not advance physics.

Each captured frame accumulates 128 path-tracing samples per pixel and uses
native OptiX denoising. The renderer sets both the sample limit and minimum
accumulation, overriding ViewerRTX's interactive convergence setting. Temporal
denoising is disabled so replay seeks and lane changes do not mix image history.
Direct `Renderer` callers can adjust `samples_per_pixel` to trade capture time
for quality. See the [OVRTX path-tracing settings](https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/cameras/render_modes/path_tracing.html).

Start with `examples/continuum_manipulation/rollout.py` to integrate an external
controller. The optional `policy_search/train.py` and `policy_search/evaluate.py`
CLIs accept `--config` JSON and `--device`; their outputs belong to that example
algorithm. The generic `envs.continuum_manipulation.evaluation.evaluate` helper
accepts your own callable policy with `reset(mask=None)` and records episode
metrics, manifests and optional replay. Save reports, designs, controller
parameters, asset hashes, and seeds together.
