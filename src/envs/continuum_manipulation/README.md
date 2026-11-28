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
env = codesign_gym.make_vec("ContinuumManipulation-LiftFixedState", num_envs=3)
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

## Design and control

The default backbone has three soft modules and four optional rigid insertion
slots. Soft modules activate bending, twist, extension, and shear. Connections
can be fixed or passive revolute joints about a material axis.

The embodiment dictionary controls:

- Segment lengths, taper, soft stiffness, and rigid inserts.
- `section_kind`: circular (0), rectangular (1), or elliptical (2).
- `segment_radius_start/end`: material-y radius, semiaxis, or half-height.
  `section_aspect_ratio` gives the material-z half extent divided by that value,
  constant along each segment. Circular sections use ratio 1. Dimensions are in metres.
- Tendon count, boundary anchors, and explicit linear routes inside the section.
  Routes may cross fixed connections and end or begin at passive hinges.
- Sensor count and material locations in the `Sensors` presets.

Inactive fields use zero. Use `sample_valid_embodiment` to generate valid designs;
independent dictionary sampling can violate coupled geometry constraints.

Actions contain `tendon_capacity` tensions followed by seven arm channels.
Tensions are finite, nonnegative forces in newtons supplied by ideal actuators.
Arm channels range from -1 to 1 and command joint positions through bounded
position drives. `action_mask` marks active channels. Hardware cost is omitted
from the objective.

## Franka Emika Robot setup

The arm asset represents the **Franka Emika Robot (FER), formerly Panda**.
The USD filenames and joint names retain `panda`. See the manufacturer's
[model naming](https://github.com/frankarobotics/franka_description#robot-model-support).
Prepare the NVIDIA USD assets once:

```bash
python -m envs.continuum_manipulation.assets --directory /path/to/panda-cache
python examples/continuum_manipulation/evaluate.py --panda-assets /path/to/panda-cache
```

Set `RobotSetupConfig(arm_enabled=True, asset_directory="/path/to/panda-cache")`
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
separable friction.

## Reproduce the demonstrated lift

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python examples/continuum_manipulation/panda_lift_probe.py \
  --panda-assets /path/to/panda-cache --device cuda:0 --output results/lift.json
```

This controller lifts the bunny and holds it for 2.5 seconds with three backbone
stiffnesses in one heterogeneous batch. It uses configuration observations and
physical tendon/arm actuation. Results cover the fixed arm-mounted scene;
standalone lifting, varied scenes, sensor control, and pick-and-place controllers
remain to be demonstrated. The `development-2` manifest identifies the evolving
benchmark configuration. Measured results and reproduction details are in the
[validation record](../../../docs/continuum-manipulator-validation.md).

## Rendering and further experiments

Rendering uses Newton's native RTX viewer with the simulator's shapes and body
poses. It requires an RTX-capable NVIDIA GPU and driver, including for CPU simulations:

```bash
uv pip install -e '.[continuum-manipulation-rtx]'
```

Use `render_mode="rgb_array"` to return an RGB frame of lane 0, or `"human"` for
an interactive window. Add `--image` to the lift probe to render each design's
terminal state. Privileged replay records contain native body poses for rendering;
these are separate from policy observations. Renderer setup errors are reported
explicitly. Rendering does not advance physics.

The `examples/continuum_manipulation/` directory also contains `train.py` for
policy search, `evaluate.py` for held-out evaluation, and `refine.py` for quadrature,
timestep, and collision-sampling studies. They accept `--config` JSON and `--device`.
Save reports, designs, controller parameters, asset hashes, and seeds together.

Run `JAX_PLATFORMS=cpu pytest tests/continuum_manipulation -q` for regression checks.
The full lift acceptance test additionally requires `CONTINUUM_LIFT_ACCEPTANCE=1`
and `CONTINUUM_PANDA_ASSETS=/path/to/panda-cache`; it takes several minutes.
