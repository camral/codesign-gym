# Continuum manipulator co-design: implementation plan

Status: initial implementation on the branch stacked on [dependency PR #1](https://github.com/camral/codesign-gym/pull/1), updated 28 November 2026. All six environment IDs, the native heterogeneous contact backend, Panda USD mounting, embodiment compiler, state/sensor observations, lift/pick-place lifecycle, metrics, and evaluation examples are implemented. Hardware costs are excluded. Newton Cosserat is pinned to [compatibility PR #94](https://github.com/phi-lab-research/newton-cosserat/pull/94).

The [environment README](../src/envs/continuum_manipulation/README.md) documents the running interfaces and checks. The source model cache is bounded and packed simulation state is rebuilt when topology changes. CPU/CUDA tests cover the heterogeneous free-space and contact fixtures; the USD arm remains a fixed whole-batch setting. A five-module Panda-mounted controller has demonstrated an unassisted lift and continuous 2.5-second hold in three heterogeneous worlds; see the [validation record](continuum-manipulator-validation.md) for settings and results. Gaussian-point, timestep, and collision refinement have a reproducible runner. Standalone and varied-scene grasping, pick-and-place control, and benchmark-wide convergence/calibration remain acceptance work.

## 1. Scope and agreed decisions

Build a **native co-design environment family**, provisionally `ContinuumManipulation`, for a serial, slender robot that grasps and manipulates an object on a tabletop. Simulate its continuum mechanics with `newton-cosserat`, construct its GVS models with SoRoMoX, and use Newton's rigid-body solvers through the Cosserat contact coupler for the table, object, and optional rigid arm.

The robot's base is bolted to the top of the table and points upward. In the standalone case the initial backbone emerges upward from this mount. An optional rigid manipulator of one fixed commercial model occupies the same mount; the proposed model is Franka Panda, whose wrist carries the continuum backbone. Gravity acts downward. Both parts move dynamically: the soft robot receives ideal tendon forces, and the rigid arm uses its documented drive model.

Agreed requirements:

- One serial backbone. Branching and multiple fingers are future extensions.
- Morphology optimization includes length, cross-section family/dimensions/taper, material stiffness, tendon count, and tendon routing.
- Support a fully soft backbone and hybrids: an optional rigid arm at the base, rigid sections within the GVS backbone, or both. Allow fixed and passive revolute connections between backbone segments in the first version.
- Every soft GVS segment activates all six strains: bending in two directions, twist, extension, and shear in two directions. Every rigid GVS segment deactivates all six strain variations while preserving its reference geometry, mass, and inertia.
- Tendon starts and ends coincide with GVS segment boundaries. Soft segments use tendon actuation exclusively, with explicit threadlike routing. Tendons may traverse fixed connections but may not cross a revolute connection; anchors at that boundary remain on one declared side.
- Assume ideal tendon force sources. Omit motor dynamics, mass, cost, packaging, force ceilings, speed limits, and slew limits in the first version.
- Use discrete point contacts with the Hunt–Crossley normal model and separable friction.
- Fix the strain basis family/order per benchmark: proposed Legendre degree 2. Start with 13 Gaussian points per segment, then tune quadrature after the first implementation using accuracy and runtime measurements. Freeze the selected count per benchmark version. Neither is an embodiment variable.
- Two information settings: access to the simulated robot configuration, or optimized centerline pose sensors with hidden soft generalized coordinates. Sensor count and locations remain design variables within a fixed capacity, with no sensor-cost penalty.
- Task information, including object and goal poses, and rigid-arm joint positions and velocities are available in both settings.
- Confirm lifting by holding the object above a threshold for 2–3 seconds; propose 2.5 seconds as the default.
- Standalone and arm-equipped designs use the same task and scoring rules, evaluated in separate batches with arm presence fixed at construction. Neglect all hardware costs in the first version, including arm, material, joint, actuator, and sensor costs. Retain physical masses/inertias and descriptive hardware counts.
- Explicitly use the native heterogeneous batching capability of `newton-cosserat` for mixed backbone, joint, tendon, and sensor designs within each fixed arm-presence setting.
- Support lifting from a fixed object pose, lifting from varied poses, and pick-and-place to varied goals. Keep these choices composable.

Use SI units throughout. Store every benchmark choice and its version with results.

## 2. Fit to Co-Design Gym

In the paper's notation, an embodiment `e` induces a control problem `M_e` and an admissible policy set `Π_e`. Here `e = (morphology, actuation layout, sensing layout)`; a policy maps its permitted observation history to arm commands and tendon tensions. Optimize expected performance `J(e, π)` over embodiment-policy pairs. A sensor design changes the information available to the policy, and therefore its control problem. This follows the [paper's co-design formulation, Section 3](https://arxiv.org/html/2610.02366v2#S3).

The embodiment is selected at reset and fixed for the episode. Task distributions, solver resolution, command semantics, rigid-arm limits, and metric definitions are benchmark configuration. Policy parameters belong to the external co-design algorithm. Sensor-free and fixed-morphology ablations are restrictions of this design space, evaluated under the same task and objective where a direct comparison is intended.

Follow the existing [environment contribution contract](adding-an-environment.md) and [concepts](concepts.md):

| Package element | Planned behavior |
|---|---|
| `CoDesignVecEnv` | Implement `_reset`, `_step`, and `_validate_embodiment` with native heterogeneous `newton-cosserat` batching. |
| `embodiment_space` | Fixed-shape `gymnasium.spaces.Dict` of continuous and discrete design fields. |
| `base_embodiment` | A validated serial tendon robot, with a reproducible working controller supplied as a baseline once demonstrated. |
| `reset(embodiment=...)` | Decode and validate designs, construct or reuse models, reset physics, settle, sample allowed scene variation, and return `(obs, rejected, info)`. |
| `step(actions, embodiment=None)` | Advance one control interval and return the standard five values. Set `supports_transition_embodiment=False`; the base class handles ignored design-change requests. |
| `validate_embodiment` | Check structural feasibility and declared bounds; weak, poorly sensed, or unsuccessful robots remain valid designs. |
| Fixed spaces | Pad coordinates, arm joints, tendons, and sensors to configured maxima; provide explicit masks. |
| Vector semantics | Broadcast a design, accept a list of designs/`None`, or a stacked dictionary; use `split_dict_designs` and `lane_seeds`. |
| Episode lifecycle | Partial reset preserves unaffected lanes; `NEXT_STEP` autoreset preserves each lane's embodiment and returns zero reward on the reset step. |
| `make` / `make_vec` | Register one lazy `build_vec` builder; use the existing `SingleEnv` adapter for single environments. |

Reject invalid designs before simulator construction and require a valid reset before stepping a rejected lane. Do not classify a failed rollout as an invalid embodiment. Numerical failures receive explicit diagnostics and count in evaluation rather than disappearing from the results.

## 3. Verified upstream starting points and integration risks

Initially inspected Co-Design Gym at `39ac37f` and Newton Cosserat at commit `4bcfc7b41fc260a5cc5964116d87c26c3cbabe51` (25 November 2026). The contact and dependency review was updated against Cosserat commit `d77d55258fd85a76f29bc2528f849aaa2f17cb96` on 27 November 2026, including merged [separable friction PR #90](https://github.com/phi-lab-research/newton-cosserat/pull/90) and [Hunt–Crossley PR #91](https://github.com/phi-lab-research/newton-cosserat/pull/91). The older example links below remain reproduction references. These upstream observations come from source inspection; the Cosserat examples have not yet been executed as part of this integration. The separate dependency upgrade and its regression evidence are recorded in PR #1.

| Evidence | Reuse and required adaptation |
|---|---|
| [Heterogeneous manipulation example](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/examples/gvs/heterogeneous_manipulation.py) | Already constructs a tabletop Franka with tendon tentacle and a free Stanford bunny, alongside a UR5 with another soft arm. Reuse the scene, arm import, object inertia, and coupled-solver patterns. Its scripted trajectories, material choices, and disabled arm/self collisions need benchmark-specific replacements. |
| [Franka tentacle example](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/examples/gvs/franka_tentacle.py) | Demonstrates two-way fixed wrist attachment using a floating GVS base and a rigid mechanism. The internal floating representation does not make the mounted robot physically free. |
| [Kitchen drawer example](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/examples/gvs/kitchen_drawer_tentacle.py) | `make_hook_tentacle` combines a segment with all strains disabled and an all-strain soft segment, plus antagonist tendon routing. This directly supports the requested hybrid representation. Replace its first-order basis and eight-point quadrature with the benchmark constants. |
| [Shared tapered tentacle](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/examples/gvs/tapered_tentacle.py) | Provides linear taper and tendon start/end indices. Its selective strain masks violate this benchmark's soft-segment rule; construct our own all-strain model. |
| [GVS kinematics](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/src/newton_cosserat/gvs/kinematics.py) | Evaluates poses at arbitrary backbone abscissae and accommodates different samples per world. Use this for sensors independently of collision sampling and Gaussian integration points. |
| [Upstream capabilities and limitations](https://github.com/phi-lab-research/newton-cosserat/blob/4bcfc7b41fc260a5cc5964116d87c26c3cbabe51/README.md) | GVS supports heterogeneous worlds. Kamino supports heterogeneous rigid mechanisms; the documented MuJoCo path requires homogeneous world structure. Contact and dynamics use CPU/CUDA Warp buffers. Differentiability of the complete grasping rollout is not established. |

**The dependency prerequisite is implemented in [PR #1](https://github.com/camral/codesign-gym/pull/1); this branch starts from its reviewed head `fef8616`.** The package now pins Newton development revision `b3528c6cc5d8fc261f59963890084abebce86cfc` (`1.9.0.dev0`), retains MuJoCo/MuJoCo Warp 4.0.1, and requires Warp >=1.19.0 and JAX >=0.10.0. The optional MorphHand extra pins the compatible MuJoCo Warp collision-fix port. Existing environment CPU/CUDA checks and viewer checks are recorded in the prerequisite PR, including its known unrelated test failures. The PR remains open; stacking does not imply it has merged.

**Cosserat compatibility is still the first integration gate.** The inspected [Cosserat dependency specification](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/pyproject.toml) requires `newton>=1.8,<1.9`, `warp-lang>=1.19.0`, `jax>=0.10.0`, and `soromox>=0.6.0,<1.0` with Python `>=3.11,<3.14`. Cosserat compatibility fixes are implemented in PR #94 and pinned by the `continuum` extra, including the new mimic-joint representation and MuJoCo Warp 4 derivative interfaces. The initial heterogeneous and selected contact/MuJoCo integration checks pass; full task acceptance remains outstanding. The user has approved this development-version direction. Resolve the declared requirements coherently; do not bypass dependency resolution. Existing Co-Design Gym regression results do not establish Cosserat compatibility.

Build the continuum integration on that prerequisite PR and add a lazy `continuum` extra pinned to a tested Cosserat commit containing the selected contact model. Pin arm/object assets, inspect redistribution terms, and keep asset downloads out of normal reset calls.

## 4. Independent configuration axes

Use immutable configuration objects whose composition produces a versioned benchmark manifest:

| Component | Responsibility |
|---|---|
| `RobotSetupConfig` | Fixed `arm_enabled` setting for the whole environment batch, one arm model, mount, and corresponding solver composition. |
| `MorphologyConfig` | Backbone modules, material/geometry bounds, rigid insertion sites, and fixed/revolute connection choices. |
| `ActuationConfig` | Tendon capacity, explicit threadlike route geometry, ideal force command interface, rigid-arm drive model. |
| `ObservationConfig` | `configuration` or `pose_sensors`, sensor capacity, frame, sample rate, noise/delay/dropout settings. |
| `TaskConfig` | `lift` or `pick_place`, threshold, hold duration, target tolerances, episode horizon. |
| `SceneConfig` | Table and mount, object asset/scale/mass, collision properties, initial-pose and goal distributions. |
| `PhysicsConfig` | Basis and quadrature constants, integrator, physics/control rates, contact law, collision resolution, solver tolerances. |
| `ObjectiveConfig` | Training shaping, scalar evaluation weights, reference scales, constraints, component metrics. |

Start with these six named presets, all sharing the mixed morphology design space. Follow the `Family-CamelCasePreset` pattern used by native families in the [registry](../src/codesign_gym/registry.py), such as `SoftWalker-Spring2DStairs`; keep the benchmark version in the manifest. This is a naming convention rather than a parser requirement. Classic Gym ports retain their existing versioned IDs.

| Proposed ID | Object initialization | Goal | Robot observations |
|---|---|---|---|
| `ContinuumManipulation-LiftFixedState` | Fixed | Lift and hold | Configuration |
| `ContinuumManipulation-LiftVariedState` | Varied | Lift and hold | Configuration |
| `ContinuumManipulation-PickPlaceState` | Varied | Varied placement | Configuration |
| `ContinuumManipulation-LiftFixedSensors` | Fixed | Lift and hold | Pose sensors |
| `ContinuumManipulation-LiftVariedSensors` | Varied | Lift and hold | Pose sensors |
| `ContinuumManipulation-PickPlaceSensors` | Varied | Varied placement | Pose sensors |

The builder can also compose fixed-start pick-and-place or other combinations without introducing another simulator implementation. Record overrides as a custom benchmark configuration. Standalone, mounted, and internal-rigid comparisons use the same family. Pass `RobotSetupConfig(arm_enabled=False)` or `RobotSetupConfig(arm_enabled=True)` at construction and record it in the manifest. All lanes share that setting and, when enabled, the same rigid-arm model and topology. Arm presence is absent from `embodiment_space` and cannot change at reset; create a separate environment batch to evaluate the other setting. The six task/observation IDs remain composable with either setup.

### One optional rigid arm and checked asset sources

Use one rigid-arm model in the first version, proposed **Franka Panda**, with construction-time `RobotSetupConfig.arm_enabled` selecting standalone or mounted operation for the entire batch. Arm model and presence are benchmark settings. This retains the soft/hybrid comparison while reducing asset preparation, drive calibration, and collision validation. Its seven arm joints and the existing upstream Franka/tentacle attachment example make it a practical starting point. Additional manufacturers can be introduced in a later benchmark version.

Asset sources checked on 27 November 2026:

| Model | Verified source and asset identifier | First-version role |
|---|---|---|
| Franka Panda | [Isaac Lab configuration](https://github.com/isaac-sim/IsaacLab/blob/5a9126d35450acb1887828b3c12bb92bf5827a0f/source/isaaclab_assets/isaaclab_assets/robots/franka.py) references `${ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/franka_panda.usda`; direct Newton consumers are instructed to select `Physics=mujoco`. It also provides a `Colliders=primitives` variant with arm collision geometry. | Proposed single arm; asset availability is established. |
| Universal Robots UR5e | [Newton asset entry point](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/universal_robots_ur5e/usd_structured/ur5e.usda), including its referenced payload layers. | Concrete alternative if the Panda integration proves unsuitable. |
| Franka FR3 | [NVIDIA manipulator inventory](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html#frankarobotics) lists `FrankaRobotics/FrankaFR3/fr3.usd` and the multiphysics path `FrankaRobotics/FrankaFR3/fr3/fr3.usda`. | Documented option for later expansion; distinct from Panda. |
| Kinova Gen3 | [NVIDIA manipulator inventory](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html#kinova) lists `Kinova/Gen3/gen3n7_instanceable.usd` and `Kinova/Gen3/gen3n7_instanceable/gen3n7_instanceable.usda`. | Documented option for later expansion. |

NVIDIA's ordinary and multiphysics paths are relative to the corresponding `Isaac/Robots` and `Isaac/Robots_Multiphysics` asset roots. The Isaac Lab Panda path uses the separate Isaac Lab asset root. Source/configuration inspection confirms these published choices; loading their complete dependency sets and exercising them in our coupled solver remains implementation work.

The arm specification records the exact model/variant, asset release/root and content hashes for the USD and referenced layers/meshes, provenance/license, root/tool frames, units/up-axis, joint order, drive and joint limits, masses/inertias, collision filtering, and home configuration. Remove the hand for the continuum attachment or fix it in a documented configuration; expose only the seven arm joints. Select the correct USD physics variant explicitly, retain gravity, and configure all required collision pairs. Do not inherit example gravity-disable or broad self-collision-disable settings unintentionally. Verify import, mounting, drives, and wrist reactions before benchmark use.

## 5. Embodiment representation and physical constraints

### Serial structure and GVS discretization

Represent the body as an ordered serial chain. Initially fix the number of **soft actuation modules** per preset, with configurable candidate rigid insertion slots between modules and at either end. A module boundary is a physical design boundary where material, tendon anchoring, or rigid/soft composition may change. Optimize module dimensions and rigid insertion, while preserving a fixed maximum slot layout.

This avoids giving the optimizer an independent numerical refinement control. Adding arbitrary soft segments to obtain a richer strain approximation is outside the design space. A later variable-module-count preset must declare the physical meaning and allowed count of added modules and retain the same per-segment basis rule. Tendon anchor choices use existing boundaries; a decoder must never silently insert extra GVS segments to make a submitted tendon valid.

For each soft segment, use all six strain selectors and `basis_order=[2]*6`: degree 2 means constant, linear, and quadratic modes, hence 18 strain coordinates per soft segment. Start with 13 Gaussian points, exposed through `PhysicsConfig`. For each rigid segment, all strain selectors are false: it contributes no deformable coordinates but retains reference strain/shape, mass, inertia, and contact geometry. A rigid segment moves with its neighbors and can transmit loads.

After the first functioning implementation, sweep quadrature counts on representative straight, bent, tapered, and contact-loaded designs. Compare centerline poses, tendon generalized forces, mechanical work, hold outcomes, and runtime against a more refined reference while holding basis order, timestep, and collision sampling fixed. Choose a count meeting documented accuracy tolerances across the design range and freeze it in the benchmark manifest. A later change produces a new numerical configuration; optimization never chooses the count per design.

Reference strain describes undeformed geometry and is distinct from active strain variation. Start with a straight reference backbone and fixed adapter transforms. Optimizing intrinsic curvature is a future, separately declared morphology option. Collision sampling and sensor locations never introduce strain coordinates. Refinement studies may change numerical settings outside optimization, producing separately labeled validation runs.

### Connections between GVS segments

Allow **fixed and passive revolute connections in the first version** at declared inter-segment boundaries. Keep the root mount fixed. A revolute connection adds one joint coordinate independently of the six strain variations, so a rigid segment remains undeformable while rotating at its connection. Specify its material-frame axis, reference transform, rest angle, and fixed benchmark stiffness/damping; zero stiffness is admissible. Begin with a small fixed axis catalog and optimize fixed/revolute selection and axis, without also optimizing passive spring parameters. Joint stops require an explicit supported force/constraint model; angle validation alone must not be presented as a physical stop.

Upstream's [heterogeneous manipulation example](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/examples/gvs/heterogeneous_manipulation.py) constructs a passive connector using `JointSpec.revolute(axis="x", damping=[[0.02]])`. Its [heterogeneous solver tests](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/tests/unit/solvers/test_heterogeneous_gvs.py) exercise a model with an active joint coordinate alongside a different GVS model. Here “active coordinate” means free to move; it does not imply a motor. These are source-level support evidence, not completed validation of this environment.

**Reject every tendon span crossing a revolute connection.** A tendon may end on the upstream segment or start on the downstream segment at that boundary; its anchors and entire explicit path belong to that side. Fixed connections may be crossed. Apply this rule after decoding the canonical active chain, and reject a design change from fixed to revolute if it makes an existing route cross the connection. Never silently split a tendon into independently actuated pieces or insert a free-space/implicit route. With boundaries numbered `0..N` and tendon endpoints `(a,b)`, a moving internal boundary `j` is forbidden exactly when `a < j < b`.

This restriction addresses a real transmission limitation: in the inspected local SoRoMoX source at `8454769c0d5e3665d1f3f1d97e2a2fc3a6232bac`, `GVS._threadlike_actuation_matrix` fills joint rows with zero and `_threadlike_path_lengths` integrates link contributions without a joint-crossing path term. An offset path through a moving hinge would need additional geometry and the corresponding joint torque. Tendons confined to either side avoid that missing crossing term. A passive joint still responds to gravity, contacts, and coupled body motion.

The initial integration now runs with SoRoMoX 0.6.0 and the Cosserat revision
pinned by the `continuum` extra. A mixed all-strain soft/rigid/revolute batch
passes CPU/CUDA checks for finite motion, passive hinge response, upright mounting,
and agreement with independent worlds, including continuation after a masked
reset. Tendon paths remain confined to each side of the hinge. Contact reactions,
hard stops, topology-changing resets, and full task observations remain subsequent
acceptance checks; the older local SoRoMoX 0.5.0 import failure is no longer the
integration baseline.

Expose passive joint coordinates only in the configuration setting. In the pose-sensor setting, installed centerline poses can reveal their effects through observation history; there are no additional internal joint encoders. A sensor at a joint boundary uses its declared segment side to distinguish the two material frames. Rigid-arm encoders remain available in both settings. Include joint collision filtering and padding from the outset. Independently motorized backbone joints remain outside this tendon-driven backbone specification.

### Dictionary schema

Use a flat dictionary of fixed-shape array leaves so existing dictionary batching helpers can be reused. The following is a proposed schema; capacities are benchmark constants.

| Fields | Applies to | Type and meaning |
|---|---|---|
| `segment_kind` | All segment slots | Integer array `(S_max,)`: unused, soft, rigid. Allowed values depend on the physical module/insertion slot. |
| `connection_kind`, `connection_axis` | Declared internal connection slots | Fixed-shape integer arrays: fixed/revolute and an axis from the benchmark's material-frame axis catalog. Canonical values for fixed/unused connections; the root is always fixed. |
| `segment_length` | Soft and rigid segments | Array `(S_max,)` of strictly positive active lengths, in metres. |
| `segment_radius_start`, `segment_radius_end` | Soft and rigid segments | Arrays `(S_max,)` of material-y radii, semiaxes, or half-heights; interpolate a linear taper. |
| `section_kind`, `section_aspect_ratio` | Soft and rigid segments | Circular (0), rectangular (1), or elliptical (2); ratio of material-z to material-y half extents, constant along each segment. Circular sections use ratio 1. |
| `soft_young_modulus` | Soft segments only | Array `(S_max,)` in pascals; use a logarithmic optimizer encoding. Canonical zero in rigid/unused slots. |
| `tendon_active` | Tendon slots | Binary array `(T_max,)`; its sum is the tendon count. `T_max` denotes capacity, never a tension limit. |
| `tendon_start_boundary`, `tendon_end_boundary` | Active tendons | Integer arrays `(T_max,)` indexing boundaries in the canonical active chain, with start strictly before end and no revolute boundary strictly inside the span. |
| `tendon_route_start`, `tendon_route_end` | Active tendons | Transverse material-frame offsets `(T_max, 2)` in metres defining an explicit threadlike linear route over the tendon span. |
| `sensor_active` | Sensor slots | Binary array `(K_max,)`; its sum is sensor count. |
| `sensor_segment`, `sensor_fraction` | Active sensors | Segment slot index and normalized reference arclength within that segment, `(K_max,)`. |

Use one material representation for soft and rigid segments, with applicability determined by `segment_kind`. In the first version, `MorphologyConfig` supplies a fixed reference density for each kind and fixed soft Poisson ratio and damping; only soft Young's modulus is optimized. The references and their numerical values must be documented during calibration. A future material-selection extension should offer the same catalog mechanism for both kinds, with density and elastic properties where applicable in each record.

Derive soft shear modulus from Young's modulus and Poisson ratio. Keep extension and shear finite and active even if their stiffness is much greater than bending stiffness. Rigid segments use the rigid kinematic constraint rather than a very large Young's modulus. Compute each segment's mass and inertia from its geometry and reference density. Independent stiffness/inertia coefficients must not create unphysical shortcuts. The initial continuous soft-stiffness sweep at fixed density is an explicit idealization.

Use **explicit threadlike routing only**, constructed through SoRoMoX's `ThreadlikeRouting` representation. Start with explicit linear material-frame paths spanning the declared boundaries; preserve the path through each crossed soft or rigid segment. Normalize transverse offsets by local radius only in optimizer adapters, then decode to metres. Free-space and implicit routing are excluded from the first version. A later richer explicit path needs its own schema and transmission validation. Check tendon endpoint and distributed path forces, including transmission through rigid inserts, against virtual work.

Each active tendon is an independent ideal force source. Assume a motor can supply the requested finite nonnegative tension. Omit motor/spool dynamics, inertia, mass, packaging, placement, cost, efficiency, bandwidth, slew limits, and maximum force. Guide hardware mass, cost, and manufacturing constraints are also outside the first version. Retain the declared route and the mechanical force transmission and reactions; the idealization concerns supplying the tension. Record this approximation in the manifest.

Validate finite values, strictly positive active radii/lengths, allowable material parameters, serial connectivity, at least one soft segment, connection choices, capacities, and tendon endpoints at active boundaries. Reject tendon spans crossing a revolute connection. Require each explicit route to lie within the modeled section and have positive reference path length. Do not impose an arbitrary minimum segment length or a slenderness threshold on each segment: a segment may simply mark a material or tendon boundary. Assess the rod approximation over physical backbone regions, and handle degenerate numerical cases with explicit diagnostics.

An optional `min_tendon_reference_length` can constrain the total undeformed path of an active tendon, including all segments it spans. This is a geometric design constraint, not a motor stroke or force limit. Start by requiring positive path length; introduce a nonzero practical minimum only if supported by the implementation or benchmark purpose, and record it in the manifest. Keep declared sensor mounting rules and optional mass, volume, reach, and tendon-count budgets separate from segment validity.

Unused fields have documented canonical values; reject conflicting data instead of silently clipping or repairing it. Supply an external `sample_valid_embodiment` helper and optimizer decoding utilities, because independent `Dict.sample()` draws can violate coupled routing constraints. An optional repair utility must return both the repaired design and the change report before evaluation.

Keep zero sensors admissible as an information ablation: task observations and arm encoders remain available. Poor soft-state observability is an outcome, not a rejection reason. Decide explicitly whether zero tendons is admitted in a particular preset; propose at least one for the initial tendon-robot benchmark, while allowing passive-soft ablations later.

In the configuration-observation presets, freeze sensor fields to a canonical empty layout. In the sensing presets, optimize those fields. Direct soft configuration access is the declared ideal-information baseline. With ideal sensors and no hardware penalty, using fewer sensors has no direct objective benefit; report sensor-count ablations without claiming that optimization should discover a minimal sensor set.

## 6. Simulation and control interface

The runtime compilation pipeline is:

```text
embodiment + benchmark configuration
    -> validation and canonical design
    -> SoRoMoX segment/tendon model + coordinate/action map
    -> Newton table/object/arm + GVS collision and attachment geometry
    -> SolverGVS + rigid solver entries + SolverCoupledSAP
    -> reset/settle -> ideal tendon forces + arm commands -> physics substeps
    -> permitted observations + task state + metrics
```

Use a fixed GVS base for the standalone robot. Use a floating GVS representation with a physical fixed wrist attachment for a mounted soft arm. Transform the model's longitudinal material axis into the chosen world frame explicitly and test that the standalone reference backbone points upward. The root mount location and orientation are fixed scene parameters, shared across embodiments.

Choose solver composition once from `RobotSetupConfig.arm_enabled`:

| Batch setting | Solver participants |
|---|---|
| Standalone (`False`) | Heterogeneous `SolverGVS` for the backbone and `SolverSemiImplicit` for the free rigid object, coupled through `SolverCoupledSAP`; no articulated-arm MuJoCo participant. |
| Mounted (`True`) | Heterogeneous `SolverGVS`, `SolverMuJoCo` for the identical Panda articulation in every world, and `SolverSemiImplicit` for the object, coupled through `SolverCoupledSAP`. |

The [Franka example](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/examples/gvs/franka_tentacle.py) supplies the GVS/MuJoCo participant pattern; the [manipulation example](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/examples/gvs/heterogeneous_manipulation.py) separates free-object dynamics into a `SolverSemiImplicit` participant. A standalone scene still needs rigid-object dynamics and contact coupling. For SAP, use MuJoCo's Warp mechanics and let the coupler own cross-participant contacts, following the upstream adapter contract.

Keep the mounted MuJoCo participant's arm bodies, joints, ordering, and per-world structure identical. Variable GVS links and collision proxies belong to the GVS participant; they must not alter the MuJoCo model view. Verify this separation with mixed backbone sizes and joint counts. Fixing arm presence is necessary for this planned composition but is not alone proof that every heterogeneous coupling case works. Kamino and batches mixing arm presence are outside the first-version requirement.

Use linearly implicit GVS integration and **discrete point contacts with Hunt–Crossley normal response and separable friction**, calibrated on a grasp-and-hold test. Freeze that model choice for the first version. The merged [coupler configuration](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/src/newton_cosserat/solvers/solver_coupled_sap.py) requires:

```python
SolverCoupledSAP.Config(
    contact_mode="point",
    normal_contact_model="hunt_crossley",
    contact_impulse_approximation="separable",
    point_contact_parameters=PointContactParameters(
        stiffness=contact_stiffness,
        contact_dissipation_constant=contact_dissipation,
    ),
)
```

This is a configuration sketch, with stiffness and dissipation to calibrate. In this implementation the normal law is `f_n = k * max(-gap, 0) * max(1 - d*v_n, 0)`, with separating normal velocity positive. `k` has units N/m and `d` has units s/m; the latter must not be populated with an old Kelvin–Voigt relaxation time in seconds. Use the merged [material definitions](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/src/newton_cosserat/contacts/materials.py) and [contact tests](https://github.com/phi-lab-research/newton-cosserat/blob/d77d55258fd85a76f29bc2528f849aaa2f17cb96/tests/integration/coupling/test_sap_hunt_crossley_normal_law.py) for the adapter contract. Record friction coefficients, stiction regularization, and material combination rules along with the normal parameters. Validate slip and hold behavior with the selected separable formulation, including its use of lagged normal loading.

Resolve table/object, rod/object, rod/table, distant rod self-contact, arm/object, arm/table, arm/rod, and nonadjacent arm self-contact pairs. Filter only legitimate adjacent links, attachment interfaces, and nearby overlapping rod proxies. The upstream heterogeneous demo's broad collision disabling is unsuitable for evaluation.

Collision resolution is a deterministic function of physical geometry and a fixed accuracy target, with every segment boundary preserved. It is not optimized. Contact geometry must preserve features relevant to grasping the bunny; document any simplified collision mesh and use it consistently across designs. Validate object mass, center of mass, inertia, scale, and stable initial support. The upstream 24 cm / 120 g bunny is a useful reproduction fixture, not an automatically accepted physical calibration.

**Tendon actions:** fixed-size channels specifying nonnegative tension directly in newtons, with no finite upper bound. The tendon action block has bounds `[0, +inf)`; require submitted active values to be finite and nonnegative and reject invalid commands explicitly. Inactive channels produce no force. A policy adapter may use a positive output transform and a documented scale, but the environment introduces no hidden force clipping, motor dynamics, or slew limit. Hold each command over the control interval and evaluate the explicit threadlike transmission at the evolving configuration. No action directly sets a soft strain coordinate, backbone pose, or object pose. Store commands for diagnostics and mechanical-work accounting.

**Arm actions:** bounded joint position targets or target increments through a fixed, torque-limited PD drive. Use identical documented drive gains/limits for the single arm model across candidates. Expose arm joint positions and velocities in both observation settings. Include applied drive torques, gravity compensation if present, and drive power in accounting. The policy chooses arm actions; scripted IK trajectories are debugging/baseline controllers only.

Use one flat action `Box` of length `T_max + J_arm_max`, with per-channel bounds: unbounded above for tendon tension and bounded according to the arm command interface for arm channels. For the proposed Panda model, `J_arm_max=7`; a standalone batch masks the full arm block. Arm presence, model, and capacity are fixed at construction. In the state setting, three soft modules contribute 54 internal coordinates and 54 velocities; reserve separate floating-base blocks of 7 coordinates and 6 velocities where needed, because their dimensions differ. Include separate padded blocks for passive backbone joint coordinates and velocities, with masks determined by connection choices. Derive all maps explicitly, never from assumptions about a flattened Newton state.

Provisional timing: 50 Hz policy control, 1 ms physics steps, and a 15 s episode horizon including the 2.5 s success hold. These are experiment starting points. Validate stability and contact accuracy across the permitted stiffness/geometry range and a documented range of test tensions, then freeze timings and solver tolerances. An unbounded ideal-force interface cannot promise stability for arbitrary forces; numerical failures remain explicit evaluated outcomes. If a design requires smaller physical steps within the tested range, fix the shared benchmark integration strategy rather than quietly assigning it favorable numerics.

Reset installs the embodiment, initializes a standard home condition, settles gravity with a fixed initialization controller and bounded duration, and initializes the object without overlap. The initialization controller uses the same ideal tendon force interface and documented arm drives. Never initialize the object inside a robot grasp. Initialization effort is logged separately; official policy time/energy begins at action release. A physical inability to maintain the home condition is a rollout failure, while solver errors are separately labeled. Reset does not resample object/goal locations until a candidate becomes reachable.

No helper weld, object-following force, or prescribed object transport is permitted in benchmark rollouts. The upstream floating-tentacle Isaac Lab example documents an assisting retention spring, so it cannot establish an unassisted grasp baseline. The coupled contact model must sustain the object for the complete hold.

## 7. Observation and sensing contract

All measurements use a documented table/mount frame and quaternion convention (`xyzw`, with consistent sign handling). Goals and object poses use the same frame. World offsets used to batch independent scenes must not enter observations.

| Observation | Configuration setting | Pose-sensor setting |
|---|---|---|
| Soft GVS coordinates and velocities | Padded `q_soft`, `qd_soft`, with masks and fixed coordinate ordering | Absent |
| Passive backbone joint coordinates/velocities | Available in separate padded blocks | Absent; pose sensors may reveal their effects through the permitted observation history |
| Internal GVS floating-base state | Available where present in the simulator | Absent; wrist/base pose may be derived from permitted rigid-arm encoders and known kinematics |
| Rigid-arm positions/velocities | Available, padded to the fixed arm capacity | Available, identically |
| Centerline sensor readings | Optional diagnostic, not required | Pose only at installed locations, with masks and sample age |
| Object pose and velocity | Available | Available |
| Goal pose, tolerances, remaining time | Available | Available |
| Previous tendon/arm commands | Available | Available; commanded ideal tension is known, but no tendon-length or additional tension sensor measurement is supplied |
| Sensor locations and actuator masks | Installed interface metadata as needed | Available as calibration metadata |
| Full centerline, soft twists/strains, contact forces, solver diagnostics | Diagnostics outside the actor input unless explicitly part of a later preset | Diagnostics outside the actor input |

Each sensor reports the centerline material-frame position and orientation at a fixed material location `(segment, fraction)`. The location follows deformation. Sensors may be placed on soft or rigid backbone sections; their usefulness is left to optimization. They are evaluated at arbitrary material locations, independently of the integration/collision nodes. In an extensible rod, use reference arclength for mounting, not the current length fraction.

Sensor count has a fixed capacity and no cost penalty in this version. Initially make sensors ideal massless measurement devices with fixed sample rate and zero noise; document this approximation. Follow with separately configured noise, latency, dropout, and sensor-mass models. Rotation noise must stay on the rotation group. Keep buffers and noise streams independent per lane and reset them correctly.

A sensor returns pose, not simulator velocity. A recurrent policy or a fixed observation-history wrapper can infer motion from prior poses and timestamps; reset history without carrying information across episodes. Use this as the default controller class in the sensing setting. Do not expose simulator-computed soft velocities through a convenience wrapper.

The controller may use known design/calibration data when explicitly configured, but morphology parameters do not automatically become observations. Freeze and document that choice. An external optimizer naturally knows the embodiment it selected. A learned state estimator may infer configuration from allowed history; direct access to soft generalized state remains forbidden.

Implement observation builders against restricted data interfaces. The standard sensing `info` contains task metrics, not raw soft state; privileged training diagnostics require an explicit opt-in path. Asymmetric critics are a separately reported training protocol. Test all wrappers and policy inputs for accidental soft-state leakage. Task success/hold progress is legitimate task information if exposed consistently; it must not be computed using a hidden robot-state feature that becomes an unintended sensor.

## 8. Task definitions

### Lift: fixed and varied initial poses

Define the lift reference as the settled initial object center-of-mass height `z_com,0`. Let `h_lift` be the required displacement, provisionally 0.10 m. At every physics step, update a continuous hold timer while:

- `z_com - z_com,0 >= h_lift`;
- the object is clear of table support and remains in the allowed workspace; and
- the robot supports it through physical contact, with no fixture supporting it.

Reset the timer whenever a condition fails. Success is binary when the timer reaches 2.5 s. Also record raw height-threshold crossing and maximum continuous hold for diagnosing near misses. For a literal height-only experiment, make support checks an explicit task configuration option; label that variant since it can reward throws. Evaluate hold conditions on physics substeps to avoid missing brief drops between control steps. Tolerances for contact flicker must be fixed and justified.

`LiftFixed` uses one pinned object pose. `LiftVaried` draws translation and yaw from a fixed table region and valid settled orientations. Use a shared distribution for all embodiments; reach is a real design advantage. Split optimization, validation, and held-out evaluation seeds. Add held-out spatial regions as a separately reported generalization test.

### Pick-and-place

Use a small task state machine: approach/grasp, lift confirmation, transport, release, settle. Require a qualifying lift before placement can succeed. Sample goals from a predefined common table region independently of the design and enforce an initial/goal separation so an unchanged object cannot succeed.

Success requires the object to be inside target position tolerance, inside orientation tolerance when enabled, stably supported by the destination surface, released from the robot, and below linear/angular velocity thresholds for a configured settling interval. Provisional values: 3 cm position tolerance, 10 degrees orientation tolerance when used, 0.02 m/s and 0.1 rad/s velocity limits, and 1 s settling. Placement can initially ignore yaw; make this a recorded task choice. Continue measuring drops, contact loads, and energy throughout transport and release.

Terminate on confirmed success or an unrecoverable physical task failure such as falling off the table/workspace. Truncate at the time limit. Simulator nonconvergence, nonfinite state, or contact-capacity overflow are explicit numerical-error truncations with failure scores and diagnostics; do not let early numerical failure obtain a favorable completion-time score. Preserve the final observation before next-step autoreset.

Use dense training shaping for approach, acquisition, lift progress, goal progress, and stable release. Prevent repeated milestone farming by rewarding one-time transitions or using bounded potential shaping with correct terminal handling. Dense reward can use privileged state internally; it must not expose that state as an actor observation. Official task success and component metrics are computed independently of shaping.

## 9. Metrics and the co-design objective

Task success is binary per episode; success rate across held-out episodes is the central aggregate. Retain the following vector even when an algorithm requires a scalar objective:

| Metric | Definition and purpose |
|---|---|
| Success rate | Mean binary success, with an uncertainty interval and multiple independent optimization/training seeds. |
| Completion time | Time until the complete success predicate, including hold/settle, is satisfied. Report conditional time on successes and a failure-aware capped time with failures assigned the full horizon. |
| Actuation work | Positive mechanical work supplied by tendon and arm actuators; also report signed and absorbed work. |
| Material and mass | Soft/rigid volume, modeled robot mass, added arm mass, tendon count, sensor count, and rigid-section count. Ideal tendon hardware contributes no modeled mass. |
| Contact loading | Peak and accumulated object contact load from the discrete point contacts, with force/impulse units stated. |
| Grasp stability | Maximum continuous hold, drops after lift, and object slip during the hold. |
| Forces and physical limits | Peak commanded tension as a diagnostic; arm torque/saturation, strain/stretch measures, and joint-limit violations. Tendon force ceilings and saturation are absent. |
| Generalization | Success versus initial/target location and separate tests for friction, payload, material, and sensor disturbances. |
| Computational cost | Total environment steps, simulated seconds, wall time, model builds, compilation, peak memory, and numerical failure rate. |

For tendon `i`, define the power-conjugate path length `ell_i` and applied tensile effort `T_i >= 0`. Under the convention that shortening does positive work on the robot, `P_i = -T_i * d(ell_i)/dt`. Verify the sign and equivalence to generalized actuator power `tau_tendon · qd` by virtual-work and finite-difference tests against the upstream transmission. For arm joint `j`, `P_j = tau_applied,j * qd_j`, including all drive contributions.

Integrate **per actuator** `max(P, 0)` and then sum, so one actuator's absorbed power does not cancel another's expenditure. Record absorbed work separately. Integrate at physics rate, using the supplied ideal tendon tension and the arm's actual applied drive torque. Account consistently for endpoint/anchor motion in tendon length and avoid double-counting internal power transfer between the arm and tentacle.

Report mechanical work in joules. At zero path speed an ideal tendon performs zero mechanical work. Electrical consumption, static-hold losses, motor heating, and regeneration models are outside the first version.

Hardware costs are omitted from the first version. Retain descriptive material volumes, modeled mass, arm presence, tendon count, and sensor count; these quantities do not add hardware penalties to the objective. Physical mass and inertia still affect dynamics. For a linearly tapered section, undeformed volume is `V = k*aspect*L*(r0^2 + r0*r1 + r1^2)/3`, with `k=pi` for circular/elliptical sections and `k=4` for rectangles; circular sections use `aspect=1`. Compile the same section into elasticity, inertia, collision geometry, tendon containment, and material metrics.

Provide two evaluation views:

1. **Primary comparison:** success rate, completion time, mechanical work, and numerical failure rate. Show standalone and mounted results and sensor-count ablations alongside aggregate results.
2. **Scalar objective for optimizers:** a versioned, normalized score such as `success - lambda_t * capped_time/H - lambda_E * positive_work/E_ref - lambda_V * violation_cost`. Fix reference scales and weights across embodiments, and use explicit failure scores so numerical failure cannot gain a favorable score by ending early. Training reward may use additional shaping; report the official scalar score separately.

Without hardware penalties, the objective does not reward smaller hardware inventories. An optional arm or extra ideal sensors may improve performance without an acquisition penalty, although arm mass, motion, collisions, and mechanical work still matter. Do not interpret the winning design as the cheapest or simplest robot. Compare morphology and sensing ablations under common task seeds, objective definitions, and optimization budgets.

## 10. Planned code organization

```text
src/envs/continuum_manipulation/
    __init__.py
    config.py                # immutable configs, presets, manifest/version
    embodiment.py            # spaces, canonical schema, validation, sampling
    morphology.py            # serial modules, materials, SoRoMoX construction
    rigid_arm.py             # one arm model, pinned USD asset, frames, drives
    actuation.py             # explicit threadlike transmission, ideal forces, arm commands
    sensing.py               # material locations, pose readout, sensor buffers
    observations.py          # permitted policy inputs and padding
    scene.py                 # table, mount, assets, initial/goal distributions
    backend.py               # Newton/Cosserat ownership, coupling, stepping
    runtime_batch.py         # native heterogeneous worlds, packed maps, partial resets
    tasks.py                 # lift/pick-place predicates and state machines
    metrics.py               # work, task metrics, evaluation score
    vector_env.py            # CoDesignVecEnv hooks and lifecycle
    registration.py          # lazy build_vec
    rendering.py             # optional viewer and recorded trajectories
    README.md
    assets/                  # manifests, licenses, processed fixtures
tests/continuum_manipulation/
examples/continuum_manipulation/
```

Keep source models, task state, and policy-facing data separate. `morphology.py` produces a model plus stable coordinate/action maps; `backend.py` owns simulator state; `sensing.py` receives internal state only to synthesize permitted measurements; `tasks.py` and `metrics.py` consume diagnostic state; `observations.py` cannot reach hidden soft state in sensor mode. Rendering consumes a snapshot and never drives simulation behavior.

**Native heterogeneous GVS batching is required from the first implementation within each arm-presence setting.** Construct one Newton multi-world model per environment batch and use the heterogeneous `SolverGVS` interface with per-world robot models and mappings, then couple the packed worlds through `SolverCoupledSAP`. Preserve upstream coordinate, velocity, actuator, collision-body, and world offsets; padded policy spaces are only the external interface. One batch must support different geometry/materials, soft/rigid layouts, fixed/revolute connections, tendon counts/routes, and sensor layouts. Every lane is standalone or every lane has the same Panda arm. A Python loop over separate GVS solvers or partitioning by backbone topology does not satisfy this requirement. Separate environment batches for the two arm settings are intentional. If the chosen coupled path lacks a required combination within either setting, fix or extend that integration before claiming support.

Use independent single-world simulations only as correctness references. Run these checks separately for standalone and mounted batches. Adapt the upstream heterogeneous tests to compare each mixed-batch lane against its reference and verify zero cross-world contact, force, observation, and random-stream leakage. Include different internal coordinate and actuator counts, not only different parameter values in otherwise identical robots. In mounted mode, assert that varying those counts leaves the MuJoCo participant's per-world arm structure identical. Record batch composition, rebuild/compilation time, throughput, and memory; no speedup is assumed before measurement.

Cache decoded models by canonical embodiment plus robot setup and physics/asset versions. A partial reset that changes GVS topology may rebuild the packed model, but must preserve the fixed arm setting and transfer unaffected lanes' state, contacts/warm starts where required for equivalent continuation, timers, random streams, and command/history buffers. In mounted mode, preserve arm state and the homogeneous MuJoCo participant structure. Rebuild maps and recapture CUDA graphs when dimensions or addresses change. Test continuation against a batch with no reset in the unaffected lanes. Rejection of one lane must not corrupt the remaining batch. Attempts to supply arm presence as a lane-level design field are rejected.

## 11. Implementation milestones and acceptance criteria

| Milestone | Deliverables | Acceptance gate |
|---|---|---|
| P0: dependency compatibility, separate PR | Implemented in PR #1: pinned Newton development revision, MuJoCo 4.0.1, Warp/JAX updates, existing-consumer fixes, and compatible MorphHand extra. | Existing-environment regression evidence is in PR #1. Validate Cosserat against this stack as the first M0 integration step; PR #1 remains the open prerequisite. |
| M0: physics feasibility | Compatible Cosserat/SoRoMoX imports; native heterogeneous batch containing fixed/revolute GVS layouts; validated USD arm attachment; bunny scene with discrete point contacts, Hunt–Crossley normal law, and separable friction; ideal tendon forces and explicit threadlike routes. | Mixed-batch joint and partial-reset fixture passes against independent references; reproduce attachment/contact behavior; demonstrate an unassisted 2.5 s lift hold. Record failures if the all-strain model cannot yet grasp reliably. |
| M1: embodiment compiler | Fixed-shape schema; morphology, taper, soft stiffness, explicit tendon routes/count; one optional arm, rigid insertion, and fixed/revolute connections; physical validation. | Every soft segment has exactly six active strains at degree 2 and the configured quadrature count; rigid segments have zero strain variations; tendon endpoints align and moving-joint crossings are rejected; dimensions/mass/transmission match independent fixtures. |
| M2: lifting environment | Fixed and varied pose lifting, configuration observations, API registration, baseline controller, scalar/vector metrics. | Seed reproducibility, batch isolation, partial reset/autoreset, final observation, design rejection, ideal tendon command semantics, documented arm limits, and correct 2.5 s hold detection. |
| M3: sensing co-design | Optimized sensor count/locations without hardware penalties; pose observations; recurrent baseline and optional sensor imperfections. | Sensors match independent kinematics at off-grid locations; no soft coordinates/velocities leak; zero-sensor design works; noise/history reset correctly. |
| M4: mixed morphology evaluation | Separate standalone and Panda setups, each using native heterogeneous batching for rigid-insert/joint and other backbone variations. | Common scene distributions, action semantics, energy accounting, and world isolation hold across both setups; each setup demonstrably uses heterogeneous packed GVS worlds while its rigid solver topology remains fixed. |
| M5: pick-and-place | Varied goals, release and settling checks, task-conditioned observations. | A robot cannot succeed by leaving the object at its start or holding it over the target; successful release and stable placement are demonstrated. |
| M6: benchmark release | Baselines, held-out evaluation, docs, dependency regression checks, CPU/CUDA checks, profiling, reproducibility artifacts. | Quadrature, contact sampling, and timestep refinement support reported outcomes under the selected contact law; equal optimization budgets and confidence intervals are published; no unsupported differentiability or performance claims. |

M0 should test the requested all-strain model early; success with the upstream selectively constrained tentacle is insufficient. It should also test a standalone upward-mounted rod under gravity, because this is mechanically more demanding than carrying a short tentacle at a wrist. A first working arm-assisted grasp is a useful fixture, not evidence that the standalone design space is already well calibrated.

Once the first implementation runs, perform the Gaussian-point sweep described in Section 5 before freezing the benchmark numerics. Thirteen points is the initial setting, not a permanent acceptance requirement.

Tests should include explicit threadlike tendon virtual work and sign, per-actuator positive work, rigid-segment load transfer, all-strain deformation under representative loads, mount orientation, USD arm joint/frame maps, attachment reactions, sensor boundary/off-grid poses, quaternion continuity, and collision-force/energy sensitivity to timestep and collision resolution. Check quadrature convergence separately. Task tests should cover a throw, brief threshold crossing, interrupted hold, supported lift, drop, target placement without release, valid release, and numerical failure. API tests should exercise heterogeneous designs, one invalid lane, partial reset with changed topology, zero sensors, inactive action channels, rejection of nonfinite/negative active tendon commands, absence of hidden tension clipping, and reset history isolation. Include passive joint dynamics, tendon-crossing rejection, joint-boundary sensor side selection, and observation-isolation tests from the first version.

## 12. Co-design experiments and reproducibility

Use the environment with external optimizers. Begin with a fixed-embodiment policy baseline, random valid design search with equal controller-training budgets, and an alternating search over embodiment and policy. Run standalone and mounted searches in separately constructed batches under common evaluation rules. Within either setting, a mixed search enumerates rigid insertion, fixed/revolute connections and axes, and tendon/sensor counts, then optimizes continuous geometry, stiffness, routes, and sensor positions within each choice. CMA-ES or another continuous search can be used inside a fixed discrete structure; do not treat its categorical handling as automatic.

For policy learning, use a feedforward baseline with configuration access and a recurrent baseline with pose sensors. Include a recurrent configuration baseline to distinguish memory advantages from sensor limitations. A design-conditioned shared policy is a separately declared amortized-training protocol. Compare final candidates after a standardized controller fine-tuning budget to reduce bias from reusing controllers trained on other embodiments.

Run these ablations under common task seeds and budgets: fixed morphology versus co-design; full configuration versus fixed uniformly spaced sensors versus optimized sensor locations/count; fully soft versus rigid inserts versus optional arm versus both; fixed versus varied object pose; and lift versus pick-and-place. Optimize backbone, joint, actuation, and sensing choices within each fixed arm setting, then compare the resulting designs under the common scoring rules. Report empirical gains without claiming they establish the theoretical optimum or design gap.

Count all simulations used for design evaluation, controller learning, warm starts, failed designs, and numerical failures. Use repeated optimization seeds and held-out task draws. Reuse common scene seeds across candidate evaluations to reduce variance without letting held-out results guide selection. Store embodiment, controller checkpoint, complete config, dependency/asset hashes, seed manifests, raw metrics, and selected trajectory replays. No gradient-based rollout optimization is promised: contact and several inspected Warp kernels do not expose backward passes; validate derivatives separately if a future differentiable track is desired.

## 13. Proposed defaults still to calibrate

The conceptual choices are specified. The remaining choices are implementation parameters with explicit proposed starting points:

| Choice | Proposed starting point | How to settle it |
|---|---|---|
| Soft modules / capacities | Three soft modules; four optional rigid insertion sites; 12 tendon and 8 sensor slots; 7 arm channels for the proposed Panda; one possible revolute coordinate per declared inter-segment connection. | Confirm grasp capability, contact complexity, and model-build cost before freezing capacities. |
| Geometry search bounds | Strictly positive active segment lengths; proposed soft upper length 0.30 m, rigid upper length 0.10 m, total backbone at most 0.90 m; proposed shared radii 0.004–0.025 m. | Check gravity, payload, rod-model validity, and numerical conditioning. Set no arbitrary positive per-segment lower bound. |
| Tendon path length | Positive undeformed explicit path length; optional `min_tendon_reference_length`. | Add a practical minimum only with evidence; measure across the complete tendon span. |
| Materials | Soft Young's modulus initially 0.1–5 MPa; fixed soft Poisson ratio 0.45; fixed reference densities for both segment kinds and calibrated soft damping. | Establish useful deformation and numerical behavior; document the references and fixed-density stiffness approximation. |
| Tendon actuation | Ideal finite nonnegative force commands without an upper force bound, motor dynamics, or hardware mass/cost. | Validate explicit threadlike transmission and document the tested force range and numerical failures. |
| Segment connections | Fixed or passive revolute at declared boundaries; tendons cannot cross revolute connections. | Validate passive dynamics, boundary anchors, coordinate maps, collision filtering, and observations; calibrate fixed passive damping/stiffness. |
| Rigid arm | Arm presence fixed for the entire batch; mounted mode uses one proposed Franka Panda model with a published USD asset and Newton physics variant. | Pin the complete USD dependency set and validate import, dynamics, drives, joint order, tool attachment, and collisions. |
| Batching | Native heterogeneous GVS batches with different connection/segment structures; standalone and Panda setups use separate batches. | Verify packed offsets, mixed-batch/reference agreement, world isolation, and GVS topology-changing partial resets in each setup; preserve the mounted arm's homogeneous MuJoCo view. |
| Object | Stanford bunny with fixed mass/scale; a cylinder is a debugging fixture. | Start from upstream's bunny reproduction settings, then choose a documented payload that both morphology families can meaningfully attempt. |
| Success | 0.10 m COM lift from settled initial height, 2.5 s continuous supported hold. | Check against object scale and contact tolerances. |
| Sensing | Variable count 0–8, full centerline pose, ideal measurement, 50 Hz; no sensor cost. | Report count/location ablations; add noise/delay as distinct configured evaluations. |
| Objective | Common success/time/work metrics; no hardware cost or hardware penalty. | Choose reference scales and scalar weights after initial rollouts; report standalone/mounted and sensor-count results separately alongside the joint comparison. |
| Initialization and targets | Fixed mount/home protocol; shared table regions with pinned seed splits. | Choose nonoverlapping, mechanically plausible starts and varied targets without candidate-specific reach filtering. |
| Contact | Discrete point contact, Hunt–Crossley normal law, separable friction. | Calibrate stiffness, dissipation in s/m, friction, and stiction settings; validate grasp/hold and contact sampling. |
| Numerics | Legendre degree 2, initially 13 Gaussian points; tentative 1 ms physics / 50 Hz control. | Tune Gaussian count after the first implementation; run timestep and stiffness-range checks, then version the benchmark constants. |

The numerical values and proposed Panda choice remain implementation decisions to finalize. Explicit threadlike routing without revolute-joint crossings, passive revolute options, ideal tendon force supply, the selected point-contact model, omitted hardware costs, and native heterogeneous GVS batching within fixed arm-presence settings define the first-version scope. Finalizing numerical settings after the first implementation preserves these interfaces and the agreed task scope.
