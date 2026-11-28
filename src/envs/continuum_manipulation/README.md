# Continuum manipulation: initial backend

`ContinuumBatch` is the first simulator integration for the [implementation
plan](../../../docs/continuum-manipulator-plan.md). It runs three independently
actuated, fixed-base robots in one native heterogeneous `SolverGVS` batch:

| Design | Segments | Generalized coordinates | Tendons |
| --- | --- | --- | --- |
| Soft | One soft segment | 18 | 2 |
| Serial soft | Two soft segments | 36 | 3 |
| Hybrid | Soft, rigid insert, soft with a passive revolute connection | 37 | 4 |

Every soft segment activates all six strains with a degree-two Legendre basis
and initially 13 Gaussian points. Rigid segments have no strain coordinates.
The material +X backbone is mounted along world +Z; gravity points downward.
Tendons use explicit constant-offset threadlike paths and finite nonnegative
force commands in newtons, with no force ceiling or motor model. A path may
cross fixed connections, but validation rejects crossing a revolute connection.
The joint has passive stiffness/damping and no direct motor command.

## Install and run

Use Python 3.11–3.13. The `continuum` extra currently uses an SSH Git pin for
Newton Cosserat; the installing account needs access to that repository.
The existing Newton pin is `b3528c6` (1.9.0.dev0), with Warp 1.19+, JAX 0.10+,
and SoRoMoX 0.6.0. [Cosserat PR #94](https://github.com/phi-lab-research/newton-cosserat/pull/94) updates the mimic-joint API
and MuJoCo Warp 4 derivative calls, and migrates contact-force readback to
Newton's standard buffers. It also adapts Kamino's Jacobian layout and joint-limit
interface. Its full immutable revision is declared
in `pyproject.toml`.

From the Co-Design Gym repository root:

```bash
uv pip install -e '.[continuum,dev]'
JAX_PLATFORMS=cpu python examples/continuum_manipulation/heterogeneous_batch.py
JAX_PLATFORMS=cpu pytest tests/continuum_manipulation -q
```

For a CUDA 13 installation:

```bash
uv pip install -e '.[continuum-cuda13,dev]'
XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/continuum_manipulation/heterogeneous_batch.py --device cuda:0
CONTINUUM_TEST_DEVICE=cuda:0 XLA_PYTHON_CLIENT_PREALLOCATE=false pytest tests/continuum_manipulation -q
```

Do not set `JAX_PLATFORMS=cpu` for a CUDA run: SoRoMoX's coefficient arrays and
Newton's state must reside on the same device. The backend explicitly selects
matching JAX/Warp devices and enables JAX float64 coefficients. Disabling JAX
preallocation allows it to share GPU memory with Warp and other processes.
The example prints packed dimensions, initial/final tip positions, and versions
after 100 steps at 1 ms. These settings are feasibility defaults.

## Interface and verification

```python
from envs.continuum_manipulation.backend import ContinuumBatch
from envs.continuum_manipulation.morphology import demo_designs

batch = ContinuumBatch(demo_designs(), device="cpu")
batch.set_tensions([[0.4, 0.1], [0.3, 0.1, 0.2], [0.2, 0.1, 0.3, 0.1]])
batch.step(100)
state = batch.snapshot()
batch.reset([False, True, False])
```

The simulator stores 91 packed coordinates and nine controls. Each physics
step calls one solver for the complete batch; separate solvers are used only
as test references. Snapshots explicitly copy per-lane coordinates, velocities,
and exact tip poses to the host. `reset(mask)` restores selected states and
clears their commands while preserving the remaining lanes. Topology changes
at reset are not implemented yet.

The adapter regression checks CPU/CUDA batch agreement against independent
worlds, upright mounting, tendon-driven deformation, passive hinge motion,
invalid-command rejection without mutation, and unaffected-lane continuation
after a partial reset. The dependency compatibility checks also exercise
Cosserat's heterogeneous CUDA graph replay and selected Hunt–Crossley/separable
contact and MuJoCo coupling tests.

This fixture simulates free-space motion. Contact shapes are disabled; it does
not yet include a table, manipulated object, rigid arm, sensor observations,
rewards, or a registered `CoDesignVecEnv`. Physical masses and inertias are
modeled, and hardware costs are omitted. Completing the plan's M0 grasp/contact
acceptance criteria and environment API remains subsequent work.
