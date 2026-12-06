# LQ Structure

Ids: `LQStructure-LQR`, `LQStructure-LQG`, `LQStructure-QP`. Backed by a native batched PyTorch engine (CPU and GPU) with exact matrix-exponential ZOH discretization; uses python-control and cvxpy for reference optimal controllers.

A chain of masses, springs and dampers that the policy keeps steady against disturbances.

- **Design:** masses, stiffnesses, damping, and where the actuators and sensors go.
- **Control:** the actuator forces.
- **Reward:** a negative quadratic cost, so the best possible return is 0.
- **Design changes in `step`:** supported.

The optimal controller for any fixed design can be computed exactly, which makes this small, fast env a good sanity check for co-design algorithms. Pass `device="cuda"` (or `"mps"`) to `make_vec(..., device=...)` to run on an accelerator.

| Id | Problem | Return [max / min] |
|---|---|---|
| `LQStructure-LQR` | Continuous design with unconstrained LQR control. | 0 / −∞ |
| `LQStructure-LQG` | Actuator and sensor placement, with LQG control under process and measurement noise. | 0 / −∞ |
| `LQStructure-QP` | Actuator saturation under a mass and actuator budget, with control solved as a QP. | 0 / −∞ |

## 3D rendering (`render_mode="filament_3d"`)

`filament_3d` returns `1280×720` Filament PBR frames of the chain (`render3d.py`; shared studio in `core/render3d`). It needs MuJoCo's
Filament renderer (`mujoco.mjrf`, part of `mujoco-core`, already a dependency) and an offscreen Vulkan or OpenGL context; without one,
`render()` warns once (RuntimeWarning) and returns the 2D `rgb_array` frames instead. A new design appears in the next frame.

From the env: positions `q` (state), every design field, and the applied forces. Display-only choices:

- block `i` at `0.70·(i+1) + 0.22·q_i` m (`q` clipped to ±1.6), side `0.30·m_i^(1/3)` m;
- spring wire radius 2.8–9.0 mm and 9–5 coil turns from stiffness, damper bore 13–35 mm from damping, both over the config's design bounds;
- actuated masses red with a motor can, others navy; sensed masses carry a teal dome and mast;
- force arrows `0.4 m` per unit force, capped at `0.34 m`, drawn in 5 cm steps;
- the wall, plinth, rails, colours and the fixed camera.
