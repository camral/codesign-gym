# Racing

Ids: `Racing-Spielberg`, `Racing-Levine`. Uses: [f1tenth_gym_jax](https://github.com/f1tenth/f1tenth_gym_jax) (JAX), vendored with its `jax_pf` ray marcher in `_vendor/` (see `_vendor/UPSTREAM.md`).

A scaled race car runs a time trial.

- **Design:** tyre grip, cornering stiffness, drive power and weight distribution.
- **Control:** steering and throttle/brake.
- **Reward:** progress along the centre line, in metres.
- **Design changes in `step`:** supported, with no state correction needed.

Mass isn't designed directly: grippier, stiffer tyres and more power each add mass, and tyre load sensitivity then eats into the gain. You can't max out everything, but every design in range is valid.

| Id | Track | Lap length |
|---|---|---|
| `Racing-Spielberg` | Spielberg | 343.3 m |
| `Racing-Levine` | Levine | 63.2 m |

The return is the distance driven along the centre line, negative when driving backwards, and a completed lap ends the episode. Within the training step limit (top speed 20 m/s, reverse at most 5 m/s), the return is at most about 300 m on Spielberg, where a lap cannot be completed in time, and one lap (63.2 m) on Levine, and at least about −75 m and −50 m. Evaluation episodes are longer (10,000 steps).

## Install

```bash
codesign-gym-install-jax-gpu        # optional, for an NVIDIA GPU
```

`render_mode="web"` records a run, and `save_dashboard()` saves it.

## 3D rendering (`render_mode="filament_3d"`)

`filament_3d` returns `1280×720` Filament PBR frames (`render3d.py`; shared studio in `core/render3d`): the track's walls in 3D over the
env's navy floor and the car, from a chase camera behind and above it. It needs MuJoCo's Filament renderer (`mujoco.mjrf`, part of
`mujoco-core`, already a dependency) and an offscreen Vulkan or OpenGL context; without one, `render()` warns once (RuntimeWarning) and
returns the 2D `rgb_array` frames instead. A new design (also a mid-episode one) appears in the next frame.

The car shows its design (each field over the config's design bounds):

- body colour = tyre grip `mu0`, orange (low) → yellow → green → cyan (high);
- tyre width = cornering stiffness, front tyres `C_Sf`, rear tyres `C_Sr` (3.2–8.4 cm);
- engine block behind the cabin = drive force `F_drive` (grows with it);
- gold ballast weights on both side pods = CG split `lr_frac`, from 6 cm behind (low) to 6 cm ahead of (high) the car's middle;
- the front wheels turn with the steering angle.

Display-only: the car model and proportions, the scales above (the ballast travel is exaggerated: the real CG moves about 5 cm),
walls drawn along the contours of the occupancy map dilated by one cell and smoothed (simplified to 3 cm, 25 cm tall, the track-side faces on the contour), colours and the chase camera. No trail or text panel.
