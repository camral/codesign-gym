# Rendering

Choose a render mode when you create the environment, as in Gymnasium: `make(env_id, render_mode=...)`.
Without a render mode, `render()` returns `None`, except in Wireless Network, which returns `rgb_array` frames.

## Which environment supports what

| Environments | `rgb_array` | `human` | `filament_3d` | Other | `render(env_idx=i)` |
|---|---|---|---|---|---|
| MuJoCo: Ball Catcher, Solar Panel Cleaner, Truck Unloading Line, NeroGrasp, Shape-shifting Hand (Rotate, Pick Up), all seven Gym ports | Yes | MuJoCo's interactive viewer, showing one copy | — | — | Yes |
| Soft Walker | Yes (3D view; 2D side view without OpenGL) | Newton's live viewer, showing one copy | — | — | Yes |
| Warehouse | Yes | Jumanji's viewer, showing one copy | Yes | — | Yes |
| Racing | Yes | A matplotlib window showing one copy | Yes | `web` | Yes |
| LQ Structure | Yes | A window for each copy | Yes | — | Yes |
| Wireless Network | Yes | One window, showing copy 0 | Yes | — | Yes |
| Microgrid | Yes | A window for each copy | Yes | — | No |
| Pokémon | No | No | — | `html` | Yes |

Notes:

- **Which copy `human` shows.** MuJoCo environments show copy `viz_env_id` (default 0; set it with `make_vec(..., viz_env_id=i)`) or the copy passed as `render(env_idx=i)`. Soft Walker, Warehouse, Racing and Wireless Network show copy 0 or `render(env_idx=i)`.
- **When `human` redraws.** MuJoCo, Soft Walker, Warehouse and Racing refresh the window on every `reset` and `step`. LQ Structure, Microgrid and Wireless Network redraw when you call `render()`.
- **Before the first frame.** `render()` returns `None` before the first `reset`; Microgrid returns `None` until the first `step`.
- **Headless machines.** `human` needs a display. For `rgb_array`, MuJoCo needs `MUJOCO_GL=egl`, and Soft Walker's 3D view needs EGL (it warns once and falls back to the 2D side view without it).

## Images

With `render_mode="rgb_array"`, `render()` returns an RGB image as a NumPy array:

```python
from codesign_gym import make

env, base = make("LQStructure-LQR", render_mode="rgb_array")
env.reset(seed=0, embodiment=base)
frame = env.render()
print(frame.shape, frame.dtype)        # (height, width, 3) uint8
env.close()
```

A vector environment returns a tuple with one image per copy. Environments with `env_idx` support (see the table) also take `render(env_idx=i)` to draw one copy only, which is much cheaper with many copies.

To save a video, collect frames and write them with any video library, for example `imageio`:

```python
import imageio.v2 as imageio                # pip install imageio  # notest
from codesign_gym import make

env, base = make("LQStructure-LQR", render_mode="rgb_array")
env.reset(seed=0, embodiment=base)
frames = [env.render()]
for _ in range(100):
    env.step(env.action_space.sample())
    frames.append(env.render())
imageio.mimsave("lq.gif", frames, duration=0.05)
env.close()
```

## One copy of a vector environment

```python
from codesign_gym import make_vec

envs, base = make_vec("Hopper-v4", 2, device="cpu", render_mode="rgb_array")
envs.reset(seed=0)
frames = envs.render()                 # one frame per copy
frame = envs.render(env_idx=1)         # copy 1 only
print(len(frames), frame.shape)        # 2 (480, 480, 3)
envs.close()
```

## 3D frames (`filament_3d`)

LQ Structure, Microgrid, Wireless Network, Warehouse and Racing have no MuJoCo scene of their own. With `render_mode="filament_3d"`
they are rebuilt in 3D from simple shapes in a lit studio and rendered with MuJoCo's Filament PBR renderer: `render()` returns
`1280×720` RGB frames, with the same return convention as `rgb_array` (a tuple with `make_vec`; `render(env_idx=i)` where the table
says so). The design is drawn from the env's own state, so a new design shows in the next frame:

| Environment | What the 3D view shows |
|---|---|
| LQ Structure | Blocks sized by mass, coil springs whose wire and turns follow stiffness, dampers whose bore follows damping, red actuated masses, teal sensor masts, amber force arrows. |
| Microgrid | PV panels, battery containers (live charge bars) and gensets (orange while running) counted from the design; building windows glow with demand; power flows along the conduits. |
| Wireless Network | Towers at the design positions, each with its single-station coverage dome; users coloured by utility, links by rate. |
| Warehouse | A rack on every shelf cell (orange when requested); robots blue, violet while carrying, with the carried rack lifted. |
| Racing | The track walls from the occupancy map and a chase camera on the car, whose design is visible: body colour = tyre grip, tyre width = cornering stiffness (front/rear), engine block = drive power, ballast fore/aft = weight distribution. |

Scales, proportions and colours are display-only; each environment's README lists them.

It needs the `render3d` extra. Without it, or without an offscreen Vulkan/OpenGL context, it warns once and returns the 2D frames.

```python
from codesign_gym import make  # notest

env, base = make("LQStructure-LQG", render_mode="filament_3d")
env.reset(seed=0, embodiment=base)
frame = env.render()                  # (720, 1280, 3) uint8
env.close()
```

**Requirements.** Filament ships with MuJoCo (`mujoco-core`, already installed). It needs an offscreen Vulkan or OpenGL context: on
a headless Linux box, the Vulkan loader and a GPU driver. Without one, `render()` warns once (`RuntimeWarning`) and returns the
environment's 2D `rgb_array` frames instead. Filament picks its GPU through Vulkan and ignores `CUDA_VISIBLE_DEVICES`; on a
multi-GPU machine pin it yourself (for example `DRI_PRIME=pci-0000_03_00_0 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1` with the GPU's
PCI bus id) and check with `vulkaninfo --summary` that only that GPU is listed.

**Cost.** Setting the mode costs nothing until you call `render()`. Measured on one RTX PRO 6000 at 1280×720, one copy:

| Environment | Env step | `render()` | First `render()` | First `render()` after a new design |
|---|---|---|---|---|
| LQ Structure | 0.5 ms | 63 ms | ~3 s | 0.15 s |
| Microgrid | 0.1 ms | 74 ms | — | — |
| Wireless Network | 1.7 ms | 39 ms | 2.0 s | 0.39 s |
| Warehouse | 1.9 ms | 74 ms | 1.8 s | 0.35 s |
| Racing | 2.8 ms | 63 ms | 3.1 s | 0.13 s |

The first 3D render in a process also checks for a Filament context once (~6 s). Each rendered copy keeps its own scene and
context, `render()` without `env_idx` draws every copy, and a new design rebuilds that copy's scene. So render a separate one-copy
evaluation env every few updates rather than inside the training loop: a 200-step episode takes about 12 s to record.

## Pokémon replays (`html`)

Pokémon battles are turn-based, so there are no image frames. With `render_mode="html"`, `render()` returns the replay of the last finished battle as an HTML string (one string or `None` per copy with `make_vec`). It stays available until a newer battle finishes or you call `reset()`. Save it to a `.html` file and open it in a browser. See the [Pokémon examples](../envs/pokenv/examples.md).

## Racing dashboard (`web`)

With `render_mode="web"`, Racing records the whole run instead of drawing frames, and `render()` returns `None`. Call `save_dashboard()` to write an interactive dashboard of the recorded run. See the [Racing examples](../envs/f1tenth/examples.md).
