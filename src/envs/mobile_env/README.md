# Wireless Network

Ids: `Network-Urban`, `Network-Suburban`, `Network-Motorway`. Backed by a native batched PyTorch engine (CPU and GPU) matching [mobile-env](https://github.com/stefanbschneider/mobile-env)'s Okumura-Hata channel, fair-share scheduling, and bounded-log QoE utility.

A cellular network serving users who move around a map with preset-specific spatial priors and co-channel SINR interference.

- **Design:** how many base stations to deploy, plus each station's position `(x, y)` and transmit power, given as `num_bs` (`Discrete(max_bs - min_bs + 1, start=min_bs)`) and a padded `(max_bs, 3)` array.
- **Control:** which station each user connects to or disconnects from (picking a connected station drops it).
- **Reward:** the users' mean quality of experience, from −1 to +1 per step, with no cost for stations.
- **Design changes in `step`:** not supported; `step` ignores them with a warning. A new design rebuilds the network at reset.
- **Channel & handover physics:** Okumura-Hata path loss with co-channel SINR interference (idle pilot + active-cell interference), urban NLOS building shadowing (`Network-Urban`), and a single-step handover throughput drop on newly established links.

Two budgets limit the design: the station count (`min_bs` to `max_bs`), and the total transmit power, capped at 80% of `max_bs` stations running at `tx_max`.

Observation and action spaces are padded to `max_bs`. `info["action_mask"]` marks the deployed stations, and an action that picks a padded station does nothing.

| Id | Setup | Spatial Prior | Stations | Return [max / min] |
|---|---|---|---|---|
| `Network-Urban` | Pedestrians, capacity-limited, small low-power cells. | Hotspots + building shadowing | 3–8 | +100 / −100 |
| `Network-Suburban` | Slow vehicles, micro and macro cells. | Arterial roads + clusters | 3–7 | +100 / −100 |
| `Network-Motorway` | Sparse, fast-moving users and high-power macro cells. | Multi-lane highway corridor | 1–4 | +100 / −100 |

Pass `device="cuda"` (or `"mps"`) to `make_vec(..., device=...)` to run the batched simulation on an accelerator. Episodes last 100 steps.

## 3D rendering (`render_mode="filament_3d"`)

`filament_3d` returns `1280×720` Filament PBR frames of the map in 3D (`render3d.py`; shared studio in `core/render3d`). It needs
MuJoCo's Filament renderer (`mujoco.mjrf`, part of `mujoco-core`, already a dependency) and an offscreen Vulkan or OpenGL context;
without one, `render()` warns once (RuntimeWarning) and returns the 2D `rgb_array` frames instead. A new design appears in the next frame.

From the env: station positions, tx powers and active flags, user positions, connections, link rates, user utility, the scenario
geometry and the config. Mapping and display-only choices:

- a tower at each active station, mast `bs_height` tall (parts scaled by `bs_height / 25 m`);
- a ground disc of the single-station coverage radius at the station's tx power (the engine's path loss down to SNR = `snr_tr`; no
  interference or building shadowing), capped at 1.5× the longer map side; a translucent dome of the same radius capped at half the
  map side (Motorway radii reach 550 m on a 400 m map), drawn fainter when wider than a quarter of the map;
- users as figures (~8 m tall per 150 m of map) coloured by utility on the 2D view's red-yellow-green scale;
- each connection as an arc of 20 dots from the user to its station's antennas, coloured by rate on the 2D view's scale;
- building heights (tall blocks 9.5–22 m, low-rise 5–9 m), the city tile, street and water styling, colours and the fixed camera;
  the scene is built in metres and rendered at `1.5 / max(width, height)` scale.
