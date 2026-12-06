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
