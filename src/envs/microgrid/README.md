# Microgrid

Ids: `Microgrid-Random`, `Microgrid-Forecast`, `Microgrid-Campus`, `Microgrid-OffGridSingle`, `Microgrid-OffGridCampus`. Uses: python-microgrid (pymgrid).

An energy system of solar panels, a battery and a generator, run against random demand and sunlight.

- **Design:** solar capacity, battery size and generator rating.
- **Control:** battery, generator and grid commands; solar covers the remaining load automatically and the excess is curtailed.
- **Reward:** operating returns, with a large penalty for unmet load.
- **Design changes in `step`:** supported during training.

Industry usually sizes the system first and assumes a fixed dispatch rule. Here the two can't be judged apart: a battery is worthless to a policy that doesn't plan ahead and valuable to one that does.

| Id | Setup | Return [max / min] |
|---|---|---|
| `Microgrid-Random` | One grid-connected building, random demand and sunlight (24 h). | +720 / ≈−270,000 |
| `Microgrid-Forecast` | Random, plus noisy forecasts in the observation. | +720 / ≈−270,000 |
| `Microgrid-Campus` | Several buildings combined into one larger grid-connected microgrid. | +2,880 / ≈−1,080,000 |
| `Microgrid-OffGridSingle` | One building with no grid, only solar, battery and generator (72 h). | 0 / ≈−378,000 |
| `Microgrid-OffGridCampus` | Several buildings with no grid (72 h). | 0 / ≈−1,512,000 |

The minimums are worst-case bounds; realistic returns are far higher.

## 3D rendering (`render_mode="filament_3d"`)

`filament_3d` returns `1280×720` Filament PBR frames of an island campus (`render3d.py`; shared studio in `core/render3d`). It needs
MuJoCo's Filament renderer (`mujoco.mjrf`, part of `mujoco-core`, already a dependency) and an offscreen Vulkan or OpenGL context;
without one, `render()` warns once (RuntimeWarning) and returns the 2D schematic instead. A new design appears in the next frame.

From the env: the design, the hour's dispatch (PV, battery, genset, grid, SoC), the hour's solar capacity factor, and each building's
hourly demand. Display-only choices:

- each design bound is split into units: 36 panels for the PV bound (`round`), 8 battery containers and 4 gensets (`ceil`); unused pad space is trees;
- panel cells brighten with the capacity factor; each container's 8-segment LED bar shows the SoC; gensets are orange while producing, grey when idle;
- window glow = the building's demand this hour over its episode peak; buildings, heights and roofs follow the sampled building types;
- conduits tint with flow (reference 0.75× the demand peak for PV/battery/genset, 0.25× for the grid, 1/3 for each building); beads
  sit on conduits carrying ≥ 5 kW and advance 0.5 s of display time per hour at 0.35–1.75 m/s with the signed flow
  (battery out = discharge, grid in = import);
- off-grid setups have no pylon or grid conduit; the island, trees, colours and the fixed camera are decoration.
