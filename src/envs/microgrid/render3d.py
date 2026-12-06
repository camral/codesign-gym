"""``filament_3d`` view of the microgrid: an island campus rebuilt from primitives in a Filament studio (colours from the 2D schematic:
solar amber, battery green, genset orange, grid blue).

Read from the env (per frame): the design (PV kW, battery kWh, genset kW), the hour-by-hour dispatch history it records while a
render mode is set (PV, battery, genset, grid, SoC), the hour's solar capacity factor and each building's hourly demand. Mapping:

- PV array: ``round(N_PANELS * pv / pv_high)`` panels; cell brightness = this hour's capacity factor;
- battery yard: ``ceil(N_CONTAINERS * kWh / kWh_high)`` containers, each with an 8-segment LED bar showing the real SoC;
- genset plant: ``ceil(N_GENSETS * kW / kW_high)`` units, orange while the genset produces, grey when idle;
- buildings (the episode's sampled ones): window glow = the building's demand this hour over its episode peak;
- conduits from each source / to each building: tint grows with this hour's flow; beads sit along every conduit carrying more than
  ``FLOW_MIN`` kW, advanced each hour by the signed flow (direction = flow direction: battery out = discharge, grid in = import);
- unused pad space reverts to trees, as in the schematic; off-grid setups have no pylon or grid conduit.

Display-only (documented in the README): the island, layout, building heights and roofs, trees, the unit sizes (the design bound
split into N_* units), the bead spacing and speed, colours and the fixed camera. A new design simply appears in the next frame.
"""

from __future__ import annotations

import math

import numpy as np

from core.render3d import Prim, PrimScene, hexrgb, rot_axis, rot_z_to

N_PANELS, N_CONTAINERS, N_GENSETS = 36, 8, 4
FLOW_MIN, PULSE_SP, HOUR_SECS, BEAD_R = 5.0, 0.22, 0.5, 0.045           # beads only on conduits above FLOW_MIN kW; bead spacing (m); display s per hour
FAR = (0.0, 0.0, -50.0)
Z0 = 0.31                                                   # island top
C = {k: hexrgb(v) for k, v in dict(solar="F59E0B", solar_hi="FDE68A", battery="10B981", genset="F97316", genset_dk="C2410C", grid="38BDF8", unmet="EF4444",
                                   grass="64C782", soil="8B694E", cell_off="172554", cell_on="1D4ED8", white="F8FAFC", wall="EBF0F5", ink="0B1221", idle="7E8FA6",
                                   tree="3F9D5A", tree2="2F855A", trunk="6B4E37", school="3B82F6", bat_hi="14B8A6", demand="FACC15").items()}
CONC, ALU, GLASS_OFF, PIPE = (0.86, 0.86, 0.84, 1), (0.80, 0.81, 0.83, 1), (0.20, 0.24, 0.30, 1), (0.66, 0.68, 0.71, 1)
HEIGHT = {"office": 1.75, "hospital": 1.35, "hotel": 1.45, "school": 1.1, "restaurant": 0.8}
PV_SLOTS = [(-3.3, 2.4, 1.1), (-2.6, 2.5, 0.95), (-1.8, 2.45, 1.05), (-3.35, 1.6, 1.0), (-3.3, 0.8, 1.1), (-2.4, 1.5, 0.9), (-1.6, 1.2, 1.0), (-2.5, 0.6, 1.05), (-1.1, 2.3, 0.9)]
BAT_SLOTS = [(-3.3, -2.45, 1.05), (-2.5, -2.5, 0.95), (-1.6, -2.45, 1.1), (-3.35, -1.6, 0.9), (-2.4, -1.7, 1.0), (-3.3, -0.8, 1.0)]
GEN_SLOTS = [(1.2, -0.95, 1.1), (2.2, -1.0, 0.95), (3.1, -0.9, 1.05), (1.0, -1.9, 0.95), (1.9, -2.0, 1.15), (2.9, -1.9, 1.0), (1.4, -2.55, 0.9), (2.5, -2.55, 1.0)]
EDGE_TREES = [(3.65, 0.05, 0.85), (3.6, 2.6, 0.9), (0.05, 2.6, 0.85), (3.6, -2.6, 0.8), (-0.05, -2.62, 0.75), (-3.65, 2.65, 0.8)]
SPOTS = [(1.15, 2.15), (2.85, 2.15), (1.15, 0.75), (2.85, 0.75)]       # tallest at the back so none hides another
SPOT_ONE = (2.0, 1.45)
PATHS = {"pv": [(-3.1, 0.3), (-0.42, 0.3), (-0.42, 0.14), (-0.22, 0.14)], "bat": [(-0.5, -0.85), (-0.35, -0.85), (-0.35, -0.14), (-0.22, -0.14)],
         "gen": [(0.9, -0.55), (0.9, -0.14), (0.22, -0.14)], "grid": [(-3.35, 0.0), (-0.22, 0.0)],
         "b0": [(0.22, 0.14), (0.42, 0.14), (0.42, 2.15), (0.62, 2.15)], "b1": [(0.22, 0.14), (2.0, 0.14), (2.0, 2.15), (2.32, 2.15)],
         "b2": [(0.22, 0.14), (1.15, 0.14), (1.15, 0.33)], "b3": [(0.22, 0.14), (2.85, 0.14), (2.85, 0.33)], "b_one": [(0.22, 0.14), (2.0, 0.14), (2.0, 1.03)]}
REF_KW = {"pv": 0.75, "bat": 0.75, "gen": 0.75, "grid": 0.25}       # tint / speed reference, x demand peak; buildings use 1/3 of the peak


def mix(c0, c1, t):
    return (1 - t) * np.asarray(c0, float) + t * np.asarray(c1, float)


def n_panels(pv, hi):
    return int(round(N_PANELS * pv / hi)) if hi > 0 else 0


def n_containers(kwh, hi):
    return int(math.ceil(N_CONTAINERS * kwh / hi - 1e-9)) if hi > 0 else 0


def n_gensets(kw, hi):
    return int(math.ceil(N_GENSETS * kw / hi - 1e-9)) if hi > 0 else 0


def _path_len(path):
    return float(np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1).sum())


def n_beads(key):
    return max(1, int(_path_len(PATHS[key]) / PULSE_SP))


def building_paths(nb):
    return ["b_one"] if nb == 1 else [f"b{j}" for j in range(nb)]


def bead_speed(kw, ref):
    """Signed display speed (m/s) for a flow of kw (0 below FLOW_MIN)."""
    return float(np.sign(kw) * (0.35 + 1.4 * min(1.0, abs(kw) / ref))) if abs(kw) >= FLOW_MIN else 0.0


class _B:
    def __init__(self):
        self.P = []

    def add(self, t, size, pos, R=None, rgba=(0.8, 0.8, 0.8, 1), mat="paint"):
        self.P.append(Prim(t, size, pos, R=R, rgba=rgba, mat=mat))

    def pad(self, x0, x1, y0, y1, acc):
        cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        self.add("box", [hx, hy, 0.012], [cx, cy, Z0 + 0.012], rgba=CONC, mat="satin")
        for (px, py, sx, sy) in ((cx, y0, hx, 0.025), (cx, y1, hx, 0.025), (x0, cy, 0.025, hy), (x1, cy, 0.025, hy)):
            self.add("box", [sx, sy, 0.02], [px, py, Z0 + 0.02], rgba=acc, mat="paint")

    def tree(self, x, y, s=1.0):
        self.add("cyl", [0.035 * s, 0.09 * s], [x, y, Z0 + 0.09 * s], rgba=C["trunk"], mat="matte")
        self.add("ell", [0.19 * s, 0.19 * s, 0.24 * s], [x, y, Z0 + 0.36 * s], rgba=C["tree"] if (int(x * 7 + y * 3) % 2) else C["tree2"], mat="matte")


def _zone_trees(B, rect, slots):
    for (x, y, s) in slots:
        if rect is None or not (rect[0] - 0.25 < x < rect[1] + 0.25 and rect[2] - 0.25 < y < rect[3] + 0.25):
            B.tree(x, y, s)


def build(design, bounds, st, off_grid=False) -> list[Prim]:
    """design: {pv_capacity_kw, battery_capacity_kwh, genset_rating_kw}; bounds: {key: (lo, hi)}; st: live state, see ``state_from``."""
    B = _B()
    add = B.add
    add("box", [3.9, 2.9, 0.14], [0, 0, 0.14], rgba=C["soil"], mat="matte")
    add("box", [3.93, 2.93, 0.016], [0, 0, Z0 - 0.016], rgba=C["grass"], mat="matte")
    for (x, y, s) in EDGE_TREES:
        B.tree(x, y, s)
    add("box", [0.22, 0.22, 0.12], [0, 0, Z0 + 0.12], rgba=(0.55, 0.58, 0.62, 1), mat="metal")
    add("box", [0.24, 0.24, 0.015], [0, 0, Z0 + 0.25], rgba=(0.30, 0.33, 0.38, 1), mat="metal")
    for key, hue, kw, ref in st["net"]:                      # conduits; beads (fixed size and count per conduit) where flow >= FLOW_MIN
        P_ = np.asarray(PATHS[key], float)
        seg = np.diff(P_, axis=0)
        sl = np.linalg.norm(seg, axis=1)
        cum = np.concatenate([[0], np.cumsum(sl)])
        Ltot = cum[-1]
        f_ = min(1.0, abs(kw) / ref)
        for (p0, d_, l_) in zip(P_[:-1], seg, sl):
            add("box", [l_ / 2 + 0.045, 0.045, 0.016], [*(p0 + d_ / 2), Z0 + 0.016], R=rot_axis([0, 0, 1], math.atan2(d_[1], d_[0])), rgba=mix(PIPE, hue, 0.15 + 0.35 * f_), mat="glow")
        nb = n_beads(key)
        Lw = nb * PULSE_SP
        for k in range(nb):
            if abs(kw) < FLOW_MIN:
                add("sph", [BEAD_R], FAR, rgba=hue, mat="glow")
                continue
            sa = ((st["phase"][key] + k * PULSE_SP) % Lw) * Ltot / Lw
            i = min(int(np.searchsorted(cum, sa, side="right")) - 1, len(sl) - 1)
            xy = P_[i] + seg[i] * ((sa - cum[i]) / max(sl[i], 1e-9))
            add("sph", [BEAD_R], [xy[0], xy[1], Z0 + 0.032 + BEAD_R], rgba=hue, mat="glow")
    if not off_grid:                                          # grid pylon (left edge)
        px, py, pc = -3.55, 0.0, (0.42, 0.50, 0.58, 1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                b0 = np.array([px + 0.17 * sx, py + 0.17 * sy, Z0])
                b1 = np.array([px + 0.04 * sx, py + 0.04 * sy, Z0 + 1.35])
                add("cyl", [0.018, np.linalg.norm(b1 - b0) / 2], 0.5 * (b0 + b1), R=rot_z_to(b1 - b0), rgba=pc, mat="metal")
        for zz, hw in ((1.05, 0.42), (1.3, 0.32)):
            add("box", [0.025, hw, 0.02], [px, py, Z0 + zz], rgba=pc, mat="metal")
        for zz in (0.35, 0.7):
            add("box", [0.14, 0.14, 0.012], [px, py, Z0 + zz], rgba=pc, mat="metal")
        for yy in (-0.42, -0.32, 0.32, 0.42):
            add("cyl", [0.022, 0.03], [px, py + yy, Z0 + (1.05 if abs(yy) > 0.4 else 1.3) - 0.04], rgba=C["grid"], mat="glass")
    npv, rect = n_panels(design["pv_capacity_kw"], bounds["pv_capacity_kw"][1]), None   # PV array (back-left)
    if npv > 0:
        cols = min(6, int(math.ceil(math.sqrt(npv))))
        rows = int(math.ceil(npv / cols))
        xs = [-0.75 - c * 0.48 for c in range(cols)]
        ys = [0.62 + r * 0.34 for r in range(rows)]
        rect = (min(xs) - 0.3, max(xs) + 0.3, min(ys) - 0.24, max(ys) + 0.24)
        B.pad(*rect, C["solar"])
        cell = mix(C["cell_off"], C["cell_on"], 0.15 + 0.85 * float(np.clip(st["cf"], 0, 1)))
        R = rot_axis([1, 0, 0], math.radians(28))
        for n in range(npv):
            r, c = divmod(n, cols)
            x, y, zc = xs[c], ys[r], Z0 + 0.24
            add("cyl", [0.018, 0.11], [x, y + 0.03, Z0 + 0.11], rgba=ALU, mat="steel")
            add("box", [0.215, 0.145, 0.010], [x, y, zc - 0.004], R=R, rgba=ALU, mat="metal")
            add("box", [0.2, 0.13, 0.008], [x, y, zc + 0.004], R=R, rgba=cell, mat="glass")
    _zone_trees(B, rect, PV_SLOTS)
    nbat, rect = n_containers(design["battery_capacity_kwh"], bounds["battery_capacity_kwh"][1]), None   # battery yard (front-left)
    if nbat > 0:
        pos = [(-0.95 - 0.78 * (k % 4), -0.85 - 0.95 * (k // 4)) for k in range(nbat)]
        rect = (min(p[0] for p in pos) - 0.45, max(p[0] for p in pos) + 0.45, min(p[1] for p in pos) - 0.35, max(p[1] for p in pos) + 0.35)
        B.pad(*rect, C["battery"])
        lit = float(np.clip(st["soc"], 0, 1)) * 8
        for (x, y) in pos:
            add("box", [0.31, 0.18, 0.23], [x, y, Z0 + 0.255], rgba=C["white"], mat="satin")
            add("box", [0.32, 0.19, 0.012], [x, y, Z0 + 0.49], rgba=(0.62, 0.66, 0.70, 1), mat="metal")
            add("box", [0.33, 0.20, 0.012], [x, y, Z0 + 0.025], rgba=(0.30, 0.33, 0.38, 1), mat="metal")
            add("box", [0.12, 0.006, 0.17], [x - 0.12, y - 0.18, Z0 + 0.26], rgba=C["ink"], mat="paint")
            for s_ in range(8):
                add("box", [0.095, 0.006, 0.0145], [x - 0.12, y - 0.186, Z0 + 0.115 + s_ * 0.0415], rgba=mix((0.10, 0.17, 0.16, 1), C["battery"], float(np.clip(lit - s_, 0, 1))), mat="glow")
            for s_ in range(3):
                add("box", [0.012, 0.006, 0.15], [x + 0.06 + s_ * 0.07, y - 0.182, Z0 + 0.26], rgba=(0.78, 0.81, 0.85, 1), mat="metal")
    _zone_trees(B, rect, BAT_SLOTS)
    ng, rect = n_gensets(design["genset_rating_kw"], bounds["genset_rating_kw"][1]), None   # genset plant (front-right)
    if ng > 0:
        pos = [(1.2 + 1.1 * (k % 2), -0.95 - 0.95 * (k // 2)) for k in range(ng)]
        rect = (min(p[0] for p in pos) - 0.6, max(p[0] for p in pos) + 0.6, min(p[1] for p in pos) - 0.4, max(p[1] for p in pos) + 0.4)
        B.pad(*rect, C["genset"])
        on = st["gen_on"]
        top, side = (C["genset"], C["genset_dk"]) if on else (C["idle"], mix(C["idle"], (0.2, 0.22, 0.26, 1), 0.3))
        for (x, y) in pos:
            add("box", [0.42, 0.24, 0.21], [x, y, Z0 + 0.24], rgba=top, mat="paint")
            add("box", [0.44, 0.26, 0.03], [x, y, Z0 + 0.03], rgba=(0.20, 0.21, 0.24, 1), mat="metal")
            for s_ in range(4):
                add("box", [0.2, 0.006, 0.012], [x - 0.12, y - 0.243, Z0 + 0.16 + s_ * 0.055], rgba=(0.12, 0.10, 0.09, 1), mat="metal")
            add("box", [0.09, 0.006, 0.09], [x + 0.25, y - 0.243, Z0 + 0.25], rgba=side, mat="paint")
            add("cyl", [0.045, 0.17], [x + 0.26, y + 0.1, Z0 + 0.62], rgba=(0.45, 0.47, 0.50, 1), mat="metal")
            add("cyl", [0.055, 0.015], [x + 0.26, y + 0.1, Z0 + 0.79], rgba=(0.25, 0.26, 0.28, 1), mat="metal")
    _zone_trees(B, rect, GEN_SLOTS)
    spots = [SPOT_ONE] if len(st["bldg"]) == 1 else SPOTS
    for (x, y), (nm, f) in zip(spots, st["bldg"]):          # st["bldg"] sorted tallest first (back row)
        h, hx, hy = HEIGHT.get(nm, 1.2), 0.5, 0.36
        add("box", [hx + 0.06, hy + 0.06, 0.02], [x, y, Z0 + 0.02], rgba=CONC, mat="satin")
        add("box", [hx, hy, h / 2], [x, y, Z0 + h / 2], rgba=C["wall"], mat="satin")
        win = mix(GLASS_OFF, C["solar_hi"], 0.25 + 0.75 * float(np.clip(f, 0, 1)))
        nfl = max(2, int((h - 0.12) / 0.27))
        for k in range(nfl):
            zf = Z0 + 0.17 + k * (h - 0.22) / nfl
            add("box", [hx * 0.82, 0.006, 0.05], [x, y - hy - 0.004, zf], rgba=win, mat="glow")
            add("box", [0.006, hy * 0.78, 0.05], [x - hx - 0.004, y, zf], rgba=win, mat="glow")
            add("box", [0.006, hy * 0.78, 0.05], [x + hx + 0.004, y, zf], rgba=win, mat="glow")
        rz = Z0 + h
        add("box", [hx + 0.015, hy + 0.015, 0.02], [x, y, rz + 0.01], rgba=(0.80, 0.83, 0.87, 1), mat="satin")
        if nm == "hospital":
            add("box", [0.22, 0.07, 0.015], [x, y, rz + 0.035], rgba=C["unmet"], mat="paint")
            add("box", [0.07, 0.22, 0.015], [x, y, rz + 0.036], rgba=C["unmet"], mat="paint")
        elif nm == "office":
            add("box", [0.32, 0.22, 0.012], [x, y, rz + 0.032], rgba=C["grid"], mat="glass")
            add("cyl", [0.01, 0.17], [x + 0.3, y + 0.2, rz + 0.19], rgba=(0.55, 0.58, 0.62, 1), mat="steel")
            add("sph", [0.025], [x + 0.3, y + 0.2, rz + 0.37], rgba=C["grid"], mat="paint")
        elif nm == "school":
            add("box", [0.34, 0.24, 0.012], [x, y, rz + 0.032], rgba=C["school"], mat="paint")
            add("cyl", [0.009, 0.22], [x - 0.36, y - 0.2, rz + 0.24], rgba=(0.7, 0.72, 0.75, 1), mat="steel")
            add("box", [0.09, 0.005, 0.055], [x - 0.27, y - 0.2, rz + 0.40], rgba=C["grid"], mat="paint")
        elif nm == "restaurant":
            add("box", [0.34, 0.24, 0.012], [x, y, rz + 0.032], rgba=C["solar"], mat="paint")
            add("box", [hx * 0.9, 0.13, 0.01], [x, y - hy - 0.11, Z0 + h * 0.62], R=rot_axis([1, 0, 0], math.radians(-22)), rgba=C["solar"], mat="paint")
        else:
            add("box", [0.34, 0.24, 0.012], [x, y, rz + 0.032], rgba=C["battery"], mat="paint")
    return B.P


def state_from(hist, cf, buildings, dem_hist, dem_peak, demand_peak_kw, off_grid=False) -> dict:
    """Live state for ``build`` from the env's dispatch history (list of per-hour dicts with pv / battery / genset / grid / soc), this
    hour's capacity factor, the building names, their demand for the hours so far ((hours, n_buildings), last row = this hour) and their
    episode peaks."""
    last = hist[-1]
    dem_hist = np.asarray(dem_hist, float).reshape(-1, len(buildings))
    dem_now = dem_hist[-1]
    ref = {k: v * demand_peak_kw for k, v in REF_KW.items()}
    src = [("pv", C["solar"], "pv"), ("bat", C["bat_hi"], "battery"), ("gen", C["genset"], "genset")] + ([] if off_grid else [("grid", C["grid"], "grid")])
    order = sorted(range(len(buildings)), key=lambda j: -HEIGHT.get(buildings[j], 1.2))
    bpaths = building_paths(len(buildings))
    net = [(key, hue, float(last[h]), ref[key]) for key, hue, h in src]
    net += [(bpaths[j], C["demand"], float(dem_now[i]), demand_peak_kw / 3.0) for j, i in enumerate(order)]
    phase = {key: 0.0 for key, *_ in net}                     # bead offset: the signed flow integrated over the episode's hours
    for rec in hist:
        for key, _, h in src:
            phase[key] += bead_speed(rec[h], ref[key]) * HOUR_SECS
    for j, i in enumerate(order):
        phase[bpaths[j]] += sum(bead_speed(float(v), demand_peak_kw / 3.0) for v in dem_hist[:, i]) * HOUR_SECS
    bldg = [(buildings[i], float(dem_now[i]) / max(float(dem_peak[i]), 1e-6)) for i in order]
    return dict(cf=float(cf), soc=float(last["soc"]), gen_on=float(last["genset"]) > 1.0, bldg=bldg, net=net, phase=phase)


def pool_counts(n_buildings: int) -> dict[str, int]:
    return {"box": 520 + 30 * n_buildings, "cyl": 130, "sph": 200, "ell": 40}


class MicrogridScene3D:
    """Filament view of one microgrid copy. ``render(design, state)`` -> (H, W, 3) uint8, with state from ``state_from``."""

    def __init__(self, bounds, n_buildings: int, off_grid: bool = False, width: int = 1280, height: int = 720):
        self.bounds, self.off_grid = bounds, off_grid
        self.cam = dict(lookat=[0.0, -0.1, 0.45], azimuth=88.0, elevation=-35.0, distance=11.5)
        self.scene = PrimScene(pool_counts(n_buildings), width, height, center=self.cam["lookat"], radius=3.2, fovy=30.0, mirror_y=True)

    def render(self, design, state) -> np.ndarray:
        return self.scene.render(build(design, self.bounds, state, self.off_grid), self.cam)

    def close(self) -> None:
        self.scene.close()
