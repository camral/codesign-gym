"""``filament_3d`` view of the Network env: the scenario's map rebuilt in 3D with towers, coverage domes, users and links.

Read from the env (per frame, one lane): the design (``bs_pos``, ``bs_tx``, ``bs_active``, ``num_bs``), user positions ``ue_pos``,
connections ``conn``, per-link rates ``last_rates`` and per-user utility ``last_util``; the map from the scenario geometry
(``geometry.get_scenario_geometry``: buildings, low-rise blocks, streets, plazas, roundabouts, water) and the config.
Mapping:

- a tower stands at each active station's (x, y); its mast is ``bs_height`` tall (parts scaled by ``bs_height / 25 m``);
- each tower's ground disc radius is the single-station coverage radius at its tx power: the distance where the engine's path
  loss (``_oh_c1 + _oh_c2·log10 d``) brings SNR down to ``snr_tr`` (ignores interference and building shadowing); the dome over it
  has the same radius, capped at half the longer map side (Motorway radii reach 550 m on a 400 m map); domes wider than a
  quarter of the map are drawn fainter (alpha × (0.25·L / r)², at least 0.15×) so overlapping cells don't fog the view;
- users stand at their positions, coloured by utility on the 2D view's RdYlGn map (-1 red .. +1 green);
- each connection is a dotted arc (20 dots) from the user to its station's antennas, coloured by rate on the 2D view's rate scale.

Display-only (documented in the README): building and block heights, figure / tower proportions (users ~8 m tall per 150 m of
map), dome and link styling, colours, and the fixed camera. The whole scene is built in metres and rendered at
``1.5 / max(width, height)`` scale (the studio lighting is tuned for ~1 m scenes). A new design appears in the next frame.
"""

from __future__ import annotations

import math

import numpy as np

from core.render3d import FAR, Prim, PrimScene, rot_axis

from .geometry import get_scenario_geometry
from .render import _rdylgn

Z0 = 0.5                                    # city tile top (m)
KD = 20                                     # dots per link
DOME_CAP, DISC_CAP = 0.5, 1.5               # dome / ground-disc radius caps, as fractions of the longer map side
C_TOWER, C_PANEL, C_PAD, C_BEACON = (0.11, 0.115, 0.125, 1), (0.90, 0.91, 0.93, 1), (0.56, 0.58, 0.62, 1), (0.22, 0.41, 0.62, 1)
C_DOME, C_DISC = (0.22, 0.48, 0.86, 0.36), (0.30, 0.58, 0.95, 0.5)
# tower parts for a 25 m mast: (type, size, offset, colour, yaw); antennas just below the top
TOWER = [("cyl", (2.4, 0.35), (0, 0, 0.35), C_PAD, 0.0), ("cyl", (0.95, 6.0), (0, 0, 6.6), C_TOWER, 0.0), ("cyl", (0.68, 5.2), (0, 0, 17.6), C_TOWER, 0.0),
         ("cyl", (0.45, 2.4), (0, 0, 25.0), C_TOWER, 0.0), ("sph", (1.05,), (0, 0, 28.2), C_BEACON, 0.0)]
TOWER += [("box", (0.35, 0.95, 1.9), (1.15 * math.cos(2 * math.pi * k / 3), 1.15 * math.sin(2 * math.pi * k / 3), 23.6), C_PANEL, 2 * math.pi * k / 3) for k in range(3)]
ANT_Z = 23.6


def _rgb(*c):
    return tuple(x / 255 for x in c) + (1.0,)


def _rz(th):
    return rot_axis([0, 0, 1], th)


def coverage_radius(engine, tx_dbm) -> np.ndarray:
    """Distance (m) at which a lone station's SNR falls to ``snr_tr``, from the engine's own path-loss constants."""
    cfg = engine.cfg
    expo = (np.asarray(tx_dbm, float) - engine._oh_c1 - 10.0 * math.log10(cfg.snr_tr * cfg.noise)) / engine._oh_c2
    return np.power(10.0, expo)


def rate_norm(rate) -> float:
    """The 2D view's rate colour scale: 10·log10(rate) from -20 to +20 mapped to [0, 1]."""
    return max(0.0, min(1.0, (10.0 * math.log10(max(1e-2, float(rate))) + 20.0) / 40.0))


def lane_state(engine, i: int) -> dict:
    n = int(engine.num_bs[i].item())
    g = lambda t: t[i].detach().cpu().numpy()
    act = g(engine.bs_active)[:n].astype(bool)
    return dict(bs_pos=g(engine.bs_pos)[:n][act], bs_tx=g(engine.bs_tx)[:n][act], bs_idx=np.flatnonzero(act), ue_pos=g(engine.ue_pos), conn=g(engine.conn)[:, :n],
                rates=g(engine.last_rates)[:, :n], util=g(engine.last_util))


class NetworkScene3D:
    """Filament view of one Network lane. ``render(engine, lane)`` -> (H, W, 3) uint8."""

    def __init__(self, cfg, width: int = 1280, height: int = 720):
        self.cfg = cfg
        self.L = float(max(cfg.width, cfg.height))
        self.S = 1.5 / self.L                                   # metres -> scene units
        self.k_fig = self.L / 150.0                             # user / link figure scale
        self.k_tow = float(cfg.bs_height) / 25.0                # tower scale (mast = bs_height)
        self.static = self._static_prims()
        U, M = int(cfg.num_ues), int(cfg.max_bs)
        counts = {t: sum(p.t == t for p in self.static) for t in ("box", "cyl", "cap", "sph")}
        counts["cyl"] += 5 * M
        counts["sph"] += 2 * M + U + U * KD
        counts["box"] += 3 * M
        counts["cap"] += U
        S = self.S
        look = np.array([cfg.width / 2, cfg.height / 2, 0.0]) * S
        self.cam = dict(lookat=look, azimuth=-58.0, elevation=-35.0, distance=1.03 * self.L * S)
        self.scene = PrimScene({t: n for t, n in counts.items() if n}, width, height, center=look + [0, 0, 0.1], radius=0.95, fovy=45.0, floor_rgba=(0.9, 0.9, 0.89, 1))
        M_ = self.scene.model                                   # key light more overhead: shorter shadows (domes cast them too)
        for li in range(M_.nlight):
            if M_.light(li).name == "studio_key":
                kd = np.array([-0.36, 0.32, -0.88])
                kd /= np.linalg.norm(kd)
                M_.light_dir[li] = kd
                M_.light_pos[li] = look + [0, 0, 0.1] - kd * 3.8
                M_.light_pos0[li] = M_.light_pos[li]

    # ---- prims in metres, scaled here ----
    def _p(self, t, size, pos, R=None, rgba=(0.8, 0.8, 0.8, 1), mat="matte"):
        return Prim(t, [s * self.S for s in size], np.asarray(pos, float) * self.S, R=R, rgba=rgba, mat=mat)

    def _static_prims(self) -> list[Prim]:
        cfg, P = self.cfg, []
        geom = get_scenario_geometry(cfg)
        W_, H_ = float(cfg.width), float(cfg.height)
        P.append(self._p("box", (W_ / 2, H_ / 2, Z0 / 2), (W_ / 2, H_ / 2, Z0 / 2), rgba=_rgb(150, 162, 180)))
        L_ = 0.04 * self.k_fig

        def strip(pts, hw, z, rgba, closed=False):
            pts = np.asarray(pts, float)
            if closed:
                pts = np.vstack([pts, pts[:1]])
            step = max(1, int(math.ceil((len(pts) - 1) / 20)))   # at most ~20 segments per path
            idx = list(range(0, len(pts) - 1, step)) + [len(pts) - 1]
            for a, b in zip(idx[:-1], idx[1:]):
                p0, p1 = pts[a], pts[b]
                m = (p0 + p1) / 2
                if not (0 < m[0] < W_ and 0 < m[1] < H_):
                    continue
                dv = p1 - p0
                ln = float(np.hypot(*dv))
                P.append(self._p("box", (ln / 2 + 0.3 * hw, hw, L_), (m[0], m[1], Z0 + z), R=_rz(math.atan2(dv[1], dv[0])), rgba=rgba))

        for kind, x0, y0, x1, y1 in geom.plazas:
            P.append(self._p("box", ((x1 - x0) / 2, (y1 - y0) / 2, L_), ((x0 + x1) / 2, (y0 + y1) / 2, Z0 + L_), rgba=_rgb(206, 228, 200) if kind == "park" else _rgb(242, 234, 220)))
        for wc in geom.water_corridors:
            strip(wc.points, wc.half_width, 2 * L_, _rgb(150, 196, 228), wc.closed)
        for cx, cy, r in geom.water_circles:
            P.append(self._p("cyl", (r, L_), (cx, cy, Z0 + 2 * L_), rgba=_rgb(150, 196, 228)))
        for mp in geom.mobility_paths:
            if mp.closed and geom.roundabouts:
                continue                                         # drawn as a roundabout disc below
            strip(mp.points, mp.half_width, (4 if mp.is_main else 3) * L_, _rgb(252, 251, 246) if mp.is_main else _rgb(250, 251, 252), mp.closed)
        for cx, cy, ro, ri in geom.roundabouts:
            P.append(self._p("cyl", (ro, L_), (cx, cy, Z0 + 5 * L_), rgba=_rgb(252, 251, 246)))
            P.append(self._p("cyl", (ri, L_ + 0.3), (cx, cy, Z0 + 6 * L_ + 0.3), rgba=_rgb(196, 222, 190)))
        for k, (x0, y0, x1, y1) in enumerate(geom.minor_buildings):
            h = 5.0 + 2.0 * ((k * 7) % 3)
            P.append(self._p("box", ((x1 - x0) / 2 - 0.6, (y1 - y0) / 2 - 0.6, h / 2), ((x0 + x1) / 2, (y0 + y1) / 2, Z0 + h / 2), rgba=_rgb(240, 238, 234), mat="satin"))
        for k, (x0, y0, x1, y1) in enumerate(cfg.buildings or geom.buildings):
            h = 22.0 - 2.5 * (k % 6)
            P.append(self._p("box", ((x1 - x0) / 2, (y1 - y0) / 2, h / 2), ((x0 + x1) / 2, (y0 + y1) / 2, Z0 + h / 2), rgba=_rgb(226, 228, 232), mat="satin"))
            if min(x1 - x0, y1 - y0) > 8:
                P.append(self._p("box", ((x1 - x0) / 2 - 3, (y1 - y0) / 2 - 3, 0.6), ((x0 + x1) / 2, (y0 + y1) / 2, Z0 + h + 0.6), rgba=_rgb(150, 158, 170)))
        return P

    def dynamic_prims(self, st: dict, radius_of) -> list[Prim]:
        P, kt, kf = [], self.k_tow, self.k_fig
        rad = radius_of(st["bs_tx"]) if len(st["bs_tx"]) else np.zeros(0)
        disc = np.clip(rad, 0.5, DISC_CAP * self.L)                 # ground disc: the true radius (capped far past the map)
        dome = np.clip(rad, 0.5, DOME_CAP * self.L)                 # dome: capped so the camera stays outside it (Motorway reaches 550 m)
        for j, (x, y) in enumerate(st["bs_pos"]):
            for t, sz, off, col, yaw in TOWER:
                P.append(self._p(t, [s * kt for s in sz], (x + off[0] * kt, y + off[1] * kt, Z0 + off[2] * kt), R=_rz(yaw), rgba=col, mat="metal"))
            fade = float(np.clip((0.25 * self.L / dome[j]) ** 2, 0.15, 1.0))   # big domes fainter, so overlapping ones don't fog the map
            P.append(self._p("sph", (dome[j],), (x, y, Z0), rgba=C_DOME[:3] + (C_DOME[3] * fade,), mat="satin"))
            P.append(self._p("cyl", (disc[j], 0.03), (x, y, Z0 + 0.32 + 0.015 * j), rgba=C_DISC[:3] + (C_DISC[3] * fade,), mat="satin"))
        up, util = st["ue_pos"], st["util"]
        slot = {int(b): j for j, b in enumerate(st["bs_idx"])}
        for u in range(len(up)):
            col = tuple(c / 255 for c in _rdylgn((float(util[u]) + 1) * 0.5)) + (1.0,)
            P.append(self._p("cap", (1.5 * kf, 1.5 * kf), (up[u, 0], up[u, 1], Z0 + 3.0 * kf), rgba=col, mat="paint"))
            P.append(self._p("sph", (1.35 * kf,), (up[u, 0], up[u, 1], Z0 + 6.6 * kf), rgba=col, mat="paint"))
            bs = np.flatnonzero(st["conn"][u])
            if len(bs) == 0 or int(bs[0]) not in slot:            # always KD dots per user (unused ones parked far away): the pool's
                P += [self._p("sph", (0.5 * kf,), FAR / self.S, rgba=(0.5, 0.5, 0.5, 1), mat="glow") for _ in range(KD)]   # sizes stay fixed
                continue
            b = int(bs[0])
            x, y = st["bs_pos"][slot[b]]
            p0 = np.array([up[u, 0], up[u, 1], Z0 + 8.2 * kf])
            p1 = np.array([x, y, Z0 + ANT_Z * kt])
            q = (np.arange(KD) + 0.5) / KD
            mid = (p0 + p1) / 2 + np.array([0, 0, 0.08 * np.linalg.norm(p1 - p0)])
            pts = ((1 - q) ** 2)[:, None] * p0 + (2 * q * (1 - q))[:, None] * mid + (q ** 2)[:, None] * p1
            lc = tuple(c / 255 for c in _rdylgn(rate_norm(st["rates"][u, b]))) + (1.0,)
            P += [self._p("sph", (0.5 * kf,), pt, rgba=lc, mat="glow") for pt in pts]
        return P

    def render(self, engine, lane: int) -> np.ndarray:
        st = lane_state(engine, lane)
        prims = self.static + self.dynamic_prims(st, lambda tx: coverage_radius(engine, tx))
        return self.scene.render(prims, self.cam)

    def close(self) -> None:
        self.scene.close()
