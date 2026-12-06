"""``filament_3d`` view of the LQ chain: the wall-anchored chain of masses rebuilt from primitives in a Filament studio.

Read from the env (per frame): positions ``state[:n]``, the design (masses, stiffness, damping, actuators, sensors) and the
applied control (packed over the actuated masses, as the env stores it). Mapping:

- block i sits at ``SPACING * (i + 1) + DISP_SCALE * q_i`` (q clipped to ``±Q_CLIP``); its side is ``0.30 * m_i^(1/3)`` m;
- link i (wall or block i-1 to block i): a coil spring on top whose wire is thicker and has fewer turns when stiffer, and a
  damper below whose bore grows with damping (both normalised by the config's design bounds);
- actuated masses are red with a motor can, the others navy; sensed masses carry a teal dome and mast;
- amber arrows show the applied force on each actuated mass (``ARROW_SCALE`` m per unit, capped at ``ARROW_MAX``).

Display-only (documented in the README): the displacement and force scales, block/spring/damper proportions, the wall, plinth
and rails, colours and the camera. A new design simply appears in the next frame.
"""

from __future__ import annotations

import math

import numpy as np

from core.render3d import FAR, RX90, RY90, Prim, PrimScene, hexrgb, rot_z_to

SPACING, WALL_X, Z_BLK, Z_SPR, Z_DMP, R_COIL, SEG_TURN = 0.70, 0.04, 0.100, 0.270, 0.160, 0.036, 14
DISP_SCALE, Q_CLIP = 0.22, 1.6
ARROW_SCALE, ARROW_MAX, ARROW_SEG = 0.4, 0.34, 0.025          # arrow shafts are chains of fixed 2.5 cm capsules (no renderer rebuild)
MAX_TURNS = 9
C_NAVY, C_RED, C_TEAL, C_ARROW = hexrgb("3D5A80"), hexrgb("D1495B"), hexrgb("2A9D8F"), hexrgb("F59E0B")
C_SPRING, C_HOUSE, C_STEEL, C_DARK = (0.55, 0.57, 0.60, 1), (0.22, 0.24, 0.28, 1), (0.78, 0.79, 0.80, 1), (0.10, 0.11, 0.13, 1)
C_PLINTH, C_WALL, C_RAIL, C_BAND = (0.90, 0.89, 0.87, 1), hexrgb("374151"), (0.66, 0.67, 0.69, 1), (0.85, 0.62, 0.25, 1)


def _norm(v, lo, hi):
    return np.clip((np.asarray(v, float) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def block_side(m):
    return 0.30 * np.asarray(m, float) ** (1 / 3)


def wire_radius(k, cfg):
    return 0.0028 + 0.0062 * _norm(k, cfg.stiffness_low, cfg.stiffness_high)


def coil_turns(k, cfg):
    return np.rint(MAX_TURNS - 4 * _norm(k, cfg.stiffness_low, cfg.stiffness_high)).astype(int)


def damper_bore(c, cfg):
    return 0.013 + 0.022 * _norm(c, cfg.damping_low, cfg.damping_high)


def block_x(q, n):
    """Block centres for positions q (env units)."""
    return SPACING * (np.arange(n) + 1) + DISP_SCALE * np.clip(np.asarray(q, float)[:n], -Q_CLIP, Q_CLIP)


def forces_per_mass(u, actuators):
    """Applied control (packed over actuated masses, in mass order) spread to one force per mass."""
    act = np.asarray(actuators).astype(bool)
    f = np.zeros(act.size)
    if u is not None and act.any():
        uu = np.asarray(u, float).reshape(-1)
        f[np.flatnonzero(act)[: uu.size]] = uu[: int(act.sum())]
    return f


def build(q, emb, cfg, force=None) -> list[Prim]:
    n = len(np.asarray(emb["masses"]))
    m, k, c = (np.asarray(emb[key], float) for key in ("masses", "stiffness", "damping"))
    act, sen = np.asarray(emb["actuators"]).astype(bool), np.asarray(emb["sensors"]).astype(bool)
    s, x = block_side(m), block_x(q, n)
    end = SPACING * n + 0.28
    P = [Prim("box", [(end + 0.24) / 2, 0.34, 0.025], [(end - 0.24) / 2, 0, 0.025], rgba=C_PLINTH, mat="satin")]
    P += [Prim("cyl", [0.011, (end + 0.08) / 2], [(end - 0.08) / 2, yy, 0.062], R=RY90, rgba=C_RAIL, mat="steel") for yy in (-0.13, 0.13)]
    P += [Prim("box", [0.04, 0.30, 0.30], [WALL_X - 0.04, 0, 0.35], rgba=C_WALL, mat="metal"), Prim("box", [0.06, 0.34, 0.02], [WALL_X - 0.05, 0, 0.67], rgba=(0.30, 0.33, 0.38, 1), mat="metal")]
    for i in range(n):
        si, top = s[i], Z_BLK + s[i]
        P.append(Prim("box", [si / 2] * 3, [x[i], 0, Z_BLK + si / 2], rgba=C_RED if act[i] else C_NAVY, mat="paint"))
        P.append(Prim("box", [si / 2 + 0.008, 0.155, 0.009], [x[i], 0, Z_BLK - 0.009], rgba=C_DARK, mat="metal"))
        P += [Prim("cyl", [0.019, 0.012], [x[i] + dx * si, yy, 0.083], R=RX90, rgba=C_DARK, mat="rubber") for dx in (-0.32, 0.32) for yy in (-0.13, 0.13)]
        if act[i]:
            mx = x[i] - (0.24 * si if sen[i] else 0.0)
            P += [Prim("cyl", [0.040, 0.032], [mx, 0, top + 0.032], rgba=(0.17, 0.18, 0.20, 1), mat="metal"), Prim("cyl", [0.042, 0.008], [mx, 0, top + 0.046], rgba=C_RED, mat="paint"),
                  Prim("cyl", [0.010, 0.012], [mx, 0, top + 0.074], rgba=C_STEEL, mat="steel")]
        if sen[i]:
            sx = x[i] + (0.24 * si if act[i] else 0.0)
            P += [Prim("cyl", [0.026, 0.006], [sx, 0, top + 0.006], rgba=C_DARK, mat="metal"), Prim("sph", [0.024], [sx, 0, top + 0.012], rgba=C_TEAL, mat="paint"),
                  Prim("cyl", [0.0035, 0.045], [sx, 0, top + 0.075], rgba=C_STEEL, mat="steel"), Prim("sph", [0.010], [sx, 0, top + 0.122], rgba=C_TEAL, mat="paint")]
    if force is not None:                       # every actuated mass always gets the full arrow set (unused parts parked at FAR), so the
        mseg = int(ARROW_MAX // (2 * ARROW_SEG))  # pool's sizes never change with the force and the renderer is not rebuilt per frame
        for i in range(n):
            if not act[i]:
                continue
            L = float(np.clip(ARROW_SCALE * force[i], -ARROW_MAX, ARROW_MAX))
            nseg = int(abs(L) // (2 * ARROW_SEG))
            sg = math.copysign(1.0, L)
            ya, za, x0 = -s[i] / 2 - 0.045, Z_BLK + 0.5 * s[i], x[i] + sg * 0.03
            at = lambda p_, on: p_ if on else FAR
            P += [Prim("cap", [0.016, ARROW_SEG], at([x0 + sg * (2 * j + 1) * ARROW_SEG, ya, za], j < nseg), R=RY90, rgba=C_ARROW, mat="paint") for j in range(mseg)]
            P += [Prim("sph", [0.032], at([x0 + sg * 2 * nseg * ARROW_SEG, ya, za], nseg > 0), rgba=C_ARROW, mat="paint"),
                  Prim("sph", [0.018], at([x0, ya, za], nseg > 0), rgba=C_DARK, mat="metal")]
    rw, nt, rb = wire_radius(k, cfg), coil_turns(k, cfg), damper_bore(c, cfg)
    for i in range(n):
        xl = WALL_X if i == 0 else x[i - 1] + s[i - 1] / 2
        xr = x[i] - s[i] / 2
        l0 = (SPACING - WALL_X if i == 0 else SPACING) - s[i] / 2 - (0 if i == 0 else s[i - 1] / 2)   # rest length: coil pitch is fixed per design
        nseg = int(nt[i]) * SEG_TURN
        hl = 0.5 * math.hypot(2 * math.pi * R_COIL / SEG_TURN, (l0 + 0.06) / nseg) * 1.04
        th = 2 * np.pi * np.arange(nseg + 1) / SEG_TURN
        px = (xl + 0.012) + ((xr - 0.012) - (xl + 0.012)) * np.arange(nseg + 1) / nseg
        pts = np.stack([px, R_COIL * np.cos(th), Z_SPR + R_COIL * np.sin(th)], 1)
        P += [Prim("cap", [rw[i], hl], 0.5 * (pts[j] + pts[j + 1]), R=rot_z_to(pts[j + 1] - pts[j]), rgba=C_SPRING, mat="steel") for j in range(nseg)]
        P += [Prim("cyl", [R_COIL + rw[i], 0.005], [xe, 0, Z_SPR], R=RY90, rgba=C_HOUSE, mat="metal") for xe in (xl + 0.005, xr - 0.005)]
        lh, lr = 0.55 * l0, 0.75 * l0
        P += [Prim("cyl", [rb[i], lh / 2], [xl + 0.006 + lh / 2, 0, Z_DMP], R=RY90, rgba=C_HOUSE, mat="metal"),
              Prim("cyl", [rb[i] + 0.004, 0.007], [xl + 0.006 + lh - 0.007, 0, Z_DMP], R=RY90, rgba=C_BAND, mat="paint"),
              Prim("cyl", [0.0065, lr / 2], [xr - lr / 2, 0, Z_DMP], R=RY90, rgba=C_STEEL, mat="steel"),
              Prim("cyl", [0.020, 0.005], [xr - 0.005, 0, Z_DMP], R=RY90, rgba=C_HOUSE, mat="metal"),
              Prim("cyl", [rb[i] * 0.9, 0.005], [xl + 0.005, 0, Z_DMP], R=RY90, rgba=C_HOUSE, mat="metal")]
    return P


def pool_counts(n: int) -> dict[str, int]:
    max_arrow = int(ARROW_MAX // (2 * ARROW_SEG))
    return {"box": 4 + 2 * n, "cyl": 2 + 16 * n, "cap": (MAX_TURNS * SEG_TURN + max_arrow) * n, "sph": 4 * n}


class ChainScene3D:
    """Filament view of one chain copy. ``render(state, embodiment, applied_control)`` -> (H, W, 3) uint8."""

    def __init__(self, cfg, n: int, width: int = 1280, height: int = 720):
        self.cfg, self.n = cfg, int(n)
        span = SPACING * self.n + 0.5
        self.cam = dict(lookat=[span / 2 - 0.3, 0.0, 0.1], azimuth=52.0, elevation=-24.0, distance=5.35 * span / 4.7)
        self.scene = PrimScene(pool_counts(self.n), width, height, center=self.cam["lookat"], radius=0.28 * span, fovy=30.0, mirror_y=True)

    def render(self, state, embodiment, applied_control=None) -> np.ndarray:
        f = forces_per_mass(applied_control, embodiment["actuators"])
        return self.scene.render(build(np.asarray(state, float)[: self.n], embodiment, self.cfg, f), self.cam)

    def close(self) -> None:
        self.scene.close()
