"""``filament_3d`` view of a Racing copy: the track's walls in 3D over the env's navy floor and the car, built from primitives in a
Filament studio, seen from a chase camera that follows the car.

Read from the env (per frame): the car's ``x, y``, steering angle and heading (``cartesian_states``), its design ``[mu0, C_Sf, C_Sr,
F_drive, lr_frac]``, and the track's occupancy map (once). Mapping (every design field over the config's design bounds, u in [0, 1]):

- body colour = tyre grip ``mu0``: orange (low) -> yellow -> green -> cyan (high), as in the promo clip;
- tyre width = cornering stiffness (front tyres ``C_Sf``, rear tyres ``C_Sr``): ``2 * (0.016 + 0.026 u)`` m;
- engine block behind the cabin = drive force ``F_drive``: grows with u (and its intake glows brighter);
- gold ballast weights on both side pods = CG split ``lr_frac``: slide from ``-BALLAST_RANGE`` (rear) to ``+BALLAST_RANGE`` (front);
- the front wheels turn with the steering angle.

Walls follow the occupied cells (``occ_map == 0``): the 0.5 contours of the occupancy mask (dilated one cell, then
smoothed with sigma ``WALL_SMOOTH`` cells), simplified to within ``WALL_TOL`` m (Douglas-Peucker), each segment a ``WALL_HEIGHT`` box reaching ``WALL_THICK`` into the
wall from the outline. A thin wall's two outlines overlap into one solid wall; its track-side faces sit on the outline. The renderer is rebuilt only on a design change; the
key light follows the car so shadows stay sharp on a large track.

Display-only (documented in the README): the car model and proportions, the design->geometry scales above (the ballast travel is
exaggerated), wall smoothing / simplification / thickness / height, colours, the chase camera.
"""

from __future__ import annotations

import colorsys
import math

import mujoco
import numpy as np

from core.render3d import RX90, Prim, PrimScene, rot_axis

NAVY = np.array([9, 32, 87, 255]) / 255
LAVENDER = np.array([183, 193, 222, 255]) / 255
WALL_SMOOTH, WALL_TOL, WALL_THICK, WALL_HEIGHT = 0.8, 0.03, 0.12, 0.25
CAR_L, CAR_W = 0.58, 0.31
WHEEL_R, AXLE_F, AXLE_R = 0.05, 0.58 * CAR_L / 2, -0.56 * CAR_L / 2
BALLAST_RANGE = 0.06
C_DARK, C_TYRE, C_STEEL, C_BALLAST, C_INTAKE = (0.10, 0.11, 0.14, 1), (0.06, 0.06, 0.07, 1), (0.78, 0.79, 0.80, 1), (0.85, 0.68, 0.22, 1), (0.95, 0.35, 0.12, 1)
CAM = dict(elevation=-38.0, distance=3.2)


def grip_rgba(u):
    """Low grip warm orange -> high grip cyan along the hue wheel (no grey middle)."""
    return (*colorsys.hsv_to_rgb((18 + 170 * float(np.clip(u, 0, 1))) / 360, 0.72, 0.95), 1.0)


def design_u(design, low, high):
    return np.clip((np.asarray(design, float) - low) / np.maximum(high - low, 1e-12), 0.0, 1.0)


def tyre_half_width(u_cs):
    return 0.016 + 0.026 * float(u_cs)


def engine_half(u_f):
    u = float(u_f)
    return np.array([0.035 + 0.035 * u, 0.045 + 0.03 * u, 0.018 + 0.022 * u])


def ballast_x(u_lr):
    """Larger lr/L puts the CG further ahead of the rear axle."""
    return -BALLAST_RANGE + 2 * BALLAST_RANGE * float(u_lr)


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: keep the fewest points of the polyline with every dropped point within tol of the kept chord."""
    keep = np.zeros(len(pts), bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = pts[i + 1:j] - a
        d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / L if L > 1e-12 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def wall_polylines(wall: np.ndarray, res: float, ox: float, oy: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simplified wall outlines in world metres (cell (r, c) centred at x = ox + c*res, y = oy + r*res, as the env's collision map), each
    with the side (+1 left / -1 right of each segment's direction) the wall lies on."""
    import contourpy
    from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates

    rows, cols = np.nonzero(wall)
    if rows.size == 0:
        return []
    r0, c0 = max(0, rows.min() - 3), max(0, cols.min() - 3)
    sub = binary_dilation(wall[r0:rows.max() + 4, c0:cols.max() + 4], np.ones((3, 3), bool))       # one cell thicker: 1-cell walls survive the blur
    sub = gaussian_filter(sub.astype(np.float32), WALL_SMOOTH)
    out = []
    for ln in contourpy.contour_generator(z=sub).lines(0.5):              # (x = col, y = row) in sub-grid cells
        ln = _simplify(np.asarray(ln, float), WALL_TOL / res)
        if len(ln) < 2:
            continue
        d = np.diff(ln, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        probe = 0.5 * (ln[:-1] + ln[1:]) + 1.0 * nrm                      # one cell to the left of each segment's midpoint
        side = np.where(map_coordinates(sub, [probe[:, 1], probe[:, 0]], order=1, mode="nearest") > 0.5, 1.0, -1.0)
        out.append((np.stack([ox + (ln[:, 0] + c0) * res, oy + (ln[:, 1] + r0) * res], 1), side))
    return out


def wall_prims(wall, res, ox, oy) -> list[Prim]:
    """One box per outline segment, WALL_THICK deep into the wall (the track-side face stays on the outline): the two outlines of a
    thin wall overlap into one solid wall."""
    P = []
    for pl, side in wall_polylines(wall, res, ox, oy):
        for a, b, sd in zip(pl[:-1], pl[1:], side):
            d = b - a
            L = float(np.hypot(*d))
            if L < 1e-6:
                continue
            n = sd * np.array([-d[1], d[0]]) / L
            R = rot_axis([0, 0, 1], math.atan2(d[1], d[0]))
            c = (a + b) / 2 + n * WALL_THICK / 2
            P.append(Prim("box", [L / 2 + 0.01, WALL_THICK / 2, WALL_HEIGHT / 2], [c[0], c[1], WALL_HEIGHT / 2], R=R, rgba=LAVENDER, mat="matte"))
    return P


def car_prims(x, y, psi, steer, u) -> list[Prim]:
    """The car at (x, y) heading psi with front-wheel steer, from the design fractions u = [mu0, C_Sf, C_Sr, F_drive, lr_frac]."""
    R = rot_axis([0, 0, 1], psi)
    c = np.array([x, y, 0.0])
    W = lambda p: c + R @ np.asarray(p, float)
    hl, hw = CAR_L / 2, CAR_W / 2
    body = grip_rgba(u[0])
    P = [Prim("box", [hl * 0.94, hw * 0.62, 0.022], W([0, 0, 0.055]), R=R, rgba=body, mat="paint"),
         Prim("box", [hl * 0.20, hw * 0.55, 0.014], W([hl * 0.80, 0, 0.050]), R=R, rgba=body, mat="paint"),
         Prim("box", [0.012, hw * 0.92, 0.006], W([hl * 1.0, 0, 0.040]), R=R, rgba=C_DARK, mat="metal"),
         Prim("box", [hl * 0.24, hw * 0.42, 0.024], W([hl * 0.05, 0, 0.098]), R=R, rgba=C_DARK, mat="glass"),
         Prim("box", [0.028, hw * 0.98, 0.006], W([-hl * 0.95, 0, 0.165]), R=R, rgba=C_DARK, mat="metal")]
    P += [Prim("box", [0.006, 0.006, 0.035], W([-hl * 0.92, sy * hw * 0.55, 0.128]), R=R, rgba=C_STEEL, mat="steel") for sy in (-1, 1)]
    eh = engine_half(u[3])
    ex = -hl * 0.42
    P += [Prim("box", eh, W([ex, 0, 0.077 + eh[2]]), R=R, rgba=(0.20, 0.21, 0.24, 1), mat="metal"),
          Prim("cyl", [0.45 * eh[1], 0.006], W([ex, 0, 0.077 + 2 * eh[2] + 0.006]), R=R, rgba=C_INTAKE, mat="glow")]
    P += [Prim("box", [0.028, 0.016, 0.016], W([ballast_x(u[4]), sy * (hw * 0.62 + 0.016), 0.05]), R=R, rgba=C_BALLAST, mat="metal") for sy in (-1, 1)]
    for ax, ui, st in ((AXLE_F, u[1], steer), (AXLE_R, u[2], 0.0)):
        tw = tyre_half_width(ui)
        Rw = R @ rot_axis([0, 0, 1], st) @ RX90
        for sy in (-1, 1):
            p = W([ax, sy * (hw * 0.96 + tw - 0.02), WHEEL_R])
            P += [Prim("cyl", [WHEEL_R, tw], p, R=Rw, rgba=C_TYRE, mat="rubber"), Prim("cyl", [WHEEL_R * 0.55, tw + 0.002], p, R=Rw, rgba=C_STEEL, mat="steel")]
    return P


N_CAR = {"box": 13, "cyl": 10}


class TrackScene3D:
    """Filament view of one Racing copy. ``render(x, y, psi, steer, design)`` -> (H, W, 3) uint8."""

    def __init__(self, track, low, high, width: int = 1280, height: int = 720):
        wall = np.asarray(track.occ_map) == 0.0
        self.walls = wall_prims(wall, float(track.resolution), float(track.ox), float(track.oy))
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        counts = {"box": len(self.walls) + N_CAR["box"], "cyl": N_CAR["cyl"]}
        self.scene = PrimScene(counts, width, height, center=(0, 0, 0), radius=2.0, fovy=40.0, floor_rgba=NAVY, sky=([0.80, 0.82, 0.88], [0.55, 0.60, 0.72]))
        M = self.scene.model
        self._key = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_LIGHT, "studio_key")
        self._key_off = M.light_pos[self._key].copy()                         # key light rides with the car (shadow map stays dense)

    def render(self, x, y, psi, steer, design) -> np.ndarray:
        u = design_u(design, self.low, self.high)
        self.scene.model.light_pos[self._key] = self._key_off + np.array([x, y, 0.0])
        cam = dict(lookat=[x, y, 0.08], azimuth=math.degrees(psi), **CAM)
        return self.scene.render(self.walls + car_prims(x, y, psi, steer, u), cam)

    def close(self) -> None:
        self.scene.close()
