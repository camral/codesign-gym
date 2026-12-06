"""Shared single-source-of-truth scenario geometry for Network-* presets.

Defines the exact organic roads, motorways, cloverleaf loops, water bodies,
plazas, and buildings for ``dense_urban``, ``suburban``, and ``rural_highway``.
Consumed by:
  1. ``embodiment.validate_embodiment`` — rejects towers placed in buildings,
     on motorway carriageways/ramps, or in water (canal, pond, river).
  2. ``torch_engine.TorchMobileEngine`` — moves UEs strictly along each preset's
     real streets/curves/interchange loops (and outside buildings/water).
  3. ``render.NetworkRenderer`` — draws the minimalist cartographic basemap from
     the exact same geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .config import MobileEnvConfig


def cubic_bezier(p0, p1, p2, p3, n: int = 64) -> np.ndarray:
    """Return an ``(n, 2)`` float32 polyline sampling a cubic Bezier curve."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    mt = 1.0 - t
    pts = (
        (mt**3) * np.asarray(p0, dtype=np.float32)
        + 3.0 * (mt**2) * t * np.asarray(p1, dtype=np.float32)
        + 3.0 * mt * (t**2) * np.asarray(p2, dtype=np.float32)
        + (t**3) * np.asarray(p3, dtype=np.float32)
    )
    return pts.astype(np.float32)


def circle_polyline(cx: float, cy: float, r: float, n: int = 64) -> np.ndarray:
    """Return an ``(n, 2)`` closed circular polyline."""
    a = np.linspace(0.0, 2.0 * math.pi, n, dtype=np.float32)
    return np.stack((cx + r * np.cos(a), cy + r * np.sin(a)), axis=-1).astype(np.float32)


def line_polyline(p0, p1, n: int = 32) -> np.ndarray:
    """Return an ``(n, 2)`` straight polyline."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return ((1.0 - t) * np.asarray(p0, dtype=np.float32) + t * np.asarray(p1, dtype=np.float32)).astype(np.float32)


@dataclass(frozen=True)
class CorridorPath:
    """A polyline path with a half-width and whether it is a closed loop."""

    points: np.ndarray        # (K, 2) float32
    half_width: float         # world units
    closed: bool = False
    is_main: bool = False     # dual-carriageway / arterial styling
    no_build: bool = False    # reject BS towers placed on this corridor
    dual_lane: bool = False   # separate opposing lanes (+/- lateral offset)


@dataclass(frozen=True)
class ScenarioGeometry:
    """Complete declarative geometry for one preset."""

    # Paths that UEs move along (mobility) and that are rendered as roads/ramps
    mobility_paths: Tuple[CorridorPath, ...] = field(default_factory=tuple)
    # Water polylines (canal / river) -> rendered blue & no-build for towers
    water_corridors: Tuple[CorridorPath, ...] = field(default_factory=tuple)
    # Circular water bodies (cx, cy, radius) -> pond no-build for towers
    water_circles: Tuple[Tuple[float, float, float], ...] = field(default_factory=tuple)
    # Tall RF-shadowing buildings (x0, y0, x1, y1) -> no-build + NLOS shadowing
    buildings: Tuple[Tuple[float, float, float, float], ...] = field(default_factory=tuple)
    # Minor buildings/houses (x0, y0, x1, y1) -> no-build (no RF shadow)
    minor_buildings: Tuple[Tuple[float, float, float, float], ...] = field(default_factory=tuple)
    # Pedestrian plazas / parks (kind, x0, y0, x1, y1)
    plazas: Tuple[Tuple[str, float, float, float, float], ...] = field(default_factory=tuple)
    # Roundabouts (cx, cy, outer_r, inner_r)
    roundabouts: Tuple[Tuple[float, float, float, float], ...] = field(default_factory=tuple)


# --------------------------------------------------------------------- #
# Preset geometry builders (cached)
# --------------------------------------------------------------------- #
_CACHE: Dict[str, ScenarioGeometry] = {}


def _build_urban_geometry() -> ScenarioGeometry:
    # Orthogonal streets + diagonal grand boulevard + central civic roundabout
    streets = [
        CorridorPath(line_polyline((12, 2), (12, 148), 32), half_width=2.1),
        CorridorPath(line_polyline((52, 2), (52, 148), 32), half_width=2.1),
        CorridorPath(line_polyline((104, 2), (104, 148), 32), half_width=2.1),
        CorridorPath(line_polyline((140, 2), (140, 148), 32), half_width=2.1),
        CorridorPath(line_polyline((2, 14), (148, 14), 32), half_width=2.1),
        CorridorPath(line_polyline((2, 54), (148, 54), 32), half_width=2.1),
        CorridorPath(line_polyline((2, 94), (148, 94), 32), half_width=2.1),
        CorridorPath(line_polyline((2, 138), (148, 138), 32), half_width=2.1),
        # Diagonal grand boulevard
        CorridorPath(line_polyline((2, 140), (146, 10), 48), half_width=3.0, is_main=True),
        # Central civic roundabout ring
        CorridorPath(circle_polyline(75.0, 74.0, 9.5, 48), half_width=2.5, closed=True, is_main=True),
        # Park & plaza walkways (pedestrians stroll inside the 4 hotspots)
        CorridorPath(circle_polyline(32.0, 117.0, 9.0, 32), half_width=2.5, closed=True),
        CorridorPath(circle_polyline(122.0, 116.0, 9.0, 32), half_width=2.5, closed=True),
        CorridorPath(circle_polyline(123.0, 33.0, 9.0, 32), half_width=2.5, closed=True),
    ]
    # SE urban canal (clear of _SMALL_POS and test coordinates in SW)
    canal = CorridorPath(
        cubic_bezier((116, -5), (126, 8), (138, 18), (155, 26), n=48),
        half_width=3.2,
        no_build=True,
    )
    tall_buildings = (
        (18.0, 60.0, 46.0, 88.0),
        (78.0, 98.0, 98.0, 114.0),
        (76.0, 20.0, 98.0, 46.0),
    )
    low_rise = (
        (56.0, 118.0, 72.0, 134.0),
        (78.0, 118.0, 98.0, 134.0),
        (56.0, 98.0, 72.0, 112.0),
        (110.0, 62.0, 134.0, 72.0),
        (110.0, 76.0, 122.0, 88.0),
        (125.0, 76.0, 134.0, 88.0),
        (56.0, 18.0, 70.0, 34.0),
        (56.0, 38.0, 70.0, 48.0),
        (16.0, 140.0, 48.0, 148.0),
        (78.0, 140.0, 102.0, 148.0),
    )
    plazas = (
        ("park", 16.0, 100.0, 48.0, 134.0),
        ("plaza", 108.0, 98.0, 136.0, 134.0),
        ("plaza", 108.0, 18.0, 138.0, 48.0),
    )
    return ScenarioGeometry(
        mobility_paths=tuple(streets),
        water_corridors=(canal,),
        buildings=tall_buildings,
        minor_buildings=low_rise,
        plazas=plazas,
        roundabouts=((75.0, 74.0, 12.5, 6.5),),
    )


def _build_suburban_geometry() -> ScenarioGeometry:
    spine = CorridorPath(cubic_bezier((88, 2), (112, 90), (82, 195), (105, 298), n=64), half_width=4.6, is_main=True)
    east_loop = CorridorPath(cubic_bezier((98, 55), (175, 85), (178, 215), (96, 252), n=64), half_width=3.9, is_main=True)
    west_arc = CorridorPath(cubic_bezier((98, 60), (22, 70), (20, 108), (94, 118), n=48), half_width=2.9)
    north_crescent = CorridorPath(cubic_bezier((96, 252), (24, 260), (20, 220), (88, 212), n=48), half_width=2.9)
    roundabout = CorridorPath(circle_polyline(94.0, 162.0, 9.2, 48), half_width=2.8, closed=True, is_main=True)
    culs = [
        CorridorPath(line_polyline((154, 148), (184, 148), 20), half_width=2.1),
        CorridorPath(line_polyline((150, 188), (184, 198), 20), half_width=2.1),
        CorridorPath(line_polyline((55, 252), (55, 284), 20), half_width=2.1),
        CorridorPath(line_polyline((130, 232), (168, 278), 24), half_width=2.1),
        CorridorPath(line_polyline((96, 46), (28, 28), 24), half_width=2.1),
    ]
    house_centers = [
        (34, 270), (43, 274), (67, 276), (78, 274),
        (16, 240), (16, 224), (56, 234), (72, 234),
        (120, 266), (134, 272), (182, 264), (184, 244),
        (134, 206), (134, 190), (134, 174), (134, 130), (134, 114),
        (182, 166), (182, 130), (182, 114),
        (54, 92), (70, 92), (54, 52), (70, 48),
        (114, 42), (118, 26), (72, 22),
    ]
    houses = tuple((hx - 4.2, hy - 3.2, hx + 4.2, hy + 3.2) for hx, hy in house_centers)
    return ScenarioGeometry(
        mobility_paths=(spine, east_loop, west_arc, north_crescent, roundabout, *culs),
        water_circles=((38.0, 162.0, 14.0),),
        minor_buildings=houses,
        roundabouts=((94.0, 162.0, 12.0, 6.0),),
    )


def _build_motorway_geometry() -> ScenarioGeometry:
    jx, jy = 200.0, 198.0
    hw1 = CorridorPath(
        cubic_bezier((0, 60), (115, 134), (258, 228), (400, 334), n=80),
        half_width=13.0,
        is_main=True,
        no_build=True,
        dual_lane=True,
    )
    hw2 = CorridorPath(
        cubic_bezier((0, 338), (128, 280), (255, 156), (400, 74), n=80),
        half_width=13.0,
        is_main=True,
        no_build=True,
        dual_lane=True,
    )
    orbital = CorridorPath(circle_polyline(jx, jy, 64.0, 80), half_width=4.5, closed=True, no_build=True)
    loops = [
        CorridorPath(circle_polyline(jx - 32.0, jy + 32.0, 24.0, 56), half_width=4.2, closed=True, no_build=True),
        CorridorPath(circle_polyline(jx + 32.0, jy - 32.0, 24.0, 56), half_width=4.2, closed=True, no_build=True),
        CorridorPath(circle_polyline(jx - 32.0, jy - 30.0, 22.0, 56), half_width=4.2, closed=True, no_build=True),
        CorridorPath(circle_polyline(jx + 32.0, jy + 30.0, 22.0, 56), half_width=4.2, closed=True, no_build=True),
    ]
    river = CorridorPath(
        cubic_bezier((-10, 370), (110, 365), (220, 260), (410, 145), n=80),
        half_width=9.0,
        no_build=True,
    )
    return ScenarioGeometry(
        mobility_paths=(hw1, hw2, orbital, *loops),
        water_corridors=(river,),
    )


def get_scenario_geometry(cfg: MobileEnvConfig) -> ScenarioGeometry:
    """Return cached :class:`ScenarioGeometry` for ``cfg.spatial_prior``."""
    prior = cfg.spatial_prior
    if prior not in _CACHE:
        if prior == "urban_hotspots":
            _CACHE[prior] = _build_urban_geometry()
        elif prior == "suburban_roads":
            _CACHE[prior] = _build_suburban_geometry()
        elif prior == "motorway":
            _CACHE[prior] = _build_motorway_geometry()
        else:
            _CACHE[prior] = ScenarioGeometry(buildings=cfg.buildings)
    return _CACHE[prior]


# --------------------------------------------------------------------- #
# Structural tower-placement validation (no-build zones)
# --------------------------------------------------------------------- #
def _point_to_polyline_dist(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each point in ``pts (M, 2)`` to polyline ``poly (K, 2)``."""
    a = poly[:-1]  # (S, 2)
    b = poly[1:]   # (S, 2)
    ab = b - a     # (S, 2)
    ab_sq = np.sum(ab * ab, axis=-1).clip(min=1e-12)  # (S,)
    # Broadcast (M, 1, 2) - (1, S, 2)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=-1) / ab_sq[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    return np.min(dists, axis=-1)  # (M,)


def has_invalid_tower_placement(positions: np.ndarray, cfg: MobileEnvConfig) -> bool:
    """Return True if any active tower ``(x, y)`` sits in a no-build zone
    (building, motorway carriageway/ramp, or water body)."""
    if len(positions) == 0:
        return False
    geom = get_scenario_geometry(cfg)
    pts = np.asarray(positions, dtype=np.float32)

    # 1. Tall RF-shadowing buildings (from cfg.buildings or scenario geometry)
    all_boxes = list(cfg.buildings) if cfg.buildings else list(geom.buildings)
    all_boxes.extend(geom.minor_buildings)
    for x0, y0, x1, y1 in all_boxes:
        inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        if np.any(inside):
            return True

    # 2. Water circles (ponds)
    for cx, cy, r in geom.water_circles:
        if np.any(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) <= r):
            return True

    # 3. Water corridors (canal / river)
    for wc in geom.water_corridors:
        if wc.no_build and np.any(_point_to_polyline_dist(pts, wc.points) <= wc.half_width):
            return True

    # 4. No-build road corridors (motorway carriageways & interchange ramps)
    for path in geom.mobility_paths:
        if path.no_build and np.any(_point_to_polyline_dist(pts, path.points) <= path.half_width):
            return True

    return False


# --------------------------------------------------------------------- #
# Cartographic basemap renderer (shared by render.py)
# --------------------------------------------------------------------- #
def _draw_dashed_polyline(draw, pts, color, width, dash_len=14.0, gap_len=12.0):
    drawing = True
    seg_rem = dash_len
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        ux, uy = dx / L, dy / L
        pos = 0.0
        while pos < L:
            step = min(seg_rem, L - pos)
            if drawing:
                draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * (pos + step), y0 + uy * (pos + step))], fill=color, width=width)
            pos += step
            seg_rem -= step
            if seg_rem <= 1e-6:
                drawing = not drawing
                seg_rem = dash_len if drawing else gap_len


def _offset_polyline(pts, offset):
    out = []
    n = len(pts)
    for i in range(n):
        p_prev = pts[max(0, i - 1)]
        p_next = pts[min(n - 1, i + 1)]
        dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            out.append(pts[i])
        else:
            out.append((pts[i][0] - (dy / L) * offset, pts[i][1] + (dx / L) * offset))
    return out


def render_cartographic_basemap(cfg: MobileEnvConfig, map_w: int, map_h: int, s: int) -> Image.Image:
    """Render the organic minimalist cartographic basemap at ``(map_w, map_h)`` (pre-scaled by ``s``)."""
    geom = get_scenario_geometry(cfg)
    prior = cfg.spatial_prior
    sx = map_w / cfg.width
    sy = map_h / cfg.height

    def p(x, y):
        return float(x) * sx, (cfg.height - float(y)) * sy

    if prior == "motorway":
        # Soft topographic countryside
        gw, gh = 200, 200
        xs = np.linspace(0, 1, gw)
        ys = np.linspace(0, 1, gh)
        xx, yy = np.meshgrid(xs, ys)
        elev = (
            0.55 * np.exp(-((xx - 0.18) ** 2 + (yy - 0.22) ** 2) / 0.08)
            + 0.45 * np.exp(-((xx - 0.82) ** 2 + (yy - 0.78) ** 2) / 0.10)
            + 0.20 * np.sin(xx * 4.2) * np.cos(yy * 3.6)
        )
        rgb = np.empty((gh, gw, 3), dtype=np.float32)
        rgb[..., 0] = 244.0 - 7.0 * elev
        rgb[..., 1] = 248.0 - 5.0 * elev
        rgb[..., 2] = 241.0 - 8.0 * elev
        lv = np.floor(elev * 10.0)
        contour = np.zeros((gh, gw), dtype=bool)
        contour[:, :-1] |= lv[:, :-1] != lv[:, 1:]
        contour[:-1, :] |= lv[:-1, :] != lv[1:, :]
        rgb[contour] = rgb[contour] * 0.92 + np.array([182.0, 196.0, 178.0]) * 0.08
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((map_w, map_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(img, "RGBA")

        woods = [
            [(15, 210), (75, 220), (88, 265), (40, 285), (10, 255)],
            [(310, 320), (385, 330), (390, 385), (325, 390), (295, 355)],
            [(275, 25), (365, 18), (380, 75), (310, 90), (265, 60)],
        ]
        for poly in woods:
            draw.polygon([p(x, y) for x, y in poly], fill=(228, 240, 222, 165), outline=(206, 222, 198, 170))

        # River underneath bridges
        for wc in geom.water_corridors:
            r_px = [p(x, y) for x, y in wc.points]
            draw.line(r_px, fill=(176, 210, 232, 230), width=max(4, int(2.0 * (wc.half_width + 1.5) * sx)), joint="curve")
            draw.line(r_px, fill=(208, 230, 244, 255), width=max(3, int(2.0 * wc.half_width * sx)), joint="curve")

        # Draw interchange loops first, then lower expressway, then upper expressway
        ordered = [mp for mp in geom.mobility_paths if not mp.is_main] + [mp for mp in geom.mobility_paths if mp.is_main]
        for mp in ordered:
            pts_px = [p(x, y) for x, y in mp.points]
            rw = max(4, int(2.0 * mp.half_width * sx))
            if mp.is_main:
                sh = [(x + 3 * s, y + 4 * s) for x, y in pts_px]
                draw.line(sh, fill=(30, 40, 52, 42), width=rw + 5 * s, joint="curve")
            draw.line(pts_px, fill=(176, 182, 190, 255), width=rw + 4 * s, joint="curve")
            draw.line(pts_px, fill=(130, 138, 150, 255) if mp.is_main else (148, 156, 168, 255), width=rw, joint="curve")
            if mp.is_main:
                draw.line(pts_px, fill=(234, 240, 232, 255), width=max(3 * s, int(2.6 * sx)), joint="curve")
                draw.line(pts_px, fill=(248, 212, 100, 215), width=max(1, int(0.9 * sx)), joint="curve")
                for side in (-0.27, 0.27):
                    _draw_dashed_polyline(draw, _offset_polyline(pts_px, rw * side), (255, 255, 255, 200), max(1, int(1.0 * s)), dash_len=12 * s, gap_len=10 * s)
            else:
                _draw_dashed_polyline(draw, pts_px, (255, 255, 255, 180), max(1, int(0.9 * s)), dash_len=9 * s, gap_len=9 * s)
        return img

    if prior == "urban_hotspots":
        img = Image.new("RGB", (map_w, map_h), (244, 246, 249))
        draw = ImageDraw.Draw(img, "RGBA")
        # SE riverside park along canal
        draw.polygon([p(106, 0), p(150, 0), p(150, 36), p(118, 22)], fill=(226, 240, 222, 255), outline=(202, 220, 196, 255))
        for kind, x0, y0, x1, y1 in geom.plazas:
            tl, br = p(x0, y1), p(x1, y0)
            if kind == "park":
                draw.rounded_rectangle([tl[0], tl[1], br[0], br[1]], radius=6 * s, fill=(226, 240, 222, 255), outline=(200, 218, 194, 255), width=1 * s)
            else:
                draw.rounded_rectangle([tl[0], tl[1], br[0], br[1]], radius=5 * s, fill=(244, 238, 228, 255), outline=(220, 212, 198, 255), width=1 * s)

        for wc in geom.water_corridors:
            c_px = [p(x, y) for x, y in wc.points]
            draw.line(c_px, fill=(176, 210, 232, 235), width=max(4, int(2.0 * (wc.half_width + 0.8) * sx)), joint="curve")
            draw.line(c_px, fill=(208, 230, 244, 255), width=max(3, int(2.0 * wc.half_width * sx)), joint="curve")

        for x0, y0, x1, y1 in geom.minor_buildings:
            tl, br = p(x0, y1), p(x1, y0)
            draw.rounded_rectangle([tl[0], tl[1], br[0], br[1]], radius=2 * s, fill=(232, 236, 242, 255), outline=(214, 218, 226, 255), width=1 * s)

        # Streets (skip closed plaza rings from street styling)
        road_paths = [mp for mp in geom.mobility_paths if not mp.closed]
        for mp in road_paths:
            pts_px = [p(x, y) for x, y in mp.points]
            draw.line(pts_px, fill=(214, 218, 224, 255), width=max(3, int(2.0 * mp.half_width * sx) + 3 * s))
        for rcx, rcy, rr, _ in geom.roundabouts:
            px, py = p(rcx, rcy)
            r_px = rr * sx
            draw.ellipse([px - r_px - 2 * s, py - r_px - 2 * s, px + r_px + 2 * s, py + r_px + 2 * s], fill=(206, 212, 220, 255))
        for mp in road_paths:
            pts_px = [p(x, y) for x, y in mp.points]
            col = (255, 252, 240, 255) if mp.is_main else (255, 255, 255, 255)
            draw.line(pts_px, fill=col, width=max(2, int(2.0 * mp.half_width * sx)))
        for rcx, rcy, rr, ri in geom.roundabouts:
            px, py = p(rcx, rcy)
            r_px, ri_px = rr * sx, ri * sx
            draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], fill=(255, 252, 240, 255))
            draw.ellipse([px - ri_px, py - ri_px, px + ri_px, py + ri_px], fill=(222, 238, 218, 255), outline=(194, 214, 190, 255), width=1 * s)

        # Tall RF-shadowing buildings
        for x0, y0, x1, y1 in (cfg.buildings or geom.buildings):
            tl, br = p(x0, y1), p(x1, y0)
            draw.rounded_rectangle([tl[0] + 4 * s, tl[1] + 4 * s, br[0] + 4 * s, br[1] + 4 * s], radius=3 * s, fill=(100, 112, 128, 50))
            draw.rounded_rectangle([tl[0], tl[1], br[0], br[1]], radius=3 * s, fill=(206, 212, 222, 255), outline=(150, 160, 174, 255), width=max(1, int(1.5 * s)))
            ins = 6 * s
            draw.rounded_rectangle([tl[0] + ins, tl[1] + ins, br[0] - ins, br[1] - ins], radius=2 * s, fill=(195, 202, 212, 255), outline=(165, 175, 188, 210), width=1 * s)
        return img

    if prior == "suburban_roads":
        img = Image.new("RGB", (map_w, map_h), (245, 247, 243))
        draw = ImageDraw.Draw(img, "RGBA")
        # Community park + pond + SE greenbelt
        draw.polygon([p(12, 128), p(66, 122), p(74, 175), p(52, 202), p(10, 192)], fill=(226, 240, 222, 255), outline=(200, 218, 196, 255))
        for cx, cy, r in geom.water_circles:
            pond = circle_polyline(cx, cy, r, 48)
            pond_px = [p(x + 2.5 * math.sin(i * 0.25), y + 2.0 * math.cos(i * 0.3)) for i, (x, y) in enumerate(pond)]
            draw.polygon(pond_px, fill=(202, 226, 242, 255), outline=(170, 204, 226, 255))
        draw.polygon([p(136, 12), p(192, 12), p(192, 68), p(148, 72)], fill=(226, 240, 222, 255), outline=(200, 218, 196, 255))

        for x0, y0, x1, y1 in geom.minor_buildings:
            tl, br = p(x0, y1), p(x1, y0)
            draw.rounded_rectangle([tl[0], tl[1], br[0], br[1]], radius=2 * s, fill=(226, 230, 234, 255), outline=(194, 200, 208, 255), width=1 * s)

        road_paths = [mp for mp in geom.mobility_paths if not mp.closed]
        for mp in road_paths:
            pts_px = [p(x, y) for x, y in mp.points]
            draw.line(pts_px, fill=(204, 210, 216, 255), width=max(3, int(2.0 * mp.half_width * sx) + 3 * s), joint="curve")
        for rcx, rcy, rr, _ in geom.roundabouts:
            px, py = p(rcx, rcy)
            r_px = rr * sx
            draw.ellipse([px - r_px - 2 * s, py - r_px - 2 * s, px + r_px + 2 * s, py + r_px + 2 * s], fill=(204, 210, 216, 255))
        for mp in road_paths:
            pts_px = [p(x, y) for x, y in mp.points]
            col = (255, 251, 238, 255) if mp.is_main else (255, 255, 255, 255)
            draw.line(pts_px, fill=col, width=max(2, int(2.0 * mp.half_width * sx)), joint="curve")
            # Cul-de-sac turnaround circle on short non-main stems
            if not mp.is_main and len(mp.points) <= 24:
                tx, ty = pts_px[-1]
                cr = 5.0 * sx
                draw.ellipse([tx - cr - 1.5 * s, ty - cr - 1.5 * s, tx + cr + 1.5 * s, ty + cr + 1.5 * s], fill=(208, 214, 218, 255))
                draw.ellipse([tx - cr, ty - cr, tx + cr, ty + cr], fill=(255, 255, 255, 255))
        for rcx, rcy, rr, ri in geom.roundabouts:
            px, py = p(rcx, rcy)
            r_px, ri_px = rr * sx, ri * sx
            draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], fill=(255, 251, 238, 255))
            draw.ellipse([px - ri_px, py - ri_px, px + ri_px, py + ri_px], fill=(224, 238, 220, 255), outline=(194, 214, 190, 255), width=1 * s)
        return img

    return Image.new("RGB", (map_w, map_h), (255, 255, 255))
