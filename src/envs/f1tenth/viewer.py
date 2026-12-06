"""A faithful, fast reproduction of the canonical f1tenth_gym viewer.

f1tenth_gym_jax ships only a web dashboard, and the original ``f110_gym`` pyglet renderer
cannot run alongside our numpy-2 / JAX stack (it pins numpy<=1.22, gym 0.19, numba, and
pyglet<1.5 -- which cannot even open an OpenGL context on modern macOS). So we redraw the
classic look ourselves from the same data, matching its exact palette and geometry:

  - background  RGB (9, 32, 87)     -- dark navy (``glClearColor`` in f110_gym/rendering.py)
  - wall points RGB (183, 193, 222) -- occupied map cells (``map_img == 0``)
  - ego car     RGB (172, 97, 185)  -- a ``0.58 x 0.31`` m oriented rectangle (``get_vertices``)
  - a zoom-follow camera centred on the car.

Speed: the whole track is rasterised to a static navy+walls image **once**; each frame just
crops the follow window and paints the car + trail with PIL -- no per-frame matplotlib, so the
live view runs at tens of fps.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

NAVY = (9, 32, 87)
LAVENDER = (183, 193, 222)
EGO = (172, 97, 185)
EGO_OUTLINE = (112, 54, 126)
EGO_CABIN = (40, 28, 66)
EGO_WHEEL = (24, 28, 44)
EGO_NOSE = (232, 220, 245)
TRAIL = (150, 80, 165)
HUD_BG = (6, 20, 58, 195)
HUD_BORDER = (110, 130, 175, 110)
HUD_TEXT = (235, 240, 250)
CAR_LENGTH, CAR_WIDTH = 0.58, 0.31


def _load_font(size: int):
    from PIL import ImageFont

    candidates = (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "DejaVuSans.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _transform_pts(local_pts: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local_pts @ R.T + (x, y)


def _car_corners(x: float, y: float, theta: float) -> np.ndarray:
    c = np.array([[CAR_LENGTH / 2, CAR_WIDTH / 2], [CAR_LENGTH / 2, -CAR_WIDTH / 2],
                  [-CAR_LENGTH / 2, -CAR_WIDTH / 2], [-CAR_LENGTH / 2, CAR_WIDTH / 2]])
    return _transform_pts(c, x, y, theta)


# Local-frame car geometry (metres; +x is forward, +y is left)
_HL, _HW = CAR_LENGTH / 2.0, CAR_WIDTH / 2.0
_CHASSIS_LOCAL = np.array([
    [_HL, _HW * 0.62],
    [_HL * 0.55, _HW],
    [-_HL * 0.88, _HW],
    [-_HL, _HW * 0.78],
    [-_HL, -_HW * 0.78],
    [-_HL * 0.88, -_HW],
    [_HL * 0.55, -_HW],
    [_HL, -_HW * 0.62],
], dtype=np.float64)
_CABIN_LOCAL = np.array([
    [_HL * 0.28, _HW * 0.56],
    [-_HL * 0.48, _HW * 0.50],
    [-_HL * 0.48, -_HW * 0.50],
    [_HL * 0.28, -_HW * 0.56],
], dtype=np.float64)
_NOSE_LOCAL = np.array([
    [_HL * 0.98, _HW * 0.52],
    [_HL * 0.78, _HW * 0.64],
    [_HL * 0.78, -_HW * 0.64],
    [_HL * 0.98, -_HW * 0.52],
], dtype=np.float64)
_WHEEL_CENTERS = (
    (_HL * 0.58, _HW * 0.96),
    (_HL * 0.58, -_HW * 0.96),
    (-_HL * 0.56, _HW * 0.96),
    (-_HL * 0.56, -_HW * 0.96),
)
_WL, _WW = 0.125, 0.055
_WHEEL_BASE = np.array([
    [_WL / 2, _WW / 2],
    [_WL / 2, -_WW / 2],
    [-_WL / 2, -_WW / 2],
    [-_WL / 2, _WW / 2],
], dtype=np.float64)


class CanonicalViewer:
    """Fast rasterised f1tenth track view: static walls + a zoom-follow crop with the car."""

    def __init__(self, track, zoom: float = 10.0, ppm: int = 42, out_px: int = 840):
        self._ppm = int(ppm)                       # pixels per metre
        self._zoom = float(zoom)                   # half-window in metres
        self._out = int(out_px)
        self._half = int(round(self._zoom * self._ppm))   # crop half-size in px
        self._font = _load_font(max(13, int(round(self._out * 0.021))))

        occ = np.asarray(track.occ_map)
        res, ox, oy = float(track.resolution), float(track.ox), float(track.oy)
        rows, cols = np.where(occ == 0.0)
        wx = ox + cols * res
        wy = oy + rows * res
        self._xmin, self._ymax = float(wx.min()), float(wy.max())

        w = int((wx.max() - self._xmin) * self._ppm) + 1
        h = int((self._ymax - wy.min()) * self._ppm) + 1
        pad = self._half
        # static canvas (padded so a follow crop is always in bounds for on-track cars)
        img = np.empty((h + 2 * pad, w + 2 * pad, 3), np.uint8)
        img[:] = NAVY
        px = ((wx - self._xmin) * self._ppm).astype(int) + pad
        py = ((self._ymax - wy) * self._ppm).astype(int) + pad
        r_wall = max(1, int(round(res * self._ppm * 0.65)))
        for dx in range(-r_wall, r_wall + 1):
            for dy in range(-r_wall, r_wall + 1):
                img[np.clip(py + dy, 0, img.shape[0] - 1), np.clip(px + dx, 0, img.shape[1] - 1)] = LAVENDER
        self._img = img
        self._pad = pad

    def _to_px(self, x: float, y: float) -> Tuple[float, float]:
        return ((x - self._xmin) * self._ppm) + self._pad, ((self._ymax - y) * self._ppm) + self._pad

    def _pts_to_crop(self, world_pts: np.ndarray, x0: int, y0: int) -> List[Tuple[float, float]]:
        px = (world_pts[:, 0] - self._xmin) * self._ppm + self._pad - x0
        py = (self._ymax - world_pts[:, 1]) * self._ppm + self._pad - y0
        return list(zip(px.tolist(), py.tolist()))

    def _safe_crop(self, x0: int, y0: int) -> np.ndarray:
        """Extract a ``(2*half, 2*half, 3)`` crop, safely padding with NAVY if out of bounds."""
        size = 2 * self._half
        H, W = self._img.shape[:2]
        if 0 <= x0 and x0 + size <= W and 0 <= y0 and y0 + size <= H:
            return self._img[y0:y0 + size, x0:x0 + size].copy()
        crop = np.empty((size, size, 3), dtype=np.uint8)
        crop[:] = NAVY
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x0 + size), min(H, y0 + size)
        if sx0 < sx1 and sy0 < sy1:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self._img[sy0:sy1, sx0:sx1]
        return crop

    def frame(self, x: float, y: float, theta: float, lines: Optional[List[str]] = None,
              trail: Optional[np.ndarray] = None) -> np.ndarray:
        from PIL import Image, ImageDraw

        cxp, cyp = self._to_px(x, y)
        x0, y0 = int(round(cxp)) - self._half, int(round(cyp)) - self._half
        im = Image.fromarray(self._safe_crop(x0, y0))
        draw = ImageDraw.Draw(im)

        if trail is not None and len(trail) > 1:
            pts = self._pts_to_crop(np.asarray(trail, dtype=np.float64), x0, y0)
            draw.line(pts, fill=TRAIL, width=max(2, int(round(self._ppm * 0.08))), joint="curve")

        # Wheels underneath chassis
        for wx_l, wy_l in _WHEEL_CENTERS:
            w_world = _transform_pts(_WHEEL_BASE + (wx_l, wy_l), x, y, theta)
            draw.polygon(self._pts_to_crop(w_world, x0, y0), fill=EGO_WHEEL)

        # Tapered canonical-purple chassis + subtle outline, cabin, and front nose accent
        chassis = self._pts_to_crop(_transform_pts(_CHASSIS_LOCAL, x, y, theta), x0, y0)
        draw.polygon(chassis, fill=EGO, outline=EGO_OUTLINE)
        cabin = self._pts_to_crop(_transform_pts(_CABIN_LOCAL, x, y, theta), x0, y0)
        draw.polygon(cabin, fill=EGO_CABIN)
        nose = self._pts_to_crop(_transform_pts(_NOSE_LOCAL, x, y, theta), x0, y0)
        draw.polygon(nose, fill=EGO_NOSE)

        if lines:
            text = "\n".join(lines)
            spacing = 5
            pad_x, pad_y = 12, 9
            margin = 14
            bbox = draw.multiline_textbbox((0, 0), text, font=self._font, spacing=spacing)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            bw, bh = int(tw + 2 * pad_x), int(th + 2 * pad_y)
            # Composite translucent dark-navy backing only over the small HUD region
            box = (margin, margin, min(im.width, margin + bw), min(im.height, margin + bh))
            region = im.crop(box).convert("RGBA")
            overlay = Image.new("RGBA", region.size, (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)
            odraw.rounded_rectangle(
                (0, 0, region.width - 1, region.height - 1),
                radius=8,
                fill=HUD_BG,
                outline=HUD_BORDER,
                width=1,
            )
            im.paste(Image.alpha_composite(region, overlay).convert("RGB"), (box[0], box[1]))
            draw = ImageDraw.Draw(im)
            draw.multiline_text(
                (margin + pad_x - bbox[0], margin + pad_y - bbox[1]),
                text,
                fill=HUD_TEXT,
                font=self._font,
                spacing=spacing,
            )

        if im.size != (self._out, self._out):
            im = im.resize((self._out, self._out), Image.Resampling.LANCZOS)
        return np.asarray(im)
