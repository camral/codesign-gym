"""High-resolution Pillow renderer for LQStructure-* (Option 3 + Live Scientific Plots).

Draws the wall-anchored mass-spring-damper chain on a horizontal guide rail with
roller wheels, parallel springs (thickness = stiffness k) and dashpot dampers
(fluid shading = damping c), per-link k/c annotations, equilibrium ticks,
horizontal live applied-force vectors u_i, and two live scientific traces
underneath (mass displacements q_i(t) and quadratic stage cost).
"""

from __future__ import annotations

import math
import os
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import LQConfig

_TRACE_COLORS = (
    (209, 73, 91),
    (61, 90, 128),
    (42, 157, 143),
    (224, 159, 62),
    (148, 103, 189),
    (231, 111, 81),
    (38, 70, 83),
    (106, 153, 78),
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    try:
        import matplotlib
        fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates.insert(0, os.path.join(matplotlib.get_data_path(), "fonts", "ttf", fname))
    except Exception:
        pass
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover
        return ImageFont.load_default()


def _draw_spring(draw: ImageDraw.ImageDraw, x0: float, x1: float, y: float, amp: float, coils: int, color, width: int) -> None:
    lead = min(14.0, max(2.0, (x1 - x0) * 0.14))
    sx0, sx1 = x0 + lead, x1 - lead
    if sx1 <= sx0:
        draw.line([(x0, y), (x1, y)], fill=color, width=width)
        return
    pts = [(x0, y), (sx0, y)]
    n = max(4, coils * 2)
    xs = np.linspace(sx0, sx1, n + 1)
    for k in range(1, n):
        pts.append((float(xs[k]), y + amp * (1.0 if k % 2 else -1.0)))
    pts.append((sx1, y))
    pts.append((x1, y))
    draw.line(pts, fill=color, width=width, joint="curve")


def _draw_damper(draw: ImageDraw.ImageDraw, x0: float, x1: float, y: float, h: float, damp_norm: float, s: int) -> None:
    mid = 0.5 * (x0 + x1)
    cyl_w = min(26.0 * s, max(10.0 * s, (x1 - x0) * 0.28))
    c_left = mid - cyl_w * 0.45
    c_right = mid + cyl_w * 0.55
    stroke = (75, 85, 99, 255)
    lw = max(1, int((1.3 + 1.1 * damp_norm) * s))

    fill_a = int(30 + 130 * damp_norm)
    draw.rectangle([c_left, y - h, c_right, y + h], fill=(100, 116, 139, fill_a))

    piston_x = mid - cyl_w * 0.05
    draw.line([(x0, y), (piston_x, y)], fill=stroke, width=lw)
    draw.line([(piston_x, y - h * 0.72), (piston_x, y + h * 0.72)], fill=(30, 41, 59, 255), width=max(2, int(2.0 * s)))
    draw.line([(c_left, y - h), (c_right, y - h), (c_right, y + h), (c_left, y + h)], fill=stroke, width=lw)
    draw.line([(c_right, y), (x1, y)], fill=stroke, width=lw)


def _draw_arrow(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, color, width: int, head: float) -> None:
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    p1 = (x1, y1)
    p2 = (x1 - ux * head + px * head * 0.55, y1 - uy * head + py * head * 0.55)
    p3 = (x1 - ux * head - px * head * 0.55, y1 - uy * head - py * head * 0.55)
    draw.polygon([p1, p2, p3], fill=color)


class ChainRenderer:
    """High-resolution Pillow renderer (Option 3 mechanical spec + live scientific plots)."""

    def __init__(
        self,
        n: int,
        mode: str = "rgb_array",
        fps: int = 20,
        *,
        cfg: Optional[LQConfig] = None,
        width: int = 1280,
        height: int = 640,
        supersample: int = 2,
    ) -> None:
        self.n = int(n)
        self.mode = mode
        self.fps = int(fps)
        self.cfg = cfg
        self.width = int(width)
        self.height = int(height)
        self._ss = int(max(1, supersample))

        self._q_hist: List[np.ndarray] = []
        self._cost_hist: List[float] = []
        self._cum_return: float = 0.0
        self._pygame_screen = None

        s = self._ss
        self._f_title = _load_font(15 * s, bold=True)
        self._f_meta = _load_font(12 * s)
        self._f_m = _load_font(12 * s, bold=True)
        self._f_sm = _load_font(10 * s)
        self._f_ax = _load_font(11 * s)

    def reset_history(self, initial_state: Optional[np.ndarray] = None) -> None:
        self._q_hist = []
        self._cost_hist = []
        self._cum_return = 0.0
        if initial_state is not None:
            self._q_hist.append(np.asarray(initial_state, dtype=np.float64)[: self.n].copy())
            self._cost_hist.append(0.0)

    def record_step(self, state: np.ndarray, stage_cost: float, reward: float) -> None:
        self._q_hist.append(np.asarray(state, dtype=np.float64)[: self.n].copy())
        self._cost_hist.append(float(stage_cost))
        self._cum_return += float(reward)

    def render(
        self,
        state: np.ndarray,
        embodiment: dict,
        *,
        applied_control: Optional[np.ndarray] = None,
        step: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        s = self._ss
        W, H = self.width * s, self.height * s
        n = self.n
        q = np.asarray(state, dtype=np.float64)[:n]
        masses = np.asarray(embodiment["masses"], dtype=np.float64)
        stiff = np.asarray(embodiment["stiffness"], dtype=np.float64)
        damp = np.asarray(embodiment["damping"], dtype=np.float64)
        acts = np.asarray(embodiment["actuators"]).astype(bool)
        sens = np.asarray(embodiment["sensors"]).astype(bool)

        if not self._q_hist:
            self._q_hist.append(q.copy())
            self._cost_hist.append(0.0)

        cfg = self.cfg
        horizon = cfg.horizon if cfg is not None else 200
        m_lo = cfg.mass_low if cfg is not None else 0.5
        m_hi = cfg.mass_high if cfg is not None else 2.0
        k_lo = cfg.stiffness_low if cfg is not None else 0.5
        k_hi = cfg.stiffness_high if cfg is not None else 5.0
        c_lo = cfg.damping_low if cfg is not None else 0.05
        c_hi = cfg.damping_high if cfg is not None else 1.0
        u_max = cfg.u_max if cfg is not None else None
        ctrl_name = cfg.controller.upper() if cfg is not None else "LQ"

        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")

        pad = 24 * s
        t_cur = step if step is not None else max(0, len(self._cost_hist) - 1)

        # --- Header ---
        draw.text((pad, 12 * s), f"LQStructure-{ctrl_name}  —  Mass-Spring-Damper Chain (n={n})", fill=(15, 23, 42, 255), font=self._f_title)
        meta_parts = [f"Step {t_cur}/{horizon}", f"Return {self._cum_return:.2f}"]
        if cfg is not None and cfg.mass_budget is not None:
            meta_parts.append(f"Mass {masses.sum():.2f}/{cfg.mass_budget:.2f}")
        if cfg is not None and cfg.actuator_budget is not None:
            meta_parts.append(f"Actuators {int(acts.sum())}/{cfg.actuator_budget}")
        meta_str = "   |   ".join(meta_parts)
        tb = draw.textbbox((0, 0), meta_str, font=self._f_meta)
        draw.text((W - pad - (tb[2] - tb[0]), 15 * s), meta_str, fill=(71, 85, 105, 255), font=self._f_meta)

        # --- Top Chain Schematic (Option 3: rollers on rail + k/c annotations) ---
        cx0, cy0 = pad, 42 * s
        cw, ch = W - 2 * pad, 318 * s
        draw.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], fill=(255, 255, 255, 255), outline=(208, 214, 222, 255), width=max(1, int(1.2 * s)))

        cy = cy0 + ch * 0.45
        wall_x = cx0 + 62 * s
        right_x = cx0 + cw - 48 * s
        spacing = (right_x - wall_x) / (n + 0.55)
        disp_scale = spacing * 0.40
        rail_y = cy + 44 * s

        # Guide rail
        draw.line([(wall_x, rail_y), (right_x + 10 * s, rail_y)], fill=(185, 194, 204, 255), width=max(2, int(1.8 * s)))

        # Hatched wall
        wall_w = 22 * s
        wt, wb = cy - 72 * s, cy + 72 * s
        draw.rectangle([wall_x - wall_w, wt, wall_x, wb], fill=(242, 244, 247, 255), outline=(140, 148, 160, 255), width=1 * s)
        for yy in range(int(wt), int(wb + wall_w), int(11 * s)):
            ax = wall_x - wall_w
            ay = min(wb, yy)
            bx = min(wall_x, wall_x - wall_w + (yy - wt))
            by = max(wt, yy - wall_w)
            if ay > wt and bx > ax:
                draw.line([(ax, ay), (bx, by)], fill=(160, 168, 178, 220), width=1 * s)
        draw.line([(wall_x, wt - 3 * s), (wall_x, wb + 3 * s)], fill=(55, 65, 81, 255), width=3 * s)

        rest_xs = [wall_x + spacing * (i + 1) for i in range(n)]
        pos_xs = [rest_xs[i] + disp_scale * float(np.clip(q[i], -1.8, 1.8)) for i in range(n)]
        half_ws, half_hs = [], []
        for i in range(n):
            mf = float(np.clip((masses[i] - m_lo) / max(1e-6, m_hi - m_lo), 0.0, 1.0))
            half_ws.append((20.0 + 13.0 * mf) * s)
            half_hs.append((20.0 + 11.0 * mf) * s)

        # Equilibrium tick marks
        for rx in rest_xs:
            draw.line([(rx, cy - 60 * s), (rx, cy - 51 * s)], fill=(192, 200, 210, 255), width=1 * s)
            draw.line([(rx, rail_y + 4 * s), (rx, rail_y + 12 * s)], fill=(192, 200, 210, 255), width=1 * s)

        # Parallel springs + dashpots + k/c labels
        spr_y = cy - 11 * s
        dmp_y = cy + 12 * s
        for i in range(n):
            lx = wall_x if i == 0 else pos_xs[i - 1] + half_ws[i - 1]
            rx = pos_xs[i] - half_ws[i]
            kf = float(np.clip((stiff[i] - k_lo) / max(1e-6, k_hi - k_lo), 0.0, 1.0))
            cf = float(np.clip((damp[i] - c_lo) / max(1e-6, c_hi - c_lo), 0.0, 1.0))
            draw.line([(lx, spr_y), (lx, dmp_y)], fill=(140, 148, 160, 190), width=1 * s)
            draw.line([(rx, spr_y), (rx, dmp_y)], fill=(140, 148, 160, 190), width=1 * s)
            s_lw = max(1, int((1.2 + 2.1 * kf) * s))
            s_col = (int(120 - 60 * kf), int(130 - 60 * kf), int(145 - 60 * kf), 255)
            _draw_spring(draw, lx, rx, spr_y, amp=7.5 * s, coils=5, color=s_col, width=s_lw)
            _draw_damper(draw, lx, rx, dmp_y, h=6.5 * s, damp_norm=cf, s=s)
            if rx - lx > 45 * s:
                mx = 0.5 * (lx + rx)
                lbl = f"k={stiff[i]:.1f} c={damp[i]:.2f}"
                tb = draw.textbbox((0, 0), lbl, font=self._f_sm)
                draw.text((mx - (tb[2] - tb[0]) / 2, cy - 38 * s), lbl, fill=(100, 116, 139, 255), font=self._f_sm)

        # Masses, rollers, sensors, and horizontal force arrows
        act_k = 0
        u_arr = np.asarray(applied_control, dtype=np.float64).reshape(-1) if applied_control is not None else np.zeros(0)
        for i in range(n):
            mx = pos_xs[i]
            hw, hh = half_ws[i], half_hs[i]
            is_act = bool(acts[i])
            is_sen = bool(sens[i])

            draw.rounded_rectangle([mx - hw + 3 * s, cy - hh + 3 * s, mx + hw + 3 * s, cy + hh + 3 * s], radius=4 * s, fill=(15, 23, 42, 30))
            fc = (209, 73, 91, 255) if is_act else (61, 90, 128, 255)
            ec = (140, 38, 52, 255) if is_act else (36, 56, 84, 255)
            draw.rounded_rectangle([mx - hw, cy - hh, mx + hw, cy + hh], radius=4 * s, fill=fc, outline=ec, width=max(2, int(1.6 * s)))

            # Rollers on guide rail
            wr = 5.0 * s
            wy = rail_y - wr
            for wx in (mx - hw * 0.55, mx + hw * 0.55):
                draw.line([(wx, cy + hh), (wx, wy)], fill=(71, 85, 105, 255), width=max(1, int(1.3 * s)))
                draw.ellipse([wx - wr, wy - wr, wx + wr, wy + wr], fill=(226, 232, 240, 255), outline=(71, 85, 105, 255), width=max(1, int(1.3 * s)))

            lbl = f"m{i+1}"
            tb = draw.textbbox((0, 0), lbl, font=self._f_m)
            draw.text((mx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - 1.5 * s), lbl, fill=(255, 255, 255, 255), font=self._f_m)

            if is_sen:
                sy = cy - hh - 9 * s
                draw.polygon([(mx, sy), (mx - 7 * s, sy - 11 * s), (mx + 7 * s, sy - 11 * s)], fill=(42, 157, 143, 255), outline=(24, 108, 98, 255))

            if is_act:
                u_val = float(u_arr[act_k]) if act_k < u_arr.size else 0.0
                act_k += 1
                u_ref = float(u_max) if u_max is not None else 2.0
                u_norm = max(-1.0, min(1.0, u_val / max(1e-6, u_ref)))
                sat = u_max is not None and abs(u_val) >= u_max - 1e-4
                ay = rail_y + 20 * s
                alen = 46 * s * u_norm
                acol = (220, 38, 38, 255) if sat else (209, 73, 91, 240)
                draw.ellipse([mx - 2.8 * s, ay - 2.8 * s, mx + 2.8 * s, ay + 2.8 * s], fill=acol)
                if abs(alen) > 3.5 * s:
                    _draw_arrow(draw, mx, ay, mx + alen, ay, acol, width=max(2, int(2.4 * s)), head=8 * s)
                utxt = f"u={u_val:+.2f}" + (" [SAT]" if sat else "")
                tb = draw.textbbox((0, 0), utxt, font=self._f_sm)
                draw.text((mx - (tb[2] - tb[0]) / 2, ay + 7 * s), utxt, fill=acol, font=self._f_sm)

        # --- Bottom 2 Live Scientific Plots ---
        py0 = 396 * s
        ph = 204 * s
        gap = 40 * s
        pw = (W - 2 * pad - gap) // 2

        def plot_box(px0: int, title: str, yticks: list[float], ymin: float, ymax: float):
            ix0, ix1 = px0 + 44 * s, px0 + pw
            iy0, iy1 = py0, py0 + ph
            draw.rectangle([ix0, iy0, ix1, iy1], fill=(255, 255, 255, 255), outline=(45, 45, 45, 255), width=max(1, int(1.2 * s)))
            draw.text((ix0, iy0 - 17 * s), title, fill=(30, 30, 30, 255), font=self._f_meta)
            for yt in yticks:
                f = (yt - ymin) / max(1e-9, ymax - ymin)
                yy = iy1 - f * ph
                draw.line([(ix0 - 4 * s, yy), (ix0, yy)], fill=(45, 45, 45, 255), width=1 * s)
                if ymin < yt < ymax:
                    draw.line([(ix0 + 1 * s, yy), (ix1 - 1 * s, yy)], fill=(234, 238, 242, 255), width=1 * s)
                lbl = f"{yt:g}"
                tb = draw.textbbox((0, 0), lbl, font=self._f_ax)
                draw.text((ix0 - 8 * s - (tb[2] - tb[0]), yy - (tb[3] - tb[1]) / 2 - 1 * s), lbl, fill=(40, 40, 40, 255), font=self._f_ax)
            for k_t in range(5):
                xt = int(round(horizon * k_t / 4))
                xx = ix0 + (xt / max(1, horizon)) * (ix1 - ix0)
                draw.line([(xx, iy1), (xx, iy1 + 4 * s)], fill=(45, 45, 45, 255), width=1 * s)
                lbl = str(xt)
                tb = draw.textbbox((0, 0), lbl, font=self._f_ax)
                draw.text((xx - (tb[2] - tb[0]) / 2, iy1 + 6 * s), lbl, fill=(40, 40, 40, 255), font=self._f_ax)
            return ix0, iy0, ix1, iy1

        q_arr = np.asarray(self._q_hist, dtype=np.float64)
        qmax = max(1.0, float(np.ceil(np.abs(q_arr).max() * 1.1)))
        ix0, iy0, ix1, iy1 = plot_box(pad, "Mass Displacements q_i(t)", [-qmax, 0.0, qmax], -qmax, qmax)
        if len(q_arr) >= 2:
            for i in range(n):
                pts = [
                    (
                        ix0 + (t_i / max(1, horizon)) * (ix1 - ix0),
                        iy1 - ((max(-qmax, min(qmax, float(q_arr[t_i, i]))) + qmax) / (2.0 * qmax)) * ph,
                    )
                    for t_i in range(len(q_arr))
                ]
                draw.line(pts, fill=_TRACE_COLORS[i % len(_TRACE_COLORS)] + (225,), width=max(1, int(1.6 * s)))

        c_arr = np.asarray(self._cost_hist, dtype=np.float64)
        cmax = max(2.0, float(np.ceil(c_arr.max() * 1.15)))
        ix0, iy0, ix1, iy1 = plot_box(pad + pw + gap, "Quadratic Stage Cost  x'Qx + u'Ru", [0.0, round(cmax / 2, 1), round(cmax, 1)], 0.0, cmax)
        if len(c_arr) >= 2:
            pts = [
                (
                    ix0 + (t_i / max(1, horizon)) * (ix1 - ix0),
                    iy1 - (min(cmax, float(c_arr[t_i])) / cmax) * ph,
                )
                for t_i in range(len(c_arr))
            ]
            draw.line(pts, fill=(20, 20, 20, 255), width=max(2, int(1.9 * s)))

        if s > 1:
            img = img.resize((self.width, self.height), resample=Image.Resampling.LANCZOS)
        frame = np.asarray(img, dtype=np.uint8)

        if self.mode == "human":
            self._show_human(frame)
            return None
        return frame

    def _show_human(self, frame: np.ndarray) -> None:  # pragma: no cover - needs display
        try:
            import pygame

            if not pygame.get_init():
                pygame.init()
            h, w = frame.shape[:2]
            if self._pygame_screen is None or self._pygame_screen.get_size() != (w, h):
                self._pygame_screen = pygame.display.set_mode((w, h))
                pygame.display.set_caption("codesign-gym · LQStructure")
            surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            self._pygame_screen.blit(surf, (0, 0))
            pygame.display.flip()
            pygame.event.pump()
        except Exception:
            return

    def close(self) -> None:
        if self._pygame_screen is not None:
            try:
                import pygame
                pygame.display.quit()
            except Exception:
                pass
            self._pygame_screen = None
