"""Faithful high-resolution scientific renderer (Option 2: RF Contour Upgrade)
composited over the organic cartographic basemaps from :mod:`envs.mobile_env.geometry`.

Preserves mobile-env's iconic visual language:
  - Pure white 16:10 scientific canvas (2x supersampled)
  - Cartographic map + subtle monochrome SINR contour overlay cached once per deployment
  - Black radio-tower glyphs (A, B, C, ...), numbered RdYlGn UEs, shadowed RdYlGn links
  - Right-hand booktabs summary table, slim TX power budget bar, and Avg. Utility [-1, 1]
    & # Conn. UEs line plots.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import embodiment as emb_mod
from .config import MobileEnvConfig
from .geometry import render_cartographic_basemap
from .torch_engine import TorchMobileEngine


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    try:
        import matplotlib
        candidates.insert(0, os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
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


def _rdylgn(t: float) -> Tuple[int, int, int]:
    """Matplotlib-like RdYlGn colormap for t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    stops = [
        (0.0, (165, 0, 38)),
        (0.25, (244, 109, 67)),
        (0.5, (254, 224, 139)),
        (0.75, (166, 217, 106)),
        (1.0, (26, 152, 80)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            return tuple(int(c0[k] + (c1[k] - c0[k]) * u) for k in range(3))
    return stops[-1][1]


def _draw_radio_tower(draw: ImageDraw.ImageDraw, bx: float, by: float, label: str, s: int, font) -> None:
    """Draw mobile-env's iconic black radio-tower glyph (lattice + 3 broadcast arcs)."""
    ty = by - 4 * s
    for r in (5.5 * s, 10 * s, 14.5 * s):
        draw.arc([bx - r, ty - r, bx + r, ty + r], start=130, end=410, fill=(20, 20, 20, 240), width=max(1, int(1.5 * s)))
    draw.ellipse([bx - 2.2 * s, ty - 2.2 * s, bx + 2.2 * s, ty + 2.2 * s], fill=(20, 20, 20, 255))

    top = (bx, ty)
    bl = (bx - 8 * s, by + 14 * s)
    br = (bx + 8 * s, by + 14 * s)
    draw.line([top, bl, br, top], fill=(15, 15, 15, 255), width=max(1, int(1.6 * s)))
    ml = (bx - 4 * s, by + 5 * s)
    mr = (bx + 4 * s, by + 5 * s)
    draw.line([ml, mr], fill=(15, 15, 15, 220), width=max(1, int(1.1 * s)))
    draw.line([ml, br], fill=(15, 15, 15, 180), width=max(1, int(0.9 * s)))
    draw.line([mr, bl], fill=(15, 15, 15, 180), width=max(1, int(0.9 * s)))

    tb = draw.textbbox((0, 0), label, font=font)
    tw = tb[2] - tb[0]
    draw.text((bx - tw / 2, by + 16 * s), label, fill=(20, 20, 20, 255), font=font)


class NetworkRenderer:
    """Option 2 (RF Contour Upgrade) renderer over organic cartographic basemaps."""

    def __init__(self, cfg: MobileEnvConfig, *, width: int = 1280, height: int = 800, supersample: int = 2) -> None:
        self.cfg = cfg
        self._ss = int(max(1, supersample))
        self.canvas_w = int(width)
        self.canvas_h = int(height)

        self.pad = 30
        avail_h = self.canvas_h - 2 * self.pad
        aspect = cfg.width / max(1.0, cfg.height)
        if aspect >= 1.0:
            self.map_h = avail_h
            self.map_w = min(int(round(avail_h * aspect)), int(self.canvas_w * 0.60))
        else:
            self.map_h = avail_h
            self.map_w = max(360, int(round(avail_h * aspect)))
        self.map_x = self.pad
        self.map_y = self.pad
        self.panel_x = self.map_x + self.map_w + 34
        self.panel_w = self.canvas_w - self.panel_x - self.pad

        self._basemap: Optional[Image.Image] = None
        self._bg_cache: Dict[int, Tuple[tuple, Image.Image]] = {}
        self._qoe_hist: Dict[int, List[float]] = {}
        self._conn_hist: Dict[int, List[int]] = {}
        self._dr_hist: Dict[int, List[float]] = {}
        self._pygame_screen = None

        s = self._ss
        self._f_hdr = _load_font(14 * s)
        self._f_val = _load_font(14 * s)
        self._f_ax = _load_font(12 * s)
        self._f_sm = _load_font(11 * s)
        self._f_ue = _load_font(11 * s)
        self._f_bs = _load_font(14 * s)

    def record_step(
        self,
        lane_idx: int,
        step_count: int,
        mean_qoe: float,
        conn_ues: int = 0,
        avg_dr: float = 0.0,
    ) -> None:
        if step_count == 0:
            self._qoe_hist[lane_idx] = [float(mean_qoe)]
            self._conn_hist[lane_idx] = [int(conn_ues)]
            self._dr_hist[lane_idx] = [float(avg_dr)]
        else:
            for store, val in (
                (self._qoe_hist, float(mean_qoe)),
                (self._conn_hist, int(conn_ues)),
                (self._dr_hist, float(avg_dr)),
            ):
                hist = store.setdefault(lane_idx, [])
                if len(hist) <= step_count:
                    hist.append(val)
                else:
                    hist[step_count] = val

    def _get_basemap(self) -> Image.Image:
        if self._basemap is None:
            s = self._ss
            self._basemap = render_cartographic_basemap(self.cfg, self.map_w * s, self.map_h * s, s)
        return self._basemap

    def _build_background(
        self,
        engine: TorchMobileEngine,
        bs_pos: torch.Tensor,
        bs_tx: torch.Tensor,
        bs_active: torch.Tensor,
    ) -> Image.Image:
        """Composite subtle monochrome RF contour field (Option 2) over the cartographic basemap."""
        s = self._ss
        gw = 280
        gh = max(140, int(round(gw * self.map_h / self.map_w)))
        xs = torch.linspace(0.0, float(self.cfg.width), gw, device=engine.device)
        ys = torch.linspace(float(self.cfg.height), 0.0, gh, device=engine.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid_pts = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1).unsqueeze(0)

        with torch.no_grad():
            rx = engine.compute_rx_power(
                grid_pts,
                bs_pos.unsqueeze(0),
                bs_tx.unsqueeze(0),
                bs_active.unsqueeze(0),
            )[0]
            snr0 = rx / self.cfg.noise
            alpha = self.cfg.interference_factor
            if alpha > 0.0:
                rho = torch.where(bs_active, 1.0, 0.0).unsqueeze(0)
                w = snr0 * rho
                interf = (w.sum(dim=-1, keepdim=True) - w).clamp_min(0.0) / float(self.cfg.snr_tr)
                sinr = snr0 / (1.0 + alpha * interf)
            else:
                sinr = snr0
            sinr = torch.where(bs_active.unsqueeze(0), sinr, torch.zeros_like(sinr))
            best_sinr, best_bs = sinr.max(dim=-1)

        best_sinr_np = best_sinr.reshape(gh, gw).cpu().numpy()
        best_bs_np = best_bs.reshape(gh, gw).cpu().numpy()

        snr_tr = float(self.cfg.snr_tr)
        covered = best_sinr_np > snr_tr
        db_above = np.log10(np.maximum(best_sinr_np, 1e-15) / snr_tr) * 10.0
        t = np.clip(db_above / 28.0, 0.0, 1.0)

        # Translucent RGBA RF contour overlay (cool slate tint + crisp 8 dB contours + Voronoi edges)
        rf = np.zeros((gh, gw, 4), dtype=np.uint8)
        rf[..., 0] = 56
        rf[..., 1] = 104
        rf[..., 2] = 158
        rf[..., 3] = np.clip((48.0 * t * covered), 0, 60).astype(np.uint8)

        # Coverage outer boundary
        cov_e = np.zeros((gh, gw), dtype=bool)
        cov_e[:, :-1] |= covered[:, :-1] != covered[:, 1:]
        cov_e[:-1, :] |= covered[:-1, :] != covered[1:, :]
        rf[cov_e] = np.array([75, 92, 112, 185], dtype=np.uint8)

        # 8 dB iso-SINR contours
        cv = np.floor(db_above / 8.0)
        iso = np.zeros((gh, gw), dtype=bool)
        iso[:, :-1] |= (cv[:, :-1] != cv[:, 1:]) & covered[:, :-1] & covered[:, 1:]
        iso[:-1, :] |= (cv[:-1, :] != cv[1:, :]) & covered[:-1, :] & covered[1:, :]
        rf[iso] = np.array([95, 115, 138, 125], dtype=np.uint8)

        # Voronoi cell dividers
        if int(bs_active.sum().item()) > 1:
            vor = np.zeros((gh, gw), dtype=bool)
            vor[:, :-1] |= (best_bs_np[:, :-1] != best_bs_np[:, 1:]) & (covered[:, :-1] | covered[:, 1:])
            vor[:-1, :] |= (best_bs_np[:-1, :] != best_bs_np[1:, :]) & (covered[:-1, :] | covered[1:, :])
            rf[vor] = np.array([85, 100, 120, 145], dtype=np.uint8)

        rf_img = Image.fromarray(rf, mode="RGBA").resize((self.map_w * s, self.map_h * s), resample=Image.Resampling.BILINEAR)
        map_comp = self._get_basemap().convert("RGBA")
        map_comp.alpha_composite(rf_img)

        canvas = Image.new("RGB", (self.canvas_w * s, self.canvas_h * s), (255, 255, 255))
        canvas.paste(map_comp.convert("RGB"), (self.map_x * s, self.map_y * s))

        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle(
            [self.map_x * s, self.map_y * s, (self.map_x + self.map_w) * s, (self.map_y + self.map_h) * s],
            outline=(198, 204, 212, 255),
            width=max(1, int(1.2 * s)),
        )
        return canvas

    def _get_background(self, engine: TorchMobileEngine, lane_idx: int) -> Image.Image:
        n = int(engine.num_bs[lane_idx].item())
        bs_pos = engine.bs_pos[lane_idx]
        bs_tx = engine.bs_tx[lane_idx]
        bs_active = engine.bs_active[lane_idx]
        key = (
            n,
            tuple(np.round(bs_pos[:n].detach().cpu().numpy().reshape(-1), 3).tolist()),
            tuple(np.round(bs_tx[:n].detach().cpu().numpy().reshape(-1), 3).tolist()),
        )
        cached = self._bg_cache.get(lane_idx)
        if cached is not None and cached[0] == key:
            return cached[1].copy()
        bg = self._build_background(engine, bs_pos, bs_tx, bs_active)
        self._bg_cache[lane_idx] = (key, bg)
        return bg.copy()

    def _draw_scientific_panel(
        self,
        draw: ImageDraw.ImageDraw,
        lane_idx: int,
        n: int,
        bs_tx: np.ndarray,
        cur_util: float,
        cur_conn: int,
        cur_dr: float,
    ) -> None:
        s = self._ss
        x0 = self.panel_x * s
        y0 = self.map_y * s
        w = self.panel_w * s
        h = self.map_h * s

        util_hist = self._qoe_hist.get(lane_idx, [cur_util])
        conn_hist = self._conn_hist.get(lane_idx, [cur_conn])
        dr_hist = self._dr_hist.get(lane_idx, [cur_dr])

        avg_dr = float(np.mean(dr_hist[1:])) if len(dr_hist) > 1 else cur_dr
        avg_u = float(np.mean(util_hist[1:])) if len(util_hist) > 1 else cur_util
        used_w = float(emb_mod._dbm_to_watts(bs_tx).sum()) if n > 0 else 0.0
        bud_w = emb_mod.tx_budget_watts(self.cfg)

        # Booktabs summary table
        ty = y0 + 8 * s
        col1 = x0 + int(w * 0.34)
        col2 = x0 + int(w * 0.67)
        draw.text((col1, ty), "Avg. DR", fill=(20, 20, 20, 255), font=self._f_hdr)
        draw.text((col2, ty), "Avg. Utility", fill=(20, 20, 20, 255), font=self._f_hdr)
        ty += 22 * s
        draw.line([(col1 - 8 * s, ty), (x0 + w, ty)], fill=(30, 30, 30, 255), width=max(1, int(1.4 * s)))
        ty += 9 * s
        draw.text((x0, ty), "Current", fill=(20, 20, 20, 255), font=self._f_val)
        draw.text((col1 + 4 * s, ty), f"{cur_dr:.1f}", fill=(20, 20, 20, 255), font=self._f_val)
        draw.text((col2 + 8 * s, ty), f"{cur_util:+.3f}", fill=(20, 20, 20, 255), font=self._f_val)
        ty += 24 * s
        draw.line([(x0, ty), (x0 + w, ty)], fill=(30, 30, 30, 255), width=max(1, int(1.1 * s)))
        ty += 9 * s
        draw.text((x0, ty), "History", fill=(20, 20, 20, 255), font=self._f_val)
        draw.text((col1 + 4 * s, ty), f"{avg_dr:.1f}", fill=(20, 20, 20, 255), font=self._f_val)
        draw.text((col2 + 8 * s, ty), f"{avg_u:+.3f}", fill=(20, 20, 20, 255), font=self._f_val)
        ty += 24 * s
        draw.line([(x0, ty), (x0 + w, ty)], fill=(30, 30, 30, 255), width=max(1, int(1.4 * s)))

        # Co-design budget line + slim TX power budget bar
        ty += 12 * s
        draw.text(
            (x0, ty),
            f"{self.cfg.name}  ·  {n}/{self.cfg.max_bs} BS ({self.cfg.min_bs}–{self.cfg.max_bs})  |  TX {used_w:.1f}/{bud_w:.1f} W",
            fill=(55, 65, 81, 255),
            font=self._f_sm,
        )
        ty += 18 * s
        bh = 6 * s
        draw.rounded_rectangle([x0, ty, x0 + w, ty + bh], radius=3 * s, fill=(229, 231, 235, 255))
        frac = min(1.0, max(0.0, used_w / max(1e-9, bud_w)))
        if frac > 0.0:
            draw.rounded_rectangle([x0, ty, x0 + max(6 * s, int(w * frac)), ty + bh], radius=3 * s, fill=(55, 65, 81, 255))
        ty += 18 * s

        # Matplotlib-style line plots
        def draw_plot(py0: int, ph: int, ylabel: str, values: list, ymin: float, ymax: float, yticks: list, show_x: bool):
            px0 = x0 + 58 * s
            px1 = x0 + w - 6 * s
            py1 = py0 + ph
            pw = px1 - px0
            draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255, 255), outline=(40, 40, 40, 255), width=max(1, int(1.2 * s)))
            for yt in yticks:
                f = (yt - ymin) / max(1e-9, ymax - ymin)
                yy = py1 - f * ph
                draw.line([(px0 - 5 * s, yy), (px0, yy)], fill=(40, 40, 40, 255), width=max(1, int(1.1 * s)))
                if ymin < yt < ymax:
                    draw.line([(px0 + 1 * s, yy), (px1 - 1 * s, yy)], fill=(234, 238, 242, 255), width=1 * s)
                lbl = f"{yt:g}"
                tb = draw.textbbox((0, 0), lbl, font=self._f_ax)
                draw.text((px0 - 9 * s - (tb[2] - tb[0]), yy - (tb[3] - tb[1]) / 2 - 2 * s), lbl, fill=(30, 30, 30, 255), font=self._f_ax)
            for xt in (0, 25, 50, 75, 100):
                xx = px0 + (xt / max(1, self.cfg.ep_max_time)) * pw
                draw.line([(xx, py1), (xx, py1 + 4 * s)], fill=(40, 40, 40, 255), width=max(1, int(1.1 * s)))
                if show_x:
                    lbl = str(xt)
                    tb = draw.textbbox((0, 0), lbl, font=self._f_ax)
                    draw.text((xx - (tb[2] - tb[0]) / 2, py1 + 7 * s), lbl, fill=(30, 30, 30, 255), font=self._f_ax)
            draw.text((px0, py0 - 17 * s), ylabel, fill=(30, 30, 30, 255), font=self._f_sm)
            if show_x:
                tb = draw.textbbox((0, 0), "Time", font=self._f_ax)
                draw.text((px0 + pw / 2 - (tb[2] - tb[0]) / 2, py1 + 24 * s), "Time", fill=(30, 30, 30, 255), font=self._f_ax)
            if len(values) >= 2:
                pts = [
                    (
                        px0 + (t_i / max(1, self.cfg.ep_max_time)) * pw,
                        py1 - ((max(ymin, min(ymax, float(v))) - ymin) / max(1e-9, ymax - ymin)) * ph,
                    )
                    for t_i, v in enumerate(values)
                ]
                draw.line(pts, fill=(20, 20, 20, 255), width=max(2, int(1.8 * s)))

        rem_h = (y0 + h) - ty
        ph = max(80 * s, int((rem_h - 86 * s) / 2))
        draw_plot(ty + 22 * s, ph, "Avg. Utility [-1, 1]", util_hist, -1.0, 1.0, [-1.0, 0.0, 1.0], False)
        draw_plot(ty + 22 * s + ph + 34 * s, ph, "# Conn. UEs", conn_hist, 0.0, float(self.cfg.num_ues), [0, self.cfg.num_ues // 2, self.cfg.num_ues], True)

    def render_lane(self, engine: TorchMobileEngine, lane_idx: int) -> np.ndarray:
        """Render a single lane to a crisp ``(H, W, 3)`` uint8 RGB array."""
        s = self._ss
        img = self._get_background(engine, lane_idx)
        draw = ImageDraw.Draw(img, "RGBA")

        n = int(engine.num_bs[lane_idx].item())
        bs_pos = engine.bs_pos[lane_idx, :n].detach().cpu().numpy()
        bs_tx = engine.bs_tx[lane_idx, :n].detach().cpu().numpy()
        ue_pos = engine.ue_pos[lane_idx].detach().cpu().numpy()
        conn = engine.conn[lane_idx, :, :n].detach().cpu().numpy()
        rates = engine.last_rates[lane_idx, :, :n].detach().cpu().numpy()
        util = engine.last_util[lane_idx].detach().cpu().numpy()

        def to_px(x: float, y: float) -> Tuple[float, float]:
            return (
                (self.map_x + (x / self.cfg.width) * self.map_w) * s,
                (self.map_y + (1.0 - y / self.cfg.height) * self.map_h) * s,
            )

        # 1. Shadowed RdYlGn connection lines
        for u in range(engine.U):
            ux, uy = to_px(ue_pos[u, 0], ue_pos[u, 1])
            for b in range(n):
                if conn[u, b]:
                    bx, by = to_px(bs_pos[b, 0], bs_pos[b, 1])
                    r_norm = max(0.0, min(1.0, (10.0 * math.log10(max(1e-2, float(rates[u, b]))) + 20.0) / 40.0))
                    col = _rdylgn(r_norm)
                    draw.line([(bx + 2 * s, by + 2.5 * s), (ux + 2 * s, uy + 2.5 * s)], fill=(175, 180, 188, 155), width=max(2, int(3.5 * s)))
                    draw.line([(bx, by), (ux, uy)], fill=col + (240,), width=max(2, int(3.5 * s)))

        # 2. Iconic black radio towers (A, B, C, ...)
        for b in range(n):
            bx, by = to_px(bs_pos[b, 0], bs_pos[b, 1])
            _draw_radio_tower(draw, bx, by, chr(ord("A") + b), s, self._f_bs)

        # 3. Numbered RdYlGn UE circles (0, 1, 2, ...)
        for u in range(engine.U):
            ux, uy = to_px(ue_pos[u, 0], ue_pos[u, 1])
            qc = _rdylgn((float(util[u]) + 1.0) * 0.5)
            r = 11.5 * s
            draw.ellipse([ux - r, uy - r, ux + r, uy + r], fill=qc + (255,), outline=(255, 255, 255, 225), width=max(1, int(1.0 * s)))
            lbl = str(u)
            tb = draw.textbbox((0, 0), lbl, font=self._f_ue)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lum = 0.299 * qc[0] + 0.587 * qc[1] + 0.114 * qc[2]
            tcol = (15, 15, 15, 255) if lum > 135 else (255, 255, 255, 255)
            draw.text((ux - tw / 2, uy - th / 2 - 1.5 * s), lbl, fill=tcol, font=self._f_ue)

        # 4. Right-hand scientific panel
        cur_util = float(util.mean())
        cur_conn = int(conn.any(axis=-1).sum())
        cur_dr = float(rates.sum()) / max(1, engine.U)
        self._draw_scientific_panel(draw, lane_idx, n, bs_tx, cur_util, cur_conn, cur_dr)

        if s > 1:
            img = img.resize((self.canvas_w, self.canvas_h), resample=Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.uint8)

    def show_human(self, frame: np.ndarray) -> None:  # pragma: no cover - needs display
        try:
            import pygame

            if not pygame.get_init():
                pygame.init()
            h, w = frame.shape[:2]
            if self._pygame_screen is None or self._pygame_screen.get_size() != (w, h):
                self._pygame_screen = pygame.display.set_mode((w, h))
                pygame.display.set_caption(f"codesign-gym · {self.cfg.name}")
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
