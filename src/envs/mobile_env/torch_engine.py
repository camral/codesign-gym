"""Native batched PyTorch simulation engine for the mobile-env co-design environment.

Replaces the per-instance Python ``MComCore`` loop with vectorized tensor operations
over ``(num_envs, num_ues, max_bs)`` on CPU or GPU, while preserving exact
Okumura-Hata propagation, ResourceFair sharing, BoundedLogUtility QoE, and
multi-connectivity toggle action semantics.

UE mobility for preset spatial priors follows the exact polylines/curves defined in
:mod:`envs.mobile_env.geometry` via vectorized arc-length interpolation.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import MobileEnvConfig
from .geometry import CorridorPath, get_scenario_geometry

_EPSILON = 1e-8
_TRAIL_LEN = 6
_U32_MASK = 0xFFFFFFFF
_POLY_SAMPLES = 64


def _resample_polyline(pts: np.ndarray, k: int = _POLY_SAMPLES) -> tuple[np.ndarray, np.ndarray, float]:
    """Uniformly resample polyline ``(M, 2)`` by arc length to ``(k, 2)`` + unit normals + total length."""
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total < 1e-6:
        out = np.repeat(pts[:1], k, axis=0).astype(np.float32)
        norms = np.zeros_like(out)
        norms[:, 1] = 1.0
        return out, norms, 1.0
    s_new = np.linspace(0.0, total, k, dtype=np.float32)
    x_new = np.interp(s_new, cum, pts[:, 0]).astype(np.float32)
    y_new = np.interp(s_new, cum, pts[:, 1]).astype(np.float32)
    out = np.stack((x_new, y_new), axis=-1)

    tang = np.zeros_like(out)
    tang[1:-1] = out[2:] - out[:-2]
    tang[0] = out[1] - out[0]
    tang[-1] = out[-1] - out[-2]
    tlen = np.linalg.norm(tang, axis=-1, keepdims=True).clip(min=1e-6)
    tang /= tlen
    norms = np.stack((-tang[:, 1], tang[:, 0]), axis=-1).astype(np.float32)
    return out, norms, total


class TorchMobileEngine:
    """Batched cellular network simulator running on CPU or GPU via PyTorch."""

    def __init__(
        self,
        num_envs: int,
        cfg: MobileEnvConfig,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        self.U = int(cfg.num_ues)
        self.M = int(cfg.max_bs)

        # Precompute Okumura-Hata scalar constants.
        f_log10 = math.log10(cfg.freq)
        hb_log10 = math.log10(cfg.bs_height)
        ch = 0.8 + (1.1 * f_log10 - 0.7) * cfg.ue_height - 1.56 * f_log10
        self._oh_c1 = 69.55 - ch + 26.16 * f_log10 - 13.82 * hb_log10
        self._oh_c2 = 44.9 - 6.55 * hb_log10

        # Shared scenario geometry (buildings for NLOS + mobility polylines).
        geom = get_scenario_geometry(cfg)
        blds = cfg.buildings if cfg.buildings else geom.buildings
        self._buildings = (
            torch.tensor(blds, dtype=torch.float32, device=self.device)
            if blds
            else torch.empty((0, 4), dtype=torch.float32, device=self.device)
        )

        # Precompute vectorized polyline tables for non-uniform spatial priors.
        self._use_polylines = cfg.spatial_prior != "uniform" and len(geom.mobility_paths) > 0
        if self._use_polylines:
            self._init_polyline_tables(geom.mobility_paths)

        # Simulation state tensors (N, ...).
        N, U, M = self.num_envs, self.U, self.M
        self.bs_pos = torch.zeros((N, M, 2), dtype=torch.float32, device=self.device)
        self.bs_tx = torch.zeros((N, M), dtype=torch.float32, device=self.device)
        self.bs_active = torch.zeros((N, M), dtype=torch.bool, device=self.device)
        self.num_bs = torch.zeros((N,), dtype=torch.int64, device=self.device)

        self.ue_pos = torch.zeros((N, U, 2), dtype=torch.float32, device=self.device)
        self.ue_wp = torch.zeros((N, U, 2), dtype=torch.float32, device=self.device)
        self.ue_vel = torch.zeros((N, U, 2), dtype=torch.float32, device=self.device)
        self.ue_trail = torch.zeros((N, U, _TRAIL_LEN, 2), dtype=torch.float32, device=self.device)

        # Polyline mobility state (N, U)
        self._ue_path = torch.zeros((N, U), dtype=torch.int64, device=self.device)
        self._ue_s = torch.zeros((N, U), dtype=torch.float32, device=self.device)
        self._ue_dir = torch.ones((N, U), dtype=torch.float32, device=self.device)
        self._ue_lat = torch.zeros((N, U), dtype=torch.float32, device=self.device)

        self.conn = torch.zeros((N, U, M), dtype=torch.bool, device=self.device)
        self.last_sinr = torch.zeros((N, U, M), dtype=torch.float32, device=self.device)
        self.last_rates = torch.zeros((N, U, M), dtype=torch.float32, device=self.device)
        self.last_util = torch.full((N, U), -1.0, dtype=torch.float32, device=self.device)
        self.step_count = torch.zeros((N,), dtype=torch.int64, device=self.device)

        # Cached action mask (N, U, M + 1) updated only on reset.
        self.action_mask = torch.zeros((N, U, M + 1), dtype=torch.bool, device=self.device)
        self.action_mask[:, :, 0] = True

        # Vectorized per-(lane, UE) PRNG state (uint32 stored in int64).
        self.rng_state = torch.zeros((N, U), dtype=torch.int64, device=self.device)
        self._ue_offsets = torch.arange(U, dtype=torch.int64, device=self.device).unsqueeze(0) * 0x9E3779B9

    def _init_polyline_tables(self, paths: tuple[CorridorPath, ...]) -> None:
        pts_list, norm_list, len_list, closed_list, hw_list, dual_list = [], [], [], [], [], []
        for mp in paths:
            p_res, n_res, total = _resample_polyline(mp.points, _POLY_SAMPLES)
            pts_list.append(p_res)
            norm_list.append(n_res)
            len_list.append(total)
            closed_list.append(mp.closed)
            hw_list.append(mp.half_width)
            dual_list.append(mp.dual_lane)

        self._path_pts = torch.tensor(np.stack(pts_list), dtype=torch.float32, device=self.device)      # (P, K, 2)
        self._path_norms = torch.tensor(np.stack(norm_list), dtype=torch.float32, device=self.device)   # (P, K, 2)
        self._path_len = torch.tensor(len_list, dtype=torch.float32, device=self.device)                # (P,)
        self._path_closed = torch.tensor(closed_list, dtype=torch.bool, device=self.device)             # (P,)
        self._path_hw = torch.tensor(hw_list, dtype=torch.float32, device=self.device)                  # (P,)
        self._path_dual = torch.tensor(dual_list, dtype=torch.bool, device=self.device)                 # (P,)

        # Length-weighted CDF so longer roads/highways carry proportionally more traffic
        weights = np.asarray(len_list, dtype=np.float32)
        cdf = np.cumsum(weights) / np.sum(weights)
        cdf[-1] = 1.0
        self._path_cdf = torch.tensor(cdf, dtype=torch.float32, device=self.device)                     # (P,)

    # ------------------------------------------------------------------ #
    # Vectorized deterministic PRNG (overflow-free in signed int64)
    # ------------------------------------------------------------------ #
    def _rand_u(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            s = (self.rng_state * 1664525 + 1013904223) & _U32_MASK
            self.rng_state = s
        else:
            s = (self.rng_state[mask] * 1664525 + 1013904223) & _U32_MASK
            self.rng_state[mask] = s
        z = s ^ (s >> 16)
        z = (z * 0x45D9F3B) & _U32_MASK
        z = z ^ (z >> 16)
        return (z & 0x00FFFFFF).to(torch.float32) / 16777216.0

    # ------------------------------------------------------------------ #
    # Channel / Path Loss / Shadowing / SINR
    # ------------------------------------------------------------------ #
    def _segment_intersects_buildings(self, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
        b = self._buildings
        d = p1 - p0
        p0_e = p0.unsqueeze(-2)
        d_e = d.unsqueeze(-2)
        b_min = b[:, :2]
        b_max = b[:, 2:]

        parallel = d_e.abs() < 1e-8
        safe_d = torch.where(parallel, torch.ones_like(d_e), d_e)
        t_a = (b_min - p0_e) / safe_d
        t_b = (b_max - p0_e) / safe_d
        t_low = torch.minimum(t_a, t_b)
        t_high = torch.maximum(t_a, t_b)

        inside_slab = (p0_e >= b_min) & (p0_e <= b_max)
        t_low = torch.where(parallel, torch.where(inside_slab, -1e9, 1e9), t_low)
        t_high = torch.where(parallel, torch.where(inside_slab, 1e9, -1e9), t_high)

        t_enter = torch.maximum(torch.zeros_like(t_low[..., 0]), torch.maximum(t_low[..., 0], t_low[..., 1]))
        t_exit = torch.minimum(torch.ones_like(t_high[..., 0]), torch.minimum(t_high[..., 0], t_high[..., 1]))
        return (t_enter < t_exit).any(dim=-1)

    def compute_rx_power(
        self,
        ue_pos: torch.Tensor,
        bs_pos: torch.Tensor,
        bs_tx: torch.Tensor,
        bs_active: torch.Tensor,
    ) -> torch.Tensor:
        diff = ue_pos.unsqueeze(2) - bs_pos.unsqueeze(1)
        dist = torch.linalg.norm(diff, dim=-1)
        loss = self._oh_c1 + self._oh_c2 * torch.log10(dist + _EPSILON)

        if self.cfg.building_shadowing_db > 0.0 and self._buildings.numel() > 0:
            p0 = bs_pos.unsqueeze(1).expand(-1, ue_pos.shape[1], -1, -1)
            p1 = ue_pos.unsqueeze(2).expand(-1, -1, bs_pos.shape[1], -1)
            blocked = self._segment_intersects_buildings(p0, p1)
            loss = loss + blocked.to(torch.float32) * self.cfg.building_shadowing_db

        rx = torch.pow(10.0, (bs_tx.unsqueeze(1) - loss) / 10.0)
        return torch.where(bs_active.unsqueeze(1), rx, torch.zeros_like(rx))

    def compute_sinr(
        self,
        ue_pos: Optional[torch.Tensor] = None,
        conn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ue_p = self.ue_pos if ue_pos is None else ue_pos
        c = self.conn if conn is None else conn
        rx = self.compute_rx_power(ue_p, self.bs_pos, self.bs_tx, self.bs_active)
        snr0 = rx / self.cfg.noise

        alpha = self.cfg.interference_factor
        if alpha <= 0.0:
            return torch.where(self.bs_active.unsqueeze(1), snr0, torch.zeros_like(snr0))

        bs_load = c.sum(dim=1)
        rho = torch.where(bs_load > 0, 1.0, float(self.cfg.idle_interference))
        rho = torch.where(self.bs_active, rho, torch.zeros_like(rho))
        weighted = snr0 * rho.unsqueeze(1)
        total_snr = weighted.sum(dim=-1, keepdim=True)
        interf_ratio = (total_snr - weighted).clamp_min(0.0) / float(self.cfg.snr_tr)
        sinr = snr0 / (1.0 + alpha * interf_ratio)
        return torch.where(self.bs_active.unsqueeze(1), sinr, torch.zeros_like(sinr))

    # ------------------------------------------------------------------ #
    # Vectorized polyline & uniform mobility
    # ------------------------------------------------------------------ #
    def _eval_polyline_pos(
        self,
        path_idx: torch.Tensor,
        s: torch.Tensor,
        lat: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate world ``(x, y)`` positions along ``path_idx`` at arc length ``s`` + lateral offset ``lat``."""
        K = _POLY_SAMPLES
        L = self._path_len[path_idx]
        u = (s / L.clamp_min(1e-6)).clamp(0.0, 1.0) * (K - 1)
        i0 = u.to(torch.int64).clamp(0, K - 2)
        i1 = i0 + 1
        frac = (u - i0.to(torch.float32)).unsqueeze(-1)

        p0 = self._path_pts[path_idx, i0]
        p1 = self._path_pts[path_idx, i1]
        n0 = self._path_norms[path_idx, i0]
        pos = p0 + frac * (p1 - p0) + lat.unsqueeze(-1) * n0
        pos[..., 0] = pos[..., 0].clamp(0.0, float(self.cfg.width))
        pos[..., 1] = pos[..., 1].clamp(0.0, float(self.cfg.height))
        return pos

    def _init_mobility(self, mask: torch.Tensor) -> None:
        if self._use_polylines:
            u_path = self._rand_u(mask)
            # Length-weighted categorical sample via searchsorted on CDF
            p_idx = torch.searchsorted(self._path_cdf, u_path).clamp(0, self._path_len.shape[0] - 1)
            L = self._path_len[p_idx]
            hw = self._path_hw[p_idx]
            dual = self._path_dual[p_idx]

            s = self._rand_u(mask) * L
            d = torch.where(self._rand_u(mask) < 0.5, 1.0, -1.0)
            lat_dual = d * (0.25 + 0.50 * self._rand_u(mask)) * hw
            lat_single = (self._rand_u(mask) * 2.0 - 1.0) * (0.65 * hw)
            lat = torch.where(dual, lat_dual, lat_single)

            self._ue_path[mask] = p_idx
            self._ue_s[mask] = s
            self._ue_dir[mask] = d
            self._ue_lat[mask] = lat

            pos = self._eval_polyline_pos(p_idx, s, lat)
            self.ue_pos[mask] = pos
            self.ue_wp[mask] = pos
            self.ue_vel[mask] = 0.0
        else:
            W, H = float(self.cfg.width), float(self.cfg.height)
            pos = torch.stack((self._rand_u(mask) * W, self._rand_u(mask) * H), dim=-1)
            wp = torch.stack((self._rand_u(mask) * W, self._rand_u(mask) * H), dim=-1)
            self.ue_pos[mask] = pos
            self.ue_wp[mask] = wp
            self.ue_vel[mask] = 0.0

        self.ue_trail[mask] = self.ue_pos[mask].unsqueeze(2).expand(-1, -1, _TRAIL_LEN, -1)

    def _step_mobility(self) -> None:
        vel = float(self.cfg.velocity)
        if vel <= 0.0:
            self.ue_vel.zero_()
            return
        if self._use_polylines:
            L = self._path_len[self._ue_path]
            closed = self._path_closed[self._ue_path]
            dual = self._path_dual[self._ue_path]

            s_raw = self._ue_s + self._ue_dir * vel
            # Closed loops wrap smoothly; open roads bounce at endpoints
            s_wrap = torch.remainder(s_raw, L)
            over_hi = s_raw > L
            under_lo = s_raw < 0.0
            bounce = (~closed) & (over_hi | under_lo)
            zeros_L = torch.zeros_like(L)
            s_open = torch.where(over_hi, torch.clamp(2.0 * L - s_raw, min=zeros_L, max=L), s_raw)
            s_open = torch.where(under_lo, torch.clamp(-s_raw, min=zeros_L, max=L), s_open)

            self._ue_s = torch.where(closed, s_wrap, s_open)
            self._ue_dir = torch.where(bounce, -self._ue_dir, self._ue_dir)
            self._ue_lat = torch.where(bounce & dual, -self._ue_lat, self._ue_lat)

            new_pos = self._eval_polyline_pos(self._ue_path, self._ue_s, self._ue_lat)
            self.ue_vel = new_pos - self.ue_pos
            self.ue_pos = new_pos
        else:
            W, H = float(self.cfg.width), float(self.cfg.height)
            diff = self.ue_wp - self.ue_pos
            dist = torch.linalg.norm(diff, dim=-1, keepdim=True)
            arrived = dist.squeeze(-1) <= vel
            step_vec = torch.where(dist > 1e-8, diff / dist.clamp_min(1e-8) * vel, torch.zeros_like(diff))
            new_pos = torch.where(arrived.unsqueeze(-1), self.ue_wp, self.ue_pos + step_vec)
            self.ue_vel = new_pos - self.ue_pos
            self.ue_pos = new_pos

            new_wp = torch.stack((self._rand_u() * W, self._rand_u() * H), dim=-1)
            self.ue_wp = torch.where(arrived.unsqueeze(-1), new_wp, self.ue_wp)

        self.ue_trail[:, :, :-1] = self.ue_trail[:, :, 1:].clone()
        self.ue_trail[:, :, -1] = self.ue_pos

    # ------------------------------------------------------------------ #
    # Observation assembly
    # ------------------------------------------------------------------ #
    def _build_obs(self, sinr: torch.Tensor) -> torch.Tensor:
        conn_f = self.conn.to(torch.float32)
        max_sinr = sinr.max(dim=-1, keepdim=True).values.clamp_min(1e-30)
        norm_sinr = torch.where(self.bs_active.unsqueeze(1), sinr / max_sinr, torch.zeros_like(sinr))
        util = self.last_util.unsqueeze(-1)
        block = torch.cat((conn_f, norm_sinr, util), dim=-1)
        return block.reshape(self.num_envs, self.U * (2 * self.M + 1))

    # ------------------------------------------------------------------ #
    # Public reset / step
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        mask: torch.Tensor,
        num_bs: torch.Tensor,
        stations: torch.Tensor,
        seeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = mask.to(self.device, dtype=torch.bool)
        if mask.any():
            n_bs_m = num_bs[mask].to(self.device, dtype=torch.int64)
            st_m = stations[mask].to(self.device, dtype=torch.float32)
            seeds_m = seeds[mask].to(self.device, dtype=torch.int64)

            self.num_bs[mask] = n_bs_m
            self.bs_pos[mask] = st_m[:, :, :2]
            self.bs_tx[mask] = st_m[:, :, 2]

            bs_idx = torch.arange(self.M, device=self.device).unsqueeze(0)
            active_m = bs_idx < n_bs_m.unsqueeze(1)
            self.bs_active[mask] = active_m

            am_m = torch.zeros((int(mask.sum().item()), self.U, self.M + 1), dtype=torch.bool, device=self.device)
            am_m[:, :, 0] = True
            am_m[:, :, 1:] = active_m.unsqueeze(1)
            self.action_mask[mask] = am_m

            self.rng_state[mask] = (seeds_m.unsqueeze(1) ^ self._ue_offsets) & _U32_MASK

            self.conn[mask] = False
            self.last_rates[mask] = 0.0
            self.last_util[mask] = -1.0
            self.step_count[mask] = 0

            self._init_mobility(mask)

        sinr = self.compute_sinr()
        self.last_sinr = sinr
        return self._build_obs(sinr), self.action_mask

    def step(
        self,
        actions: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(actions, torch.Tensor):
            a = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        else:
            a = actions.to(device=self.device, dtype=torch.int64)
        a = a.reshape(self.num_envs, self.U).clamp(0, self.M)
        a = torch.where(a <= self.num_bs.unsqueeze(1), a, torch.zeros_like(a))

        sinr = self.compute_sinr()
        self.conn = self.conn & (sinr > self.cfg.snr_tr) & self.bs_active.unsqueeze(1)

        toggle_mask = F.one_hot(a, num_classes=self.M + 1)[..., 1:].to(torch.bool)
        disconnect = self.conn & toggle_mask
        connect = (~self.conn) & toggle_mask & (sinr > self.cfg.snr_tr) & self.bs_active.unsqueeze(1)
        self.conn = (self.conn & ~disconnect) | connect

        if self.cfg.interference_factor > 0.0:
            sinr = self.compute_sinr()

        n_conn = self.conn.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float32)
        max_rate = torch.where(
            (sinr > self.cfg.snr_tr) & self.conn,
            float(self.cfg.bw) * torch.log2(1.0 + sinr),
            torch.zeros_like(sinr),
        )
        rates = max_rate / n_conn
        if self.cfg.handover_overhead > 0.0:
            rates = torch.where(connect, rates * (1.0 - float(self.cfg.handover_overhead)), rates)
        self.last_rates = rates

        macro_rate = rates.sum(dim=-1)
        log_rate = 10.0 * torch.log10(macro_rate.clamp_min(1e-30))
        raw_util = torch.where(
            macro_rate > 0.0,
            torch.clamp(log_rate, -20.0, 20.0),
            torch.full_like(macro_rate, -20.0),
        )
        util = raw_util / 20.0
        self.last_util = util
        rewards = util.mean(dim=-1)

        self._step_mobility()
        post_sinr = self.compute_sinr()
        self.last_sinr = post_sinr
        obs = self._build_obs(post_sinr)

        self.step_count += 1
        truncated = self.step_count >= int(self.cfg.ep_max_time)
        terminated = torch.zeros_like(truncated)
        return obs, rewards, terminated, truncated
