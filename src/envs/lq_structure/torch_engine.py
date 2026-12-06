"""Native batched PyTorch simulation engine for LQStructure-* (CPU & GPU).

Vectorizes all ``num_envs`` mass-spring-damper chains into batched tensors of
shape ``(N, 2n)`` and discretizes ``(A, B, G)`` in a single batched
``torch.linalg.matrix_exp`` call whenever a lane's embodiment changes.
Uses ``float64`` by default (or ``float32`` on MPS) to preserve exact analytical
LQR / LQG / QP parity.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .config import LQConfig

_U32_MASK = 0xFFFFFFFF


class TorchLQEngine:
    """Batched discrete-time linear-quadratic mass-spring-damper simulator."""

    def __init__(
        self,
        num_envs: int,
        cfg: LQConfig,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        # MPS does not support float64; use float64 on CPU/CUDA for exact LQ parity.
        self.dtype = torch.float32 if self.device.type == "mps" else torch.float64

        self.n = int(cfg.n)
        self.state_dim = 2 * self.n
        N, n = self.num_envs, self.n

        # Precompute diagonal cost weights (avoid allocating Q() every step).
        q_diag = np.concatenate([np.full(n, cfg.q_pos), np.full(n, cfg.q_vel)])
        self._q_diag = torch.tensor(q_diag, dtype=self.dtype, device=self.device)  # (2n,)
        self._eye_n = torch.eye(n, dtype=self.dtype, device=self.device)

        # Plant matrices per lane (N, ...)
        self.A_cont = torch.zeros((N, 2 * n, 2 * n), dtype=self.dtype, device=self.device)
        self.Ad = torch.zeros((N, 2 * n, 2 * n), dtype=self.dtype, device=self.device)
        self.Gd = torch.zeros((N, 2 * n, n), dtype=self.dtype, device=self.device)
        # Bd_packed[:, :, k] holds the k-th active actuator column of Gd (0 for k >= n_act)
        self.Bd_packed = torch.zeros((N, 2 * n, n), dtype=self.dtype, device=self.device)

        # Current embodiment tensors
        self.masses = torch.ones((N, n), dtype=self.dtype, device=self.device)
        self.stiffness = torch.ones((N, n), dtype=self.dtype, device=self.device)
        self.damping = torch.ones((N, n), dtype=self.dtype, device=self.device)
        self.actuators = torch.ones((N, n), dtype=torch.bool, device=self.device)
        self.sensors = torch.ones((N, n), dtype=torch.bool, device=self.device)
        self.n_actuators = torch.full((N,), n, dtype=torch.int64, device=self.device)
        self.act_slot_mask = torch.ones((N, n), dtype=self.dtype, device=self.device)

        # Episode state
        self.x = torch.zeros((N, 2 * n), dtype=self.dtype, device=self.device)
        self.step_count = torch.zeros((N,), dtype=torch.int64, device=self.device)

        # Vectorized per-(lane, dim) deterministic PRNG (uint32 stored in int64)
        self.rng_state = torch.zeros((N, 2 * n), dtype=torch.int64, device=self.device)
        self._dim_offsets = torch.arange(2 * n, dtype=torch.int64, device=self.device).unsqueeze(0) * 0x9E3779B9

    # ------------------------------------------------------------------ #
    # Vectorized deterministic PRNG (Box-Muller Gaussian)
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
        return (z & 0x00FFFFFF).to(self.dtype) / 16777216.0

    def _randn(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        u1 = self._rand_u(mask).clamp_min(1e-12)
        u2 = self._rand_u(mask)
        return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)

    # ------------------------------------------------------------------ #
    # Batched plant assembly & ZOH discretization via matrix_exp
    # ------------------------------------------------------------------ #
    @staticmethod
    def _tridiagonal_batch(v: torch.Tensor) -> torch.Tensor:
        """Build ``(K, n, n)`` wall-anchored tridiagonal coupling matrices from ``v (K, n)``."""
        K, n = v.shape
        M = torch.zeros((K, n, n), dtype=v.dtype, device=v.device)
        diag = v.clone()
        if n > 1:
            diag[:, :-1] = diag[:, :-1] + v[:, 1:]
        idx = torch.arange(n, device=v.device)
        M[:, idx, idx] = diag
        if n > 1:
            off = -v[:, 1:]
            M[:, idx[:-1], idx[1:]] = off
            M[:, idx[1:], idx[:-1]] = off
        return M

    def update_plants(
        self,
        mask: torch.Tensor,
        masses: torch.Tensor,
        stiffness: torch.Tensor,
        damping: torch.Tensor,
        actuators: torch.Tensor,
        sensors: torch.Tensor,
    ) -> None:
        """Rebuild continuous & discrete plant matrices for lanes selected by ``mask``."""
        mask = mask.to(self.device, dtype=torch.bool)
        if not mask.any():
            return

        n = self.n
        m = masses[mask].to(device=self.device, dtype=self.dtype)
        k = stiffness[mask].to(device=self.device, dtype=self.dtype)
        c = damping[mask].to(device=self.device, dtype=self.dtype)
        act = actuators[mask].to(device=self.device, dtype=torch.bool)
        sen = sensors[mask].to(device=self.device, dtype=torch.bool)
        K = m.shape[0]

        self.masses[mask] = m
        self.stiffness[mask] = k
        self.damping[mask] = c
        self.actuators[mask] = act
        self.sensors[mask] = sen

        # Build continuous-time A (K, 2n, 2n) and G (K, 2n, n)
        minv = 1.0 / m  # (K, n)
        K_mat = self._tridiagonal_batch(k)
        C_mat = self._tridiagonal_batch(c)

        A = torch.zeros((K, 2 * n, 2 * n), dtype=self.dtype, device=self.device)
        A[:, :n, n:] = self._eye_n.unsqueeze(0)
        A[:, n:, :n] = -minv.unsqueeze(-1) * K_mat
        A[:, n:, n:] = -minv.unsqueeze(-1) * C_mat

        # Single augmented matrix_exp gives BOTH Ad and Gd simultaneously!
        # (B columns are a subset of G columns, so Bd_packed is sliced directly from Gd.)
        aug = torch.zeros((K, 3 * n, 3 * n), dtype=self.dtype, device=self.device)
        aug[:, : 2 * n, : 2 * n] = A * float(self.cfg.dt)
        idx_n = torch.arange(n, device=self.device)
        aug[:, n + idx_n, 2 * n + idx_n] = minv * float(self.cfg.dt)

        E = torch.linalg.matrix_exp(aug)
        Ad = E[:, : 2 * n, : 2 * n]
        Gd = E[:, : 2 * n, 2 * n :]

        self.A_cont[mask] = A
        self.Ad[mask] = Ad
        self.Gd[mask] = Gd

        # Pack active actuator columns of Gd into leading slots 0..n_act-1
        n_act = act.sum(dim=-1)  # (K,)
        self.n_actuators[mask] = n_act
        slot_mask = (torch.arange(n, device=self.device).unsqueeze(0) < n_act.unsqueeze(1)).to(self.dtype)
        self.act_slot_mask[mask] = slot_mask

        # Sort actuator indices so active ones move to the front in ascending mass index
        # Stable sort key: 0 for active, 1 for inactive -> preserves ascending mass order
        order = torch.argsort((~act).to(torch.int64), dim=-1, stable=True)  # (K, n)
        order_exp = order.unsqueeze(1).expand(-1, 2 * n, -1)
        Bd_packed = torch.gather(Gd, dim=-1, index=order_exp) * slot_mask.unsqueeze(1)
        self.Bd_packed[mask] = Bd_packed

    # ------------------------------------------------------------------ #
    # Observation assembly (4n)
    # ------------------------------------------------------------------ #
    def _build_obs(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Assemble ``(N, 4n)`` observation: ``[measurement(2n), actuators(n), sensors(n)]``."""
        x = self.x
        if self.cfg.observation_mode == "full":
            meas = x
        else:
            sen_f = self.sensors.to(self.dtype)
            sen_2n = torch.cat((sen_f, sen_f), dim=-1)  # (N, 2n)
            if self.cfg.measurement_noise_std > 0.0:
                noise = self._randn() * float(self.cfg.measurement_noise_std)
                meas = (x + noise) * sen_2n
            else:
                meas = x * sen_2n
        return torch.cat((meas, self.actuators.to(self.dtype), self.sensors.to(self.dtype)), dim=-1)

    # ------------------------------------------------------------------ #
    # Reset & Step
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        mask: torch.Tensor,
        masses: torch.Tensor,
        stiffness: torch.Tensor,
        damping: torch.Tensor,
        actuators: torch.Tensor,
        sensors: torch.Tensor,
        seeds: torch.Tensor,
    ) -> torch.Tensor:
        """Reset masked lanes with designs and seeds; return batched obs ``(N, 4n)``."""
        mask = mask.to(self.device, dtype=torch.bool)
        if mask.any():
            self.update_plants(mask, masses, stiffness, damping, actuators, sensors)
            seeds_m = seeds[mask].to(self.device, dtype=torch.int64)
            self.rng_state[mask] = (seeds_m.unsqueeze(1) ^ self._dim_offsets) & _U32_MASK

            K = int(mask.sum().item())
            if self.cfg.reset_mode == "impulse":
                x0 = torch.zeros((K, 2 * self.n), dtype=self.dtype, device=self.device)
                x0[:, self.n] = 1.0
            else:
                z = self._randn(mask)
                pos = z[:, : self.n] * float(self.cfg.init_pos_std)
                vel = z[:, self.n :] * float(self.cfg.init_vel_std)
                x0 = torch.cat((pos, vel), dim=-1)
            self.x[mask] = x0
            self.step_count[mask] = 0

        return self._build_obs()

    def step(
        self,
        actions: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all lanes one step.

        Returns ``(obs, rewards, terminated, truncated, pre_state, u_eff, stage_cost)``.
        """
        if not isinstance(actions, torch.Tensor):
            u = torch.as_tensor(actions, dtype=self.dtype, device=self.device)
        else:
            u = actions.to(device=self.device, dtype=self.dtype)
        u = u.reshape(self.num_envs, self.n)

        if self.cfg.u_max is not None:
            u = u.clamp(-float(self.cfg.u_max), float(self.cfg.u_max))
        u_eff = u * self.act_slot_mask

        pre_x = self.x.clone()
        stage_cost = (pre_x * pre_x * self._q_diag).sum(dim=-1) + float(self.cfg.r_act) * (u_eff * u_eff).sum(dim=-1)
        rewards = -stage_cost * float(self.cfg.dt)

        # x+ = Ad x + Bd_packed u_eff + Gd w
        x_next = torch.bmm(self.Ad, pre_x.unsqueeze(-1)).squeeze(-1) + torch.bmm(
            self.Bd_packed, u_eff.unsqueeze(-1)
        ).squeeze(-1)
        if self.cfg.process_noise_std > 0.0:
            w = self._randn()[:, : self.n] * float(self.cfg.process_noise_std)
            x_next = x_next + torch.bmm(self.Gd, w.unsqueeze(-1)).squeeze(-1)

        self.x = x_next
        self.step_count += 1
        truncated = self.step_count >= int(self.cfg.horizon)
        terminated = torch.zeros_like(truncated)
        obs = self._build_obs()
        return obs, rewards, terminated, truncated, pre_x, u_eff, stage_cost
