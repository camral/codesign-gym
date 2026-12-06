"""Codesign-aware natively vectorized LQ-structure environment backed by PyTorch.

Runs all ``num_envs`` mass-spring-damper chains in batched PyTorch tensors via
:class:`~envs.lq_structure.torch_engine.TorchLQEngine` (CPU & GPU), supporting
transition-level embodiment changes, partial resets (``reset_mask``), Gymnasium
``NEXT_STEP`` autoresets, and cached per-lane plant info dicts.
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from core.codesign_vec_env import CoDesignVecEnv
from core.embodiment_batch import split_dict_designs
from core.seeding import lane_seeds

from . import designs, dynamics
from .config import LQConfig
from .designs import EMB_KEYS
from .rendering import ChainRenderer
from .torch_engine import TorchLQEngine


def _split_embodiment(embodiment, num_envs: int) -> list[dict | None]:
    return split_dict_designs(embodiment, num_envs, {k: 1 for k in EMB_KEYS})


class LQStructureVectorEnv(CoDesignVecEnv):
    """Natively batched PyTorch LQ-structure co-design environment (CPU & GPU)."""

    metadata = {
        "autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP,
        "supports_partial_reset": True,
        "render_modes": ["human", "rgb_array", "filament_3d"],
        "render_fps": 20,
    }

    def __init__(
        self,
        cfg: LQConfig,
        num_envs: int,
        is_eval_env: bool = False,
        render_mode: str | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")

        self.render_mode = render_mode
        self.cfg = cfg
        self.device = torch.device(device)
        self.n = int(cfg.n)

        emb_space = designs.build_embodiment_space(cfg)
        base_emb = designs.base_embodiment(cfg)
        u_bound = cfg.u_max if cfg.u_max is not None else np.inf
        act_space = spaces.Box(low=-u_bound, high=u_bound, shape=(cfg.n,), dtype=np.float64)
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(designs.observation_dim(cfg),), dtype=np.float64)

        super().__init__(
            num_envs,
            obs_space,
            act_space,
            emb_space,
            base_emb,
            is_eval_env=is_eval_env,
        )

        self.engine = TorchLQEngine(num_envs, cfg, device=self.device)
        self._np_rng = np.random.default_rng()

        self._has_reset = False
        self._valid = np.zeros(num_envs, dtype=bool)
        self._autoreset = np.zeros(num_envs, dtype=bool)
        self._embs: list[dict[str, np.ndarray] | None] = [None] * num_envs
        self._plant_cache: list[dict[str, Any] | None] = [None] * num_envs
        self._last_obs: Optional[np.ndarray] = None
        self._last_state = np.zeros((num_envs, cfg.state_dim), dtype=np.float64)
        self._last_u: list[np.ndarray | None] = [None] * num_envs
        self._renderers: list[ChainRenderer | None] = [None] * num_envs
        self._scenes3d: list = [None] * num_envs          # filament_3d scenes (render3d.ChainScene3D), made on first render
        self._filament_ok: bool | None = None

    # --- helpers ------------------------------------------------------------------

    def _build_plant_dict(self, lane_idx: int) -> dict[str, Any]:
        """Extract cached numpy plant dict for ``lane_idx`` from engine tensors."""
        eng = self.engine
        act = eng.actuators[lane_idx].detach().cpu().numpy()
        sen = eng.sensors[lane_idx].detach().cpu().numpy()
        A_cont = eng.A_cont[lane_idx].detach().cpu().numpy().astype(np.float64)
        Ad = eng.Ad[lane_idx].detach().cpu().numpy().astype(np.float64)
        Gd = eng.Gd[lane_idx].detach().cpu().numpy().astype(np.float64)
        act_idx = np.flatnonzero(act)
        Bd = Gd[:, act_idx].copy()
        Cs = dynamics.sensor_matrix(sen)
        return {
            "A_cont": A_cont,
            "Ad": Ad,
            "Bd": Bd,
            "Gd": Gd,
            "Cs": Cs,
            "n_actuators": int(act_idx.size),
            "n_sensors": int(sen.sum()),
        }

    def _emb_copy(self, lane_idx: int) -> Optional[dict[str, np.ndarray]]:
        e = self._embs[lane_idx]
        return None if e is None else {k: v.copy() for k, v in e.items()}

    def _pack_designs(self, embs: list[dict[str, np.ndarray] | None], mask: np.ndarray):
        N, n = self.num_envs, self.n
        masses = np.ones((N, n), dtype=np.float64)
        stiff = np.ones((N, n), dtype=np.float64)
        damp = np.ones((N, n), dtype=np.float64)
        acts = np.ones((N, n), dtype=bool)
        sens = np.ones((N, n), dtype=bool)
        for i in np.flatnonzero(mask):
            e = embs[i]
            masses[i] = e["masses"]
            stiff[i] = e["stiffness"]
            damp[i] = e["damping"]
            acts[i] = e["actuators"].astype(bool)
            sens[i] = e["sensors"].astype(bool)
        return (
            torch.as_tensor(masses, dtype=self.engine.dtype, device=self.device),
            torch.as_tensor(stiff, dtype=self.engine.dtype, device=self.device),
            torch.as_tensor(damp, dtype=self.engine.dtype, device=self.device),
            torch.as_tensor(acts, dtype=torch.bool, device=self.device),
            torch.as_tensor(sens, dtype=torch.bool, device=self.device),
        )

    # --- codesign extension -------------------------------------------------------

    def _validate_embodiment(self, embodiment) -> np.ndarray:
        try:
            split = _split_embodiment(embodiment, self.num_envs)
        except (TypeError, ValueError):
            return np.zeros(self.num_envs, dtype=bool)
        valid = np.zeros(self.num_envs, dtype=bool)
        for i, emb in enumerate(split):
            if emb is None:
                valid[i] = True
            else:
                try:
                    ok, _ = designs.validate_embodiment(emb, self.cfg)
                    valid[i] = bool(ok)
                except (TypeError, ValueError, KeyError):
                    valid[i] = False
        return valid

    # --- vector API (extended) ----------------------------------------------------

    def _reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, Any] | None = None,
        embodiment=None,
    ):
        mask = np.ones(self.num_envs, dtype=bool)
        if options is not None and "reset_mask" in options:
            mask = np.asarray(options["reset_mask"], dtype=bool)
            if mask.shape != (self.num_envs,):
                raise ValueError("reset_mask must have shape (num_envs,)")
            if not self._has_reset or self._last_obs is None:
                raise ValueError("a full reset is required before a partial reset")

        if seed is not None:
            parsed = lane_seeds(seed, self.num_envs)
            if isinstance(seed, (int, np.integer)):
                self._np_rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
            seeds_np = np.array(
                [int(self._np_rng.integers(2**31 - 1)) if s is None else int(s) for s in parsed],
                dtype=np.int64,
            )
        else:
            seeds_np = self._np_rng.integers(0, 2**31 - 1, size=self.num_envs, dtype=np.int64)

        split = _split_embodiment(embodiment, self.num_envs)
        rejected = np.zeros(self.num_envs, dtype=bool)
        apply_mask = np.zeros(self.num_envs, dtype=bool)

        for i in range(self.num_envs):
            if not mask[i]:
                continue
            raw = split[i]
            if raw is None:
                norm = designs.coerce_embodiment(self.base_embodiment, self.cfg)
            else:
                ok, _ = designs.validate_embodiment(raw, self.cfg)
                norm = designs.coerce_embodiment(raw, self.cfg) if ok else None
            if norm is None:
                rejected[i] = True
                self._valid[i] = False
                self._embs[i] = None
                self._plant_cache[i] = None
                self._autoreset[i] = False
            else:
                apply_mask[i] = True
                self._valid[i] = True
                self._embs[i] = norm
                self._autoreset[i] = False

        if apply_mask.any():
            m_t, k_t, c_t, a_t, s_t = self._pack_designs(self._embs, apply_mask)
            obs_t = self.engine.reset(
                mask=torch.as_tensor(apply_mask, dtype=torch.bool, device=self.device),
                masses=m_t,
                stiffness=k_t,
                damping=c_t,
                actuators=a_t,
                sensors=s_t,
                seeds=torch.as_tensor(seeds_np, dtype=torch.int64, device=self.device),
            )
            obs_eng = obs_t.detach().cpu().numpy().astype(np.float64)
            x_eng = self.engine.x.detach().cpu().numpy().astype(np.float64)
            for i in np.flatnonzero(apply_mask):
                self._plant_cache[i] = self._build_plant_dict(i)
                self._last_state[i] = x_eng[i]
                self._last_u[i] = None
                if self._renderers[i] is not None:
                    self._renderers[i].reset_history(x_eng[i])
        else:
            obs_eng = np.zeros((self.num_envs, designs.observation_dim(self.cfg)), dtype=np.float64)

        obs = np.zeros((self.num_envs, designs.observation_dim(self.cfg)), dtype=np.float64) if self._last_obs is None else self._last_obs.copy()
        for i in range(self.num_envs):
            if not mask[i]:
                continue
            if rejected[i]:
                obs[i] = 0.0
                self._last_state[i] = 0.0
            else:
                obs[i] = obs_eng[i]

        self._has_reset = True
        self._last_obs = obs
        info = {
            "state": self._last_state.copy(),
            "embodiment": [self._emb_copy(i) for i in range(self.num_envs)],
            "plant": list(self._plant_cache),
        }
        return obs, rejected, info

    def _step(self, actions: np.ndarray, embodiment=None):
        if not self._has_reset or np.any(~self._valid & ~self._autoreset):
            raise RuntimeError(
                "step called before a successful reset (embodiment was rejected or reset not called)"
            )

        autoreset_mask = self._autoreset.copy()
        split = _split_embodiment(embodiment, self.num_envs)

        # 1. Apply any transition-level embodiment changes on non-autoreset lanes
        change_mask = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            if autoreset_mask[i] or split[i] is None:
                continue
            ok, reason = designs.validate_embodiment(split[i], self.cfg)
            if not ok:
                raise ValueError(f"invalid embodiment passed to step: {reason}")
            self._embs[i] = designs.coerce_embodiment(split[i], self.cfg)
            change_mask[i] = True

        if change_mask.any():
            m_t, k_t, c_t, a_t, s_t = self._pack_designs(self._embs, change_mask)
            self.engine.update_plants(
                torch.as_tensor(change_mask, dtype=torch.bool, device=self.device),
                m_t, k_t, c_t, a_t, s_t,
            )
            for i in np.flatnonzero(change_mask):
                self._plant_cache[i] = self._build_plant_dict(i)

        # 2. Batched physics step across all lanes
        obs_t, rew_t, term_t, trunc_t, pre_x_t, u_eff_t, cost_t = self.engine.step(actions)
        obs = obs_t.detach().cpu().numpy().astype(np.float64)
        rewards = rew_t.detach().cpu().numpy().astype(np.float64)
        terms = term_t.detach().cpu().numpy().astype(bool)
        truncs = trunc_t.detach().cpu().numpy().astype(bool)
        pre_x = pre_x_t.detach().cpu().numpy().astype(np.float64)
        u_eff = u_eff_t.detach().cpu().numpy().astype(np.float64)
        costs = cost_t.detach().cpu().numpy().astype(np.float64)
        n_acts = self.engine.n_actuators.detach().cpu().numpy().astype(np.int64)
        rejected = np.zeros(self.num_envs, dtype=bool)

        applied_control: list[np.ndarray | None] = [
            None if autoreset_mask[i] else u_eff[i, : n_acts[i]].copy()
            for i in range(self.num_envs)
        ]

        # 3. Handle NEXT_STEP autoresets (overwrite those lanes cleanly)
        if autoreset_mask.any():
            rst_apply = np.zeros(self.num_envs, dtype=bool)
            for i in np.flatnonzero(autoreset_mask):
                raw = split[i]
                if raw is not None:
                    ok, _ = designs.validate_embodiment(raw, self.cfg)
                    norm = designs.coerce_embodiment(raw, self.cfg) if ok else None
                else:
                    norm = self._embs[i] or designs.coerce_embodiment(self.base_embodiment, self.cfg)
                if norm is None:
                    rejected[i] = True
                    self._valid[i] = False
                    self._embs[i] = None
                    self._plant_cache[i] = None
                else:
                    self._embs[i] = norm
                    self._valid[i] = True
                    rst_apply[i] = True

            if rst_apply.any():
                m_t, k_t, c_t, a_t, s_t = self._pack_designs(self._embs, rst_apply)
                seeds_np = self._np_rng.integers(0, 2**31 - 1, size=self.num_envs, dtype=np.int64)
                rst_obs_t = self.engine.reset(
                    mask=torch.as_tensor(rst_apply, dtype=torch.bool, device=self.device),
                    masses=m_t, stiffness=k_t, damping=c_t, actuators=a_t, sensors=s_t,
                    seeds=torch.as_tensor(seeds_np, dtype=torch.int64, device=self.device),
                )
                rst_obs = rst_obs_t.detach().cpu().numpy().astype(np.float64)
                rst_x = self.engine.x.detach().cpu().numpy().astype(np.float64)
                for i in np.flatnonzero(rst_apply):
                    obs[i] = rst_obs[i]
                    pre_x[i] = rst_x[i]
                    self._plant_cache[i] = self._build_plant_dict(i)
                    if self._renderers[i] is not None:
                        self._renderers[i].reset_history(rst_x[i])

            for i in np.flatnonzero(autoreset_mask & rejected):
                obs[i] = 0.0
                pre_x[i] = 0.0

            rewards[autoreset_mask] = 0.0
            terms[autoreset_mask] = False
            truncs[autoreset_mask] = False
            costs[autoreset_mask] = 0.0
            n_acts[autoreset_mask] = 0
            self._autoreset[autoreset_mask] = False

        stepped_mask = ~autoreset_mask
        self._autoreset[stepped_mask] = terms[stepped_mask] | truncs[stepped_mask]
        self._last_obs = obs
        self._last_state = pre_x.copy()
        self._last_u = applied_control

        # Update any active renderers' histories
        cur_x = self.engine.x.detach().cpu().numpy().astype(np.float64)
        for i in np.flatnonzero(stepped_mask):
            if self._renderers[i] is not None:
                self._renderers[i].record_step(cur_x[i], float(costs[i]), float(rewards[i]))

        info = {
            "embodiment_rejected": rejected,
            "n_actuators": n_acts,
            "state": pre_x,
            "applied_control": applied_control,
            "stage_cost": costs,
            "embodiment": [self._emb_copy(i) for i in range(self.num_envs)],
            "plant": list(self._plant_cache),
        }
        return obs, rewards, terms, truncs, info

    def render(self, env_idx: Optional[int] = None):
        """Render every sub-env (returns tuple) or a single ``env_idx`` frame."""
        if self.render_mode is None or not self._has_reset:
            return None if env_idx is not None else (None,) * self.num_envs

        def _render_one(i: int):
            if not self._valid[i] or self._embs[i] is None:
                return None
            if self._renderers[i] is None:
                mode2d = "rgb_array" if self.render_mode == "filament_3d" else self.render_mode   # filament_3d falling back to 2D
                self._renderers[i] = ChainRenderer(self.n, mode2d, fps=self.metadata["render_fps"], cfg=self.cfg)
                self._renderers[i].reset_history(self.engine.x[i].detach().cpu().numpy())
            return self._renderers[i].render(
                self.engine.x[i].detach().cpu().numpy(),
                self._embs[i],
                applied_control=self._last_u[i],
                step=int(self.engine.step_count[i].item()),
            )

        if self.render_mode == "filament_3d" and self._use_filament():
            render = self._render_one_3d
        else:
            render = _render_one
        if env_idx is not None:
            return render(int(env_idx))
        return tuple(render(i) for i in range(self.num_envs))

    def _use_filament(self) -> bool:
        """filament_3d frames if a Filament context can be made here; else one RuntimeWarning and the 2D view from then on."""
        if self._filament_ok is None:
            from core.render3d import filament_available, warn_fallback

            self._filament_ok = filament_available()
            if not self._filament_ok:
                warn_fallback("LQStructure")
        return self._filament_ok

    def _render_one_3d(self, i: int):
        if not self._valid[i] or self._embs[i] is None:
            return None
        if self._scenes3d[i] is None:
            from .render3d import ChainScene3D

            self._scenes3d[i] = ChainScene3D(self.cfg, self.n)
        return self._scenes3d[i].render(self.engine.x[i].detach().cpu().numpy(), self._embs[i], applied_control=self._last_u[i])

    def close_extras(self, **kwargs):
        for r in self._renderers:
            if r is not None:
                r.close()
        self._renderers = [None] * self.num_envs
        for sc in self._scenes3d:
            if sc is not None:
                sc.close()
        self._scenes3d = [None] * self.num_envs
