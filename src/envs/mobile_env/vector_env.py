"""Codesign-aware natively vectorized mobile-env environment backed by PyTorch.

``MobileEnvVectorEnv`` runs all ``num_envs`` lanes simultaneously in
:class:`~envs.mobile_env.torch_engine.TorchMobileEngine` on CPU or GPU, and
plumbs a batch of embodiments (base-station deployments) through ``reset`` and
``step``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from core.codesign_vec_env import CoDesignVecEnv
from core.embodiment_batch import split_dict_designs
from core.seeding import lane_seeds

from . import embodiment as emb_mod
from .config import MobileEnvConfig
from .render import NetworkRenderer
from .torch_engine import TorchMobileEngine

BatchedEmb = Union[None, Mapping[str, Any], Sequence[Optional[Mapping[str, Any]]]]


def _validate_single_embodiment(
    embodiment: Any,
    emb_space: spaces.Space,
    cfg: MobileEnvConfig,
) -> Optional[emb_mod.EmbType]:
    """Validate one embodiment against space + network rules; return normalized or None."""
    if not isinstance(embodiment, Mapping) or set(embodiment) != set(emb_mod.EMBODIMENT_KEYS):
        return None
    try:
        coerced = {
            "num_bs": np.asarray(embodiment["num_bs"]),
            "stations": np.asarray(embodiment["stations"], dtype=np.float32),
        }
    except (TypeError, ValueError):
        return None
    if not emb_space.contains(coerced):
        return None
    if not emb_mod.validate_embodiment(coerced, cfg):
        return None
    return {
        "num_bs": int(coerced["num_bs"]),
        "stations": np.array(coerced["stations"], dtype=np.float32),
    }


class MobileEnvVectorEnv(CoDesignVecEnv):
    """Natively batched PyTorch mobile-env co-design environment (CPU & GPU)."""

    metadata = {
        "autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP,
        "supports_transition_embodiment": False,
        "supports_partial_reset": True,
        "render_modes": ["human", "rgb_array", "filament_3d"],
    }

    def __init__(
        self,
        num_envs: int,
        *,
        cfg: MobileEnvConfig,
        is_eval_env: bool = False,
        render_mode: Optional[str] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")

        self.render_mode = render_mode
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_ues = int(cfg.num_ues)
        self.max_bs = int(cfg.max_bs)

        emb_space = emb_mod.make_embodiment_space(cfg)
        base_emb = emb_mod.base_embodiment(cfg)
        obs_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_ues * (2 * self.max_bs + 1),),
            dtype=np.float32,
        )
        act_space = spaces.MultiDiscrete([self.max_bs + 1] * self.num_ues)

        super().__init__(
            num_envs,
            obs_space,
            act_space,
            emb_space,
            base_emb,
            is_eval_env=is_eval_env,
        )

        self.engine = TorchMobileEngine(num_envs, cfg, device=self.device)
        self._renderer: Optional[NetworkRenderer] = NetworkRenderer(cfg) if render_mode is not None else None
        self._scenes3d: list = [None] * self.num_envs      # filament_3d scenes (render3d.NetworkScene3D), made on first render
        self._filament_ok: Optional[bool] = None
        self._np_rng = np.random.default_rng()

        self._has_reset = False
        self._valid = np.zeros(self.num_envs, dtype=bool)
        self._autoreset = np.zeros(self.num_envs, dtype=bool)
        self._last_obs: Optional[np.ndarray] = None
        self._last_num_bs = np.zeros(self.num_envs, dtype=np.int64)
        self._last_action_mask = np.zeros((self.num_envs, self.num_ues, self.max_bs + 1), dtype=bool)
        self._last_action_mask[:, :, 0] = True
        self._current_embodiments: List[Optional[emb_mod.EmbType]] = [None] * self.num_envs

    # ------------------------------------------------------------------ #
    # Codesign API helpers
    # ------------------------------------------------------------------ #
    def _validate_embodiment(self, embodiment: BatchedEmb) -> np.ndarray:
        """Validate a batch of designs; returns a boolean array of shape ``(num_envs,)``."""
        try:
            embs = self._split_embodiment(embodiment)
        except (TypeError, ValueError):
            return np.zeros(self.num_envs, dtype=bool)
        valid = np.zeros(self.num_envs, dtype=bool)
        for i, emb in enumerate(embs):
            if emb is None:
                valid[i] = True
            else:
                valid[i] = _validate_single_embodiment(emb, self.embodiment_space, self.cfg) is not None
        return valid

    def _split_embodiment(self, embodiment: BatchedEmb) -> List[Optional[emb_mod.EmbType]]:
        return split_dict_designs(embodiment, self.num_envs, {"num_bs": 0, "stations": 2})

    def _draw_lane_seeds(self, seed: Any) -> np.ndarray:
        raw = lane_seeds(seed, self.num_envs)
        out = np.empty(self.num_envs, dtype=np.int64)
        for i, s in enumerate(raw):
            out[i] = int(self._np_rng.integers(2**31 - 1)) if s is None else int(s)
        return out

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #
    def _reset(
        self,
        *,
        seed: Optional[Union[int, Sequence[int]]] = None,
        options: Optional[dict] = None,
        embodiment: BatchedEmb = None,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        options = dict(options or {})
        mask = np.ones(self.num_envs, dtype=bool)
        if "reset_mask" in options:
            mask = np.asarray(options.pop("reset_mask"), dtype=bool)
            if mask.shape != (self.num_envs,):
                raise ValueError("reset_mask must have shape (num_envs,)")
            if not self._has_reset or self._last_obs is None:
                raise ValueError("a full reset is required before a partial reset")

        if seed is not None:
            parsed = lane_seeds(seed, self.num_envs)
            # Re-seed np_rng deterministically when a full integer seed is given so subsequent unseeded resets are well-defined.
            if isinstance(seed, (int, np.integer)):
                self._np_rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
            seeds_np = np.array(
                [int(self._np_rng.integers(2**31 - 1)) if s is None else int(s) for s in parsed],
                dtype=np.int64,
            )
        else:
            seeds_np = self._np_rng.integers(0, 2**31 - 1, size=self.num_envs, dtype=np.int64)

        embs = self._split_embodiment(embodiment)
        rejected = np.zeros(self.num_envs, dtype=bool)
        num_bs_np = np.zeros(self.num_envs, dtype=np.int64)
        stations_np = np.zeros((self.num_envs, self.max_bs, 3), dtype=np.float32)

        apply_mask = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            if not mask[i]:
                continue
            raw_emb = embs[i]
            if raw_emb is None:
                norm = emb_mod.base_embodiment(self.cfg)
            else:
                norm = _validate_single_embodiment(raw_emb, self.embodiment_space, self.cfg)
            if norm is None:
                rejected[i] = True
                self._valid[i] = False
                self._current_embodiments[i] = None
                self._autoreset[i] = False
            else:
                apply_mask[i] = True
                self._valid[i] = True
                self._current_embodiments[i] = norm
                self._autoreset[i] = False
                num_bs_np[i] = norm["num_bs"]
                stations_np[i] = norm["stations"]

        if apply_mask.any():
            obs_t, am_t = self.engine.reset(
                mask=torch.as_tensor(apply_mask, dtype=torch.bool, device=self.device),
                num_bs=torch.as_tensor(num_bs_np, dtype=torch.int64, device=self.device),
                stations=torch.as_tensor(stations_np, dtype=torch.float32, device=self.device),
                seeds=torch.as_tensor(seeds_np, dtype=torch.int64, device=self.device),
            )
            obs_engine = obs_t.detach().cpu().numpy()
            am_engine = am_t.detach().cpu().numpy()
        else:
            obs_engine = np.zeros((self.num_envs, self.num_ues * (2 * self.max_bs + 1)), dtype=np.float32)
            am_engine = np.zeros((self.num_envs, self.num_ues, self.max_bs + 1), dtype=bool)

        if self._last_obs is None:
            obs = np.zeros((self.num_envs, self.num_ues * (2 * self.max_bs + 1)), dtype=np.float32)
        else:
            obs = self._last_obs.copy()

        for i in range(self.num_envs):
            if not mask[i]:
                continue
            if rejected[i]:
                obs[i] = 0.0
                self._last_num_bs[i] = 0
                self._last_action_mask[i] = False
            else:
                obs[i] = obs_engine[i]
                self._last_num_bs[i] = num_bs_np[i]
                self._last_action_mask[i] = am_engine[i]
                if self._renderer is not None:
                    self._renderer.record_step(i, 0, -1.0)

        self._has_reset = True
        self._last_obs = obs
        info = {
            "embodiment_rejected": rejected.copy(),
            "num_bs": self._last_num_bs.copy(),
            "action_mask": self._last_action_mask.copy(),
        }
        return obs, rejected, info

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    def _step(
        self,
        actions: np.ndarray,
        embodiment: BatchedEmb = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        if not self._has_reset or np.any(~self._valid & ~self._autoreset):
            raise RuntimeError(
                "step() called on an invalid environment (embodiment was rejected "
                "at reset, or reset was never called)."
            )

        autoreset_mask = self._autoreset.copy()
        obs_t, rew_t, term_t, trunc_t = self.engine.step(actions)
        obs = obs_t.detach().cpu().numpy()
        rewards = rew_t.detach().cpu().numpy().astype(np.float32)
        terms = term_t.detach().cpu().numpy().astype(bool)
        truncs = trunc_t.detach().cpu().numpy().astype(bool)

        if autoreset_mask.any():
            num_bs_np = np.zeros(self.num_envs, dtype=np.int64)
            stations_np = np.zeros((self.num_envs, self.max_bs, 3), dtype=np.float32)
            seeds_np = self._np_rng.integers(0, 2**31 - 1, size=self.num_envs, dtype=np.int64)
            for i in np.flatnonzero(autoreset_mask):
                emb_i = self._current_embodiments[i] or emb_mod.base_embodiment(self.cfg)
                num_bs_np[i] = emb_i["num_bs"]
                stations_np[i] = emb_i["stations"]
                self._last_num_bs[i] = emb_i["num_bs"]
                self._valid[i] = True

            rst_obs_t, rst_am_t = self.engine.reset(
                mask=torch.as_tensor(autoreset_mask, dtype=torch.bool, device=self.device),
                num_bs=torch.as_tensor(num_bs_np, dtype=torch.int64, device=self.device),
                stations=torch.as_tensor(stations_np, dtype=torch.float32, device=self.device),
                seeds=torch.as_tensor(seeds_np, dtype=torch.int64, device=self.device),
            )
            rst_obs = rst_obs_t.detach().cpu().numpy()
            rst_am = rst_am_t.detach().cpu().numpy()

            obs[autoreset_mask] = rst_obs[autoreset_mask]
            self._last_action_mask[autoreset_mask] = rst_am[autoreset_mask]
            rewards[autoreset_mask] = 0.0
            terms[autoreset_mask] = False
            truncs[autoreset_mask] = False
            self._autoreset[autoreset_mask] = False

        # Lanes that terminated/truncated this step will autoreset on the next step.
        stepped_mask = ~autoreset_mask
        self._autoreset[stepped_mask] = terms[stepped_mask] | truncs[stepped_mask]

        if self._renderer is not None:
            steps_np = self.engine.step_count.detach().cpu().numpy()
            utils_np = self.engine.last_util.mean(dim=-1).detach().cpu().numpy()
            conns_np = self.engine.conn.any(dim=-1).sum(dim=-1).detach().cpu().numpy()
            drs_np = (self.engine.last_rates.sum(dim=(-1, -2)) / max(1, self.num_ues)).detach().cpu().numpy()
            for i in range(self.num_envs):
                self._renderer.record_step(i, int(steps_np[i]), float(utils_np[i]), int(conns_np[i]), float(drs_np[i]))

        self._last_obs = obs
        info = {
            "embodiment_rejected": np.zeros(self.num_envs, dtype=bool),
            "num_bs": self._last_num_bs.copy(),
            "action_mask": self._last_action_mask.copy(),
            "mean_utility": rewards.copy(),
        }
        return obs, rewards, terms, truncs, info

    def render(self, env_idx: Optional[int] = None):
        """Render every sub-env (returns tuple) or a single ``env_idx`` frame."""
        if not self._has_reset:
            if env_idx is not None:
                return None
            return (None,) * self.num_envs
        if self.render_mode == "filament_3d" and self._use_filament():
            if env_idx is not None:
                return self._render_3d(int(env_idx))
            return tuple(self._render_3d(i) for i in range(self.num_envs))
        if self._renderer is None:
            self._renderer = NetworkRenderer(self.cfg)
        if env_idx is not None:
            frame = self._renderer.render_lane(self.engine, int(env_idx))
            if self.render_mode == "human":
                self._renderer.show_human(frame)
            return frame
        frames = tuple(self._renderer.render_lane(self.engine, i) for i in range(self.num_envs))
        if self.render_mode == "human" and len(frames) > 0:
            self._renderer.show_human(frames[0])
        return frames

    def _use_filament(self) -> bool:
        """filament_3d frames if a Filament context can be made here; else one RuntimeWarning and the 2D view from then on."""
        if self._filament_ok is None:
            from core.render3d import filament_available, warn_fallback

            self._filament_ok = filament_available()
            if not self._filament_ok:
                warn_fallback("Network")
        return self._filament_ok

    def _render_3d(self, i: int):
        if self._scenes3d[i] is None:
            from .render3d import NetworkScene3D

            self._scenes3d[i] = NetworkScene3D(self.cfg)
        return self._scenes3d[i].render(self.engine, i)

    def close_extras(self, **kwargs):
        for sc in self._scenes3d:
            if sc is not None:
                sc.close()
        self._scenes3d = [None] * self.num_envs
        if self._renderer is not None:
            self._renderer.close()
