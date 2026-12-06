"""Single-instance mobile-env co-design environment backed by PyTorch.

A ``core.codesign_env.CoDesignEnv`` powered by :class:`TorchMobileEngine`
(``num_envs=1``) and :class:`NetworkRenderer`. Preserves the original ``U*(2M+1)``
observation layout, multi-connectivity toggle actions, pure QoE reward in
``[-1, 1]``, and ``action_mask`` info contract.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from core.codesign_env import CoDesignEnv

from . import embodiment as emb_mod
from .config import MobileEnvConfig
from .render import NetworkRenderer
from .torch_engine import TorchMobileEngine


class MobileEnvCoDesign(CoDesignEnv):
    """Single mobile-network placement-and-connection co-design environment."""

    metadata = {"render_modes": ["rgb_array", "human", "filament_3d"], "supports_transition_embodiment": False}

    def __init__(
        self,
        cfg: MobileEnvConfig,
        *,
        is_eval_env: bool = False,
        render_mode: Optional[str] = None,
        device: str | torch.device = "cpu",
    ):
        self.cfg = cfg
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.device = torch.device(device)

        embodiment_space = emb_mod.make_embodiment_space(cfg)
        super().__init__(embodiment_space=embodiment_space, is_eval_env=is_eval_env)
        self._base_embodiment = emb_mod.base_embodiment(cfg)

        self.num_ues = int(cfg.num_ues)
        self.max_bs = int(cfg.max_bs)

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

        self.engine = TorchMobileEngine(1, cfg, device=self.device)
        self._renderer: Optional[NetworkRenderer] = NetworkRenderer(cfg) if render_mode is not None else None
        self._scene3d = None                               # filament_3d scene (render3d.NetworkScene3D), made on first render
        self._filament_ok: Optional[bool] = None

        self._embodiment: emb_mod.EmbType = self.base_embodiment
        self._num_bs = int(self._base_embodiment["num_bs"])
        self._action_mask_cache = np.zeros((self.num_ues, self.max_bs + 1), dtype=bool)
        self._action_mask_cache[:, 0] = True
        self._valid = False
        self._rejected = False

    def _build_action_space(self) -> spaces.MultiDiscrete:
        return spaces.MultiDiscrete([self.max_bs + 1] * self.num_ues)

    def _build_observation_space(self) -> spaces.Box:
        return spaces.Box(low=-1.0, high=1.0, shape=(self.num_ues * (2 * self.max_bs + 1),), dtype=np.float32)

    @property
    def base_embodiment(self) -> emb_mod.EmbType:
        emb = self._base_embodiment
        return {"num_bs": int(emb["num_bs"]), "stations": np.array(emb["stations"], dtype=np.float32)}

    def validate_embodiment(self, embodiment: Mapping[str, Any]) -> bool:
        if isinstance(embodiment, Mapping) and set(embodiment) == set(emb_mod.EMBODIMENT_KEYS):
            try:
                embodiment = {
                    "num_bs": np.asarray(embodiment["num_bs"]),
                    "stations": np.asarray(embodiment["stations"], dtype=np.float32),
                }
            except (TypeError, ValueError):
                return False
        return super().validate_embodiment(embodiment)

    def _validate_embodiment(self, embodiment: Mapping[str, Any]) -> bool:
        return emb_mod.validate_embodiment(embodiment, self.cfg)

    def _reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
        embodiment: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[np.ndarray, bool, dict]:
        gym.Env.reset(self, seed=seed)

        if embodiment is not None and not self.validate_embodiment(embodiment):
            emb = None
        else:
            emb = self._normalize_emb(embodiment) if embodiment is not None else self.base_embodiment
        if emb is None or not self._validate_embodiment(emb):
            self._rejected = True
            self._valid = False
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, True, {}

        num_bs = int(emb["num_bs"])
        build_seed = int(self.np_random.integers(2**31 - 1)) if seed is None else int(seed)

        obs_t, am_t = self.engine.reset(
            mask=torch.ones((1,), dtype=torch.bool, device=self.device),
            num_bs=torch.tensor([num_bs], dtype=torch.int64, device=self.device),
            stations=torch.as_tensor(emb["stations"], dtype=torch.float32, device=self.device).unsqueeze(0),
            seeds=torch.tensor([build_seed], dtype=torch.int64, device=self.device),
        )

        self._embodiment = emb
        self._num_bs = num_bs
        self._rejected = False
        self._valid = True
        self._action_mask_cache = am_t[0].detach().cpu().numpy().copy()

        if self._renderer is not None:
            self._renderer.record_step(0, 0, -1.0)

        obs = obs_t[0].detach().cpu().numpy()
        info = {
            "embodiment_rejected": False,
            "num_bs": num_bs,
            "action_mask": self._action_mask_cache.copy(),
        }
        return obs, False, info

    def _step(
        self,
        action: np.ndarray,
        embodiment: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if not self._valid:
            raise RuntimeError(
                "step() called on an invalid environment (embodiment was rejected "
                "at reset, or reset was never called)."
            )

        a = np.asarray(action).reshape(1, -1)[:, : self.num_ues]
        obs_t, rew_t, term_t, trunc_t = self.engine.step(a)

        obs = obs_t[0].detach().cpu().numpy()
        reward = float(rew_t[0].item())
        terminated = bool(term_t[0].item())
        truncated = bool(trunc_t[0].item())

        if self._renderer is not None:
            conn_n = int(self.engine.conn[0].any(dim=-1).sum().item())
            avg_dr = float(self.engine.last_rates[0].sum().item()) / max(1, self.num_ues)
            self._renderer.record_step(0, int(self.engine.step_count[0].item()), reward, conn_n, avg_dr)

        info = {
            "embodiment_rejected": False,
            "num_bs": self._num_bs,
            "action_mask": self._action_mask_cache.copy(),
            "mean_utility": reward,
        }
        return obs, reward, terminated, truncated, info

    @staticmethod
    def _normalize_emb(embodiment: Mapping[str, Any]) -> emb_mod.EmbType:
        return {
            "num_bs": int(embodiment["num_bs"]),
            "stations": np.asarray(embodiment["stations"], dtype=np.float32),
        }

    def _overlay_lines(self) -> list[str]:
        """Compact co-design status lines: budget, per-BS tx power, radio, mask."""
        cfg = self.cfg
        n = self._num_bs
        tx = np.asarray(self._embodiment["stations"], dtype=np.float32)[:n, 2]
        tx_str = ", ".join(f"{t:.0f}" for t in tx) if n else "-"
        return [
            f"{cfg.name}  ·  {n}/{cfg.max_bs} BS  (budget {cfg.min_bs}-{cfg.max_bs})",
            f"tx: [{tx_str}] dBm  (range {cfg.tx_min:.0f}-{cfg.tx_max:.0f})",
            f"{cfg.freq:.0f} MHz  ·  {cfg.num_ues} UEs @ {cfg.velocity:.1f} m/s",
            f"action slots: {n} live + {cfg.max_bs - n} padded (+ NOOP)",
        ]

    def render(self):
        """Render heatmap + spatial priors + live state with co-design HUD (``filament_3d``: the 3D view of ``render3d.py``, or this
        2D frame with one RuntimeWarning when no Filament context can be made)."""
        if not self._valid:
            return None
        if self.render_mode == "filament_3d":
            if self._filament_ok is None:
                from core.render3d import filament_available, warn_fallback

                self._filament_ok = filament_available()
                if not self._filament_ok:
                    warn_fallback("Network")
            if self._filament_ok:
                if self._scene3d is None:
                    from .render3d import NetworkScene3D

                    self._scene3d = NetworkScene3D(self.cfg)
                return self._scene3d.render(self.engine, 0)
        if self._renderer is None:
            self._renderer = NetworkRenderer(self.cfg)
        frame = self._renderer.render_lane(self.engine, 0)
        if self.render_mode == "human":
            self._renderer.show_human(frame)
            return None
        return frame

    def close(self):
        if self._scene3d is not None:
            self._scene3d.close()
            self._scene3d = None
        if self._renderer is not None:
            self._renderer.close()
        return None
