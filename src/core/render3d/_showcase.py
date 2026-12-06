# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for codesign-gym (2026-12): trimmed from the robotics toolkit's showcase turntable script (render_showcase_shot.py) to
# the helpers the filament_3d render mode uses: the studio softbox cubemap, MjSpec custom numeric/text fields, the offscreen
# Filament context, and renderer creation / one-frame rendering on the View API. The classic-OpenGL and legacy-API paths were
# removed (callers fall back to their own 2D views instead); a context can be shared by several renderers.

"""Filament helpers vendored from the showcase turntable script (see the header)."""

from __future__ import annotations

import importlib
import math
import sys
from typing import Any

import mujoco
import numpy as np

try:
    mjrf: Any = importlib.import_module("mujoco.mjrf")
    filament_renderer: Any = importlib.import_module("mujoco.rendering.filament.renderer")
    HAS_FILAMENT = hasattr(filament_renderer, "View")
except ImportError:
    mjrf = None
    filament_renderer = None
    HAS_FILAMENT = False


def add_custom_numeric(spec: mujoco.MjSpec, name: str, data: list[float]) -> None:
    num = spec.add_numeric()
    num.name = name
    num.size = len(data)
    num.data = data


def add_custom_text(spec: mujoco.MjSpec, name: str, data: str) -> None:
    txt = spec.add_text()
    txt.name = name
    txt.data = data


def _build_studio_softbox_cubemap_rgb(face_size: int = 128) -> bytes:
    """6-face linear-RGB procedural studio softbox cubemap (MuJoCo / Filament face order, height = 6 * width): a warm-neutral floor
    bounce, a bright horizon band and an upper dome with overhead, key, rim and two fill softbox lobes."""
    w = int(face_size)
    coords = (2.0 * (np.arange(w, dtype=np.float32) + 0.5) / float(w)) - 1.0
    sc, tc_flip_r = np.meshgrid(coords, -coords, indexing="xy")
    ones = np.ones_like(sc)
    gl_faces = [(ones, tc_flip_r, -sc), (-ones, tc_flip_r, sc), (sc, ones, -tc_flip_r), (sc, -ones, tc_flip_r), (sc, tc_flip_r, ones), (-sc, tc_flip_r, -ones)]

    def lobe(mx, my, mz, direction, cos_inner, cos_outer):
        dx, dy, dz = direction
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        dot = (mx * (dx / norm)) + (my * (dy / norm)) + (mz * (dz / norm))
        t = np.clip((dot - cos_outer) / max(cos_inner - cos_outer, 1e-4), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    face_bufs = []
    for gx, gy, gz in gl_faces:
        inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
        mx, my, mz = gx * inv_len, -gz * inv_len, gy * inv_len                     # OpenGL cubemap ray -> MuJoCo z-up direction
        up_t = np.clip(0.5 * (mz + 1.0), 0.0, 1.0)
        horiz_band = np.exp(-((mz / 0.32) ** 2))
        nadir_pocket = lobe(mx, my, mz, (0.0, 0.0, -1.0), 0.96, 0.84)
        r = 0.34 + 0.16 * up_t + 0.11 * horiz_band - 0.11 * nadir_pocket
        g = 0.35 + 0.17 * up_t + 0.11 * horiz_band - 0.11 * nadir_pocket
        b = 0.37 + 0.19 * up_t + 0.12 * horiz_band - 0.11 * nadir_pocket
        sb_top = lobe(mx, my, mz, (0.10, -0.08, 0.99), 0.85, 0.50)
        sb_key = lobe(mx, my, mz, (0.52, -0.46, 0.72), 0.86, 0.54)
        sb_rim = lobe(mx, my, mz, (-0.42, 0.68, 0.52), 0.87, 0.58)
        sb_fill_a = lobe(mx, my, mz, (0.48, 0.66, 0.36), 0.87, 0.58)
        sb_fill_b = lobe(mx, my, mz, (-0.64, -0.48, 0.42), 0.88, 0.60)
        r = r + 0.48 * sb_top + 0.46 * sb_key + 0.40 * sb_rim + 0.36 * sb_fill_a + 0.34 * sb_fill_b
        g = g + 0.47 * sb_top + 0.45 * sb_key + 0.41 * sb_rim + 0.37 * sb_fill_a + 0.35 * sb_fill_b
        b = b + 0.45 * sb_top + 0.42 * sb_key + 0.43 * sb_rim + 0.39 * sb_fill_a + 0.37 * sb_fill_b
        face_bufs.append(np.round(np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0) * 255.0).astype(np.uint8))
    return np.concatenate(face_bufs, axis=0).tobytes()


_CUBEMAP: bytes | None = None


def studio_softbox_cubemap_bytes() -> bytes:
    global _CUBEMAP
    if _CUBEMAP is None:
        _CUBEMAP = _build_studio_softbox_cubemap_rgb(128)
    return _CUBEMAP


def _register_vfs_providers() -> bool:
    """Registers the `filament:` / `font:` VFS providers (via MuJoCo's window module); without them mjrf.Context aborts in C."""
    for mod_name in ("mujoco.studio.window", "mujoco.experimental.studio.window"):
        try:
            importlib.import_module(mod_name)
            return True
        except (ImportError, OSError):
            continue
    return False


def create_context() -> Any:
    """An offscreen mjrf.Context (macOS: OpenGL; Linux: default, OpenGL, Vulkan, Vulkan software), or None if none can be made."""
    if not HAS_FILAMENT or not _register_vfs_providers():
        return None
    G = mjrf.GraphicsApi
    if sys.platform == "darwin":
        configs = [mjrf.ContextConfig(graphics_api=G.GRAPHICS_API_OPENGL)]
    else:
        configs = [mjrf.ContextConfig(graphics_api=G.GRAPHICS_API_DEFAULT), mjrf.ContextConfig(graphics_api=G.GRAPHICS_API_OPENGL),
                   mjrf.ContextConfig(graphics_api=G.GRAPHICS_API_VULKAN, software_rendering=False),
                   mjrf.ContextConfig(graphics_api=G.GRAPHICS_API_VULKAN, software_rendering=True)]
    for cfg in configs:
        try:
            return mjrf.Context(cfg)
        except Exception:  # noqa: BLE001 - any backend failure means "try the next one"
            continue
    return None


def create_renderer(ctx: Any, model: mujoco.MjModel, width: int, height: int, *, headlight_intensity: float = 1400.0) -> dict[str, Any]:
    """A Filament renderer bundle for `model` (bakes its geom sizes, materials and opaque/transparent modes) with one RGB target."""
    r = filament_renderer.Renderer(ctx)
    scn = r.scene("studio")
    scn.configure_from_model(model)
    resources = mjrf.ModelResources(ctx, model)
    lights = mjrf.ModelLights(scn, resources)
    renderables = mjrf.ModelRenderables(scn, resources)
    view = filament_renderer.View(scene="studio", target="out_buf", headlight=True, headlight_color=(0.96, 0.98, 1.00),
                                  headlight_intensity=float(headlight_intensity))
    buf = np.empty((int(height), int(width), 3), dtype=np.uint8)
    r.target("out_buf", buf)
    return {"renderer": r, "scene": scn, "resources": resources, "lights": lights, "renderables": renderables, "view": view, "buf": buf}


def render_rgb(bundle: dict[str, Any], model: mujoco.MjModel, data: mujoco.MjData, cam: mujoco.MjvCamera, opt: mujoco.MjvOption | None = None) -> np.ndarray:
    """One RGB frame (a copy) from the bundle."""
    if opt is None:
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
    bundle["renderables"].set_options(opt)
    bundle["lights"].update(data)
    bundle["renderables"].update(data)
    bundle["view"].camera = mujoco.mjv_camera2GLCamera(model, data, cam)
    bundle["renderer"].render([bundle["view"]])
    return bundle["buf"].copy()
