"""Shared machinery for the ``filament_3d`` render mode (Filament PBR frames of envs that have no MuJoCo scene of their own).

A scene is a fixed pool of primitive geoms (boxes, cylinders, capsules, spheres, ellipsoids) on one body in a studio (IBL, key /
fill / rim / bounce lights, floor, gradient sky, Filament post settings). Each frame the env's builder returns a list of `Prim`;
`PrimScene.render` assigns them to pool slots in order, writes sizes / materials / colours on the model and poses on the data
(after `mj_forward`), and renders. Filament bakes sizes, materials and the opaque/transparent mode when a renderer is created, so
the renderer is rebuilt only when those change (in practice: a new design); colours and poses change freely per frame. Unused slots
are moved far below the floor, not made transparent.

`filament_available()` says whether an offscreen Filament context can be made here (MuJoCo's `mujoco.mjrf`, plus Vulkan / OpenGL);
envs use it to fall back to their 2D view with one warning.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:                                   # MuJoCo comes with the `render3d` extra; without it filament_available() is False
    import mujoco
    from . import _showcase as SC
except ImportError:
    mujoco = SC = None

GT = mujoco.mjtGeom if mujoco is not None else None
TYPES = {k: getattr(GT, f"mjGEOM_{v}") for k, v in (("box", "BOX"), ("cyl", "CYLINDER"), ("cap", "CAPSULE"), ("sph", "SPHERE"), ("ell", "ELLIPSOID"))} if GT else {}
FAR = np.array([0.0, 0.0, -50.0])
FINISHES = {"paint": (0.0, 0.40, 0.0), "matte": (0.0, 0.62, 0.0), "metal": (0.75, 0.32, 0.0), "steel": (1.0, 0.22, 0.0), "rubber": (0.12, 0.55, 0.0),
            "glass": (0.35, 0.08, 0.4), "glow": (0.0, 0.25, 0.0), "satin": (0.0, 0.30, 0.1)}   # (metallic, roughness, reflectance); colour from rgba
FALLBACK_HINT = ("filament_3d needs MuJoCo's Filament renderer (mujoco.mjrf, in mujoco-core) and an offscreen Vulkan or OpenGL context "
                 "(e.g. the Vulkan loader + GPU driver on a headless Linux box)")
MISSING_HINT = "filament_3d needs MuJoCo 4.0.1: pip install 'codesign-gym[render3d]'"


@dataclass
class Prim:
    """One primitive: type key of TYPES, MuJoCo size (padded to 3), world position, rotation matrix, rgba, finish key of FINISHES."""
    t: str
    size: Any
    pos: Any
    R: Any = None
    rgba: Any = (0.8, 0.8, 0.8, 1.0)
    mat: str = "paint"
    _s: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        s = [float(v) for v in np.atleast_1d(self.size)]
        self._s = np.array(s + [0.0] * (3 - len(s)), float)
        self.pos = np.asarray(self.pos, float)
        self.R = np.eye(3) if self.R is None else np.asarray(self.R, float)
        self.rgba = np.asarray(self.rgba, float)


def rot_z_to(v) -> np.ndarray:
    """Rotation whose z axis points along v."""
    z = np.asarray(v, float)
    z = z / (np.linalg.norm(z) + 1e-12)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def rot_axis(ax, ang) -> np.ndarray:
    ax = np.asarray(ax, float)
    ax = ax / (np.linalg.norm(ax) + 1e-9)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


RX90 = rot_axis([1, 0, 0], np.pi / 2)     # cylinder axis z -> along y
RY90 = rot_axis([0, 1, 0], np.pi / 2)     # cylinder axis z -> along x


def hexrgb(h: str, a: float = 1.0) -> tuple:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


_CTX: Any = None
_CTX_TRIED = False


def _context():
    global _CTX, _CTX_TRIED
    if not _CTX_TRIED:
        _CTX_TRIED = True
        if SC is None:
            return None
        try:
            _CTX = SC.create_context()
        except Exception:  # noqa: BLE001 - no usable backend
            _CTX = None
    return _CTX


def filament_available() -> bool:
    """True if an offscreen Filament context can be made in this process (probed once; each scene then makes its own)."""
    return _context() is not None


def warn_fallback(env_name: str) -> None:
    warnings.warn(f"{env_name}: render_mode='filament_3d' is unavailable here ({FALLBACK_HINT if SC is not None else MISSING_HINT}); falling back to the 2D rgb_array view.",
                  RuntimeWarning, stacklevel=3)


def add_studio(spec: mujoco.MjSpec, center=(0, 0, 0), radius: float = 1.0, *, dark: bool = False, floor_z: float = 0.0, exposure: float = 0.0,
               mirror_y: bool = False, floor_rgba=None, floor_reflectance: float = 0.0) -> None:
    """IBL softbox + key (shadowed spot) / fill / rim / bounce lights sized to a scene of `radius` around `center`, a floor plane and the
    Filament post settings (PCF shadows, AO, bloom, vignette, ACES). The floor is not reflective unless asked."""
    center = np.asarray(center, float)
    my = -1.0 if mirror_y else 1.0
    tex = spec.add_texture()
    tex.name = "studio_ibl_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_CUBE
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    tex.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    tex.width, tex.height, tex.nchannel = 128, 768, 3
    tex.data = SC.studio_softbox_cubemap_bytes()
    ibl = spec.worldbody.add_light()
    ibl.name = "studio_ibl"
    ibl.type = mujoco.mjtLightType.mjLIGHT_IMAGE
    ibl.texture = "studio_ibl_tex"
    ibl.intensity = 6000.0 if dark else 26000.0
    kd = np.array([-0.52, 0.46 * my, -0.72])
    kd /= np.linalg.norm(kd)
    dist = 4.0 * radius
    key = spec.worldbody.add_light()
    key.name = "studio_key"
    key.type = mujoco.mjtLightType.mjLIGHT_SPOT
    key.pos = (center - kd * dist).tolist()
    key.dir = kd.tolist()
    key.castshadow = True
    key.cutoff = 45.0
    key.range = dist * 4.0
    key.intensity = float((30000.0 if dark else 48000.0) * dist ** 2)
    for nm, d_, it in (("studio_fill", [0.58, 0.45 * my, -0.48], 1500.0 if dark else 7200.0), ("studio_rim", [0.34, -0.72 * my, -0.56], 26000.0 if dark else 15500.0),
                       ("studio_bounce", [-0.22, 0.26 * my, 0.94], 600.0 if dark else 2500.0)):
        L = spec.worldbody.add_light()
        L.name = nm
        L.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        L.dir = d_
        L.castshadow = False
        L.intensity = it
    fm = spec.add_material()
    fm.name = "studio_floor_mat"
    fm.rgba = list(floor_rgba) if floor_rgba is not None else ([0.045, 0.05, 0.06, 1] if dark else [0.74, 0.72, 0.69, 1])
    fm.reflectance = floor_reflectance                    # > 0 draws a planar reflection that leaks into the sky at low camera angles
    fg = spec.worldbody.add_geom()
    fg.name = "studio_floor"
    fg.type = GT.mjGEOM_PLANE
    fg.size = [0, 0, 0.05]
    fg.pos = [float(center[0]), float(center[1]), floor_z]
    fg.material = "studio_floor_mat"
    fg.rgba = list(fm.rgba)
    fg.contype = 0
    fg.conaffinity = 0
    SC.add_custom_text(spec, "filament.shadows.type", "pcf")
    SC.add_custom_numeric(spec, "filament.shadows.map_size", [4096.0])
    SC.add_custom_numeric(spec, "filament.ao.enabled", [1.0])
    SC.add_custom_text(spec, "filament.ao.quality", "high")
    SC.add_custom_numeric(spec, "filament.ao.ssct", [0.0])
    SC.add_custom_numeric(spec, "filament.bloom.enabled", [1.0])
    SC.add_custom_numeric(spec, "filament.bloom.strength", [0.04 if dark else 0.025])
    SC.add_custom_numeric(spec, "filament.vignette.enabled", [1.0])
    SC.add_custom_numeric(spec, "filament.vignette.midpoint", [0.75 if dark else 0.85])
    SC.add_custom_text(spec, "filament.cg.tone_mapping", "aces")
    SC.add_custom_numeric(spec, "filament.cg.exposure", [float(exposure)])
    SC.add_custom_numeric(spec, "filament.cg.contrast", [1.08])
    SC.add_custom_numeric(spec, "filament.cg.vibrance", [1.1])


def gradient_sky(spec: mujoco.MjSpec, dark: bool = False, colors=None) -> None:
    top, bot = colors if colors else (([0.012, 0.013, 0.016], [0.05, 0.053, 0.06]) if dark else ([0.95, 0.95, 0.94], [0.80, 0.79, 0.77]))
    t = spec.add_texture()
    t.name = "studio_sky"
    t.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    t.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    t.rgb1 = top
    t.rgb2 = bot
    t.width = 512
    t.height = 3072


class PrimScene:
    """A studio with a fixed primitive pool, rendered with Filament. `counts` = pool size per primitive type (a frame may use fewer;
    more raises). `cam` passed to render: dict(lookat, azimuth, elevation, distance)."""

    def __init__(self, counts: dict[str, int], width: int, height: int, *, center=(0, 0, 0), radius: float = 1.0, fovy: float = 30.0,
                 dark: bool = False, exposure: float = 0.0, mirror_y: bool = False, floor_rgba=None, sky=None, clear=None, headlight: float = 300.0):
        self.width, self.height, self.dark, self.headlight = int(width), int(height), dark, headlight
        self.clear = clear or ([0.02, 0.022, 0.028] if dark else [0.86, 0.85, 0.83])
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth = self.width
        spec.visual.global_.offheight = self.height
        spec.visual.global_.fovy = fovy
        for k, (me, ro, re) in FINISHES.items():
            m = spec.add_material()
            m.name = "fm_" + k
            m.rgba = [1, 1, 1, 1]
            m.metallic = me
            m.roughness = ro
            m.reflectance = re
        body = spec.worldbody.add_body()
        body.name = "pool"
        for t, n in counts.items():
            for k in range(n):
                g = body.add_geom()
                g.name = f"pool_{t}{k}"
                g.type = TYPES[t]
                g.size = [0.01, 0.01, 0.01]
                g.pos = FAR.tolist()
                g.contype = 0
                g.conaffinity = 0
                g.rgba = [0.7, 0.7, 0.7, 1]
        add_studio(spec, center=center, radius=radius, dark=dark, exposure=exposure, mirror_y=mirror_y, floor_rgba=floor_rgba)
        gradient_sky(spec, dark=dark, colors=sky)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        M = self.model
        self.slots = {t: np.array([mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, f"pool_{t}{k}") for k in range(n)], int) for t, n in counts.items()}
        self.all = np.concatenate(list(self.slots.values()))
        self.mats = {k: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_MATERIAL, "fm_" + k) for k in FINISHES}
        self._bundle = None
        self._sig = None
        self._ctx = None

    def apply(self, prims: list[Prim]) -> np.ndarray:
        """Write sizes / materials / colours for this frame; returns the pool slot of each prim."""
        M = self.model
        use = {t: 0 for t in self.slots}
        gid = np.empty(len(prims), int)
        for i, p in enumerate(prims):
            k = use[p.t]
            use[p.t] += 1
            if k >= len(self.slots[p.t]):
                raise RuntimeError(f"filament_3d primitive pool too small for {p.t!r} ({len(self.slots[p.t])})")
            g = self.slots[p.t][k]
            gid[i] = g
            s = p._s
            M.geom_size[g] = s
            M.geom_rgba[g] = p.rgba
            M.geom_matid[g] = self.mats[p.mat]
            ext = {"cyl": np.array([s[0], s[0], s[1]]), "cap": np.array([s[0], s[0], s[1] + s[0]]), "sph": np.full(3, s[0])}.get(p.t, s)
            M.geom_rbound[g] = np.linalg.norm(ext)
            M.geom_aabb[g] = np.concatenate([np.zeros(3), ext])
        for t, sl in self.slots.items():
            for g in sl[use[t]:]:
                M.geom_size[g] = [0.01, 0.01, 0.01]
                M.geom_rgba[g] = [0.7, 0.7, 0.7, 1]
                M.geom_matid[g] = -1
        return gid

    def signature(self) -> tuple:
        M = self.model
        return (np.round(M.geom_size[self.all], 5).tobytes(), M.geom_matid[self.all].tobytes(), (M.geom_rgba[self.all, 3] < 1).tobytes())

    def render(self, prims: list[Prim], cam: dict) -> np.ndarray:
        if self._ctx is None:
            self._ctx = SC.create_context() if filament_available() else None   # one context per scene: a context serves one live renderer
            if self._ctx is None:
                raise RuntimeError(FALLBACK_HINT)
        ctx = self._ctx
        M, d = self.model, self.data
        gid = self.apply(prims)
        sig = self.signature()
        fresh = self._bundle is None or sig != self._sig
        if fresh:
            self._bundle = None
            ctx.set_clear_color(self.clear)
            self._bundle = SC.create_renderer(ctx, M, self.width, self.height, headlight_intensity=self.headlight)
            self._sig = sig
        mujoco.mj_forward(M, d)
        d.geom_xpos[self.all] = FAR
        for p, g in zip(prims, gid):
            d.geom_xpos[g] = p.pos
            d.geom_xmat[g] = p.R.reshape(9)
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = np.asarray(cam["lookat"], float)
        c.azimuth, c.elevation, c.distance = float(cam["azimuth"]), float(cam["elevation"]), float(cam["distance"])
        if fresh:
            SC.render_rgb(self._bundle, M, d, c)                                 # a new renderer's first frame is not settled (shadows)
        return SC.render_rgb(self._bundle, M, d, c)

    def close(self) -> None:
        self._bundle = None
        self._sig = None
        self._ctx = None
