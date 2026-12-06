"""Render the images on the environment pages (docs/envs/<family>/); docs/visuals/place_visuals.py puts them into the pages.

For every family: one frame per preset at its base design (after a short seeded rollout), and a design panel that shows the
base design next to three other valid designs of the first preset. Images go to docs/envs/<family>/visuals/ as WebP.

Needs the `all` extra and a GPU box (MuJoCo, Warp, Soft Walker). Headless Linux: MUJOCO_GL=egl.

    MUJOCO_GL=egl python docs/visuals/make_visuals.py                 # every family
    MUJOCO_GL=egl python docs/visuals/make_visuals.py --family lq_structure racing
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont

import codesign_gym as cg

DOCS = Path(__file__).resolve().parents[1]
WIDTH = 640                     # per-preset image width (px)
PANEL_TILE = 480                # design panel tile width (px)
QUALITY = 80                    # WebP quality

# family doc dir -> (env id prefixes, options, rollout steps before the frame, design variants). Options are make kwargs, except
# "_actions": "zero" holds zero actions during the rollout (so a body stays near its rest pose and its shape reads clearly; the default
# is seeded random actions); "_panel" names the preset for the design panel (default: the first). Pokemon designs nothing by default
# (a random team per battle), so its panel designs the six species (TEAM_CONFIG). A "render_mode" overrides rgb_array: Racing and Microgrid use filament_3d, which draws the design (the car's
# grip, tyres, engine and ballast; the PV panels, batteries and gensets), and falls back to the 2D view without a GPU context.
FAMILIES = {
    "ball_catcher": (("BallCatcher-",), {"_actions": "zero"}, 8, "offsets"),
    "panel_cleaner": (("SolarCleaner-",), {"_actions": "zero"}, 8, "offsets"),
    "truck_unload": (("TruckUnload-",), {"_actions": "zero"}, 8, "offsets"),
    "gym_mujoco": (("HalfCheetah-v4", "Swimmer-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4", "HumanoidStandup-v4"), {"_actions": "zero"}, 5, "offsets"),
    "nerograsp": (("NeroGrasp-",), {"_panel": "NeroGrasp-Thin"}, 40, "fingertips"),
    "rotate_in_hand": (("RotateInHand-",), {"_actions": "zero"}, 5, "sampled"),
    "hand_pick_up": (("HandPickUp-",), {"_actions": "zero"}, 5, "sampled"),
    "soft_walker": (("SoftWalker-",), {}, 20, "softwalker"),
    "lq_structure": (("LQStructure-",), {}, 60, "sampled"),
    "microgrid": (("Microgrid-",), {"render_mode": "filament_3d"}, 12, "sampled"),
    "mobile_env": (("Network-",), {}, 20, "sampled"),
    "f1tenth": (("Racing-",), {"render_mode": "filament_3d"}, 150, "sampled"),
    "robot_warehouse": (("Warehouse-",), {}, 30, "shuffled"),
    # Pokemon renders battle replays as HTML: play one battle with random legal moves, then screenshot the replay in headless Chrome.
    "pokenv": (("Pokenv-Random", "Pokenv-MaxPower", "Pokenv-Heuristic"), {"render_mode": "html", "_panel": "Pokenv-Random"}, 0, "teams"),
}


def presets(prefixes) -> list[str]:
    ids = cg.list_envs()
    return [i for p in prefixes for i in ids if i == p or (p.endswith("-") and i.startswith(p))]


def _np(x) -> np.ndarray:
    """NumPy view of an env output (some vector envs return device tensors)."""
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)


def to_frame(frame) -> np.ndarray:
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame * (255 if frame.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
    return frame[..., :3]


def _build(env_id: str, kwargs: dict):
    """(env, base, n): a single env, or a vector env of n copies when the id needs several (NeroGrasp-All: one per object)."""
    try:
        env, base = cg.make(env_id, **kwargs)
        return env, base, 1
    except ValueError as error:
        m = re.search(r"divisible by the number of unique objects \((\d+)\)", str(error))
        if not m:
            raise
        n = int(m.group(1))
        env, base = cg.make_vec(env_id, n, **kwargs)
        return env, base, n


CHROME = os.environ.get("CHROME") or next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)


def html_screenshot(html: str, wait_ms: int = 8000) -> np.ndarray:
    """A 1280x800 screenshot of an HTML page after `wait_ms` of (virtual) time, from headless Chrome."""
    if CHROME is None:
        raise RuntimeError("Pokemon screenshots need Chrome or Chromium (set CHROME=/path/to/chrome)")
    turns = html.count("|turn|")
    if turns:                                   # a Showdown replay: jump to the middle of the battle (it opens on its Play button)
        seek = ("<script>window.addEventListener('load', function () { var t = setInterval(function () { try { var b = window.Replays && "
                f"Replays.battle; if (b) {{ clearInterval(t); if (b.setMute) b.setMute(true); b.seekTurn({max(1, turns // 2)}, true); }} }} catch (e) {{}} }}, 200); }});"
                "</script>")
        html = html.replace("</body>", seek + "</body>") if "</body>" in html else html + seek
    with tempfile.TemporaryDirectory() as tmp:
        page, png = Path(tmp) / "replay.html", Path(tmp) / "shot.png"
        page.write_text(html, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--window-size=1280,800",
                        f"--virtual-time-budget={wait_ms}", f"--screenshot={png}", page.as_uri()], check=True, capture_output=True, timeout=180)
        shot = np.asarray(Image.open(png).convert("RGB"))
        return shot[:460] if turns else shot    # a replay: keep the battle, its log and the controls, not the page footer


def team_config(env_id: str):
    """The design-space config for Pokemon's design panel: the six species, in the id's format."""
    from pokemon_codesign_env.configs import FormatConfig, SelectionMode, TeamSearchConfig
    fmt = {"Pokenv-Random": "gen4customgame", "Pokenv-MaxPower": "gen6customgame", "Pokenv-Heuristic": "gen9customgame"}[env_id]
    return TeamSearchConfig(format=FormatConfig.from_showdown(fmt), team_size=6, species=SelectionMode.OPTIMIZED)


def battle_frame(env_id: str, kwargs: dict, design=None, seed: int = 0, max_steps: int = 3000, tries: int = 4) -> np.ndarray:
    """Play one battle (random legal attacks, switching only when forced) and screenshot its HTML replay. A battle that runs past
    `max_steps` (random play can stall) or a blank screenshot is retried with the next seed."""
    for attempt in range(tries):
        env, base = cg.make(env_id, **kwargs)
        try:
            obs, rejected, _ = env.reset(seed=seed + attempt) if design is None else env.reset(seed=seed + attempt, embodiment=design)
            if _np(rejected).any():
                raise ValueError(f"{env_id}: design rejected")
            rng = np.random.default_rng(seed + attempt)
            html = None
            for step in range(max_steps):
                legal = np.flatnonzero(obs["action_mask"])
                moves = legal[legal >= 6]                  # 0-5 switch; attack when possible (random switching can loop forever)
                obs, _, term, trunc, info = env.step(int(rng.choice(moves if len(moves) else legal)))
                if bool(term) or bool(trunc):     # same-step autoreset: the finished battle's replay is in this step's info
                    html = info.get("replay_html") or (info.get("final_info") or {}).get("replay_html") or env.render()
                    break
        finally:
            env.close()
        if not html:
            print(f"    battle: no end in {max_steps} steps, retrying", flush=True)
            continue
        shot = html_screenshot(html, wait_ms=15000)
        if shot[40:360, 170:570].std() > 15:      # the battle field: flat grey when the replay did not load in time
            print(f"    battle: {step + 1} steps", flush=True)
            return shot
        print("    battle: blank screenshot, retrying", flush=True)
    raise ValueError(f"{env_id}: no usable replay in {tries} tries")


def rollout_frame(env_id: str, kwargs: dict, steps: int, design=None, seed: int = 0) -> np.ndarray:
    if kwargs.get("render_mode") == "html":
        return battle_frame(env_id, {k: v for k, v in kwargs.items() if not k.startswith("_")}, design, seed)
    zero = kwargs.get("_actions") == "zero"
    env, base, n = _build(env_id, {"render_mode": "rgb_array", **{k: v for k, v in kwargs.items() if not k.startswith("_")}})
    try:
        _, rejected, _ = env.reset(seed=seed, embodiment=base if design is None else design)
        if _np(rejected).any():
            raise ValueError(f"{env_id}: design rejected")
        env.action_space.seed(seed)
        frame = None
        for _ in range(steps):
            action = np.zeros(env.action_space.shape, env.action_space.dtype) if zero else env.action_space.sample()
            _, _, term, trunc, _ = env.step(action)
            frame = env.render() if n == 1 else env.render(env_idx=0)
            if _np(term).any() or _np(trunc).any():
                break
        if frame is None:
            frame = env.render() if n == 1 else env.render(env_idx=0)
        return to_frame(frame)
    finally:
        env.close()


def _toward(space, base, rng, t):
    """A random point a fraction t of the way from `base` to a sample of `space` (Box), or a fresh sample (others)."""
    if isinstance(space, spaces.Dict):
        return {k: _toward(space[k], base[k] if isinstance(base, dict) and k in base else None, rng, t) for k in space.spaces}
    if isinstance(space, spaces.MultiBinary) and base is not None:    # e.g. a shelf layout: same count, cells moved
        return rng.permutation(np.asarray(base).reshape(-1)).reshape(space.shape).astype(space.dtype)
    sample = space.sample()
    if isinstance(space, spaces.Box) and base is not None and np.issubdtype(space.dtype, np.floating):
        b = np.asarray(base, dtype=space.dtype).reshape(space.shape)
        return np.clip(b + t * (sample - b), space.low, space.high).astype(space.dtype)
    return sample


def design_variants(env_id: str, kind: str, kwargs: dict) -> list[tuple[str, object]]:
    env, base, n = _build(env_id, {k: v for k, v in kwargs.items() if k != "render_mode" and not k.startswith("_")})
    try:
        space = env.embodiment_space
        space.seed(0)
        rng = np.random.default_rng(0)
        out: list[tuple[str, object]] = [("base design", base)]
        if kind == "offsets":
            b = np.asarray(base, dtype=np.float64)
            for label, end in (("links shortened", space.low), ("links lengthened", space.high)):
                d = (b + 0.6 * (np.asarray(end, np.float64) - b)).astype(space.dtype)
                if _np(env.validate_embodiment(d)).all():
                    out.append((label, d))
        elif kind == "softwalker":
            out += softwalker_variants(env, base)
        elif kind == "fingertips":
            out += fingertip_variants(env, base)
        elif kind == "teams":
            for k in range(20):
                if len(out) >= 4:
                    break
                d = space.sample()
                if _np(env.validate_embodiment(d)).all():
                    out.append((f"sampled team {len(out)}", d))
        for t in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0) * 10:
            if len(out) >= 4:
                break
            d = _toward(space, base, rng, t)
            if _np(env.validate_embodiment(d)).all():
                out.append((f"random design {len(out)}", d))
        return out[:4]
    finally:
        env.close()


def fingertip_variants(env, base) -> list[tuple[str, object]]:
    """NeroGrasp: fingertips stretched away from the mounting plane (the docs' "Build a design" recipe); the mounting patch is kept."""
    counts = env.embodiment_space._mounting_vertex_counts

    def stretch(mesh, name, factor, mount_y=0.004):
        out = mesh.copy()
        k = counts[name]
        out.vertices[k:, 1] = mount_y + (out.vertices[k:, 1] - mount_y) * factor
        return out

    base = base[0] if isinstance(base, (list, tuple)) else base          # a vector env's base is one design per copy
    candidates = (("index tip 1.3x longer", {"index": 1.3}), ("thumb tip 1.3x longer", {"thumb": 1.3}), ("both tips 1.5x longer", {"index": 1.5, "thumb": 1.5}))
    out = []
    for label, factors in candidates:
        d = {name: stretch(mesh, name, factors[name]) if name in factors else mesh.copy() for name, mesh in base.items()}
        if _np(env.validate_embodiment(d)).all():
            out.append((label, d))
    return out


def softwalker_variants(env, base) -> list[tuple[str, object]]:
    """Hand-made bodies on Soft Walker's cell grid: two legs, a lower body and a shorter body (the back half removed)."""
    from envs.soft_walker import embodiment as E
    base = np.asarray(base, dtype=np.float64)
    out = []
    for dim in (2, 3):
        w = E.width(dim)
        if base.size % w:
            continue
        cells = base.reshape(-1, w).copy()
        shape = (8, 6) if dim == 2 else (8, 6, 6)
        if cells.shape[0] != int(np.prod(shape)):
            continue
        idx = np.indices(shape).reshape(dim, -1)
        x, y = idx[0], idx[1]
        sl = E._slices(dim)
        legs = cells.copy(); legs[(y < 2) & (x >= 2) & (x < 6), sl["occupancy"]] = 0.0
        low = cells.copy(); low[y >= 4, sl["occupancy"]] = 0.0
        short = cells.copy(); short[x >= shape[0] // 2, sl["occupancy"]] = 0.0
        for label, c in (("two legs", legs), ("lower body", low), ("shorter body", short)):
            d = c.reshape(-1).astype(np.asarray(env.embodiment_space.low).dtype)
            if _np(env.validate_embodiment(d)).all():
                out.append((label, d))
        break
    return out


def save(img: np.ndarray, path: Path, width: int) -> None:
    im = Image.fromarray(img)
    if im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "WEBP", quality=QUALITY, method=6)


def panel(tiles: list[tuple[str, np.ndarray]]) -> np.ndarray:
    ims = []
    for label, frame in tiles:
        im = Image.fromarray(frame)
        im = im.resize((PANEL_TILE, round(im.height * PANEL_TILE / im.width)), Image.LANCZOS)
        ims.append((label, im))
    h = max(im.height for _, im in ims)
    bar = 34
    cols = 2 if len(ims) > 2 else len(ims)
    rows = (len(ims) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * PANEL_TILE, rows * (h + bar)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    for k, (label, im) in enumerate(ims):
        x, y = (k % cols) * PANEL_TILE, (k // cols) * (h + bar)
        draw.text((x + 10, y + 6), label, fill=(20, 20, 20), font=font)
        canvas.paste(im, (x, y + bar))
    return np.asarray(canvas)


def run_family(family: str) -> list[str]:
    prefixes, kwargs, steps, kind = FAMILIES[family]
    out_dir = DOCS / "envs" / family / "visuals"
    made, ids = [], presets(prefixes)
    for env_id in ids:
        save(rollout_frame(env_id, kwargs, steps), out_dir / f"{env_id}.webp", WIDTH)
        made.append(env_id)
        print(f"  {env_id}", flush=True)
    panel_id = kwargs.get("_panel", ids[0])
    panel_kwargs = {**kwargs, "embodiment_config": team_config(panel_id)} if kind == "teams" else kwargs
    variants = design_variants(panel_id, kind, panel_kwargs)
    tiles = [(label, rollout_frame(panel_id, panel_kwargs, steps, design=d)) for label, d in variants]
    save(panel(tiles), out_dir / "designs.webp", 2 * PANEL_TILE)
    print(f"  designs: {[label for label, _ in variants]}", flush=True)
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", nargs="*", default=list(FAMILIES), choices=list(FAMILIES))
    args = parser.parse_args()
    failed = []
    for family in args.family:
        print(family, flush=True)
        try:
            run_family(family)
        except Exception:  # noqa: BLE001 - report and continue with the next family
            traceback.print_exc()
            failed.append(family)
    print("FAILED: " + ", ".join(failed) if failed else "ALL_DONE", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
