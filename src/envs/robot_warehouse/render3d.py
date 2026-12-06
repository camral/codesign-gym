"""``filament_3d`` view of the warehouse: the env's grid rebuilt from primitives in a Filament studio.

Read from the env (per frame, from the Jumanji state of one copy, active shelves only): every shelf's cell and requested flag,
every robot's cell, heading and carrying flag, and the preset's goal cells. Mapping:

- the floor in the env's 2D colours: light tiles, grey grid lines, green goal cells;
- one rack (4 legs, tray, goods block) per shelf, on its cell; goods and tray orange when requested, grey otherwise;
- one robot per agent: a round base, blue (violet while carrying), with a white heading bar; a carried rack rides on it, lifted.

Display-only (documented in the README): the rack and robot models, the lift height, the 1 cell = 1 m model scaled by 1/10 into
the studio (so its lighting and shadows work), colours and the fixed camera. A new layout simply appears in the next frame.
"""

from __future__ import annotations

import math

import numpy as np

from core.render3d import Prim, PrimScene, hexrgb

S = 0.1                       # 1 cell = 1 m, drawn at 1/10 scale (the studio rig is tuned for ~1 m scenes)
Z0 = 0.0012                   # the warehouse floor sits just above the studio floor (no z-fighting)
LIFT = 0.07                   # a carried rack is lifted this far (m, model scale)
C_FLOOR, C_LINE, C_GOAL, C_BASE = hexrgb("f1f3f5"), hexrgb("cbd0d5"), hexrgb("37a772"), (0.80, 0.82, 0.85, 1)
C_SHELF, C_REQ, C_LEG = hexrgb("8f9aa6"), hexrgb("e88832"), hexrgb("374151")
C_BOT, C_CARRY, C_CAP, C_WHITE = hexrgb("2563eb"), hexrgb("8b5cf6"), (0.86, 0.88, 0.92, 1), (0.97, 0.97, 0.98, 1)
# rack in cell-centred model metres: 4 legs + tray + goods (a robot drives under the tray)
RACK_LEGS = [((0.035, 0.035, 0.40), (sx * 0.36, sy * 0.36, 0.40)) for sx in (-1, 1) for sy in (-1, 1)]
RACK_TRAY, RACK_GOODS = ((0.42, 0.42, 0.035), (0, 0, 0.83)), ((0.33, 0.33, 0.16), (0, 0, 1.03))
YAW = {0: math.pi / 2, 1: 0.0, 2: -math.pi / 2, 3: math.pi}      # Jumanji heading (up, right, down, left) -> world yaw


def cell_xy(row, col, n_rows):
    """Cell (row, col) -> world (x, y) of its centre in model metres: columns run along +x, row 0 at the far (+y) edge."""
    return np.array([col + 0.5, (n_rows - 1 - row) + 0.5], float)


def yaw_mat(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _p(t, size, pos, R=None, rgba=(0.8, 0.8, 0.8, 1), mat="paint"):
    """A prim given in model metres, scaled into the studio."""
    return Prim(t, np.asarray(size, float) * S, np.asarray(pos, float) * S + [0, 0, Z0], R=R, rgba=rgba, mat=mat)


def floor_prims(n_rows, n_cols, goals):
    P = [_p("box", (n_cols / 2 + 0.25, n_rows / 2 + 0.25, 0.05), (n_cols / 2, n_rows / 2, -0.05), rgba=C_BASE, mat="matte"),
         _p("box", (n_cols / 2, n_rows / 2, 0.01), (n_cols / 2, n_rows / 2, 0.01), rgba=C_FLOOR, mat="satin")]
    P += [_p("box", (n_cols / 2, 0.018, 0.004), (n_cols / 2, k, 0.022), rgba=C_LINE, mat="matte") for k in range(n_rows + 1)]
    P += [_p("box", (0.018, n_rows / 2, 0.004), (k, n_rows / 2, 0.022), rgba=C_LINE, mat="matte") for k in range(n_cols + 1)]
    for col, row in np.asarray(goals).reshape(-1, 2):
        x, y = cell_xy(int(row), int(col), n_rows)
        P.append(_p("box", (0.47, 0.47, 0.006), (x, y, 0.026), rgba=C_GOAL, mat="matte"))
    return P


def build(n_rows, n_cols, goals, shelf_rc, shelf_req, agent_rc, agent_dir, agent_carry):
    """Prims for one warehouse state: shelf_rc (S, 2) rows/cols with flags shelf_req (S,); agent_rc (A, 2), agent_dir (A,), agent_carry (A,)."""
    P = floor_prims(n_rows, n_cols, goals)
    carried_cells = {tuple(int(v) for v in rc) for rc, c in zip(np.asarray(agent_rc).reshape(-1, 2), np.asarray(agent_carry).reshape(-1)) if c}
    for rc, req in zip(np.asarray(shelf_rc).reshape(-1, 2), np.asarray(shelf_req).reshape(-1)):
        x, y = cell_xy(int(rc[0]), int(rc[1]), n_rows)
        z = LIFT if tuple(int(v) for v in rc) in carried_cells else 0.0
        col = C_REQ if req else C_SHELF
        P += [_p("box", sz, (x + off[0], y + off[1], z + off[2]), rgba=C_LEG, mat="metal") for sz, off in RACK_LEGS]
        P += [_p("box", RACK_TRAY[0], (x, y, z + RACK_TRAY[1][2]), rgba=col, mat="paint"), _p("box", RACK_GOODS[0], (x, y, z + RACK_GOODS[1][2]), rgba=col, mat="paint")]
    for rc, d, c in zip(np.asarray(agent_rc).reshape(-1, 2), np.asarray(agent_dir).reshape(-1), np.asarray(agent_carry).reshape(-1)):
        x, y = cell_xy(int(rc[0]), int(rc[1]), n_rows)
        R = yaw_mat(YAW[int(d)])
        P += [_p("cyl", (0.38, 0.15), (x, y, 0.17), rgba=C_CARRY if c else C_BOT, mat="paint"), _p("cyl", (0.24, 0.04), (x, y, 0.36), rgba=C_CAP, mat="satin"),
              _p("box", (0.16, 0.04, 0.012), np.array([x, y, 0.328]) + R @ np.array([0.19, 0, 0]), R=R, rgba=C_WHITE, mat="paint")]
    return P


def pool_counts(n_rows, n_cols, n_goals, max_shelves, n_agents):
    return {"box": 2 + (n_rows + 1) + (n_cols + 1) + n_goals + 6 * max_shelves + n_agents, "cyl": 2 * n_agents}


class WarehouseScene3D:
    """Filament view of one warehouse copy. ``render(state)`` takes a host-side Jumanji state (active shelves only) -> (H, W, 3) uint8."""

    def __init__(self, grid_size, goals, max_shelves, n_agents, width: int = 1280, height: int = 720):
        self.n_rows, self.n_cols = (int(v) for v in grid_size)
        self.goals = np.asarray(goals).reshape(-1, 2)
        span = max(self.n_rows, self.n_cols)
        look = [self.n_cols / 2 * S, self.n_rows / 2 * S * 0.92, 0.0]
        self.cam = dict(lookat=look, azimuth=90.0, elevation=-48.0, distance=1.3 * span * S)
        self.scene = PrimScene(pool_counts(self.n_rows, self.n_cols, len(self.goals), max_shelves, n_agents), width, height,
                               center=(self.n_cols / 2 * S, self.n_rows / 2 * S, 0.05), radius=0.0625 * span, fovy=45.0)

    def render(self, state) -> np.ndarray:
        sh, ag = state.shelves, state.agents
        prims = build(self.n_rows, self.n_cols, self.goals, np.stack([np.asarray(sh.position.x), np.asarray(sh.position.y)], -1), np.asarray(sh.is_requested),
                      np.stack([np.asarray(ag.position.x), np.asarray(ag.position.y)], -1), np.asarray(ag.direction), np.asarray(ag.is_carrying))
        return self.scene.render(prims, self.cam)

    def close(self) -> None:
        self.scene.close()
