"""Table and object geometry in a mount frame whose table surface is z=0."""

import hashlib
from functools import lru_cache
from pathlib import Path

import newton
import numpy as np
import pymeshlab
import warp as wp
from pxr import Usd, UsdGeom

from .shell import shell_mass_properties


@lru_cache(maxsize=8)
def bunny_mesh(height, target_faces=1000):
    path = Path(newton.__file__).parent / "examples/assets/bunny.usd"
    if not path.exists():
        raise FileNotFoundError(f"Newton's pinned bunny asset is missing: {path}")
    stage = Usd.Stage.Open(str(path))
    prim = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(prim)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("bunny mesh must be triangulated")
    vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)[:, [0, 2, 1]].copy()
    vertices[:, 1] *= -1
    vertices *= height / np.ptp(vertices[:, 2])
    vertices[:, :2] -= (vertices[:, :2].max(0) + vertices[:, :2].min(0)) / 2
    vertices[:, 2] -= vertices[:, 2].min()
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    original_faces = len(indices)
    if target_faces and target_faces < original_faces:
        meshset = pymeshlab.MeshSet()
        meshset.add_mesh(pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=indices))
        meshset.apply_filter(
            "meshing_decimation_quadric_edge_collapse",
            targetfacenum=target_faces,
            preservenormal=True,
            preservetopology=True,
            preserveboundary=True,
            optimalplacement=True,
            autoclean=True,
        )
        simplified = meshset.current_mesh()
        vertices, indices = simplified.vertex_matrix(), simplified.face_matrix()
    result = newton.Mesh(vertices=vertices, indices=indices.ravel())
    return result, {
        "source": "Newton examples/assets/bunny.usd",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "height": height,
        "collision_geometry": "quadric decimation with topology/boundary/normal preservation"
        if target_faces
        else "original triangle mesh",
        "original_faces": original_faces,
        "collision_faces": len(indices),
        "geometry_sha256": hashlib.sha256(
            np.asarray(vertices, dtype="<f8").tobytes() + np.asarray(indices, dtype="<i4").tobytes()
        ).hexdigest(),
    }


@lru_cache(maxsize=8)
def bunny_shell_properties(height, thickness, density, spacing, device):
    # Physical properties use the full asset, independently of collision decimation.
    mesh, manifest = bunny_mesh(height, 0)
    return shell_mass_properties(
        mesh.vertices,
        mesh.indices,
        thickness=thickness,
        density=density,
        spacing=spacing,
        device=device,
    ) | {"source_geometry_sha256": manifest["geometry_sha256"]}


def add_scene(builder, config, offset):
    s = config.scene
    table = builder.add_shape_box(
        -1,
        xform=wp.transform(
            (s.table_center[0], offset + s.table_center[1], -0.025), wp.quat_identity()
        ),
        hx=s.table_half_extents[0],
        hy=s.table_half_extents[1],
        hz=0.025,
        cfg=builder.ShapeConfig(density=0, mu=s.friction),
        label="table",
        color=(0.48, 0.46, 0.42),
    )
    if s.object_kind == "bunny":
        mesh, manifest = bunny_mesh(s.object_height, s.object_faces)
        if s.object_shell_thickness is not None:
            properties = bunny_shell_properties(
                s.object_height,
                s.object_shell_thickness,
                s.object_density,
                s.object_shell_spacing,
                wp.get_device().alias,
            )
            mass, com = properties["mass_kg"], properties["com_m"]
            inertia = np.asarray(properties["inertia_about_com_kg_m2"])
            manifest = manifest | {"mass_properties": properties}
        else:
            mass, com = s.object_mass, mesh.com
            inertia = np.asarray(mesh.inertia) * (mass / mesh.mass)
        body = builder.add_link(
            xform=wp.transform(
                (s.object_pose[0], offset + s.object_pose[1], 0.002),
                wp.quat_from_axis_angle(wp.vec3(0, 0, 1), s.object_pose[2]),
            ),
            mass=mass,
            com=com,
            inertia=wp.mat33(inertia),
            lock_inertia=True,
            label="object",
        )
        shape = builder.add_shape_mesh(
            body,
            mesh=mesh,
            cfg=builder.ShapeConfig(density=0, mu=s.friction),
            color=(0.10, 0.32, 0.60),
        )
    else:
        h, r, mass = s.object_height, s.object_height / 3, s.object_mass
        inertia = np.diag([mass * (3 * r * r + h * h) / 12] * 2 + [mass * r * r / 2])
        body = builder.add_link(
            xform=wp.transform(
                (s.object_pose[0], offset + s.object_pose[1], h / 2 + 0.002),
                wp.quat_from_axis_angle(wp.vec3(0, 0, 1), s.object_pose[2]),
            ),
            mass=mass,
            inertia=wp.mat33(inertia),
            lock_inertia=True,
            label="object",
        )
        shape = builder.add_shape_cylinder(
            body,
            radius=r,
            half_height=h / 2,
            color=(0.10, 0.32, 0.60),
            cfg=builder.ShapeConfig(density=0, mu=s.friction),
        )
        manifest = {"source": "analytic cylinder", "radius": r, "height": h}
    return table, body, shape, manifest


def sample_scene(rng, config):
    s, t = config.scene, config.task
    start = np.array(s.object_pose, float)
    if t.varied_start:
        start += rng.uniform(-np.asarray(s.start_half_width), s.start_half_width)
    goal = np.array(s.goal_pose, float)
    if t.kind == "pick_place":
        for _ in range(100):
            goal = np.asarray(s.goal_pose) + rng.uniform(
                -np.asarray(s.goal_half_width), s.goal_half_width
            )
            if np.linalg.norm(goal[:2] - start[:2]) >= t.minimum_goal_distance:
                break
        else:
            raise ValueError("goal distribution cannot satisfy minimum separation")
    start[2] = (start[2] + np.pi) % (2 * np.pi) - np.pi
    goal[2] = (goal[2] + np.pi) % (2 * np.pi) - np.pi
    return start, goal
