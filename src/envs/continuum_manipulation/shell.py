"""Volume quadrature for a uniform shell measured inward from a closed mesh."""

import numpy as np
import warp as wp


@wp.kernel
def _shell_columns(
    mesh: wp.uint64,
    origin: wp.vec3,
    spacing: float,
    thickness: float,
    ny: int,
    nz: int,
    moments: wp.array2d(dtype=wp.float64),
):
    column = wp.tid()
    x = origin[0] + (float(column // ny) + 0.5) * spacing
    y = origin[1] + (float(column % ny) + 0.5) * spacing
    count = wp.float64(0.0)
    sx = wp.float64(0.0)
    sy = wp.float64(0.0)
    sz = wp.float64(0.0)
    xx = wp.float64(0.0)
    yy = wp.float64(0.0)
    zz = wp.float64(0.0)
    xy = wp.float64(0.0)
    xz = wp.float64(0.0)
    yz = wp.float64(0.0)
    for k in range(nz):
        z = origin[2] + (float(k) + 0.5) * spacing
        p = wp.vec3(x, y, z)
        query = wp.mesh_query_point_sign_winding_number(mesh, p, thickness)
        if query.result and query.sign < 0.0:
            # max_dist already restricts membership to the inner surface band.
            dx = wp.float64(x)
            dy = wp.float64(y)
            dz = wp.float64(z)
            count += wp.float64(1.0)
            sx += dx
            sy += dy
            sz += dz
            xx += dx * dx
            yy += dy * dy
            zz += dz * dz
            xy += dx * dy
            xz += dx * dz
            yz += dy * dz
    moments[column, 0] = count
    moments[column, 1] = sx
    moments[column, 2] = sy
    moments[column, 3] = sz
    moments[column, 4] = xx
    moments[column, 5] = yy
    moments[column, 6] = zz
    moments[column, 7] = xy
    moments[column, 8] = xz
    moments[column, 9] = yz


def shell_mass_properties(vertices, faces, *, thickness, density, spacing, device="cpu"):
    """Integrate cells inside the mesh within ``thickness`` of its surface.

    Cells use midpoint membership and uniform cuboid moments. The empty cavity
    is the inward distance offset; features thinner than twice the wall remain
    solid. Refine ``spacing`` to establish accuracy for a particular geometry.
    Inertia is about the computed COM, expressed in the input mesh axes.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if (
        not np.isfinite([thickness, density, spacing]).all()
        or min(thickness, density, spacing) <= 0
    ):
        raise ValueError("shell thickness, density, and spacing must be finite and positive")
    if spacing > thickness / 2:
        raise ValueError("shell integration requires at least two cells across the wall")
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not np.all(counts == 2):
        raise ValueError("shell requires a closed manifold mesh")
    directed, counts = np.unique(edges, axis=0, return_counts=True)
    reverse = directed[:, ::-1]
    if not np.all(counts == 1) or set(map(tuple, directed)) != set(map(tuple, reverse)):
        raise ValueError("shell mesh winding must be consistent")
    triangles = vertices[faces]
    signed_volume = (
        np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    )
    if signed_volume <= 0:
        raise ValueError("shell mesh must have outward winding and positive volume")
    origin = vertices.min(axis=0)
    shape = np.ceil(np.ptp(vertices, axis=0) / spacing).astype(int)
    mesh = wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device=device),
        indices=wp.array(faces.ravel(), dtype=wp.int32, device=device),
        support_winding_number=True,
    )
    moments = wp.empty((int(shape[0] * shape[1]), 10), dtype=wp.float64, device=device)
    wp.launch(
        _shell_columns,
        dim=moments.shape[0],
        inputs=[
            mesh.id,
            wp.vec3(origin),
            spacing,
            thickness,
            int(shape[1]),
            int(shape[2]),
            moments,
        ],
        device=device,
    )
    sums = moments.numpy().sum(axis=0)
    count = sums[0]
    if count == 0:
        raise ValueError("shell contains no integration cells")
    com = sums[1:4] / count
    second = np.array(
        [
            [sums[4], sums[7], sums[8]],
            [sums[7], sums[5], sums[9]],
            [sums[8], sums[9], sums[6]],
        ]
    ) / count - np.outer(com, com)
    second += np.eye(3) * spacing**2 / 12
    volume = count * spacing**3
    mass = density * volume
    inertia = mass * (np.trace(second) * np.eye(3) - second)
    return {
        "model": "uniform inward distance-offset shell, empty cavity, rigid dynamics",
        "method": "voxel midpoint volume quadrature with cuboid moments",
        "density_kg_m3": density,
        "wall_thickness_m": thickness,
        "integration_spacing_m": spacing,
        "occupied_cells": int(count),
        "volume_m3": volume,
        "mass_kg": mass,
        "com_m": com.tolist(),
        "inertia_about_com_kg_m2": inertia.tolist(),
    }
