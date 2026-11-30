"""Independent analytic checks for shell mass, COM, and inertia."""

from dataclasses import replace

import numpy as np
import pytest

from envs.continuum_manipulation.config import Config, SceneConfig


def test_shell_configuration():
    shell = SceneConfig(object_height=0.19, object_mass=None, object_shell_thickness=0.002)
    Config(scene=shell)
    for scene in (
        replace(shell, object_mass=0.05),
        replace(shell, object_shell_thickness=-0.002),
        replace(shell, object_density=0),
        replace(shell, object_shell_spacing=0.002),
        replace(shell, object_kind="cylinder"),
        SceneConfig(object_mass=None, object_shell_thickness=None),
    ):
        with pytest.raises(ValueError):
            Config(scene=scene)


@pytest.mark.parametrize("angle", [0.0, 0.4])
def test_translated_box_shell_matches_difference_of_solid_boxes(angle):
    pytest.importorskip("warp")
    from envs.continuum_manipulation.shell import shell_mass_properties

    dimensions = np.array([0.02, 0.03, 0.04])
    center = np.array([0.01, -0.03, 0.07])
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    vertices = (
        np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        * dimensions
        / 2
        + center
    )
    vertices = (vertices - center) @ rotation.T + center
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ]
    )
    density, thickness = 1220.0, 0.002
    result = shell_mass_properties(
        vertices,
        faces,
        thickness=thickness,
        density=density,
        spacing=0.00025,
    )
    inner = dimensions - 2 * thickness
    outer_mass, inner_mass = density * np.prod(dimensions), density * np.prod(inner)

    def inertia(mass, size):
        return np.diag(mass / 12 * (np.sum(size**2) - size**2))

    expected = inertia(outer_mass, dimensions) - inertia(inner_mass, inner)
    expected = rotation @ expected @ rotation.T
    tolerance = 1e-5 if angle == 0 else 0.003
    assert result["mass_kg"] == pytest.approx(outer_mass - inner_mass, rel=tolerance)
    np.testing.assert_allclose(result["com_m"], center, atol=1e-8 if angle == 0 else 0.00003)
    np.testing.assert_allclose(
        result["inertia_about_com_kg_m2"],
        expected,
        rtol=tolerance,
        atol=1e-12 if angle == 0 else tolerance * np.max(expected),
    )
    with pytest.raises(ValueError, match="closed manifold"):
        shell_mass_properties(
            vertices,
            faces[:-1],
            thickness=thickness,
            density=density,
            spacing=0.0005,
        )


def test_bunny_body_uses_shell_properties_independent_of_collision_mesh():
    newton = pytest.importorskip("newton")
    wp = pytest.importorskip("warp")
    from envs.continuum_manipulation.scene import add_scene

    config = Config(
        scene=SceneConfig(
            object_height=0.02,
            object_mass=None,
            object_shell_thickness=0.002,
            object_shell_spacing=0.001,
        )
    )
    properties = []
    with wp.ScopedDevice("cpu"):
        for faces in (400, 1000):
            builder = newton.ModelBuilder()
            _, body, _, manifest = add_scene(
                builder,
                replace(config, scene=replace(config.scene, object_faces=faces)),
                0,
            )
            p = manifest["mass_properties"]
            model = builder.finalize(device="cpu")
            assert model.body_mass.numpy()[body] == pytest.approx(p["mass_kg"])
            np.testing.assert_allclose(model.body_com.numpy()[body], p["com_m"], rtol=1e-6)
            np.testing.assert_allclose(
                model.body_inertia.numpy()[body],
                p["inertia_about_com_kg_m2"],
                rtol=1e-6,
            )
            properties.append(p)
    assert properties[0] == properties[1]
