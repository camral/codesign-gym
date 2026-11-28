"""Diagnostic rendering of a physics snapshot; never advances the simulation."""

import numpy as np


def render_replay(config, replay):
    """Render each lane's first terminal frame, before its subsequent autoreset."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial.transform import Rotation

    from .scene import bunny_mesh

    if config.scene.object_kind != "bunny":
        raise ValueError("this close-up replay renderer requires the bunny fixture")
    mesh, _ = bunny_mesh(config.scene.object_height, config.scene.object_faces)
    count = min(len(replay[0]["first_episode"]), 3)
    figure = Figure(figsize=(5 * count, 5), dpi=120)
    canvas = FigureCanvasAgg(figure)
    for lane in range(count):
        frames = [f for f in replay if f["first_episode"][lane]]
        frame = frames[-1]
        xyz, pose = frame["centerlines"][lane], frame["object_pose"][lane]
        vertices = Rotation.from_quat(pose[3:]).apply(np.asarray(mesh.vertices)) + pose[:3]
        ax = figure.add_subplot(1, count, lane + 1, projection="3d")
        ax.plot(*xyz.T, linewidth=5, color="#df5937", label="Backbone")
        ax.scatter(*xyz[0], s=65, color="#777777", label="Wrist attachment")
        ax.add_collection3d(
            Poly3DCollection(
                vertices[np.asarray(mesh.indices).reshape(-1, 3)], facecolor="#607b9b", linewidths=0
            )
        )
        ax.add_collection3d(
            Poly3DCollection(
                [[[0.38, -0.20, 0], [0.65, -0.20, 0], [0.65, 0.12, 0], [0.38, 0.12, 0]]],
                facecolor="#cccccc",
                alpha=0.25,
            )
        )
        ax.set(
            xlim=(0.38, 0.65),
            ylim=(-0.20, 0.12),
            zlim=(0, 0.40),
            xlabel="x (m)",
            ylabel="y (m)",
            zlabel="z (m)",
            title=f"Lane {lane}: {frame['hold'][lane]:.2f} s continuous hold",
        )
        ax.set_box_aspect((0.27, 0.32, 0.40))
        ax.view_init(elev=20, azim=-55)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def render(env):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial.transform import Rotation

    b, c = env.backend, env.config
    lines = b.render_geometry()
    poses, _, _ = b.measurements()
    figure = Figure(figsize=(6 * min(env.num_envs, 3), 5), dpi=100)
    canvas = FigureCanvasAgg(figure)
    for i in range(min(env.num_envs, 3)):
        ax = figure.add_subplot(1, min(env.num_envs, 3), i + 1, projection="3d")
        xyz = lines[i]
        ax.plot(*xyz.T, linewidth=5, color="#df5937")
        if c.scene.object_kind == "bunny":
            from .scene import bunny_mesh

            mesh, _ = bunny_mesh(c.scene.object_height, c.scene.object_faces)
            vertices = (
                Rotation.from_quat(poses[i, 3:]).apply(np.asarray(mesh.vertices)) + poses[i, :3]
            )
            faces = vertices[np.asarray(mesh.indices).reshape(-1, 3)]
            ax.add_collection3d(Poly3DCollection(faces, facecolor="#607b9b", linewidths=0))
        else:
            ax.scatter(*poses[i, :3], s=300, color="#607b9b")
        if c.robot.arm_enabled:
            bodies = b.state.body_q.numpy()[b.body_world == i][:7, :3] - [
                0,
                b.offsets[i],
                0,
            ]
            ax.plot(*bodies.T, linewidth=8, color="#8d9298")
        ax.scatter(*env.goals[i, :3], marker="x", color="green", s=100)
        ax.set(
            xlim=(-0.2, 0.65),
            ylim=(-0.4, 0.4),
            zlim=(0, 1),
            xlabel="x (m)",
            ylabel="y (m)",
            zlabel="z (m)",
            title=f"Lane {i}",
        )
        ax.set_box_aspect((0.85, 0.8, 1))
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    if env.render_mode == "human":
        import matplotlib.pyplot as plt

        if not hasattr(env, "_display"):
            env._display = plt.subplots()
        figure, ax = env._display
        ax.clear()
        ax.imshow(rgb)
        ax.axis("off")
        figure.canvas.draw_idle()
        plt.pause(0.001)
        return None
    return rgb
