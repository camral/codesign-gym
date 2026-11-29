"""Newton RTX presentation of the simulator's model and body poses."""

import numpy as np
import warp as wp
from newton.viewer import ViewerRTX


class Renderer:
    """Own a native viewer; recreate it when a reset changes the model."""

    def __init__(self, backend, *, human=False, width=960, height=540, samples_per_pixel=128):
        if (
            isinstance(samples_per_pixel, bool)
            or not isinstance(samples_per_pixel, int)
            or samples_per_pixel < 1
        ):
            raise ValueError("samples_per_pixel must be a positive integer")
        samples_per_iteration = min(samples_per_pixel, 32)
        self.model = backend.model
        try:
            self.viewer = ViewerRTX(
                width=width,
                height=height,
                headless=not human,
                async_rendering=False,
                environment="studio",
                render_settings={
                    "omni:rtx:rendermode": ("token", "PathTracing"),
                    # ViewerRTX disables convergence by default. The maximum
                    # alone does not ensure a captured moving frame reaches it.
                    "omni:rtx:quality": ("int", 100),
                    # OVRTX's capture recipe budgets two additional iterations
                    # so moving frames also reach the sample-count stop criterion.
                    "omni:rtx:quality:minSpp": (
                        "int",
                        samples_per_pixel + 2 * samples_per_iteration,
                    ),
                    "omni:rtx:pt:samplesPerPixel": ("uint", samples_per_pixel),
                    "omni:rtx:pt:samplesPerIteration": ("int", samples_per_iteration),
                    "omni:rtx:pt:denoising:enabled": ("bool", True),
                    # Frames and lanes can be requested out of temporal order.
                    "omni:rtx:pt:denoising:optix:temporal": ("bool", False),
                    "omni:rtx:post:aa:op": ("int", 0),
                    "omni:rtx:dlss:frameGeneration": ("bool", False),
                },
            )
        except ImportError as exc:
            raise ImportError(
                "Continuum rendering requires codesign-gym[continuum-manipulation-rtx] "
                "and an RTX-capable NVIDIA GPU with a working driver."
            ) from exc
        try:
            self.viewer.show_ui = False
            self._set_scene(lane=0)
        except Exception:
            self.viewer.close()
            raise

    def _set_scene(self, lane):
        # ViewerRTX builds its visible geometry on the first frame. Reloading
        # the model rebuilds that geometry when selecting a different world.
        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((0, 0, 0))
        self.viewer.set_visible_worlds([lane])
        self.lane = lane
        eye = np.array([1.12, -1.10, 0.85])
        target = np.array([0.28, 0.015, 0.27])
        direction = (target - eye) / np.linalg.norm(target - eye)
        self.viewer.set_camera(
            wp.vec3(*eye),
            pitch=float(np.rad2deg(np.arcsin(direction[2]))),
            yaw=float(np.rad2deg(np.arctan2(direction[1], direction[0]))),
        )

    def frame(self, state, time=0.0, *, lane=0):
        if not 0 <= lane < self.model.world_count:
            raise ValueError("render lane is outside the batch")
        if lane != self.lane:
            self._set_scene(lane)
        self.viewer.begin_frame(float(time))
        self.viewer.log_state(state)
        self.viewer.end_frame()
        return self.viewer.get_frame().numpy().copy()

    def close(self):
        self.viewer.close()


def render(env):
    renderer = getattr(env, "_renderer", None)
    if renderer is None or renderer.model is not env.backend.model:
        if renderer is not None:
            renderer.close()
        env._renderer = Renderer(env.backend, human=env.render_mode == "human")
    frame = env._renderer.frame(env.backend.state, np.max(env.tasks.time))
    return None if env.render_mode == "human" else frame


def render_replay(backend, replay):
    """Render each lane's first terminal state from recorded native body poses."""
    if not replay or any("body_q" not in frame for frame in replay):
        raise ValueError("RTX replay requires body_q from evaluate(..., diagnostics=True)")
    renderer = Renderer(backend)
    state = backend.model.state()
    images = []
    try:
        for lane in range(backend.count):
            terminal = next(frame for frame in reversed(replay) if frame["first_episode"][lane])
            state.body_q.assign(terminal["body_q"])
            images.append(renderer.frame(state, terminal["elapsed_time"][lane], lane=lane))
    finally:
        renderer.close()
    return np.concatenate(images, axis=1)
