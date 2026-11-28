"""One native heterogeneous Cosserat solver for a batch of fixed-base rods."""

from collections.abc import Sequence

import numpy as np

from .morphology import Design, make_robot


class ContinuumBatch:
    """Free-space integration fixture; no task, object, contact, or rigid arm yet.

    Simulation state and commands use Cosserat's packed buffers. Only explicit
    snapshots transfer state to the host. All worlds advance in one solver call.
    """

    def __init__(
        self,
        designs: Sequence[Design],
        *,
        device: str = "cpu",
        dt: float = 0.001,
        gauss_points: int = 13,
    ):
        if not designs:
            raise ValueError("at least one design is required")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        for design in designs:
            design.validate()
        import jax
        import newton
        import warp as wp
        from newton_cosserat.gvs import add_gvs
        from newton_cosserat.solvers import SolverGVS

        self.designs = tuple(designs)
        self.dt = float(dt)
        wp_device = wp.get_device(device)
        platform = "gpu" if wp_device.is_cuda else "cpu"
        index = wp_device.ordinal if wp_device.is_cuda else 0
        with jax.default_device(jax.devices(platform)[index]), wp.ScopedDevice(wp_device):
            self.robots = tuple(make_robot(d, gauss_points=gauss_points) for d in self.designs)
            builder = newton.ModelBuilder()
            mappings = []
            for robot in self.robots:
                builder.begin_world()
                mappings.append(
                    add_gvs(
                        builder,
                        robot,
                        num_collision_bodies=[3] * int(robot.num_segments),
                        coupling_abscissae=[float(np.sum(robot.segment_lengths))],
                        has_shape_collision=False,
                    )
                )
                builder.end_world()
            self.model = builder.finalize(device=device)
            self.solver = SolverGVS(
                self.model,
                robots=self.robots,
                mappings=mappings,
                integrator="linearly_implicit_euler",
            )
            self.state, self.next_state = self.model.state(), self.model.state()
            self.control = self.model.control()
            self.control.gvs.u.zero_()
            self.coordinate_offsets = np.array(self.solver.dynamics.coordinate_offsets, copy=True)
            self.velocity_offsets = np.array(self.solver.dynamics.velocity_offsets, copy=True)
            self.actuator_offsets = np.array(self.solver.actuation.actuator_offsets, copy=True)
            self.tip_indices = np.array(
                [m.body_indices[0, np.argmax(m.sample_abscissae)] for m in mappings]
            )
            self.times = np.zeros(len(self.robots))
            self.solver.sync_kinematics(self.state)
            wp.synchronize_device(self.model.device)

    def set_tensions(self, tensions: Sequence[Sequence[float]]) -> None:
        """Set one finite, nonnegative force in newtons per tendon; no clipping."""
        if len(tensions) != len(self.robots):
            raise ValueError("provide one tension vector per world")
        rows = [np.asarray(row, dtype=np.float64) for row in tensions]
        for row, robot in zip(rows, self.robots, strict=True):
            if row.shape != (robot.num_actuators,) or not np.isfinite(row).all() or (row < 0).any():
                raise ValueError("each world needs a finite nonnegative tension per tendon")
        # Validate all rows before changing any commands.
        self.control.gvs.u.assign(np.concatenate(rows))

    def step(self, steps: int = 1) -> None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        import warp as wp

        with wp.ScopedDevice(self.model.device):
            for _ in range(steps):
                self.state.clear_forces()
                self.solver.step(self.state, self.next_state, self.control, None, self.dt)
                self.state, self.next_state = self.next_state, self.state
        self.times += steps * self.dt

    def reset(self, mask: Sequence[bool] | None = None) -> None:
        """Restore selected lanes and zero their commands; topology is unchanged."""
        import warp as wp

        selected = np.ones(len(self.robots), dtype=bool) if mask is None else np.asarray(mask)
        if selected.dtype != np.bool_ or selected.shape != (len(self.robots),):
            raise ValueError("reset mask must contain one boolean per world")
        world_mask = wp.array(np.append(selected, False), dtype=wp.bool, device=self.model.device)
        with wp.ScopedDevice(self.model.device):
            self.solver.reset(self.state, world_mask)
            self.solver.reset(self.next_state, world_mask)
        for i in np.flatnonzero(selected):
            a, b = self.actuator_offsets[i : i + 2]
            self.control.gvs.u[int(a) : int(b)].zero_()
        self.times[selected] = 0.0

    def snapshot(self) -> dict:
        """Return per-lane state copies and exact tip poses (position, xyzw)."""
        q, qd = self.state.gvs.q.numpy(), self.state.gvs.qd.numpy()
        tips = self.state.body_q.numpy()[self.tip_indices].copy()
        if not all(np.isfinite(a).all() for a in (q, qd, tips)):
            raise FloatingPointError("nonfinite continuum state")
        return {
            "q": [
                q[a:b].copy()
                for a, b in zip(self.coordinate_offsets[:-1], self.coordinate_offsets[1:])
            ],
            "qd": [
                qd[a:b].copy()
                for a, b in zip(self.velocity_offsets[:-1], self.velocity_offsets[1:])
            ],
            "tip_pose": tips,
            "time": self.times.copy(),
        }
