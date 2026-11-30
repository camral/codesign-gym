"""Task predicates evaluated at every physics step, independently of shaping."""

import numpy as np


class TaskState:
    def __init__(self, count, config):
        self.config = config
        self.time = np.zeros(count)
        self.initial_height = np.zeros(count)
        self.hold = np.zeros(count)
        self.maximum_hold = np.zeros(count)
        self.maximum_lift = np.zeros(count)
        self.placement_hold = np.zeros(count)
        self.lift_confirmed = np.zeros(count, bool)
        self.success = np.zeros(count, bool)
        self.failed = np.zeros(count, bool)
        self.numerical_error = np.zeros(count, bool)
        self.drops = np.zeros(count, np.int32)
        self.was_lifted = np.zeros(count, bool)
        self.completion_time = np.full(count, config.horizon, dtype=float)

    def reset(self, mask, heights):
        for name in (
            "time",
            "hold",
            "maximum_hold",
            "maximum_lift",
            "placement_hold",
            "lift_confirmed",
            "success",
            "failed",
            "numerical_error",
            "drops",
            "was_lifted",
        ):
            getattr(self, name)[mask] = 0
        self.initial_height[mask] = heights[mask]
        self.completion_time[mask] = self.config.horizon

    def advance(
        self,
        dt,
        active,
        *,
        height,
        table_support,
        robot_support,
        workspace,
        position_error,
        orientation_error,
        linear_speed,
        angular_speed,
        valid,
        robot_contact=None,
    ):
        c = self.config
        self.time[active] += dt
        error = active & ~valid
        self.numerical_error[error] = True
        self.failed[error | (active & ~workspace)] = True
        live = active & ~self.failed & ~self.success
        self.maximum_lift[live] = np.maximum(
            self.maximum_lift[live], height[live] - self.initial_height[live]
        )
        lifted = (
            live & (height - self.initial_height >= c.lift_height) & ~table_support & robot_support
        )
        self.hold[live & ~lifted] = 0
        self.hold[lifted] += dt
        self.maximum_hold = np.maximum(self.maximum_hold, self.hold)
        self.drops[live & self.was_lifted & ~lifted] += 1
        self.was_lifted[live] = lifted[live]
        self.lift_confirmed |= lifted & (self.hold + 1e-12 >= c.hold_duration)
        if c.kind == "lift":
            completed = live & self.lift_confirmed
        else:
            placed = (
                live
                & self.lift_confirmed
                & table_support
                & ~(robot_support if robot_contact is None else robot_contact)
                & (position_error <= c.position_tolerance)
                & (linear_speed <= c.linear_velocity_tolerance)
                & (angular_speed <= c.angular_velocity_tolerance)
            )
            if c.orientation_tolerance is not None:
                placed &= orientation_error <= c.orientation_tolerance
            self.placement_hold[live & ~placed] = 0
            self.placement_hold[placed] += dt
            completed = placed & (self.placement_hold + 1e-12 >= c.placement_duration)
        self.success[completed] = True
        self.completion_time[completed] = self.time[completed]

    def done(self):
        terminated = self.success | (self.failed & ~self.numerical_error)
        truncated = self.numerical_error | (
            (self.time + 1e-12 >= self.config.horizon) & ~terminated
        )
        return terminated, truncated
