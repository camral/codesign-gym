"""Policy observation assembly; sensor mode accepts measurements, never soft state."""

import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation


def observation_space(config):
    m, o = config.morphology, config.observation

    def box(shape):
        return spaces.Box(-np.inf, np.inf, shape, np.float64)

    leaves = {
        "object_pose": box((7,)),
        "object_velocity": box((6,)),
        "goal_pose": box((7,)),
        "task": box((7,)),
        "arm_q": box((7,)),
        "arm_qd": box((7,)),
        "arm_mask": box((7,)),
        "previous_command": box((m.tendon_capacity + 7,)),
        "action_mask": box((m.tendon_capacity + 7,)),
    }
    if o.mode == "configuration":
        leaves.update(
            q_soft=box((m.slots, 18)),
            qd_soft=box((m.slots, 18)),
            soft_mask=box((m.slots, 18)),
            q_joint=box((m.slots,)),
            qd_joint=box((m.slots,)),
            joint_mask=box((m.slots,)),
            base_pose=box((7,)),
            base_velocity=box((6,)),
            base_mask=box((1,)),
        )
    else:
        leaves.update(
            sensor_pose=box((o.history, m.sensor_capacity, 7)),
            sensor_mask=box((o.history, m.sensor_capacity)),
            sensor_age=box((o.history, m.sensor_capacity)),
            sensor_location=box((m.sensor_capacity, 2)),
        )
    return spaces.Dict(leaves)


class SensorBuffer:
    def __init__(self, count, config):
        self.config = config
        k, h, lag = (
            config.morphology.sensor_capacity,
            config.observation.history,
            config.observation.latency_steps,
        )
        self.poses = np.zeros((count, lag + h, k, 7))
        self.valid = np.zeros((count, lag + h, k))
        self.timestamps = np.zeros((count, lag + h, k))
        self.previous = np.zeros((count, k, 4))

    def reset(self, mask):
        for a in (self.poses, self.valid, self.timestamps, self.previous):
            a[mask] = 0

    def update(self, measurements, decoded, times, rngs, mask):
        o = self.config.observation
        for i in np.flatnonzero(mask):
            self.poses[i, 1:] = self.poses[i, :-1].copy()
            self.valid[i, 1:] = self.valid[i, :-1].copy()
            self.timestamps[i, 1:] = self.timestamps[i, :-1].copy()
            self.poses[i, 0] = 0
            self.valid[i, 0] = 0
            self.timestamps[i, 0] = times[i]
            for row, (slot, _, _) in enumerate(decoded[i].sensors):
                if rngs[i].random() < o.dropout:
                    continue
                pose = measurements[i][row].copy()
                pose[:3] += rngs[i].normal(0, o.position_noise, 3)
                rotation = Rotation.from_quat(pose[3:]) * Rotation.from_rotvec(
                    rngs[i].normal(0, o.rotation_noise, 3)
                )
                pose[3:] = rotation.as_quat()
                if np.dot(pose[3:], self.previous[i, slot]) < 0:
                    pose[3:] *= -1
                self.previous[i, slot] = pose[3:]
                self.poses[i, 0, slot] = pose
                self.valid[i, 0, slot] = 1

    def read(self, times):
        o = self.config.observation
        span = slice(o.latency_steps, o.latency_steps + o.history)
        valid = self.valid[:, span].copy()
        return {
            "sensor_pose": self.poses[:, span].copy(),
            "sensor_mask": valid,
            "sensor_age": (times[:, None, None] - self.timestamps[:, span]) * valid,
        }


def assemble(space, common, *, sensor_data=None, configuration_data=None):
    """One restricted input branch must exactly match the declared policy space."""
    values = dict(common)
    values.update(sensor_data if sensor_data is not None else configuration_data)
    if set(values) != set(space.spaces):
        raise ValueError(
            "observation builder received fields outside the declared information setting"
        )
    return values
