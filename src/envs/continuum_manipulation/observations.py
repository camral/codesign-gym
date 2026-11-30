"""Policy observation assembly; sensor mode accepts measurements, never soft state."""

import numpy as np
from gymnasium import spaces
from scipy.sparse import coo_matrix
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
            q_soft=box((m.max_segments, 18)),
            qd_soft=box((m.max_segments, 18)),
            soft_mask=box((m.max_segments, 18)),
            q_joint=box((m.max_segments,)),
            qd_joint=box((m.max_segments,)),
            joint_mask=box((m.max_segments,)),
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
        self.poses[mask, 1:] = self.poses[mask, :-1]
        self.valid[mask, 1:] = self.valid[mask, :-1]
        self.timestamps[mask, 1:] = self.timestamps[mask, :-1]
        self.poses[mask, 0] = 0
        self.valid[mask, 0] = 0
        self.timestamps[mask, 0] = times[mask, None]
        # Keep independent lane RNGs, but draw and rotate each lane's sensors in bulk.
        for i in np.flatnonzero(mask):
            slots = np.asarray([sensor[0] for sensor in decoded[i].sensors], dtype=int)
            keep = rngs[i].random(len(slots)) >= o.dropout
            slots = slots[keep]
            if not len(slots):
                continue
            poses = measurements[i][: len(keep)][keep].copy()
            poses[:, :3] += rngs[i].normal(0, o.position_noise, (len(slots), 3))
            rotation = Rotation.from_quat(poses[:, 3:]) * Rotation.from_rotvec(
                rngs[i].normal(0, o.rotation_noise, (len(slots), 3))
            )
            poses[:, 3:] = rotation.as_quat()
            flip = np.einsum("ij,ij->i", poses[:, 3:], self.previous[i, slots]) < 0
            poses[flip, 3:] *= -1
            self.previous[i, slots] = poses[:, 3:]
            self.poses[i, 0, slots] = poses
            self.valid[i, 0, slots] = 1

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


class ConfigurationMap:
    """Cache packed-to-padded coordinate projections when the topology is built."""

    def __init__(self, backend, slots):
        self.backend = backend
        n = backend.count
        self.masks = {
            "soft_mask": np.zeros((n, slots, 18)),
            "joint_mask": np.zeros((n, slots)),
            "base_mask": np.full((n, 1), backend.config.robot.arm_enabled, dtype=float),
        }
        self.maps = {}
        for velocity in (False, True):
            offsets = backend.v_offsets if velocity else backend.q_offsets
            prefix = "qd" if velocity else "q"
            rows, cols, values = (
                {"soft": [], "joint": []},
                {"soft": [], "joint": []},
                {"soft": [], "joint": []},
            )
            for i, (design, robot) in enumerate(zip(backend.decoded, backend.robots)):
                mapping = np.asarray(robot.active_dof_map_blocks)
                offset = int(offsets[i]) + ((6 if velocity else 7) if robot.floating_base else 0)
                for j, slot in enumerate(design.slots):
                    for kind, block, width, enabled in (
                        ("soft", 1, 18, not design.design.segments[j].rigid),
                        ("joint", 0, 1, design.design.segments[j].connection != "fixed"),
                    ):
                        if enabled:
                            r, c = np.nonzero(mapping[j, block][:width])
                            rows[kind].extend((i * slots + slot) * width + r)
                            cols[kind].extend(offset + c)
                            values[kind].extend(mapping[j, block][r, c])
                            self.masks[kind + "_mask"][i, slot] = 1
            for kind, width in (("soft", 18), ("joint", 1)):
                shape = (n, slots, width) if width > 1 else (n, slots)
                matrix = coo_matrix(
                    (values[kind], (rows[kind], cols[kind])),
                    shape=(int(np.prod(shape)), int(offsets[-1])),
                ).tocsr()
                self.maps[prefix + "_" + kind] = matrix, shape, velocity

    def read(self):
        b = self.backend
        q, v = b.state.gvs.q.numpy(), b.state.gvs.qd.numpy()
        data = {
            key: (matrix @ (v if velocity else q)).reshape(shape)
            for key, (matrix, shape, velocity) in self.maps.items()
        }
        data.update({key: value.copy() for key, value in self.masks.items()})
        data["base_pose"] = np.zeros((b.count, 7))
        data["base_velocity"] = np.zeros((b.count, 6))
        if b.config.robot.arm_enabled:
            bases = q[np.asarray(b.q_offsets[:-1])[:, None] + np.arange(7)]
            data["base_pose"][:] = bases[:, [4, 5, 6, 0, 1, 2, 3]]
            data["base_pose"][:, 1] -= b.offsets
            data["base_velocity"][:] = v[np.asarray(b.v_offsets[:-1])[:, None] + np.arange(6)]
        return data
