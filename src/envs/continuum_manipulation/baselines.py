"""Small feedforward/recurrent policy baselines with a trainable linear readout.

The reservoir is fixed; cross-entropy search trains the readout. These are
reproducible starting controllers, not a demonstrated grasping solution.
"""

import numpy as np


class ReservoirPolicy:
    def __init__(
        self,
        observation_space,
        action_size,
        tendon_capacity,
        *,
        count=1,
        hidden=32,
        recurrent=False,
        seed=0,
    ):
        self.keys = tuple(sorted(observation_space.spaces))
        size = sum(np.prod(observation_space[k].shape) for k in self.keys)
        rng = np.random.default_rng(seed)
        self.projection = rng.normal(0, 1 / np.sqrt(size), (hidden, size))
        self.recurrent = (
            rng.normal(0, 0.5 / np.sqrt(hidden), (hidden, hidden))
            if recurrent
            else np.zeros((hidden, hidden))
        )
        self.readout = np.zeros((count, action_size, hidden + 1))
        self.state = np.zeros((count, hidden))
        self.tendon_capacity = tendon_capacity
        self.readout[:, :tendon_capacity, -1] = -5  # Small initial ideal tensions.

    def reset(self, mask=None):
        if mask is None:
            self.state[:] = 0
        else:
            self.state[mask] = 0

    def __call__(self, observation):
        x = np.concatenate([observation[k].reshape(len(self.state), -1) for k in self.keys], axis=1)
        x = np.tanh(x)
        self.state = np.tanh(x @ self.projection.T + self.state @ self.recurrent.T)
        logits = np.einsum("bah,bh->ba", self.readout, np.c_[self.state, np.ones(len(x))])
        result = np.tanh(logits)
        result[:, : self.tendon_capacity] = np.logaddexp(0, logits[:, : self.tendon_capacity])
        return result * observation["action_mask"]

    def save(self, path, lane=0):
        np.savez_compressed(
            path,
            keys=np.asarray(self.keys),
            projection=self.projection,
            recurrent=self.recurrent,
            readout=self.readout[lane],
            tendon_capacity=self.tendon_capacity,
        )

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if (
                tuple(data["keys"]) != self.keys
                or data["projection"].shape != self.projection.shape
            ):
                raise ValueError("policy checkpoint does not match the observation interface")
            if (
                int(data["tendon_capacity"]) != self.tendon_capacity
                or data["readout"].shape != self.readout.shape[1:]
            ):
                raise ValueError("policy checkpoint does not match the action interface")
            self.projection[:] = data["projection"]
            self.recurrent[:] = data["recurrent"]
            self.readout[:] = data["readout"]
        self.reset()
