"""Native heterogeneous continuum manipulation through the Co-Design Gym contract."""

import time
from copy import deepcopy
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from core.codesign_vec_env import CoDesignVecEnv
from core.embodiment_batch import split_dict_designs
from core.seeding import lane_seeds

from .config import Config
from .embodiment import base_embodiment, decode, embodiment_space
from .metrics import Metrics, material_metrics
from .observations import SensorBuffer, assemble, observation_space
from .scene import sample_scene
from .tasks import TaskState


class ContinuumManipulationVectorEnv(CoDesignVecEnv):
    metadata: ClassVar[dict] = {
        "autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP,
        "supports_transition_embodiment": False,
        "render_modes": ["rgb_array", "human"],
        "render_fps": 50,
    }

    def __init__(
        self,
        config=None,
        *,
        num_envs=1,
        device="cpu",
        is_eval_env=False,
        render_mode=None,
    ):
        self.config = config or Config()
        c, m = self.config, self.config.morphology
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("unsupported render mode")
        self.device, self.render_mode = device, render_mode
        actions = spaces.Box(
            np.r_[np.zeros(m.tendon_capacity), -np.ones(7)],
            np.r_[np.full(m.tendon_capacity, np.inf), np.ones(7)],
            dtype=np.float64,
        )
        super().__init__(
            num_envs,
            observation_space(c),
            actions,
            embodiment_space(c),
            base_embodiment(c),
            is_eval_env=is_eval_env,
        )
        self._leaf_ndim = {k: len(v.shape) for k, v in self.embodiment_space.spaces.items()}
        self.designs = [deepcopy(self.base_embodiment) for _ in range(num_envs)]
        self.decoded = [decode(e, c) for e in self.designs]
        self.ready = np.zeros(num_envs, bool)
        self.pending = np.zeros(num_envs, bool)
        self.rngs = [np.random.default_rng() for _ in range(num_envs)]
        self.sensor_rngs = [np.random.default_rng() for _ in range(num_envs)]
        self.tasks, self.metrics = TaskState(num_envs, c.task), Metrics(num_envs)
        self.sensors = SensorBuffer(num_envs, c)
        self.goals = np.zeros((num_envs, 7))
        self.goals[:, 6] = 1
        self.backend = None
        self.model_builds, self.build_seconds, self.physics_steps = 0, 0.0, 0
        self.initialization_steps = 0
        self._last_observation = None
        self.shaping_best = np.zeros((num_envs, 4))

    def _split(self, value):
        return split_dict_designs(value, self.num_envs, self._leaf_ndim)

    def _validate_embodiment(self, embodiment):
        valid = []
        for e in self._split(embodiment):
            try:
                decode(self.base_embodiment if e is None else e, self.config)
                valid.append(True)
            except (ValueError, TypeError, OverflowError):
                valid.append(False)
        return np.array(valid)

    def _reset(self, *, seed=None, options=None, embodiment=None):
        options = options or {}
        mask = np.asarray(options.get("reset_mask", np.ones(self.num_envs, bool)))
        if mask.shape != (self.num_envs,) or mask.dtype != np.bool_:
            raise ValueError("reset_mask must contain one boolean per lane")
        if self.backend is None and not mask.all():
            raise ValueError("the first reset must initialize every lane")
        rows, seeds = self._split(embodiment), lane_seeds(seed, self.num_envs)
        rejected = np.zeros(self.num_envs, bool)
        errors = np.full(self.num_envs, "", object)
        old_designs, old_decoded = self.designs.copy(), self.decoded.copy()
        old_keys = [d.key for d in self.decoded]
        for i in np.flatnonzero(mask):
            e = self.base_embodiment if rows[i] is None else rows[i]
            try:
                d = decode(e, self.config)
            except (ValueError, TypeError, OverflowError) as exc:
                rejected[i], errors[i], self.ready[i] = True, str(exc), False
                continue
            self.designs[i], self.decoded[i], self.ready[i] = deepcopy(e), d, False
            if seeds[i] is not None:
                streams = np.random.SeedSequence(int(seeds[i]) % 2**64).spawn(2)
                self.rngs[i], self.sensor_rngs[i] = map(np.random.default_rng, streams)
        selected = mask & ~rejected
        if self.backend is None or old_keys != [d.key for d in self.decoded]:
            from .runtime_batch import ManipulationBatch

            old = self.backend
            saved = old.capture() if old is not None else None
            started = time.perf_counter()
            try:
                replacement = ManipulationBatch(self.decoded, self.config, self.device)
            except Exception:
                # Keep the previous batch usable for unaffected lanes. Selected lanes
                # remain unready until a subsequent reset completes successfully.
                self.designs, self.decoded = old_designs, old_decoded
                raise
            self.model_builds += 1
            self.build_seconds += time.perf_counter() - started
            if old is not None:
                replacement.restore(saved, ~selected, source=old)
                replacement.commands[~selected] = old.commands[~selected]
            self.backend = replacement
        starts = {}
        for i in np.flatnonzero(selected):
            xy, yaw, goal = sample_scene(self.rngs[i], self.config)
            starts[i] = xy, yaw
            self.goals[i, :2] = goal
            self.goals[i, 3:] = Rotation.from_euler("z", yaw).as_quat()
        self.backend.reset(selected, starts)
        # A fixed initialization controller holds Panda home and supplies zero tendon force.
        if self.config.robot.arm_enabled:
            from .arm_catalog import HOME

            lo, hi = (
                self.backend.model.joint_limit_lower.numpy(),
                self.backend.model.joint_limit_upper.numpy(),
            )
            for i in np.flatnonzero(selected):
                vi = self.backend.arm_v[i]
                home = (
                    HOME
                    if self.config.robot.home_joint_positions is None
                    else np.asarray(self.config.robot.home_joint_positions)
                )
                self.backend.commands[i, -7:] = 2 * (home - lo[vi]) / (hi[vi] - lo[vi]) - 1
        self.backend.set_actions(self.backend.commands.copy())
        initialized = np.ones(self.num_envs, bool)
        initialization_contact = np.zeros(self.num_envs, bool)
        self.initialization_work = getattr(self, "initialization_work", np.zeros(self.num_envs))
        self.initialization_work[selected] = 0
        for _ in range(int(np.ceil(self.config.scene.settle_time / self.config.physics.dt))):
            if not (selected & initialized).any():
                break
            powers, valid = self.backend.step(selected & initialized)
            self.initialization_steps += 1
            self.backend.contacts()
            initialization_contact[selected] |= self.backend.robot_contacts[selected]
            for lane in np.flatnonzero(selected & initialized & valid):
                self.initialization_work[lane] += (
                    np.maximum(powers[lane], 0).sum() * self.config.physics.dt
                )
            initialized[selected] &= valid[selected]
        _, com, _ = self.backend.measurements()
        self.goals[selected, 2] = com[selected, 2]
        if self.config.task.kind == "lift":
            self.goals[selected, :3] = com[selected]
            self.goals[selected, 2] += self.config.task.lift_height
        self.tasks.reset(selected, com[:, 2])
        self.metrics.reset(selected)
        self.sensors.reset(selected)
        self.tasks.numerical_error[selected & ~initialized] = True
        self.tasks.failed[selected & (~initialized | initialization_contact)] = True
        self.pending[mask] = False
        self.ready[selected] = True
        self.shaping_best[selected] = self._progress()[selected]
        obs = self._observe(selected)
        if self._last_observation is not None:
            for k in obs:
                obs[k][~selected] = self._last_observation[k][~selected]
        self._last_observation = deepcopy(obs)
        info = self._info()
        info.update(
            embodiment_rejected=rejected,
            rejection_reason=errors,
            initialization_failed=selected & (~initialized | initialization_contact),
            initialization_contact=initialization_contact,
        )
        return obs, rejected, info

    def _observe(self, update):
        b, c, n = self.backend, self.config, self.num_envs
        poses, _, velocity = b.measurements()
        masks = np.zeros_like(b.commands)
        for i, d in enumerate(self.decoded):
            masks[i, list(d.tendon_slots)] = 1
        arm_q, arm_v, arm_mask = np.zeros((n, 7)), np.zeros((n, 7)), np.zeros((n, 7))
        if c.robot.arm_enabled:
            q, v = b.state.joint_q.numpy(), b.state.joint_qd.numpy()
            for i in range(n):
                arm_q[i], arm_v[i], arm_mask[i] = q[b.arm_q[i]], v[b.arm_v[i]], 1
            masks[:, -7:] = 1
        common = {
            "object_pose": poses,
            "object_velocity": velocity,
            "goal_pose": self.goals.copy(),
            "task": np.c_[
                np.maximum(c.task.horizon - self.tasks.time, 0),
                self.tasks.hold,
                self.tasks.placement_hold,
                self.tasks.lift_confirmed,
                np.full(n, c.task.lift_height),
                np.full(n, c.task.hold_duration),
                np.full(n, c.task.position_tolerance),
            ],
            "arm_q": arm_q,
            "arm_qd": arm_v,
            "arm_mask": arm_mask,
            "previous_command": b.commands.copy(),
            "action_mask": masks,
        }
        if c.observation.mode == "pose_sensors":
            self.sensors.update(
                b.sensor_poses(),
                self.decoded,
                self.tasks.time,
                self.sensor_rngs,
                update,
            )
            data = self.sensors.read(self.tasks.time)
            data["sensor_location"] = np.zeros((n, c.morphology.sensor_capacity, 2))
            for i, d in enumerate(self.decoded):
                for slot, segment, fraction in d.sensors:
                    data["sensor_location"][i, slot] = d.slots[segment], fraction
            return assemble(self.single_observation_space, common, sensor_data=data)
        data = {
            k: np.zeros((n, *v.shape), dtype=v.dtype)
            for k, v in self.single_observation_space.spaces.items()
            if k not in common
        }
        q, v = b.state.gvs.q.numpy(), b.state.gvs.qd.numpy()
        for i, (d, robot) in enumerate(zip(self.decoded, b.robots)):
            qi, vi = (
                q[b.q_offsets[i] : b.q_offsets[i + 1]],
                v[b.v_offsets[i] : b.v_offsets[i + 1]],
            )
            if robot.floating_base:
                data["base_pose"][i] = np.r_[qi[4:7] - [0, b.offsets[i], 0], qi[:4]]
                data["base_velocity"][i], data["base_mask"][i] = vi[:6], 1
                qi, vi = qi[7:], vi[6:]
            maps = np.asarray(robot.active_dof_map_blocks)
            for j, slot in enumerate(d.slots):
                if not d.design.segments[j].rigid:
                    data["q_soft"][i, slot] = maps[j, 1] @ qi
                    data["qd_soft"][i, slot] = maps[j, 1] @ vi
                    data["soft_mask"][i, slot] = 1
                if d.design.segments[j].connection != "fixed":
                    data["q_joint"][i, slot] = (maps[j, 0] @ qi)[0]
                    data["qd_joint"][i, slot] = (maps[j, 0] @ vi)[0]
                    data["joint_mask"][i, slot] = 1
        return assemble(self.single_observation_space, common, configuration_data=data)

    def _info(self):
        t, m = self.tasks, self.metrics
        return {
            "success": t.success.copy(),
            "initialization_work": self.initialization_work.copy(),
            "physical_failure": (t.failed & ~t.numerical_error).copy(),
            "numerical_error": t.numerical_error.copy(),
            "solver_status": self.backend.last_status.copy(),
            "numerical_failure_reason": self.backend.failure_reason.copy(),
            "peak_contact_count": self.backend.peak_contact_count.copy(),
            "maximum_hold": t.maximum_hold.copy(),
            "maximum_lift": t.maximum_lift.copy(),
            "drops": t.drops.copy(),
            "completion_time": t.completion_time.copy(),
            "elapsed_time": t.time.copy(),
            "positive_work": m.positive_work.copy(),
            "absorbed_work": m.absorbed_work.copy(),
            "peak_tension": m.peak_tension.copy(),
            "peak_contact_force": m.peak_contact_force.copy(),
            "contact_impulse": m.contact_impulse.copy(),
            "slip_during_hold": m.slip_during_hold.copy(),
            "peak_arm_torque": m.peak_arm_torque.copy(),
            "arm_saturation_time": m.arm_saturation_time.copy(),
            "arm_limit_violation": m.arm_limit_violation.copy(),
            "evaluation_score": m.score(t, self.config.objective),
            "design_metrics": np.array(
                [
                    material_metrics(d.design, self.config.morphology.density)
                    | {
                        "sensor_count": len(d.sensors),
                        "arm_present": self.config.robot.arm_enabled,
                        "arm_mass": float(
                            self.backend.model.body_mass.numpy()[
                                np.flatnonzero(self.backend.body_world == i)[:7]
                            ].sum()
                        )
                        if self.config.robot.arm_enabled
                        else 0.0,
                    }
                    for i, d in enumerate(self.decoded)
                ],
                object,
            ),
        }

    def _step(self, actions, embodiment=None):
        if not self.ready.all() or self.backend is None:
            raise RuntimeError("every lane requires a valid reset before stepping")
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (self.num_envs, self.single_action_space.shape[0]):
            raise ValueError("action batch shape mismatch")
        resetting = self.pending.copy()
        masks = self._last_observation["action_mask"].astype(bool)
        checked = masks & ~resetting[:, None]
        if (
            not np.isfinite(actions[checked]).all()
            or np.any((actions < self.single_action_space.low)[checked])
            or np.any((actions > self.single_action_space.high)[checked])
        ):
            raise ValueError("active commands must be finite and within their declared bounds")
        if resetting.any():
            self._reset(options={"reset_mask": resetting}, embodiment=self.designs)
        commands = np.where(masks, actions, 0.0)
        commands[resetting] = self.backend.commands[resetting]
        self.backend.set_actions(commands)
        reward = np.zeros(self.num_envs)

        for _ in range(round(self.config.physics.control_dt / self.config.physics.dt)):
            terminated, truncated = self.tasks.done()
            active = ~resetting & ~terminated & ~truncated
            if not active.any():
                break
            powers, valid = self.backend.step(active)
            self.physics_steps += 1
            table, robot, load = self.backend.contacts()
            poses, com, velocities = self.backend.measurements()
            xy = com[:, :2] - self.config.scene.table_center
            workspace = (np.abs(xy) <= self.config.scene.table_half_extents).all(1) & (
                com[:, 2] > -0.2
            )
            rotation = Rotation.from_quat(self.goals[:, 3:]).inv() * Rotation.from_quat(
                poses[:, 3:]
            )
            self.tasks.advance(
                self.config.physics.dt,
                active,
                height=com[:, 2],
                table_support=table,
                robot_support=robot,
                robot_contact=self.backend.robot_contacts,
                workspace=workspace,
                position_error=np.linalg.norm(com - self.goals[:, :3], axis=1),
                orientation_error=rotation.magnitude(),
                linear_speed=np.linalg.norm(velocities[:, :3], axis=1),
                angular_speed=np.linalg.norm(velocities[:, 3:], axis=1),
                valid=valid,
            )
            for i in np.flatnonzero(active & valid):
                if self.tasks.hold[i] > 0:
                    self.metrics.slip_during_hold[i] += (
                        self.backend.slip_speed[i] * self.config.physics.dt
                    )
                if self.config.robot.arm_enabled:
                    self.metrics.peak_arm_torque[i] = np.maximum(
                        self.metrics.peak_arm_torque[i],
                        np.abs(self.backend.last_arm_torques[i]),
                    )
                    self.metrics.arm_saturation_time[i] += (
                        self.backend.arm_saturation[i] * self.config.physics.dt
                    )
                    qi, vi = self.backend.arm_q[i], self.backend.arm_v[i]
                    angles = self.backend.state.joint_q.numpy()[qi]
                    lo, hi = (
                        self.backend.model.joint_limit_lower.numpy()[vi],
                        self.backend.model.joint_limit_upper.numpy()[vi],
                    )
                    self.metrics.arm_limit_violation[i] = np.maximum(
                        self.metrics.arm_limit_violation[i],
                        np.maximum(lo - angles, angles - hi),
                    )
                self.metrics.advance(
                    i,
                    powers[i],
                    self.config.physics.dt,
                    commands[i, list(self.decoded[i].tendon_slots)],
                    load[i],
                )
        terminated, truncated = self.tasks.done()
        terminated[resetting] = False
        truncated[resetting] = False
        self.pending = terminated | truncated
        progress = self._progress()
        improvement = np.maximum(progress - self.shaping_best, 0)
        improvement[resetting] = 0
        self.shaping_best = np.maximum(self.shaping_best, progress)
        reward = self.config.objective.shaping_weight * (
            improvement @ np.array([0.25, 0.35, 0.25, 0.15])
        )
        reward[self.pending] += self.metrics.score(self.tasks, self.config.objective)[self.pending]
        reward[resetting] = 0
        obs = self._observe(~resetting)
        for key in obs:
            obs[key][resetting] = self._last_observation[key][resetting]
        self._last_observation = deepcopy(obs)
        return obs, reward, terminated, truncated, self._info()

    def _progress(self):
        """Bounded one-time progress; never exposed as an actor observation."""
        b, t, c = self.backend, self.tasks, self.config
        com = b.measurements()[1]
        bodies = b.state.body_q.numpy()
        distance = np.array(
            [
                np.min(np.linalg.norm(bodies[m.body_indices.ravel(), :3] - com[i], axis=1))
                for i, m in enumerate(b.mappings)
            ]
        )
        approach = 1 - np.clip(distance / 0.3, 0, 1)
        lift = np.clip((com[:, 2] - t.initial_height) / c.task.lift_height, 0, 1)
        transport = (
            1 - np.clip(np.linalg.norm(com - self.goals[:, :3], axis=1) / 0.5, 0, 1)
        ) * t.lift_confirmed
        release = np.clip(t.placement_hold / c.task.placement_duration, 0, 1)
        if c.task.kind == "lift":
            transport = np.clip(t.hold / c.task.hold_duration, 0, 1)
            release = t.success.astype(float)
        return np.c_[approach, lift, transport, release]

    def manifest(self):
        manifest = self.config.manifest()
        manifest["assets"] = self.backend.asset_manifest if self.backend is not None else {}
        manifest["device"] = self.device
        import hashlib
        import json

        manifest["config_sha256"] = manifest.pop("sha256")
        manifest["sha256"] = hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest()
        return manifest

    def render(self):
        if self.backend is None:
            raise RuntimeError("reset before rendering")
        from .rendering import render

        return render(self)

    def close(self):
        if hasattr(self, "_display"):
            import matplotlib.pyplot as plt

            plt.close(self._display[0])
            del self._display
        self.backend = None
        self.ready[:] = False
