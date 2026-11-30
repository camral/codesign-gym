"""Native heterogeneous GVS/contact simulation, shared by all Gym lanes."""

import jax
import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverSemiImplicit
from newton.solvers.experimental.coupled import SolverCoupled
from newton_cosserat.contacts import PointContactParameters
from newton_cosserat.gvs import add_gvs
from newton_cosserat.gvs.kinematics import GVSKinematics
from newton_cosserat.solvers import SolverCoupledSAP, SolverGVS
from scipy.spatial.transform import Rotation

from .arm_catalog import EFFORT, franka_builder
from .compiler import compile_robot
from .scene import add_scene


class ManipulationBatch:
    def __init__(self, decoded, config, device="cpu"):

        self.decoded, self.config, self.device = tuple(decoded), config, device
        self.count = len(decoded)
        self.offsets = np.zeros(
            self.count
        )  # World IDs isolate collisions without float32 translation error.
        self.object_bodies, self.table_shapes, self.mappings = [], [], []
        self.arm_q, self.arm_v, arm_bodies, arm_joints = [], [], [], []
        self.robots, self.asset_manifest = [], {}
        arm_shapes = []
        dev = wp.get_device(device)
        with (
            jax.default_device(
                jax.devices("gpu" if dev.is_cuda else "cpu")[dev.ordinal if dev.is_cuda else 0]
            ),
            wp.ScopedDevice(dev),
        ):
            builder = newton.ModelBuilder()
            arm = None
            if config.robot.arm_enabled:
                arm, tool, self.asset_manifest["arm"] = franka_builder(
                    config.robot.asset_directory, config.robot.home_joint_positions
                )
            alignment = wp.transform(
                (0, 0, 0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 2)
            )
            for i, design in enumerate(decoded):
                builder.begin_world()
                offset = self.offsets[i]
                placement = wp.transform((0, offset, 0), wp.quat_identity())
                if arm is not None:
                    b0, j0, q0, v0 = (
                        len(builder.body_q),
                        len(builder.joint_type),
                        len(builder.joint_q),
                        len(builder.joint_qd),
                    )
                    shape_start = len(builder.shape_body)
                    builder.add_builder(arm, xform=placement)
                    arm_shapes.extend(range(shape_start, len(builder.shape_body)))
                    arm_bodies.extend(range(b0, len(builder.body_q)))
                    arm_joints.extend(range(j0, len(builder.joint_type)))
                    self.arm_q.append(np.arange(q0, q0 + 7))
                    self.arm_v.append(np.arange(v0, v0 + 7))
                    end = b0 + tool
                    flange = wp.transform((0, 0, 0.107), wp.quat_identity())
                    base = wp.transform(builder.body_q[end]) * flange * alignment
                else:
                    base = placement * alignment
                pose = [
                    *wp.transform_get_rotation(base),
                    *wp.transform_get_translation(base),
                ]
                robot = compile_robot(
                    design.design,
                    gauss_points=config.physics.gauss_points,
                    material=config.morphology,
                    floating_base=arm is not None,
                    base_pose=tuple(pose),
                    device=device,
                )
                self.robots.append(robot)
                initial = np.zeros(robot.num_coordinates)
                if arm is not None:
                    initial[:7] = pose
                mapping = add_gvs(
                    builder,
                    robot,
                    initial_q=initial,
                    num_collision_bodies=[
                        max(2, int(np.ceil(s.length / config.physics.collision_spacing)))
                        for s in design.design.segments
                    ],
                    self_collision_filter_length=2
                    * (
                        config.physics.collision_spacing
                        + 2 * max(s.envelope_radius for s in design.design.segments)
                    ),
                    coupling_abscissae=[
                        0.0,
                        float(np.sum(np.asarray(robot.segment_lengths, dtype=np.float64))),
                    ],
                    cfg=builder.ShapeConfig(mu=config.scene.friction),
                    has_shape_collision=True,
                    color=(0.85, 0.25, 0.07),
                )
                self.mappings.append(mapping)
                if arm is not None:
                    # The authored link-7 capsule extends to local z=0.120 m,
                    # beyond the 0.107 m flange. Exclude only the short mount
                    # overlap, accounting for capsule end caps and sampling.
                    overlap = 0.120 - 0.107
                    attachment_shapes = []
                    distance, sample = 0.0, 0
                    for segment in design.design.segments:
                        count = max(
                            2, int(np.ceil(segment.length / config.physics.collision_spacing))
                        )
                        for j in range(count):
                            start = distance + j * segment.length / count
                            if start < overlap + segment.envelope_radius:
                                attachment_shapes.append(
                                    int(mapping.collision_shape_indices.flat[sample])
                                )
                            sample += 1
                        distance += segment.length
                    for shape, body in enumerate(builder.shape_body):
                        if body == end:
                            for attached in attachment_shapes:
                                builder.add_shape_collision_filter_pair(shape, attached)
                    attachment = builder.add_joint_fixed(
                        end,
                        int(mapping.coupling_body_indices[0, 0]),
                        parent_xform=flange,
                        child_xform=wp.transform_inverse(alignment),
                        collision_filter_parent=True,
                    )
                    builder._finalize_imported_articulation([attachment], parent_body=end)
                table, obj, _, manifest = add_scene(builder, config, offset)
                self.table_shapes.append(table)
                self.object_bodies.append(obj)
                self.asset_manifest["object"] = manifest
                # Capsule end caps near the fixed mount overlap the table in the
                # reference geometry. Refinement can put several proxies there.
                if arm is None:
                    distance, sample = 0.0, 0
                    for segment in design.design.segments:
                        count = max(
                            2, int(np.ceil(segment.length / config.physics.collision_spacing))
                        )
                        for j in range(count):
                            start = distance + j * segment.length / count
                            radius = (
                                segment.radius_start
                                + (segment.radius_end - segment.radius_start) * (j + 0.5) / count
                            )
                            if sample == 0 or (
                                segment.section == "circular" and start <= radius + 1e-12
                            ):
                                builder.add_shape_collision_filter_pair(
                                    table, int(mapping.collision_shape_indices.flat[sample])
                                )
                            sample += 1
                        distance += segment.length
                builder.end_world()
            self.model = builder.finalize(device=device)
            entries = [
                SolverCoupled.Entry(
                    name="gvs",
                    solver=lambda view: SolverGVS(
                        view,
                        robots=self.robots,
                        allow_model_view=True,
                        integrator="linearly_implicit_euler",
                        reuse_actuation_geometry=True,
                    ),
                    bodies=tuple(int(b) for m in self.mappings for b in m.body_indices.flat),
                    shapes=tuple(
                        int(s) for m in self.mappings for s in m.collision_shape_indices.flat
                    ),
                )
            ]
            if arm is not None:
                entries.append(
                    SolverCoupled.Entry(
                        name="arm",
                        solver=lambda view: SolverMuJoCo(
                            view,
                            use_mujoco_cpu=False,
                            use_mujoco_contacts=False,
                            enable_sleeping=False,
                        ),
                        bodies=tuple(arm_bodies),
                        joints=tuple(arm_joints),
                        shapes=tuple(arm_shapes),
                    )
                )
            entries.append(
                SolverCoupled.Entry(
                    name="objects",
                    solver=lambda view: SolverSemiImplicit(view),
                    bodies=tuple(self.object_bodies),
                )
            )
            self.solver = SolverCoupledSAP(
                self.model,
                tuple(entries),
                config=SolverCoupledSAP.Config(
                    contact_mode="point",
                    deterministic_contacts=config.physics.deterministic_contacts,
                    normal_contact_model="hunt_crossley",
                    contact_impulse_approximation="separable",
                    point_contact_parameters=PointContactParameters(
                        stiffness=config.physics.contact_stiffness,
                        contact_dissipation_constant=config.physics.contact_dissipation,
                    ),
                    contact_capacity=config.physics.contact_capacity,
                ),
            )
            self.gvs = self.solver._entries["gvs"].solver
            self.state, self.next_state = self.model.state(), self.model.state()
            self.control = self.model.control()
            self.control.gvs.u.zero_()
            if arm is not None:
                self.arm_targets = self.model.joint_target_q_start.numpy()[arm_joints].reshape(
                    self.count, 7
                )
                participant = next(
                    p for p in self.solver.participants if p.entry is self.solver._entries["arm"]
                )
                native = participant.solver.mj_model
                selected = participant.implicit_actuators.numpy()
                dofs = native.jnt_dofadr[native.actuator_trnid[selected, 0]]
                if len(selected) != 7 or sorted(dofs.tolist()) != list(range(7)):
                    raise ValueError("Franka requires one implicit position drive per joint")
                self.arm_drive_dofs = dofs
                self.arm_drive_gears = native.actuator_gear[selected, 0].copy()
                start = (
                    participant.constraint_start
                    + participant.scalar_constraint_count
                    + participant.equality_count
                )
                self.arm_drive_rows = slice(start, start + len(selected))
            self.q_offsets = self.gvs.dynamics.coordinate_offsets
            self.v_offsets = self.gvs.dynamics.velocity_offsets
            self.u_offsets = self.gvs.actuation.actuator_offsets
            samples = []
            for d, robot in zip(decoded, self.robots):
                lengths = np.asarray(robot.segment_lengths, dtype=float)
                boundaries = np.r_[0, np.cumsum(lengths)]
                boundaries[-1] = float(np.sum(lengths))
                values = [
                    np.nextafter(boundaries[j], np.inf)
                    if j > 0 and f == 0
                    else boundaries[j] + f * (boundaries[j + 1] - boundaries[j])
                    for _, j, f in d.sensors
                ]
                samples.append(np.array(values or [boundaries[-1]]))
            self.sensors = GVSKinematics(self.gvs.dynamics, samples)
            self.centerlines = GVSKinematics(
                self.gvs.dynamics,
                [
                    np.linspace(0, float(np.sum(np.asarray(r.segment_lengths, dtype=float))), 41)
                    for r in self.robots
                ],
            )
            self.body_world = self.model.body_world.numpy()
            self.joint_world = self.model.joint_world.numpy()
            self.shape_body = self.model.shape_body.numpy()
            self.backbone_bodies = {
                int(body) for mapping in self.mappings for body in mapping.body_indices.flat
            }
            self.last_arm_torques = np.zeros((self.count, 7))
            self.arm_saturation = np.zeros((self.count, 7), bool)
            self.commands = np.zeros((self.count, config.morphology.tendon_capacity + 7))
            self.arm_q = np.asarray(self.arm_q, dtype=int).reshape(self.count, -1)
            self.arm_v = np.asarray(self.arm_v, dtype=int).reshape(self.count, -1)
            self.tendon_world = np.repeat(
                np.arange(self.count), [len(d.tendon_slots) for d in decoded]
            )
            self.tendon_slot = np.asarray(
                [slot for d in decoded for slot in d.tendon_slots], dtype=int
            )
            self.q_world = np.repeat(np.arange(self.count), np.diff(self.q_offsets))
            self.v_world = np.repeat(np.arange(self.count), np.diff(self.v_offsets))
            self.is_backbone = np.zeros(self.model.body_count + 1, bool)
            self.is_backbone[list(self.backbone_bodies)] = True
            self.initial = self.capture()
            self.last_status = np.zeros(self.count, dtype=int)
            self.peak_contact_count = np.zeros(self.count, dtype=int)
            self.failure_reason = np.full(self.count, "", dtype=object)

    def capture(self):
        return {
            k: (
                getattr(self.state, k).numpy().copy()
                if getattr(self.state, k) is not None
                else np.empty(0)
            )
            for k in ("body_q", "body_qd", "joint_q", "joint_qd")
        } | {
            "q": self.state.gvs.q.numpy().copy(),
            "v": self.state.gvs.qd.numpy().copy(),
        }

    def restore(self, saved, mask, source=None):
        """Transfer selected lanes, including between differently packed topologies."""
        if not np.any(mask):
            return
        source = self if source is None else source
        current = self.capture()
        destination_bodies = np.isin(self.body_world, np.flatnonzero(mask))
        source_bodies = np.isin(source.body_world, np.flatnonzero(mask))
        for key in ("body_q", "body_qd"):
            current[key][destination_bodies] = saved[key][source_bodies]
        if self.config.robot.arm_enabled:
            current["joint_q"][self.arm_q[mask]] = saved["joint_q"][source.arm_q[mask]]
            current["joint_qd"][self.arm_v[mask]] = saved["joint_qd"][source.arm_v[mask]]
        current["q"][mask[self.q_world]] = saved["q"][mask[source.q_world]]
        current["v"][mask[self.v_world]] = saved["v"][mask[source.v_world]]
        for key in ("body_q", "body_qd", "joint_q", "joint_qd"):
            if getattr(self.state, key) is not None:
                getattr(self.state, key).assign(current[key])
        self.state.gvs.q.assign(current["q"])
        self.state.gvs.qd.assign(current["v"])
        if source is not self:
            for name in ("last_status", "peak_contact_count", "failure_reason"):
                getattr(self, name)[mask] = getattr(source, name)[mask]

    def reset(self, mask, starts):
        self.restore(self.initial, mask)
        poses = self.state.body_q.numpy()
        for i in np.flatnonzero(mask):
            xy, yaw = starts[i]
            body = self.object_bodies[i]
            poses[body, :2] = xy + [0, self.offsets[i]]
            poses[body, 3:] = Rotation.from_euler("z", yaw).as_quat()
            self.commands[i] = 0
        self.state.body_q.assign(poses)
        self.solver.reset(
            self.state,
            wp.array(np.r_[mask, False], dtype=wp.bool, device=self.device),
            flags=0,
        )
        self.last_status[mask] = 0
        self.peak_contact_count[mask] = 0
        self.failure_reason[mask] = ""

    def set_actions(self, actions):
        self.control.gvs.u.assign(actions[self.tendon_world, self.tendon_slot])
        self.commands[:] = actions

    def step(self, active):
        before = self.capture()
        powers = []
        self.gvs.actuation.evaluate(self.state.gvs.q, self.control.gvs.u, cache_geometry=True)
        for i, robot in enumerate(self.robots):
            matrix = self.gvs.actuation._views["restart_matrix"][i].numpy()[0]
            velocity = before["v"][self.v_offsets[i] : self.v_offsets[i + 1]]
            internal = velocity[6:] if robot.floating_base else velocity
            powers.append(
                (matrix.T @ internal) * self.commands[i, list(self.decoded[i].tendon_slots)]
            )
        if self.config.robot.arm_enabled:
            targets = self.control.joint_target_q.numpy().copy()
            lo, hi = (
                self.model.joint_limit_lower.numpy(),
                self.model.joint_limit_upper.numpy(),
            )
            targets[self.arm_targets] = lo[self.arm_v] + (self.commands[:, -7:] + 1) * 0.5 * (
                hi[self.arm_v] - lo[self.arm_v]
            )
            self.control.joint_target_q.assign(targets)
        with wp.ScopedDevice(self.device):
            self.state.clear_forces()
            self.solver.step(
                self.state, self.next_state, self.control, None, self.config.physics.dt
            )
            self.state, self.next_state = self.next_state, self.state
        status = self.solver.sap.status.numpy()[: self.count].copy()
        self.last_status = np.where(active, status, self.last_status)
        current = self.capture()
        if self.config.robot.arm_enabled:
            # Read the actual bounded drive impulses from the shared solve.
            # Re-evaluating an explicit PD law would report a different effort.
            impulses = self.solver.sap.impulses.numpy()[: self.count, self.arm_drive_rows, 2]
            self.last_arm_torques[:, self.arm_drive_dofs] = (
                impulses * self.arm_drive_gears / self.config.physics.dt
            )
            self.arm_saturation[:] = np.abs(self.last_arm_torques) >= EFFORT - 1e-6
            for i, vi in enumerate(self.arm_v):
                powers[i] = np.r_[powers[i], self.last_arm_torques[i] * current["joint_qd"][vi]]
        finite = np.ones(self.count, dtype=bool)
        for key in ("body_q", "body_qd"):
            dynamic = self.body_world >= 0
            np.logical_and.at(
                finite, self.body_world[dynamic], np.isfinite(current[key][dynamic]).all(axis=1)
            )
        np.logical_and.at(finite, self.q_world, np.isfinite(current["q"]))
        np.logical_and.at(finite, self.v_world, np.isfinite(current["v"]))
        valid = finite & (status == 0)
        counts = self.solver.contact_counts.numpy()[: self.count]
        contacts = self.solver.contacts
        generated = int(contacts.rigid_contact_count.numpy()[0])
        global_overflow = generated > contacts.rigid_contact_shape0.shape[0]
        # Missing source contacts cannot be assigned safely to a specific lane.
        # A successful solve of a truncated contact buffer is still invalid.
        valid &= not global_overflow
        if np.any(active & ~valid & (counts >= self.config.physics.contact_capacity)):
            # The coupler clamps its public per-world counts. Recount buffered
            # dynamic contacts on failure to distinguish overflow from bad data.
            dynamic = self.solver._dynamic.numpy()
            worlds = self.solver._worlds.numpy()
            a = contacts.rigid_contact_shape0.numpy()[:generated]
            b = contacts.rigid_contact_shape1.numpy()[:generated]
            raw = np.zeros(self.count, dtype=int)
            for sa, sb in zip(a, b):
                if min(sa, sb) < 0:
                    continue
                ba, bb = self.shape_body[sa], self.shape_body[sb]
                wa = worlds[ba] if ba >= 0 and dynamic[ba] else -1
                wb = worlds[bb] if bb >= 0 and dynamic[bb] else -1
                if wa >= 0 and wb >= 0 and wa != wb:
                    continue
                world = max(wa, wb)
                if world >= 0:
                    raw[world] += 1
            counts = np.maximum(counts, raw)
        self.peak_contact_count[active] = np.maximum(
            self.peak_contact_count[active], counts[active]
        )
        for i in np.flatnonzero(active & ~valid):
            if global_overflow or counts[i] > self.config.physics.contact_capacity:
                reason = "contact_capacity_exceeded"
            elif not finite[i]:
                reason = "nonfinite_state"
            elif status[i] == 2:
                reason = "solver_nonconvergence"
            else:
                reason = "invalid_solver_input"
            self.failure_reason[i] = reason
        self.restore(before, ~active | ~valid)
        return powers, valid

    def contacts(self):
        table, robot = np.zeros(self.count, bool), np.zeros(self.count, bool)
        self.robot_contacts = np.zeros(self.count, bool)
        self.slip_speed = np.zeros(self.count)
        self.object_contact_forces = np.zeros((self.count, 3, 3))
        self.object_contact_loads = np.zeros((self.count, 3))
        result = self.solver.contact_results
        if result.batch is None:
            return table, robot, np.zeros(self.count)
        counts = result.row_count.numpy()[: self.count]
        a, b = result.batch.shape0.numpy()[: self.count], result.batch.shape1.numpy()[: self.count]
        valid = (np.arange(a.shape[1])[None, :] < counts[:, None]) & (a >= 0) & (b >= 0)
        ba, bb = self.shape_body[np.maximum(a, 0)], self.shape_body[np.maximum(b, 0)]
        objects = np.asarray(self.object_bodies)[:, None]
        lanes, rows = np.nonzero(valid & ((ba == objects) | (bb == objects)))
        object_is_b = bb[lanes, rows] == objects[lanes, 0]
        forces = result.row_force.numpy()[lanes, rows] * np.where(object_is_b, 1, -1)[:, None]
        magnitudes = np.linalg.norm(forces, axis=1)
        other = np.where(object_is_b, a[lanes, rows], b[lanes, rows])
        bodies = self.shape_body[other]
        on_table = other == np.asarray(self.table_shapes)[lanes]
        source = np.where(
            on_table,
            0,
            np.where(self.is_backbone[np.where(bodies >= 0, bodies, self.model.body_count)], 1, 2),
        )
        np.add.at(self.object_contact_forces, (lanes, source), forces)
        np.add.at(self.object_contact_loads, (lanes, source), magnitudes)
        loaded = magnitudes > 1e-6
        upward = forces[:, 2] > 1e-6
        np.logical_or.at(table, lanes, loaded & on_table & upward)
        loaded_robot = loaded & ~on_table & (bodies >= 0)
        np.logical_or.at(self.robot_contacts, lanes, loaded_robot)
        np.logical_or.at(robot, lanes, loaded_robot & upward)
        # Gather just the loaded robot/object rows; evaluate all endpoint velocities together.
        lanes, rows = lanes[loaded_robot], rows[loaded_robot]
        if len(lanes):
            shared = self.solver.sap.velocity.numpy()
            velocities = []
            for endpoint in (result.batch.endpoint0, result.batch.endpoint1):
                ids = endpoint.columns.numpy()[lanes, rows]
                velocity = shared[lanes[:, None], np.maximum(ids, 0)] * (ids >= 0)
                velocities.append(
                    np.einsum("nck,nk->nc", endpoint.jacobian.numpy()[lanes, rows], velocity)
                    + endpoint.bias.numpy()[lanes, rows]
                )
            relative = velocities[1] - velocities[0]
            normal = result.batch.normal.numpy()[lanes, rows]
            tangent = relative - normal * np.einsum("nc,nc->n", relative, normal)[:, None]
            np.maximum.at(self.slip_speed, lanes, np.linalg.norm(tangent, axis=1))
        return table, robot, self.object_contact_loads.sum(axis=1)

    def measurements(self):
        poses = self.state.body_q.numpy()[self.object_bodies].copy()
        poses[:, 1] -= self.offsets
        com = poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(
            self.model.body_com.numpy()[self.object_bodies]
        )
        velocities = self.state.body_qd.numpy()[self.object_bodies].copy()
        return poses, com, velocities

    def sensor_poses(self):
        self.sensors.evaluate_jvp(self.state.gvs.q, self.state.gvs.qd)
        result = []
        for i in range(self.count):
            transforms = self.sensors.world_view("poses", i).numpy()[0]
            positions = transforms[:, :3, 3].copy()
            positions[:, 1] -= self.offsets[i]
            result.append(np.c_[positions, Rotation.from_matrix(transforms[:, :3, :3]).as_quat()])
        return result

    def render_geometry(self):
        self.centerlines.evaluate_jvp(self.state.gvs.q, self.state.gvs.qd)
        return [
            self.centerlines.world_view("poses", i).numpy()[0, :, :3, 3] - [0, self.offsets[i], 0]
            for i in range(self.count)
        ]
