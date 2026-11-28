"""Native heterogeneous GVS/contact simulation, shared by all Gym lanes."""

import numpy as np
from scipy.spatial.transform import Rotation

from .compiler import compile_robot
from .scene import add_scene


class ManipulationBatch:
    def __init__(self, decoded, config, device="cpu"):
        import jax
        import newton
        import warp as wp
        from newton.solvers import SolverMuJoCo, SolverSemiImplicit
        from newton.solvers.experimental.coupled import SolverCoupled
        from newton_cosserat.contacts import PointContactParameters
        from newton_cosserat.gvs import add_gvs
        from newton_cosserat.gvs.kinematics import GVSKinematics
        from newton_cosserat.solvers import SolverCoupledSAP, SolverGVS

        self.decoded, self.config, self.device = tuple(decoded), config, device
        self.count = len(decoded)
        self.offsets = np.zeros(
            self.count
        )  # World IDs isolate collisions without float32 translation error.
        self.object_bodies, self.table_shapes, self.mappings = [], [], []
        self.arm_q, self.arm_v, arm_bodies, arm_joints = [], [], [], []
        self.robots, self.asset_manifest = [], {}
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
                from .arm_catalog import panda_builder

                arm, tool, self.asset_manifest["arm"] = panda_builder(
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
                    builder.add_builder(arm, xform=placement)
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
                        + 2 * max(max(s.radius_start, s.radius_end) for s in design.design.segments)
                    ),
                    coupling_abscissae=[
                        0.0,
                        float(np.sum(np.asarray(robot.segment_lengths, dtype=np.float64))),
                    ],
                    cfg=builder.ShapeConfig(mu=config.scene.friction),
                    has_shape_collision=True,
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
                            if start < overlap + max(segment.radius_start, segment.radius_end):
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
                # The first rod proxy is part of the bolted mount in a standalone scene.
                if arm is None:
                    builder.add_shape_collision_filter_pair(
                        table, int(mapping.collision_shape_indices.flat[0])
                    )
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
                    raise ValueError("Panda requires one implicit position drive per joint")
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
        source = self if source is None else source
        current = self.capture()
        for i in np.flatnonzero(mask):
            for key in ("body_q", "body_qd"):
                current[key][self.body_world == i] = saved[key][source.body_world == i]
            if self.config.robot.arm_enabled:
                current["joint_q"][self.arm_q[i]] = saved["joint_q"][source.arm_q[i]]
                current["joint_qd"][self.arm_v[i]] = saved["joint_qd"][source.arm_v[i]]
            for key, a, b in (
                ("q", self.q_offsets, source.q_offsets),
                ("v", self.v_offsets, source.v_offsets),
            ):
                current[key][a[i] : a[i + 1]] = saved[key][b[i] : b[i + 1]]
        for key in ("body_q", "body_qd", "joint_q", "joint_qd"):
            if getattr(self.state, key) is not None:
                getattr(self.state, key).assign(current[key])
        self.state.gvs.q.assign(current["q"])
        self.state.gvs.qd.assign(current["v"])
        if source is not self:
            for name in ("last_status", "peak_contact_count", "failure_reason"):
                getattr(self, name)[mask] = getattr(source, name)[mask]

    def reset(self, mask, starts):
        import warp as wp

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
        rows = []
        for i, d in enumerate(self.decoded):
            rows.append(actions[i, list(d.tendon_slots)])
        self.control.gvs.u.assign(np.concatenate(rows))
        self.commands[:] = actions

    def step(self, active):
        import warp as wp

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
            for i, vi in enumerate(self.arm_v):
                targets[self.arm_targets[i]] = lo[vi] + (self.commands[i, -7:] + 1) * 0.5 * (
                    hi[vi] - lo[vi]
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
            from .arm_catalog import EFFORT

            # Read the actual bounded drive impulses from the shared solve.
            # Re-evaluating an explicit PD law would report a different effort.
            impulses = self.solver.sap.impulses.numpy()[: self.count, self.arm_drive_rows, 2]
            self.last_arm_torques[:, self.arm_drive_dofs] = (
                impulses * self.arm_drive_gears / self.config.physics.dt
            )
            self.arm_saturation[:] = np.abs(self.last_arm_torques) >= EFFORT - 1e-6
            for i, vi in enumerate(self.arm_v):
                powers[i] = np.r_[powers[i], self.last_arm_torques[i] * current["joint_qd"][vi]]
        finite = np.array(
            [
                all(
                    np.isfinite(current[k][self.body_world == i]).all()
                    for k in ("body_q", "body_qd")
                )
                and np.isfinite(current["q"][self.q_offsets[i] : self.q_offsets[i + 1]]).all()
                and np.isfinite(current["v"][self.v_offsets[i] : self.v_offsets[i + 1]]).all()
                for i in range(self.count)
            ]
        )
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
        table, robot, load = (
            np.zeros(self.count, bool),
            np.zeros(self.count, bool),
            np.zeros(self.count),
        )
        self.robot_contacts = np.zeros(self.count, bool)
        self.slip_speed = np.zeros(self.count)
        # Diagnostic force on the object, grouped as table, backbone, and arm.
        self.object_contact_forces = np.zeros((self.count, 3, 3))
        self.object_contact_loads = np.zeros((self.count, 3))
        endpoint_cache = None
        result = self.solver.contact_results
        if result.batch is None:
            return table, robot, load
        forces = result.row_force.numpy()
        counts = result.row_count.numpy()
        a, b = result.batch.shape0.numpy(), result.batch.shape1.numpy()
        for i, obj in enumerate(self.object_bodies):
            for row in range(int(counts[i])):
                sa, sb = int(a[i, row]), int(b[i, row])
                if min(sa, sb) < 0:
                    continue
                ba, bb = self.shape_body[sa], self.shape_body[sb]
                if ba != obj and bb != obj:
                    continue
                force = forces[i, row] if bb == obj else -forces[i, row]
                load[i] += np.linalg.norm(force)
                other = sa if bb == obj else sb
                source = (
                    0
                    if other == self.table_shapes[i]
                    else 1
                    if self.shape_body[other] in self.backbone_bodies
                    else 2
                )
                self.object_contact_forces[i, source] += force
                self.object_contact_loads[i, source] += np.linalg.norm(force)
                if np.linalg.norm(force) > 1e-6:
                    if other == self.table_shapes[i]:
                        table[i] |= force[2] > 1e-6
                    elif self.shape_body[other] >= 0:
                        self.robot_contacts[i] = True
                        robot[i] |= force[2] > 1e-6
                        if endpoint_cache is None:
                            endpoint_cache = [
                                (
                                    ep.columns.numpy(),
                                    ep.jacobian.numpy(),
                                    ep.bias.numpy(),
                                )
                                for ep in (
                                    result.batch.endpoint0,
                                    result.batch.endpoint1,
                                )
                            ]
                            shared_velocity = self.solver.sap.velocity.numpy()
                            normals = result.batch.normal.numpy()
                        velocities = []
                        for columns, jacobian, bias in endpoint_cache:
                            ids = columns[i, row]
                            used = ids >= 0
                            velocities.append(
                                jacobian[i, row][:, used] @ shared_velocity[i, ids[used]]
                                + bias[i, row]
                            )
                        relative = velocities[1] - velocities[0]
                        tangent = relative - normals[i, row] * np.dot(relative, normals[i, row])
                        self.slip_speed[i] = max(self.slip_speed[i], np.linalg.norm(tangent))
        return table, robot, load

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
