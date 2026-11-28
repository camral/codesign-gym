"""Franka Emika Robot (FER, formerly Panda) USD import and drive settings."""

import newton
import numpy as np
from pxr import Usd

from .assets import panda_asset

HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
EFFORT = np.array([87.0] * 4 + [12.0] * 3)
KP = np.array([400.0] * 4 + [150.0] * 3)
KD = np.array([40.0] * 4 + [15.0] * 3)
SHOULDER_COLLISION_EXCLUSIONS = (("panda_link1", "panda_link3"),)


def panda_builder(directory, home_joint_positions=None):

    path, manifest = panda_asset(directory)
    stage = Usd.Stage.Open(str(path))
    stage.SetEditTarget(stage.GetSessionLayer())
    root = stage.GetDefaultPrim()
    for key, value in manifest["variants"].items():
        root.GetVariantSets().GetVariantSet(key).SetVariantSelection(value)
    root.GetAttribute("newton:selfCollisionEnabled").Set(True)
    ignored = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "panda_hand"]
    b = newton.ModelBuilder()
    b.add_usd(
        stage,
        floating=False,
        collapse_fixed_joints=True,
        ignore_paths=ignored,
        enable_self_collisions=True,
        load_visual_shapes=True,
    )
    # The coarse shoulder housing overlaps across joint 2. This pair is also
    # excluded as "Never" in MoveIt's Panda SRDF; retain other nonadjacent pairs.
    # https://github.com/moveit/moveit_resources/blob/ros2/panda_moveit_config/config/panda.srdf
    body_names = [label.rsplit("/", 1)[-1] for label in b.body_label]
    for first, second in SHOULDER_COLLISION_EXCLUSIONS:
        first_body, second_body = body_names.index(first), body_names.index(second)
        for a, body_a in enumerate(b.shape_body):
            if body_a != first_body:
                continue
            for other, body_b in enumerate(b.shape_body):
                if body_b == second_body:
                    b.add_shape_collision_filter_pair(a, other)
    manifest = dict(manifest, collision_exclusions=SHOULDER_COLLISION_EXCLUSIONS)
    names = [label.rsplit("/", 1)[-1] for label in b.joint_label]
    if names != [f"panda_joint{i}" for i in range(1, 8)] or len(b.joint_q) != 7:
        raise ValueError(f"unexpected Panda joint topology: {names}")
    home = HOME if home_joint_positions is None else np.asarray(home_joint_positions, float)
    if (
        home.shape != (7,)
        or not np.isfinite(home).all()
        or np.any(home < b.joint_limit_lower)
        or np.any(home > b.joint_limit_upper)
    ):
        raise ValueError("Panda home joint positions must be finite and inside the USD limits")
    b.joint_q[:] = home.tolist()
    for j in range(7):
        b.joint_target_ke[j], b.joint_target_kd[j] = float(KP[j]), float(KD[j])
        b.joint_effort_limit[j] = float(EFFORT[j])
        b.joint_target_mode[j] = int(newton.JointTargetMode.POSITION)
    model = b.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    b.body_q[:] = state.body_q.numpy().tolist()
    tool = next(i for i, label in enumerate(b.body_label) if label.endswith("/panda_link7"))
    if np.any(model.body_mass.numpy() <= 0):
        raise ValueError("Panda dynamic links must have positive mass")
    return b, tool, manifest
