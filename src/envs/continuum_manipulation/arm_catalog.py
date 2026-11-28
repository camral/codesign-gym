"""The single supported USD arm: Franka Panda without its hand."""

import numpy as np

from .assets import panda_asset

HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
EFFORT = np.array([87.0] * 4 + [12.0] * 3)
KP = np.array([400.0] * 4 + [150.0] * 3)
KD = np.array([40.0] * 4 + [15.0] * 3)


def panda_builder(directory):
    import newton
    from pxr import Usd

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
    names = [label.rsplit("/", 1)[-1] for label in b.joint_label]
    if names != [f"panda_joint{i}" for i in range(1, 8)] or len(b.joint_q) != 7:
        raise ValueError(f"unexpected Panda joint topology: {names}")
    b.joint_q[:] = HOME.tolist()
    for j in range(7):
        b.joint_target_ke[j] = b.joint_target_kd[j] = 0.0
        b.joint_target_mode[j] = int(newton.JointTargetMode.EFFORT)
    model = b.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    b.body_q[:] = state.body_q.numpy().tolist()
    tool = next(i for i, label in enumerate(b.body_label) if label.endswith("/panda_link7"))
    if np.any(model.body_mass.numpy() <= 0):
        raise ValueError("Panda dynamic links must have positive mass")
    return b, tool, manifest
