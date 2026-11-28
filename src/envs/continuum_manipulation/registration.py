"""Lazy construction of composable continuum task and information presets."""

from dataclasses import replace

from .config import Config


def build_vec(
    num_envs=1,
    *,
    preset="LiftFixedState",
    config=None,
    device="cpu",
    arm_enabled=None,
    asset_directory=None,
    is_eval_env=False,
    render_mode=None,
):
    from .vector_env import ContinuumManipulationVectorEnv

    presets = {
        task + observation
        for task in ("LiftFixed", "LiftVaried", "PickPlace")
        for observation in ("State", "Sensors")
    }
    if preset not in presets:
        raise ValueError(f"unknown continuum preset: {preset}")
    c = config or Config()
    # Explicit Config is authoritative, so custom combinations need no additional IDs.
    if config is None:
        c = replace(
            c,
            task=replace(
                c.task,
                kind="pick_place" if preset.startswith("PickPlace") else "lift",
                varied_start=not preset.startswith("LiftFixed"),
            ),
            observation=replace(
                c.observation,
                mode="pose_sensors" if preset.endswith("Sensors") else "configuration",
            ),
        )
    if arm_enabled is not None or asset_directory is not None:
        c = replace(
            c,
            robot=replace(
                c.robot,
                arm_enabled=c.robot.arm_enabled if arm_enabled is None else arm_enabled,
                asset_directory=asset_directory or c.robot.asset_directory,
            ),
        )
    return ContinuumManipulationVectorEnv(
        c,
        num_envs=num_envs,
        device=device,
        is_eval_env=is_eval_env,
        render_mode=render_mode,
    )
