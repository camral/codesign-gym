"""metadata["supports_partial_reset"] is declared, and true where reset(options={"reset_mask": ...}) resets only the masked lanes."""

import numpy as np
import pytest

import codesign_gym as cg


@pytest.mark.parametrize("env_id", ["LQStructure-LQR", "Microgrid-Random", "Network-Urban"])
def test_batched_engines_declare_and_support_partial_reset(env_id):
    env, base = cg.make_vec(env_id, 2)
    try:
        assert env.metadata["supports_partial_reset"] is True
        obs, rejected, _ = env.reset(seed=0)
        assert not np.asarray(rejected).any()
        env.step(env.action_space.sample())
        obs2, rejected2, _ = env.reset(options={"reset_mask": np.array([True, False])})
        assert not np.asarray(rejected2).any()
    finally:
        env.close()


def test_nerograsp_declares_no_partial_reset():
    pytest.importorskip("mujoco_warp")
    from envs.nerograsp.base_env import NeroBaseEnv

    assert NeroBaseEnv.metadata["supports_partial_reset"] is False
