"""A controller probe must not silently treat invalid starts as trials."""

from types import SimpleNamespace

import numpy as np
import pytest

from envs.continuum_manipulation.evaluation import evaluate


def test_probe_rejects_partial_initialization_failure_before_running_policy():
    env = SimpleNamespace(
        physics_steps=0,
        initialization_steps=0,
        reset=lambda **kwargs: (
            {},
            np.array([False, False]),
            {
                "initialization_failed": np.array([False, True]),
                "initialization_contact": np.array([False, True]),
                "numerical_error": np.array([False, False]),
            },
        ),
    )
    with pytest.raises(ValueError, match="probe initialization failed"):
        evaluate(env, object(), require_valid_initialization=True)
