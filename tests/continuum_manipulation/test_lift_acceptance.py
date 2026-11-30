"""Opt-in physical lift acceptance; runs the regression fixture in a fresh process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(
    os.environ.get("CONTINUUM_LIFT_ACCEPTANCE") != "1",
    reason="set CONTINUUM_LIFT_ACCEPTANCE=1 for the full physical grasp rollout",
)
def test_heterogeneous_franka_lift_and_continuous_hold(tmp_path):
    assets = os.environ.get("CONTINUUM_FRANKA_ASSETS")
    if not assets:
        pytest.skip("set CONTINUUM_FRANKA_ASSETS to a prepared USD cache")
    report_path = tmp_path / "franka-lift.json"
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parent / "fixtures/franka_lift.py"),
            "--franka-assets",
            assets,
            "--device",
            os.environ.get("CONTINUUM_TEST_DEVICE", "cpu"),
            "--spacing",
            "0.015",  # Resolution of the recorded grasp regression fixture.
            "--contact-capacity",
            "2048",
            "--output",
            str(report_path),
        ],
        check=True,
        cwd=root,
        timeout=1800,
    )
    report = json.loads(report_path.read_text())
    assert report["success_rate"] == 1
    assert report["manifest"]["physics"]["gauss_points"] == 17
    assert report["manifest"]["physics"]["collision_spacing"] == 0.015
    assert report["manifest"]["physics"]["deterministic_contacts"]
    assert report["manifest"]["scene"]["object_height"] == 0.19
    assert report["manifest"]["scene"]["object_shell_thickness"] == 0.002
    np.testing.assert_allclose(report["object_dynamics"]["mass_kg"], 0.20513265, atol=1e-6)
    assert len({d["segment_radius_start"][2] for d in report["designs"]}) == 3
    assert report["manifest"]["task"]["hold_duration"] == 2.5
    assert report["manifest"]["task"]["lift_height"] == 0.10
    assert report["manifest"]["task"]["horizon"] == 15
    assert report["manifest"]["physics"]["dt"] == 0.001
    for result in report["episodes"]:
        assert result["success"] and not result["numerical_error"]
        assert result["maximum_hold"] >= 2.5 - 1e-10
        assert result["maximum_lift"] >= 0.10
    with np.load(report_path.with_suffix(".npz")) as replay:
        holding = (replay["hold"] > 0) & replay["first_episode"]
        assert holding.sum(axis=0).min() >= 100
        # Aggregate magnitudes cannot hide opposing arm/table forces by cancellation.
        loads = replay["object_contact_loads"][holding]
        assert np.max(loads[:, [0, 2]]) < 1e-6
        assert np.min(loads[:, 1]) > 0
