"""Density-aware planner pieces: resolution maths, config keys, and both planner modes run."""
import json
from pathlib import Path

import numpy as np
import pytest

import sensorsim as ss
from simulator import mission
from simulator.autonomy import AutonomousSystem
from simulator.validate import AUTONOMY_DEFAULTS

ROOT = Path(__file__).resolve().parent.parent


def test_angular_resolution_from_sensor_config():
    lidar = ss.SensorConfig.from_yaml(str(ROOT / "configs/example_lidar.yaml"))
    cam = ss.SensorConfig.from_yaml(str(ROOT / "configs/example_depth_camera.yaml"))
    assert AutonomousSystem._ang_res(lidar) == pytest.approx(np.deg2rad(1.0))     # coarser of 0.5 az / 1.0 el
    assert AutonomousSystem._ang_res(cam) == pytest.approx(np.deg2rad(87.0) / 640)      # coarser of h and v


def test_planner_defaults_present():
    for k in ("density_planner", "target_spacing_m", "densify_weight", "near_sample_frac"):
        assert k in AUTONOMY_DEFAULTS
    assert AUTONOMY_DEFAULTS["density_planner"] is True


@pytest.mark.parametrize("dens", [True, False])
def test_both_planner_modes_run(tmp_path, dens):
    s = mission.run(str(ROOT / "assets/hangar_standin.stl"), str(ROOT / "assets/aircraft_standin.stl"), None,
                    str(tmp_path), max_views=3, verbose=False, overrides={"density_planner": dens})
    assert s["views"] <= 3 and s["metrics"]["n_points"] >= 0
    assert json.loads((tmp_path / "run_log.json").read_text())["decisions"] is not None
