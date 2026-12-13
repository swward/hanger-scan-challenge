"""Guards for the architectural rules (rule 4, 7, 8, 12). Fast; no simulation run."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AUTONOMY = (ROOT / "simulator/autonomy.py").read_text()
MISSION = (ROOT / "simulator/mission.py").read_text()


def test_autonomy_never_touches_ground_truth():
    """Rules 7 & 8: the autonomy stack must not read object geometry or true poses."""
    forbidden = ["debug_true_state", "debug_object_mesh", "_object_mesh", "_object_scene",
                 "_both", "world._state", "obj_world", "object_mesh"]
    hits = [t for t in forbidden if t in AUTONOMY]
    assert not hits, f"autonomy.py references ground truth: {hits}"


def test_object_mesh_only_goes_to_world():
    """The object mesh may be passed to World (the physical sim) and evaluation, never to the planner."""
    call = re.search(r"AutonomousSystem\((.*?)\)", MISSION, re.S).group(1)
    assert "obj" not in call.replace("params", "")


def test_sensor_limit(tmp_path):
    """Rule 4: at most 20 mounted perception sensors."""
    import yaml
    from simulator.mission import load_system
    cfg = yaml.safe_load(open(ROOT / "systems/example_system.yaml"))
    cfg["platforms"][0]["sensors"] = cfg["platforms"][0]["sensors"] * 21
    p = tmp_path / "too_many.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="rule 4"):
        load_system(str(p))
