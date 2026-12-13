"""The config validator must accept the shipped examples and give clear errors for bad files."""
import copy
import shutil
from pathlib import Path

import pytest
import yaml

from simulator import validate as V
from simulator.mission import load_system

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfgs(tmp_path):
    """A scratch copy of configs/ and the example system so tests can break them freely."""
    cdir = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", cdir)
    system = yaml.safe_load((ROOT / "systems/example_system.yaml").read_text())
    return cdir, system, tmp_path


def _check_system(cdir, system, tmp_path):
    f = tmp_path / "sys.yaml"
    f.write_text(yaml.safe_dump(system))
    return V.check_system(f, cdir)[0]


def _check_sensor(tmp_path, mutate):
    d = yaml.safe_load((ROOT / "configs/example_lidar.yaml").read_text())
    mutate(d)
    f = tmp_path / "example_lidar.yaml"
    f.write_text(yaml.safe_dump(d))
    return V.check_sensor(f)


def test_shipped_examples_are_valid():
    for f in (ROOT / "configs").glob("*.yaml"):
        assert V.check_sensor(f).ok, f
    assert V.check_system(ROOT / "systems/example_system.yaml")[0].ok


def test_loader_uses_validator_and_returns_warnings():
    cfg, models, warnings = load_system("example_system")       # bare name resolves to systems/
    assert set(models) == {"crane_pod", "rover"}
    assert any("placeholder" in w for w in warnings)


def test_all_problems_reported_together(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["kind"] = "arm"
    system["platforms"][1]["workspace"]["x"] = [10, -10]
    system["platforms"][1]["sensors"][0]["sensor"] = "example_lidr"
    rep = _check_system(cdir, system, tmp)
    text = rep.message()
    assert len(rep.errors) >= 3
    assert "kind" in text and "workspace.x" in text and "did you mean 'example_lidar'" in text


@pytest.mark.parametrize("edit, expect", [
    (lambda s: s["platforms"][0]["home"].update(x=999), "outside workspace"),
    (lambda s: s["platforms"][0].pop("cable"), "cable"),
    (lambda s: s["platforms"][0]["cable"].update(anchor_z=3.0), "above the top"),
    (lambda s: s["platforms"][1]["workspace"].update(z=[0.0, 2.0]), "locked to one height"),
    (lambda s: s["platforms"][1].update(id="crane_pod"), "used twice"),
    (lambda s: s["platforms"][0]["limits"].update(v_xy=-1), "v_xy"),
    (lambda s: s["platforms"][1]["battery"].update(capacity_wh=0), "capacity_wh"),
    (lambda s: s["platforms"][0].update(sensors=[]), "at least one"),
    (lambda s: s["autonomy"].update(voxel_m=50), "voxel_m"),
])
def test_system_errors(cfgs, edit, expect):
    cdir, system, tmp = cfgs
    edit(system)
    rep = _check_system(cdir, system, tmp)
    assert not rep.ok and expect in rep.message()


def test_sensor_limit_rule_4(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["sensors"] = system["platforms"][0]["sensors"] * 21
    assert "rule 4" in _check_system(cdir, system, tmp).message()


@pytest.mark.parametrize("mutate, expect", [
    (lambda d: d.update(type="radar"), "type"),
    (lambda d: d["range"].update(min_m=20), "min_m"),
    (lambda d: d["scanning"].update(azimuth_res_deg=0), "azimuth_res_deg"),
    (lambda d: d["scanning"].update(elevation_min_deg=40), "elevation_min_deg"),
    (lambda d: d["noise"].update(dropout_prob=2), "dropout_prob"),
    (lambda d: d["scanning"].update(azimuth_res_deg=0.001), "too many"),
    (lambda d: d.pop("range"), "range"),
])
def test_sensor_errors(tmp_path, mutate, expect):
    rep = _check_sensor(tmp_path, mutate)
    assert not rep.ok and expect in rep.message()


def test_typo_keys_warn_not_fail(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["limts"] = {}
    rep = _check_system(cdir, system, tmp)
    assert rep.ok and any("did you mean 'limits'" in w for w in rep.warnings)


def test_bad_file_does_not_crash(tmp_path):
    f = tmp_path / "x.yaml"
    f.write_text("just: [unclosed")
    assert not V.check_sensor(f).ok
    f.write_text("- a\n- b\n")
    assert not V.check_sensor(f).ok


def test_system_endpoints(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.main as m
    c = TestClient(m.app)
    monkeypatch.setattr(m, "DEV_MODE", False)
    assert c.get("/api/systems/example_system/check").status_code == 403
    monkeypatch.setattr(m, "DEV_MODE", True)
    r = c.get("/api/systems/example_system/check").json()
    assert r["ok"] and {p["id"] for p in r["platforms"]} == {"crane_pod", "rover"}
    assert c.get("/api/systems/nope/check").status_code == 404
    schema = {s["key"]: s for s in c.get("/api/settings/schema").json()}
    assert "example_system" in schema["system"]["options"]


# ---- viewer_model (rule 16) ----
def test_viewer_model_accepts_valid_and_warns_when_file_missing(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["viewer_model"] = {"file": "nope/robot.urdf", "scale": 2.0, "xyz": [0, 0, 1]}
    rep = _check_system(cdir, system, tmp)
    assert rep.ok
    assert any("not found in assets/models" in w for w in rep.warnings)


@pytest.mark.parametrize("bad", [
    {"file": "../secrets.urdf"}, {"file": "/etc/x.urdf"}, {"file": "C:/x.urdf"},
    {"file": "robot.exe"}, {"scale": 1.0}, {"file": "a.glb", "scale": -1},
    "robot.urdf",
])
def test_viewer_model_rejects_bad_entries(cfgs, bad):
    cdir, system, tmp = cfgs
    system["platforms"][0]["viewer_model"] = bad
    assert not _check_system(cdir, system, tmp).ok


def test_viewer_model_on_sensor_mount(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["sensors"][0]["viewer_model"] = {"file": "s/lidar.glb"}
    assert _check_system(cdir, system, tmp).ok


def test_viewer_model_unknown_key_is_flagged(cfgs):
    cdir, system, tmp = cfgs
    system["platforms"][0]["viewer_model"] = {"file": "a.glb", "scael": 1}
    rep = _check_system(cdir, system, tmp)
    assert any("scael" in m for m in rep.warnings + getattr(rep, "errors", []))
