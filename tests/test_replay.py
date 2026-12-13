"""Rule 16 data: the run must export a replay timeline the viewer can animate."""
import json
from pathlib import Path

import numpy as np
import pytest

from simulator import mission

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("replay_run")
    mission.run(str(ROOT / "assets/hangar_standin.stl"), str(ROOT / "assets/aircraft_standin.stl"),
                None, str(out), max_views=3, verbose=False)
    return out


def test_replay_json_structure(run_dir):
    r = json.loads((run_dir / "replay.json").read_text())
    assert r["duration_s"] > 0 and r["platforms"]
    for pid, p in r["platforms"].items():
        assert p["kind"] in ("crane", "rover", "drone") and p["sensors"]
        for s in p["sensors"]:
            assert len(s["mount_R"]) == 9 and len(s["mount_xyz"]) == 3
            assert (s["scanning"] if s["type"] == "scanning" else s["depth_camera"])
        keys = r["timeline"][pid]
        t = [k[0] for k in keys]
        assert t == sorted(t) and all(len(k) == 6 for k in keys)
        assert t[0] == 0.0 and t[-1] <= r["duration_s"] + 1e-6


def test_replay_points_are_time_sorted_and_bounded(run_dir):
    z = np.load(run_dir / "replay_points.npz")
    assert z["points"].shape[1] == 3 and len(z["points"]) == len(z["times"]) > 0
    assert np.all(np.diff(z["times"]) >= 0) and z["times"].max() <= json.loads((run_dir / "replay.json").read_text())["duration_s"] + 1e-3
    assert len(z["points"]) <= 120_000


def test_api_result_carries_replay(run_dir, monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as m
    monkeypatch.setattr(m, "JOBS_DIR", run_dir.parent)
    jid = "ab" * 16
    import shutil
    shutil.copytree(run_dir, run_dir.parent / jid)      # a copy, not a symlink: Windows needs admin rights for those
    m._jobs[jid] = dict(status="done", created=0, progress={})
    c = TestClient(m.app)
    body = c.get(f"/api/missions/{jid}/result").json()
    assert body["replay"]["platforms"] and body["n_replay_points"] > 0
    assert len(body["replay_points"]) > 0 and len(body["replay_point_times"]) > 0
    assert c.get("/models/").status_code in (200, 404)         # mount exists


def test_object_size_guard():
    import trimesh
    from simulator.mission import ObjectError, check_object_size, place_object
    hangar = trimesh.load(str(ROOT / "assets/hangar_standin.stl"), force="mesh")
    train = trimesh.creation.box(extents=(37, 218, 29))            # a 218 mm model entered as metres
    with pytest.raises(ObjectError, match="mm"):
        check_object_size(train, place_object(train, "m"), hangar, "m")
    w = check_object_size(train, place_object(train, "mm"), hangar, "mm")
    assert w and "units mistake" in w[0]
    ok = trimesh.creation.box(extents=(20, 20, 5))
    assert check_object_size(ok, place_object(ok, "m"), hangar, "m") == []


def test_fit_length_rescales_longest_side():
    import trimesh
    from simulator.mission import place_object
    m = trimesh.creation.box(extents=(37, 218, 29))
    assert abs(max(place_object(m, "mm", fit_length_m=20).extents) - 20) < 1e-6
    assert abs(max(place_object(m, "m").extents) - 218) < 1e-6


def test_final_page_rejects_rescale(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as m
    monkeypatch.setattr(m, "DEV_MODE", False)
    r = TestClient(m.app).post("/api/missions", files={"file": ("a.stl", b"x")}, data={"fit_length_m": "20"})
    assert r.status_code == 403
