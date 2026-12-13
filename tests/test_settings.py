"""Settings schema, final-vs-dev gating. Fast; no mission is run."""
import pytest
import yaml
from fastapi.testclient import TestClient

from simulator import settings as S


def test_defaults_are_valid():
    assert S.validate(S.defaults()) == S.defaults()


@pytest.mark.parametrize("bad", [
    {"nope": 1}, {"final_filter": "magic"}, {"cluster_eps_m": 99.0}, {"persist_min_scans": 2.5},
    {"stitch_refine": "yes"}, {"cluster_min_points": True}, {"tau_object_m": "0.5"},
])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        S.validate(bad)


def test_saved_final_file_is_valid():
    assert set(S.load_final()) == set(S.defaults())


def test_save_roundtrip(tmp_path):
    p = tmp_path / "final.yaml"
    out = S.save_final({"final_filter": "persist+cluster", "cluster_eps_m": 0.8}, p)
    assert out["final_filter"] == "persist+cluster" and out["persist_min_scans"] == 2
    assert S.load_final(p)["cluster_eps_m"] == 0.8
    assert yaml.safe_load(p.read_text())["final_filter"] == "persist+cluster"


def test_dev_endpoints_locked_unless_dev_mode(monkeypatch, tmp_path):
    import app.main as m
    monkeypatch.setattr(S, "FINAL_PATH", tmp_path / "final.yaml")
    c = TestClient(m.app)

    monkeypatch.setattr(m, "DEV_MODE", False)
    assert c.get("/api/config").json() == {"dev": False}
    assert c.get("/api/settings/active").status_code == 200          # read-only, public
    assert c.get("/api/settings/schema").status_code == 403
    assert c.put("/api/settings/final", json={"final_filter": "raw"}).status_code == 403
    assert c.get("/dev.html").status_code == 403
    with open(m.ROOT / "assets/aircraft_standin.stl", "rb") as f:     # overrides refused on final page
        r = c.post("/api/missions", files={"file": ("a.stl", f)},
                   data={"settings": '{"final_filter": "raw"}'})
    assert r.status_code == 403

    monkeypatch.setattr(m, "DEV_MODE", True)
    assert len(c.get("/api/settings/schema").json()) == len(S.SCHEMA)
    assert c.put("/api/settings/final", json={"final_filter": "bogus"}).status_code == 400
    r = c.put("/api/settings/final", json={"final_filter": "persist"})
    assert r.status_code == 200 and r.json()["final_filter"] == "persist"
    assert c.get("/api/settings/final").json()["final_filter"] == "persist"
    assert c.get("/dev.html").status_code == 200


def test_healthz_and_dev_page_locked_when_not_dev(monkeypatch):
    import app.main as m
    monkeypatch.setattr(m, "DEV_MODE", False)
    c = TestClient(m.app)
    r = c.get("/healthz")
    assert r.status_code == 200 and r.json()["ok"] and r.json()["dev_mode"] is False
    assert c.get("/dev.html").status_code == 403
    assert c.put("/api/settings/final", json={"final_filter": "raw"}).status_code == 403   # cannot change settings
