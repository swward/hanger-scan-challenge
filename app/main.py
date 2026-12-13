"""Web wrapper: upload an STL, pick a sensor, get a simulated point cloud + metrics.

Run from the repo root:
    uvicorn app.main:app --reload
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Body
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import trimesh
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import sensorsim as ss  # noqa: E402
from simulator import settings as cfgmod  # noqa: E402

CONFIG_DIR = ROOT / "configs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_FACES = 500_000
MAX_RAYS_TOTAL = 20_000_000        # rays per scan * number of poses
MAX_POSES_PER_RING = 36
MAX_DISPLAY_POINTS = 300_000

app = FastAPI(title="Sensor Simulation")


def _b64(arr: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


def _sensor_path(name: str) -> Path:
    # Only allow names that match an existing config file (no path traversal)
    for p in CONFIG_DIR.glob("*.yaml"):
        if p.stem == name:
            return p
    raise HTTPException(404, f"Unknown sensor '{name}'")


@app.get("/api/sensors")
def list_sensors():
    out = []
    for p in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = ss.SensorConfig.from_yaml(str(p))
        out.append({"id": p.stem, "name": cfg.name, "type": cfg.type,
                    "min_m": cfg.min_m, "max_m": cfg.max_m})
    return out


@app.post("/api/simulate")
def simulate(
    file: UploadFile = File(...),
    sensor: str = Form(...),
    units: str = Form("mm"),
    poses_per_ring: int = Form(8),
    radius_m: float | None = Form(None),
):
    if units not in ss.UNIT_TO_M:
        raise HTTPException(400, f"units must be one of {list(ss.UNIT_TO_M)}")
    if not (1 <= poses_per_ring <= MAX_POSES_PER_RING):
        raise HTTPException(400, f"poses_per_ring must be 1-{MAX_POSES_PER_RING}")
    if not (file.filename or "").lower().endswith(".stl"):
        raise HTTPException(400, "Please upload an .stl file")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_BYTES // 2**20} MB)")

    cfg = ss.SensorConfig.from_yaml(str(_sensor_path(sensor)))

    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        try:
            mesh = ss.load_mesh(tmp_path, units)
        except Exception as e:
            raise HTTPException(400, f"Could not read STL: {e}")
    finally:
        os.unlink(tmp_path)

    if len(mesh.faces) > MAX_FACES:
        raise HTTPException(413, f"Mesh has {len(mesh.faces)} faces (max {MAX_FACES})")

    n_rays = len(ss.generate_rays(cfg))
    poses = ss.orbit_poses(
        radius_m or 2.0 * float(np.linalg.norm(mesh.extents)) / 2, poses_per_ring)
    if n_rays * len(poses) > MAX_RAYS_TOTAL:
        raise HTTPException(
            400, f"Too many rays ({n_rays} x {len(poses)} poses). Reduce poses or sensor resolution.")

    pts = ss.simulate(mesh, cfg, poses)
    if len(pts) == 0:
        raise HTTPException(
            422, "Sensor returned no points. Check units and orbit radius vs. sensor range.")

    metrics = ss.basic_metrics(mesh, pts)
    metrics["n_poses"] = len(poses)
    metrics["rays_per_scan"] = n_rays
    metrics["object_extents_m"] = [round(float(x), 4) for x in mesh.extents]

    show = pts
    if len(pts) > MAX_DISPLAY_POINTS:
        idx = np.random.default_rng(0).choice(len(pts), MAX_DISPLAY_POINTS, replace=False)
        show = pts[idx]

    return {
        "sensor": cfg.name,
        "metrics": metrics,
        "mesh": {"vertices": _b64(mesh.vertices, np.float32),
                 "faces": _b64(mesh.faces, np.uint32)},
        "points": _b64(show, np.float32),
        "n_points_shown": int(len(show)),
        "poses": [T[:3, 3].round(4).tolist() for T in poses],
    }


# ======================================================================== #
# Autonomous mission jobs (hangar + uploaded object -> stitched point cloud)
# ======================================================================== #
JOBS_DIR = ROOT / "runs" / "jobs"
SYSTEM_YAML = os.environ.get("SYSTEM_YAML")      # optional hard override; normally the "system" setting decides
MISSION_MAX_VIEWS = int(os.environ["MISSION_MAX_VIEWS"]) if os.environ.get("MISSION_MAX_VIEWS") else None
MAX_MISSION_UPLOAD = 50 * 1024 * 1024
MAX_MISSION_FACES = 1_000_000
MAX_QUEUE = 5
KEEP_JOBS = 20
MAX_RESULT_POINTS = 300_000

_pool = ThreadPoolExecutor(max_workers=1)        # one mission at a time (CPU heavy)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _hangar_path() -> Path:
    env = os.environ.get("HANGAR_STL")
    for p in ([Path(env)] if env else []) + [ROOT / "assets" / "hangar.stl",
                                             ROOT / "assets" / "hangar_standin.stl"]:
        if p.exists():
            return p
    raise HTTPException(503, "No hangar STL found (put it at assets/hangar.stl)")


def _mesh_payload(mesh) -> dict:
    return {"vertices": _b64(mesh.vertices, np.float32), "faces": _b64(mesh.faces, np.uint32)}


def _run_job(job_id: str, upload: Path, units: str, settings: dict | None, fit_length_m: float | None = None):
    job = _jobs[job_id]
    out = JOBS_DIR / job_id

    def progress(d):
        job["progress"].update(d)

    try:
        job["status"] = "running"
        job["started"] = time.time()
        m = trimesh.load(str(upload), force="mesh")
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            raise ValueError("File did not contain a valid triangle mesh")
        if len(m.faces) > MAX_MISSION_FACES:
            raise ValueError(f"Mesh has {len(m.faces)} faces (max {MAX_MISSION_FACES})")
        from simulator.mission import run
        run(str(_hangar_path()), str(upload), SYSTEM_YAML, str(out), object_units=units,
            max_views=MISSION_MAX_VIEWS, verbose=False, progress=progress,
            settings=settings, compare_filters=settings is not None, fit_length_m=fit_length_m)
        job["status"] = "done"
    except Exception as e:                       # report any failure to the client
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        job["finished"] = time.time()
        upload.unlink(missing_ok=True)
        _prune_jobs()


def _prune_jobs():
    with _lock:
        done = sorted((j for j in _jobs.values() if j["status"] in ("done", "error")),
                      key=lambda j: j["created"])
        for j in done[:-KEEP_JOBS]:
            shutil.rmtree(JOBS_DIR / j["id"], ignore_errors=True)
            _jobs.pop(j["id"], None)


def _job_or_404(job_id: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or job_id not in _jobs:
        raise HTTPException(404, "Unknown job")
    return _jobs[job_id]


@app.get("/api/hangar")
def hangar_mesh():
    """The environment model shown in the viewer (the same STL the robots localize against)."""
    p = _hangar_path()
    if not hasattr(hangar_mesh, "_cache") or hangar_mesh._cache[0] != p:
        hangar_mesh._cache = (p, _mesh_payload(trimesh.load(str(p), force="mesh")))
    return hangar_mesh._cache[1]


@app.post("/api/missions")
def start_mission(file: UploadFile = File(...), units: str = Form("m"),
                  settings: str | None = Form(None), fit_length_m: float | None = Form(None)):
    overrides = None
    if fit_length_m is not None:                   # dev convenience only; the final run never rescales (rule 10)
        if not DEV_MODE:
            raise HTTPException(403, "Object rescaling is disabled; this page runs the final settings")
        if not (0.1 <= fit_length_m <= 100):
            raise HTTPException(400, "fit_length_m must be between 0.1 and 100")
    if settings:                                   # per-run overrides: development mode only
        if not DEV_MODE:
            raise HTTPException(403, "Custom settings are disabled; this page runs the final settings")
        try:
            overrides = cfgmod.validate(json.loads(settings))
        except (ValueError, json.JSONDecodeError) as e:
            raise HTTPException(400, f"Invalid settings: {e}")
    if units not in ss.UNIT_TO_M:
        raise HTTPException(400, f"units must be one of {list(ss.UNIT_TO_M)}")
    if not (file.filename or "").lower().endswith(".stl"):
        raise HTTPException(400, "Please upload an .stl file")
    data = file.file.read(MAX_MISSION_UPLOAD + 1)
    if len(data) > MAX_MISSION_UPLOAD:
        raise HTTPException(413, f"File too large (max {MAX_MISSION_UPLOAD // 2**20} MB)")
    _hangar_path()                                # fail early if the hangar is missing
    with _lock:
        waiting = sum(j["status"] in ("queued", "running") for j in _jobs.values())
        if waiting > MAX_QUEUE:
            raise HTTPException(429, "Server is busy; please try again in a few minutes")
        job_id = uuid.uuid4().hex
        _jobs[job_id] = dict(id=job_id, status="queued", created=time.time(), progress={},
                             filename=file.filename)
    (JOBS_DIR / job_id).mkdir(parents=True, exist_ok=True)
    upload = JOBS_DIR / job_id / "upload.stl"
    upload.write_bytes(data)
    _pool.submit(_run_job, job_id, upload, units, overrides, fit_length_m)
    return {"job_id": job_id}


@app.get("/api/missions/{job_id}")
def mission_status(job_id: str):
    j = _job_or_404(job_id)
    ahead = sum(1 for o in _jobs.values()
                if o["status"] == "queued" and o["created"] < j["created"])
    return {"status": j["status"], "progress": j["progress"], "error": j.get("error"),
            "queue_position": ahead if j["status"] == "queued" else 0,
            "elapsed_s": (j.get("finished") or time.time()) - j.get("started", time.time())}


@app.get("/api/missions/{job_id}/result")
def mission_result(job_id: str):
    j = _job_or_404(job_id)
    if j["status"] != "done":
        raise HTTPException(409, f"Job is {j['status']}")
    out = JOBS_DIR / job_id
    summary = json.loads((out / "summary.json").read_text())
    log = json.loads((out / "run_log.json").read_text())

    pcd = o3d.io.read_point_cloud(str(out / "pointcloud.ply"))
    pts = np.asarray(pcd.points)
    n_total = len(pts)
    if n_total > MAX_RESULT_POINTS:
        pts = pts[np.random.default_rng(0).choice(n_total, MAX_RESULT_POINTS, replace=False)]

    # platform paths from the executed moves (physical path, for display)
    paths: dict[str, list] = {}
    for ev in log["events"]:
        if ev["type"] == "move":
            lst = paths.setdefault(ev["platform"], [])
            if not lst:
                lst.append([round(v, 3) for v in ev["from_"][:3]])
            lst.append([round(v, 3) for v in ev["to"][:3]])
    obj = trimesh.load(str(out / "object_placed.stl"), force="mesh")
    replay = json.loads((out / "replay.json").read_text()) if (out / "replay.json").exists() else None
    rp = {}
    if (out / "replay_points.npz").exists():
        z = np.load(out / "replay_points.npz")
        rp = {"replay_points": _b64(z["points"], np.float32), "replay_point_times": _b64(z["times"], np.float32),
              "n_replay_points": int(len(z["points"]))}
    return {
        "replay": replay, **rp,
        "summary": summary,
        "n_points_total": n_total,
        "points": _b64(pts, np.float32),
        "n_points_shown": int(len(pts)),
        "paths": paths,
        "collisions": log["collisions"],
        "object_overlay": _mesh_payload(obj),
        "scans": {"total": len(log["scans"]),
                  "localized": sum(s["localized"] for s in log["scans"])},
    }


# ======================================================================== #
# Settings: final (locked) vs development (editable)
# ======================================================================== #
DEV_MODE = os.environ.get("DEV_MODE", "0") == "1"


def _require_dev():
    if not DEV_MODE:
        raise HTTPException(403, "Development mode is off (set DEV_MODE=1 to enable)")


@app.get("/api/config")
def app_config():
    return {"dev": DEV_MODE}


@app.get("/api/settings/active")
def settings_active():
    """Read-only: the settings the final page runs with."""
    return cfgmod.load_final()


@app.get("/api/settings/schema")
def settings_schema():
    _require_dev()
    return cfgmod.schema()


@app.get("/api/systems/{name}/check")
def system_check(name: str):
    """Validation report for one system file (dev page shows it under the selector)."""
    _require_dev()
    if name not in cfgmod.list_systems():
        raise HTTPException(404, "Unknown system")
    from simulator.validate import check_system
    rep, cfg = check_system(cfgmod.SYSTEMS_DIR / f"{name}.yaml")
    plats = []
    for p in (cfg or {}).get("platforms", []) if rep.ok else []:
        plats.append(dict(id=p["id"], kind=p["kind"], sensors=[s["sensor"] for s in p["sensors"]],
                          battery=bool(p.get("battery")), placeholder=bool(p.get("placeholder"))))
    return dict(ok=rep.ok, errors=rep.errors, warnings=rep.warnings, platforms=plats)


@app.get("/api/settings/final")
def settings_final():
    _require_dev()
    return cfgmod.load_final()


@app.put("/api/settings/final")
def settings_save_final(body: dict = Body(...)):
    """Save the given settings as the final settings (merged into the existing file)."""
    _require_dev()
    try:
        return cfgmod.save_final(body)
    except ValueError as e:
        raise HTTPException(400, f"Invalid settings: {e}")


@app.get("/dev.html")
def dev_page():
    _require_dev()
    return FileResponse(STATIC_DIR / "dev.html")


@app.get("/healthz")
def healthz():
    """For hosting platforms and for you: the server is up and a hangar file is present."""
    with _lock:
        waiting = sum(j["status"] in ("queued", "running") for j in _jobs.values())
    return {"ok": True, "hangar": _hangar_path().name, "dev_mode": DEV_MODE, "jobs_waiting": waiting}


MODELS_DIR = ROOT / "assets" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")   # viewer models (rule 16)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
