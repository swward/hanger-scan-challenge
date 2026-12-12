"""Web wrapper: upload an STL, pick a sensor, get a simulated point cloud + metrics.

Run from the repo root:
    uvicorn app.main:app --reload
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import sensorsim as ss  # noqa: E402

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


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
