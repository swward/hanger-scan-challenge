"""Run one fully autonomous mission: hangar STL + object STL -> stitched point cloud + run log.

    python -m simulator.mission --hangar assets/hangar_standin.stl \
        --object assets/aircraft_standin.stl --system systems/example_system.yaml --out runs/demo

The object STL is handed to the *world* (the physical simulation) only. The autonomy
stack receives sensor measurements; it never sees the object geometry.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
import yaml

import sensorsim as ss
from .autonomy import AutonomousSystem
from .platforms import PlatformModel
from .world import World

ROOT = Path(__file__).resolve().parent.parent
MAX_SENSORS = 20                                  # rule 4


def load_system(path, config_dir=ROOT / "configs"):
    cfg = yaml.safe_load(open(path))
    needed = {s["sensor"] for p in cfg["platforms"] for s in p["sensors"]}
    sensors = {n: ss.SensorConfig.from_yaml(str(Path(config_dir) / f"{n}.yaml")) for n in needed}
    n_mounted = sum(len(p["sensors"]) for p in cfg["platforms"])
    if n_mounted > MAX_SENSORS:
        raise ValueError(f"{n_mounted} perception sensors mounted; rule 4 allows {MAX_SENSORS}")
    models = {p["id"]: PlatformModel(p, sensors) for p in cfg["platforms"]}
    warnings = [f"{p['id']}: placeholder platform (not a real product)" for p in cfg["platforms"]
                if p.get("placeholder") or not p.get("datasheet")]
    warnings += [f"sensor {n}: no datasheet link" for n in needed
                 if not sensors[n].raw.get("datasheet")]
    return cfg, models, warnings


def place_object(mesh, units="m", xy=(0.0, 0.0), yaw_deg=0.0):
    """Test-harness placement of the object on the hangar floor."""
    m = mesh.copy()
    m.apply_scale(ss.UNIT_TO_M[units])
    m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw_deg), [0, 0, 1]))
    c = m.bounding_box.centroid
    m.apply_translation((xy[0] - c[0], xy[1] - c[1], -m.bounds[0][2]))
    return m


def _j(o):
    if isinstance(o, dict):
        return {k: _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, np.ndarray):
        return _j(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def run(hangar_path, object_path, system_path, out_dir, object_units="m",
        object_xy=(0.0, 0.0), object_yaw_deg=0.0, seed=0, max_views=None, verbose=True,
        progress=None):
    """progress: optional callback receiving small status dicts (used by the web app)."""
    t0 = time.time()
    progress = progress or (lambda d: None)
    progress(dict(stage="loading meshes"))
    cfg, models, warnings = load_system(system_path)
    params = dict(cfg["autonomy"])
    if max_views:
        params["max_views"] = max_views
    hangar = trimesh.load(hangar_path, force="mesh")
    obj_world = place_object(trimesh.load(object_path, force="mesh"), object_units,
                             object_xy, object_yaw_deg)

    world = World(hangar, obj_world, models, seed=seed)
    progress(dict(stage="building hangar map"))
    sysm = AutonomousSystem(hangar, models, params, seed=seed)
    progress(dict(stage="scanning", views=0, max_views=params["max_views"]))
    log = lambda *a: print(*a, flush=True) if verbose else None

    for pid in models:                                # bootstrap scan at each home pose
        sysm.scan_here(world, pid)

    views = 0
    pose_err = []
    while views < params["max_views"]:
        if world.time > params["time_limit_s"]:
            sysm.stop_reason = "time limit"
            break
        if sysm.converged():
            sysm.stop_reason = "coverage converged"
            break
        choice = sysm.select_view()
        if choice is None:
            break
        sysm.step(world, choice)
        views += 1
        pid = choice["pid"]                           # evaluation only: pose-estimate error
        pose_err.append(float(np.linalg.norm(sysm.est[pid][:3] - world.debug_true_state(pid)[:3])))
        progress(dict(stage="scanning", views=views, max_views=params["max_views"],
                      phase=choice["phase"], object_points=int(len(sysm.obj.points())),
                      collisions=len(world.collisions), mission_time_s=world.time))
        log(f"view {views:3d} {pid:9s} phase={choice['phase']:7s} frontier={choice['frontier']:6d} "
            f"obj_pts={len(sysm.obj.points()):7d} t={world.time/60:6.1f}min "
            f"collisions={len(world.collisions)} pose_err={pose_err[-1]:.2f}m")
    else:
        sysm.stop_reason = "max views"

    # ---------------------------------------------------------- outputs
    progress(dict(stage="evaluating"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pts = sysm.obj.points()
    o3d.io.write_point_cloud(str(out / "pointcloud.ply"), sysm.obj.pcd)
    obj_world.export(out / "object_placed.stl")       # for the viewer's ground-truth overlay

    # evaluation against ground truth (NOT used by the system)
    metrics = ss.basic_metrics(obj_world, pts, coverage_tol_m=0.2) if len(pts) else {}
    if len(pts):
        from .geom import distance, make_scene
        dd = distance(make_scene(obj_world), pts)
        metrics["clutter_fraction_gt_0.3m"] = float((dd > 0.3).mean())

    summary = dict(
        system=cfg["name"], stop_reason=sysm.stop_reason, views=views,
        mission_time_s=world.time, wall_clock_s=time.time() - t0,
        n_collisions=len(world.collisions),
        collisions_with_object=sum(c["with_"] == "object" for c in world.collisions),
        energy_wh=world.energy_wh, charge_events=world.charge_events,
        pose_error_m=dict(mean=float(np.mean(pose_err)) if pose_err else None,
                          max=float(np.max(pose_err)) if pose_err else None),
        metrics=metrics, warnings=warnings)
    (out / "summary.json").write_text(json.dumps(_j(summary), indent=2))
    (out / "run_log.json").write_text(json.dumps(_j(dict(
        collisions=world.collisions, events=world.events, scans=sysm.scan_log,
        decisions=sysm.decisions, stitching=sysm.obj.stitch_log,
        trails={k: [s.tolist() for s in v] for k, v in sysm.trail.items()})), indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hangar", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--system", default=str(ROOT / "systems/example_system.yaml"))
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--object-units", default="m", choices=list(ss.UNIT_TO_M))
    ap.add_argument("--object-xy", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--object-yaw", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-views", type=int, default=None)
    a = ap.parse_args()
    s = run(a.hangar, a.object, a.system, a.out, a.object_units, tuple(a.object_xy),
            a.object_yaw, a.seed, a.max_views)
    print(json.dumps(_j(s), indent=2))


if __name__ == "__main__":
    main()
