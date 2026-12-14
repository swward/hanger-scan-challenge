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
from . import settings as cfgmod
from .validate import AUTONOMY_DEFAULTS, ConfigError, check_system, normalize_model
from .platforms import PlatformModel
from .world import World

ROOT = Path(__file__).resolve().parent.parent


def resolve_system(arg) -> Path:
    """Accepts a file path or a bare system name ('my_robot' -> systems/my_robot.yaml)."""
    p = Path(str(arg))
    if p.suffix == ".yaml" or p.parent != Path("."):
        return p
    return ROOT / "systems" / f"{p.name}.yaml"


def load_system(path, config_dir=ROOT / "configs"):
    """Validate and load a system file. Raises ConfigError listing every problem found."""
    rep, cfg = check_system(resolve_system(path), config_dir)
    rep.raise_if_errors()
    needed = {s["sensor"] for p in cfg["platforms"] for s in p["sensors"]}
    sensors = {n: ss.SensorConfig.from_yaml(str(Path(config_dir) / f"{n}.yaml")) for n in needed}
    models = {p["id"]: PlatformModel(p, sensors) for p in cfg["platforms"]}
    return cfg, models, rep.warnings


def build_replay(models, world) -> dict:
    """Everything the viewer needs to animate the mission: what the hardware is (for field-of-view
    and model display) and where every platform was over time. Uses the simulator's true state,
    because it shows the physical world, not what the autonomy stack believed."""
    plats = {}
    for pid, m in models.items():
        c = m.cfg
        sens = []
        for sn in m.sensors:
            sc = sn["cfg"]
            sens.append(dict(
                name=sn["name"], type=sc.type, range=[sc.min_m, sc.max_m],
                scanning=sc.raw.get("scanning") if sc.type == "scanning" else None,
                depth_camera=sc.raw.get("depth_camera") if sc.type == "depth_camera" else None,
                mount_xyz=[float(v) for v in sn["xyz"]], mount_R=[float(v) for v in sn["R"].flatten()],
                model=normalize_model(sn.get("viewer_model"))))
        plats[pid] = dict(
            kind=m.kind, body_radius=float(m.body["radius_m"]), model=normalize_model(c.get("viewer_model")), placeholder=not (normalize_model(c.get("viewer_model")) or {}).get("exists"),
            cable_anchor_z=(c.get("cable") or {}).get("anchor_z"), sensors=sens)
    return dict(duration_s=float(world.time), platforms=plats, timeline=world.export_track(),
                collisions=[dict(t=k["t"], platform=k["platform"], with_=k["with_"], point=k["point"])
                            for k in world.collisions],
                charges=[dict(t=c["t"], platform=c["platform"], charge_time_s=c["charge_time_s"])
                         for c in world.charge_events])


def place_object(mesh, units="m", xy=(0.0, 0.0), yaw_deg=0.0, fit_length_m=None):
    """Test-harness placement of the object on the hangar floor."""
    m = mesh.copy()
    m.apply_scale(ss.UNIT_TO_M[units])
    if fit_length_m:                                   # dev convenience: rescale so the longest side is this long
        m.apply_scale(float(fit_length_m) / float(max(m.extents)))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw_deg), [0, 0, 1]))
    c = m.bounding_box.centroid
    m.apply_translation((xy[0] - c[0], xy[1] - c[1], -m.bounds[0][2]))
    return m


class ObjectError(ValueError):
    """The uploaded object cannot be used as given (usually a units mix-up)."""


def check_object_size(raw_mesh, placed, hangar, units):
    """Reject objects that cannot fit in the hangar and warn about implausibly small ones.
    Both are almost always a units mistake, so say which unit would make it fit."""
    raw = float(max(raw_mesh.extents))
    clear = hangar.extents - 2.0                              # allow for wall thickness
    ext = placed.extents
    warn = []
    fits = lambda u: 0.1 <= raw * ss.UNIT_TO_M[u] <= 0.95 * float(min(clear[0], clear[1]))
    hint = [u for u in ss.UNIT_TO_M if fits(u)]
    joined = " or ".join(hint)
    hint_txt = (f" Did you mean units = {joined}?" if hint else "")
    if ext[0] > clear[0] or ext[1] > clear[1] or ext[2] > clear[2]:
        raise ObjectError(
            f"Object is {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} m with units '{units}', which does not "
            f"fit in the hangar ({clear[0]:.0f} x {clear[1]:.0f} x {clear[2]:.0f} m clear).{hint_txt}")
    if float(max(ext)) < 1.0:
        warn.append(f"Object is only {float(max(ext)):.2f} m long with units '{units}'; the sensors may not "
                    f"resolve it, and this is usually a units mistake.{hint_txt}")
    return warn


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
        progress=None, overrides=None, settings=None, compare_filters=False, fit_length_m=None):
    """progress: optional callback receiving small status dicts (used by the web app).
    settings: validated per-run overrides of settings/final.yaml (dev page only).
    compare_filters: also score every output filter (dev page); otherwise only the chosen one.
    overrides: raw autonomy-parameter overrides for internal tools (e.g. the ablation script)."""
    t0 = time.time()
    progress = progress or (lambda d: None)
    progress(dict(stage="loading meshes"))
    chosen = {**cfgmod.load_final(), **cfgmod.validate(settings or {})}   # final settings + dev overrides
    cfg, models, warnings = load_system(system_path or chosen["system"])  # no explicit path: use the setting
    params = {**AUTONOMY_DEFAULTS, **cfg.get("autonomy", {})}
    params.update(chosen)
    params.update(overrides or {})
    if max_views:
        params["max_views"] = max_views
    hangar = trimesh.load(hangar_path, force="mesh")
    raw_obj = trimesh.load(object_path, force="mesh")
    obj_world = place_object(raw_obj, object_units, object_xy, object_yaw_deg, fit_length_m)
    if fit_length_m:
        warnings = list(warnings) + [f"Object rescaled so its longest side is {float(fit_length_m):g} m (dev option, not part of the final run)."]
    warnings = list(warnings) + check_object_size(raw_obj, obj_world, hangar, object_units)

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
        for rec in sysm.scan_log[-len(models[pid].sensors):]:
            rec["pose_err_m"] = pose_err[-1]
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
    names = cfgmod.FILTER_NAMES if compare_filters else [params["final_filter"]]
    variants = sysm.obj.variants(params, names)
    chosen = variants[params["final_filter"]]
    pts = np.asarray(chosen.points)
    o3d.io.write_point_cloud(str(out / "pointcloud.ply"), chosen)
    obj_world.export(out / "object_placed.stl")       # for the viewer's ground-truth overlay

    # evaluation against ground truth (NOT used by the system)
    from .geom import distance, make_scene
    gt_scene = make_scene(obj_world)

    def quality(P):
        if len(P) == 0:
            return dict(n_points=0)
        q = ss.basic_metrics(obj_world, P, coverage_tol_m=0.1)   # 100 mm, matching the challenge scoreboard
        q["clutter_fraction_gt_0.3m"] = float((distance(gt_scene, P) > 0.3).mean())
        return q

    metrics = quality(pts)
    ablation = {k: quality(np.asarray(v.points)) for k, v in variants.items()}

    (out / "replay.json").write_text(json.dumps(_j(build_replay(models, world))))
    rp, rt = sysm.replay_points()
    np.savez_compressed(out / "replay_points.npz", points=rp, times=rt)

    summary = dict(
        system=cfg["name"], stop_reason=sysm.stop_reason, views=views,
        mission_time_s=world.time, wall_clock_s=time.time() - t0,
        n_collisions=len(world.collisions),
        collisions_with_object=sum(c["with_"] == "object" for c in world.collisions),
        energy_wh=world.energy_wh, charge_events=world.charge_events,
        pose_error_m=dict(mean=float(np.mean(pose_err)) if pose_err else None,
                          max=float(np.max(pose_err)) if pose_err else None),
        metrics=metrics, filter_ablation=ablation if compare_filters else None,
        settings_used={k: params[k] for k in cfgmod.defaults()}, warnings=warnings)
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
    ap.add_argument("--system", default=None, help="system name or path (default: the saved final setting)")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--object-units", default="m", choices=list(ss.UNIT_TO_M))
    ap.add_argument("--object-xy", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--object-yaw", type=float, default=0.0)
    ap.add_argument("--fit-length", type=float, default=None, help="dev: rescale the object so its longest side is this many metres")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-views", type=int, default=None)
    a = ap.parse_args()
    try:
        s = run(a.hangar, a.object, a.system, a.out, a.object_units, tuple(a.object_xy),
                a.object_yaw, a.seed, a.max_views, fit_length_m=a.fit_length)
    except ConfigError as e:
        raise SystemExit(f"Config error: {e}")
    print(json.dumps(_j(s), indent=2))


if __name__ == "__main__":
    main()
