"""Localization benchmark: how well does scan-to-hangar registration recover a perturbed pose?

For each trial a platform is placed at a random collision-free pose in the hangar (with the
object present), scans once, and the localizer is given a pose guess corrupted by
odometry-like noise. We compare the corrected pose with the truth (evaluation only).

    python tools/localization_bench.py --noise 0.15 0.4 --trials 24 --algo legacy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simulator.autonomy import HangarLocalizer                       # noqa: E402
from simulator.geom import distance, make_scene                      # noqa: E402
from simulator.mission import load_system, place_object               # noqa: E402
from simulator.platforms import wrap                                  # noqa: E402
from simulator.world import World                                     # noqa: E402


def sample_state(m, rng):
    p = rng.uniform(m.ws[:, 0], m.ws[:, 1])
    if m.kind == "rover":
        p[2] = m.home[2]
    return np.array([*p, rng.uniform(-np.pi, np.pi), rng.uniform(0, np.deg2rad(25))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.15, 0.4], help="position sigma per axis (m)")
    ap.add_argument("--yaw-noise-deg", type=float, default=1.0)
    ap.add_argument("--algo", default="map", help="legacy | map | map+model")
    ap.add_argument("--system", default=None, help="system name or path (default: saved final setting)")
    ap.add_argument("--hangar", default=str(ROOT / "assets/hangar_standin.stl"))
    ap.add_argument("--object", default=str(ROOT / "assets/aircraft_standin.stl"))
    ap.add_argument("--object-units", default="m")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    from simulator import settings as cfgmod
    cfg, models, _ = load_system(a.system or cfgmod.load_final()["system"])
    H = trimesh.load(a.hangar, force="mesh")
    O = place_object(trimesh.load(a.object, force="mesh"), a.object_units)
    world = World(H, O, models, seed=a.seed)
    loc = HangarLocalizer(H)
    hscene = make_scene(H)
    model = None
    if a.algo == "map+model":      # stand-in for the object cloud the robots would have built (uses truth: bench only)
        import open3d as o3d
        pts_m, fi = O.sample(60000, return_index=True)
        pts_m = pts_m + np.random.default_rng(0).normal(0, 0.02, pts_m.shape)
        model = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_m)).voxel_down_sample(0.2)
        model.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
    rng = np.random.default_rng(a.seed)
    pids = list(models)

    for sig in a.noise:
        rows = []
        for t in range(a.trials):
            pid = pids[t % len(pids)]
            m = models[pid]
            for _ in range(50):
                s = sample_state(m, rng)
                if world._collision(pid, s) is None:
                    break
            world._state[pid] = s
            pts, miss, _ = world.scan(pid, 0)
            if len(pts) < 800:
                continue
            est = s.copy()
            est[:3] += rng.normal(0, sig, 3) * (0 if m.kind == "rover" and False else 1)
            if m.kind == "rover":
                est[2] = s[2]
            est[3] += np.deg2rad(rng.normal(0, a.yaw_noise_deg))
            T = m.sensor_T(est, 0)
            P = pts @ T[:3, :3].T + T[:3, 3]
            if a.algo == "legacy":
                dT, fit, rmse, dof = loc.refine_legacy(P)
            else:
                cov0 = np.diag([np.deg2rad(a.yaw_noise_deg * 1.5) ** 2] + [(sig * 1.5) ** 2] * 3)
                r = loc.refine(P, T[:3, 3], cov0)
                dT, fit, rmse, dof = r.T, r.fitness, r.rmse, r.dof
                if model is not None and dof < 4 and fit >= 0.3:
                    P2 = P @ dT[:3, :3].T + dT[:3, 3]
                    T0 = dT[:3, :3] @ T[:3, 3] + dT[:3, 3]
                    cand = P2[distance(hscene, P2) > 0.5]
                    if len(cand) >= 500:
                        r2 = loc.refine(cand, dT[:3, :3] @ T[:3, 3] + dT[:3, 3], r.cov, target=model)
                        if r2.fitness >= 0.4 and np.linalg.norm(r2.T[:3, :3] @ T0 + r2.T[:3, 3] - T0) < 1.0:
                            dT = r2.T @ dT
            ok = fit >= 0.3 and np.linalg.norm(dT[:3, :3] @ T[:3, 3] + dT[:3, 3] - T[:3, 3]) < 1.5 and abs(np.arctan2(dT[1, 0], dT[0, 0])) < np.deg2rad(8)
            e2 = est.copy()
            e2[:3] = dT[:3, :3] @ est[:3] + dT[:3, 3]
            e2[3] = wrap(est[3] + np.arctan2(dT[1, 0], dT[0, 0]))
            use = e2 if ok else est
            if a.verbose and np.linalg.norm(use[:3] - s[:3]) > 0.2:
                print(f"   trial {t:2d} {pid:9s} ok={ok} dof={dof} fit={fit:.2f} rmse={rmse:.3f} n_pts={len(pts)} "
                      f"pos={np.round(s[:3],1).tolist()} tilt={np.rad2deg(s[4]):.0f}  "
                      f"err_before={np.round(est[:3]-s[:3],2).tolist()}  err_after={np.round(use[:3]-s[:3],2).tolist()}")
            rows.append(dict(pid=pid, ok=ok, dof=dof,
                             before=np.linalg.norm(est[:3] - s[:3]), after=np.linalg.norm(use[:3] - s[:3]),
                             yaw_before=abs(np.rad2deg(wrap(est[3] - s[3]))),
                             yaw_after=abs(np.rad2deg(wrap(use[3] - s[3])))))
        b = np.array([r["before"] for r in rows]); af = np.array([r["after"] for r in rows])
        yb = np.array([r["yaw_before"] for r in rows]); ya = np.array([r["yaw_after"] for r in rows])
        acc = np.mean([r["ok"] for r in rows])
        worse = np.mean(af > b + 0.05)
        print(f"[{a.algo}] pos sigma {sig:.2f} m/axis, n={len(rows)}, accepted {acc*100:.0f}%")
        print(f"   position error  before: median {np.median(b):.3f}  p90 {np.percentile(b,90):.3f} | "
              f"after: median {np.median(af):.3f}  p90 {np.percentile(af,90):.3f}  max {af.max():.3f}  "
              f">0.2 m: {np.mean(af>0.2)*100:.0f}%  made worse: {worse*100:.0f}%")
        print(f"   yaw error (deg) before: median {np.median(yb):.2f}  p90 {np.percentile(yb,90):.2f} | "
              f"after: median {np.median(ya):.2f}  p90 {np.percentile(ya,90):.2f}")
        for pid in pids:
            x = [r["after"] for r in rows if r["pid"] == pid]
            if x:
                print(f"   {pid}: median {np.median(x):.3f}  p90 {np.percentile(x,90):.3f}  n={len(x)}")


if __name__ == "__main__":
    main()
