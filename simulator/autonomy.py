"""Autonomous perception stack. Sees ONLY:
  * the hangar STL (the one environment file the rules allow at test time),
  * sensor measurements (sensor-frame points + no-return rays),
  * noisy odometry increments, battery fuel gauge, mission clock.

It never touches the object mesh, true platform poses, or world internals.
Pipeline per scan:  localize (ICP vs hangar) -> label object points -> stitch ->
update occupancy map.  Between scans: frontier-based next-best-view planning that
only moves through space the sensors have actually observed to be free.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from .geom import distance, make_scene
from .platforms import PlatformModel, rz, wrap

UNKNOWN, FREE, OBJ, STRUCT = 0, 1, 2, 3


# =========================================================================== #
# Occupancy grid over the hangar volume
# =========================================================================== #
class Grid:
    def __init__(self, hangar_scene, lo, hi, res):
        self.res = res
        self.lo = np.asarray(lo, float)
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / res).astype(int))
        self.s = np.zeros(self.shape, np.uint8)
        ii = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"),
                      -1).reshape(-1, 3)
        ctr = (self.lo + (ii + 0.5) * res).astype(np.float32)
        d = np.concatenate([distance(hangar_scene, ctr[a:a + 500_000])
                            for a in range(0, len(ctr), 500_000)])
        self.s.reshape(-1)[d < 0.87 * res] = STRUCT     # known hangar structure
        # Floor layer: structure voxels within ~1.5 voxels of the lowest surface. Ground
        # robots drive on it, so it is ignored when computing obstacle clearance.
        zc = self.lo[2] + (np.arange(self.shape[2]) + 0.5) * res
        self._floor = np.zeros(self.shape, bool)
        self._floor[:, :, zc <= 0.0 + 0.5 * res] = True    # floor top is z = 0 in the hangar frame
        self._clear = None

    # -- indexing
    def to_idx(self, P):
        return np.floor((np.asarray(P) - self.lo) / self.res).astype(int)

    def valid(self, ii):
        return ((ii >= 0) & (ii < np.array(self.shape))).all(-1)

    def get(self, P):
        ii = self.to_idx(P)
        ok = self.valid(ii)
        out = np.full(len(ii), STRUCT, np.uint8)        # outside the grid = blocked
        out[ok] = self.s[tuple(ii[ok].T)]
        return out

    @property
    def clear(self):
        """Distance (m) to the nearest occupied voxel (object or structure)."""
        if self._clear is None:
            occ = (self.s >= OBJ) & ~(self._floor & (self.s == STRUCT))
            self._clear = (ndi.distance_transform_edt(~occ) * self.res).astype(np.float32)
        return self._clear

    def clear_at(self, P):
        ii = self.to_idx(P)
        ok = self.valid(ii)
        out = np.zeros(len(ii), np.float32)
        out[ok] = self.clear[tuple(ii[ok].T)]
        return out

    # -- updates
    def integrate_free(self, origin, dirs, until):
        step = 0.5 * self.res
        flat = self.s.reshape(-1)
        for a in range(0, len(dirs), 4000):
            d, u = dirs[a:a + 4000], until[a:a + 4000]
            if len(d) == 0 or u.max() <= 0:
                continue
            ts = np.arange(int(np.ceil(u.max() / step)) + 1) * step
            m = ts[None, :] < u[:, None]
            P = origin + d[:, None, :] * ts[None, :, None]
            ii = self.to_idx(P[m])
            ii = ii[self.valid(ii)]
            f = np.unique(np.ravel_multi_index(ii.T, self.shape))
            f = f[flat[f] == UNKNOWN]
            flat[f] = FREE

    def mark_obj(self, P):
        ii = self.to_idx(P)
        ii = ii[self.valid(ii)]
        ii = ii[self.s[tuple(ii.T)] != STRUCT]
        if not len(ii):
            return 0
        flat = np.unique(np.ravel_multi_index(ii.T, self.shape))
        new = int((self.s.reshape(-1)[flat] != OBJ).sum())
        self.s.reshape(-1)[flat] = OBJ
        if new:
            self._clear = None
        return new

    def blocked_line(self, p0, P1):
        """True where the straight line p0 -> P1[k] crosses an occupied voxel."""
        d = P1 - p0
        L = np.linalg.norm(d, axis=1)
        n = int(np.ceil(L.max() / (0.5 * self.res))) + 2
        ts = np.linspace(0.0, 0.92, n)
        P = p0 + d[:, None, :] * ts[None, :, None]
        st = self.get(P.reshape(-1, 3)).reshape(len(P1), n)
        return (st >= OBJ).any(axis=1)


# =========================================================================== #
# Localization against the known hangar
# =========================================================================== #
class HangarLocalizer:
    def __init__(self, hangar_mesh: trimesh.Trimesh, voxel=0.3, seed=0):
        pts, fi = hangar_mesh.sample(200_000, return_index=True)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd.normals = o3d.utility.Vector3dVector(hangar_mesh.face_normals[fi])
        self.target = pcd.voxel_down_sample(voxel)

    def refine(self, P, schedule=((1.5, 8), (0.6, 8), (0.25, 10)), min_eig=0.05):
        """Correction dT (world frame) so that scan points P best match the hangar.

        Constrained point-to-plane ICP over 4 DOF (x, y, z, yaw): roll and pitch are known
        from the platform's tilt encoder / IMU, so they are not estimated. Each Gauss-Newton
        step uses a truncated pseudo-inverse: directions the scan does not constrain (e.g.
        sliding along a flat wall) get zero correction instead of drifting.
        Returns (dT, fitness, rmse, n_constrained_dofs).
        """
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.3)
        if len(src.points) > 15000:      # seeded subsample so runs are reproducible
            src = src.select_by_index(np.random.default_rng(0).choice(len(src.points), 15000, replace=False))
        sp = np.asarray(src.points)
        tp, tn = np.asarray(self.target.points), np.asarray(self.target.normals)
        T = np.eye(4)
        r, dof = None, 0
        for dist, iters in schedule:
            for _ in range(iters):
                r = o3d.pipelines.registration.evaluate_registration(src, self.target, dist, T)
                corr = np.asarray(r.correspondence_set)
                if len(corr) < 50:
                    return np.eye(4), float(r.fitness), float(r.inlier_rmse), 0
                p = sp[corr[:, 0]] @ T[:3, :3].T + T[:3, 3]
                q, n = tp[corr[:, 1]], tn[corr[:, 1]]
                res = np.einsum("ij,ij->i", p - q, n)
                c = p.mean(0)
                L = max(np.sqrt(((p - c) ** 2).sum(1).mean()), 1.0)
                J = np.hstack([np.cross(p - c, n)[:, 2:3] / L, n])      # [yaw*L, tx, ty, tz]
                H, g = J.T @ J / len(J), J.T @ res / len(J)
                w, V = np.linalg.eigh(H)
                keep = w > min_eig
                dof = int(keep.sum())
                x = -(V[:, keep] @ ((V[:, keep].T @ g) / w[keep])) if dof else np.zeros(4)
                Rz = rz(x[0] / L)
                dT = np.eye(4)
                dT[:3, :3] = Rz
                dT[:3, 3] = c - Rz @ c + x[1:]
                T = dT @ T
                if np.linalg.norm(x[1:]) < 1e-3 and abs(x[0] / L) < 1e-4:
                    break
        r = o3d.pipelines.registration.evaluate_registration(src, self.target, schedule[-1][0], T)
        return T, float(r.fitness), float(r.inlier_rmse), dof


# =========================================================================== #
# Object point-cloud accumulation / scan stitching
# =========================================================================== #
class ObjectModel:
    def __init__(self, final_voxel=0.05):
        self.pcd = o3d.geometry.PointCloud()
        self.final_voxel = final_voxel
        self.stitch_log = []
        self.scan_cells: list[np.ndarray] = []     # coarse cells touched by each scan

    def add(self, P, refine=True, max_shift=0.3):
        """Register new object points against the accumulated model, then merge."""
        if len(P) == 0:
            return P
        new = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        info = dict(n=len(P), applied=False)
        if refine and len(self.pcd.points) > 3000 and len(P) > 500:
            tgt = self.pcd.voxel_down_sample(0.2)
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
            src = new.voxel_down_sample(0.2)
            r = o3d.pipelines.registration.registration_icp(
                src, tgt, 0.5, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25))
            r2 = o3d.pipelines.registration.registration_icp(
                src, tgt, 0.2, r.transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25))
            shift = float(np.linalg.norm(r2.transformation[:3, 3]))
            info.update(fitness=float(r2.fitness), rmse=float(r2.inlier_rmse), shift_m=shift)
            if r2.fitness >= 0.4 and shift <= max_shift:
                new.transform(r2.transformation)
                info["applied"] = True
        self.stitch_log.append(info)
        self.scan_cells.append(np.unique(self._keys(np.asarray(new.points)))) if len(new.points) else None
        self.pcd += new
        self.pcd = self.pcd.voxel_down_sample(self.final_voxel)
        return np.asarray(new.points)

    CELL = 0.5

    def _keys(self, P):
        ii = np.floor(P / self.CELL).astype(np.int64) + 5000
        return (ii[:, 0] * 10_000 + ii[:, 1]) * 10_000 + ii[:, 2]

    def _cluster_filter(self, pcd, eps, min_cluster):
        """Drop small isolated clusters (floating stragglers). eps is deliberately large so
        genuinely sparse but connected surface (far-range returns) is kept."""
        if len(pcd.points) == 0:
            return pcd
        lab = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=5))
        ok = lab >= 0
        if ok.any():
            sizes = np.bincount(lab[ok])
            ok &= np.isin(lab, np.flatnonzero(sizes >= min_cluster))
        return pcd.select_by_index(np.flatnonzero(ok))

    def _persist(self, min_scans):
        """Keep points in coarse cells observed by >= min_scans distinct scans."""
        P = self.points()
        if len(P) == 0 or not self.scan_cells:
            return self.pcd
        keys, counts = np.unique(np.concatenate(self.scan_cells), return_counts=True)
        keep = np.isin(self._keys(P), keys[counts >= min_scans])
        return self.pcd.select_by_index(np.flatnonzero(keep))

    def apply_filter(self, name, p):
        """Output filter `name` with parameters from settings dict `p`.
          raw             - everything that was stitched
          radius_outlier  - radius outlier removal (density-sensitive)
          persist         - cells seen by >= persist_min_scans scans
          cluster         - drop small isolated clusters
          persist+cluster - persist, then cluster
        """
        if name == "raw" or len(self.pcd.points) == 0:
            return self.pcd
        if name == "radius_outlier":
            return self.pcd.remove_radius_outlier(
                nb_points=int(p["radius_outlier_nb_points"]),
                radius=float(p["radius_outlier_radius_m"]))[0]
        cl = lambda x: self._cluster_filter(x, float(p["cluster_eps_m"]), int(p["cluster_min_points"]))
        if name == "persist":
            return self._persist(int(p["persist_min_scans"]))
        if name == "cluster":
            return cl(self.pcd)
        if name == "persist+cluster":
            return cl(self._persist(int(p["persist_min_scans"])))
        raise ValueError(f"unknown filter '{name}'")

    def variants(self, p, names):
        return {n: self.apply_filter(n, p) for n in names}

    def points(self):
        return np.asarray(self.pcd.points)


# =========================================================================== #
# The autonomous system
# =========================================================================== #
def _in_fov(cfg, loc):
    r = np.linalg.norm(loc, axis=1) + 1e-9
    ok = (r >= cfg.min_m) & (r <= 0.9 * cfg.max_m)
    if cfg.type == "scanning":
        s = cfg.raw["scanning"]
        az = np.degrees(np.arctan2(loc[:, 1], loc[:, 0]))
        el = np.degrees(np.arcsin(np.clip(loc[:, 2] / r, -1, 1)))
        if s["azimuth_fov_deg"] < 359:
            ok &= np.abs(az) <= s["azimuth_fov_deg"] / 2
        ok &= (el >= s["elevation_min_deg"]) & (el <= s["elevation_max_deg"])
    else:
        s = cfg.raw["depth_camera"]
        x = np.where(loc[:, 0] > 1e-6, loc[:, 0], 1e-6)
        ok &= loc[:, 0] > 0
        ok &= np.abs(loc[:, 1] / x) <= np.tan(np.deg2rad(s["hfov_deg"]) / 2)
        ok &= np.abs(loc[:, 2] / x) <= np.tan(np.deg2rad(s["vfov_deg"]) / 2)
    return ok


class AutonomousSystem:
    def __init__(self, hangar_mesh, models: dict[str, PlatformModel], params: dict, seed=0):
        self.models, self.p = models, params
        self.rng = np.random.default_rng(seed)
        self.hscene = make_scene(hangar_mesh)            # allowed: the hangar STL
        res = params["voxel_m"]
        lo, hi = hangar_mesh.bounds
        self.grid = Grid(self.hscene, lo - res, hi + res, res)
        self.loc = HangarLocalizer(hangar_mesh)
        self.obj = ObjectModel()
        self.est = {pid: m.home.copy() for pid, m in models.items()}
        self.trail = {pid: [m.home.copy()] for pid, m in models.items()}
        self.inactive: set[str] = set()
        self.scan_log: list[dict] = []
        self.decisions: list[dict] = []
        self.frontier_hist: list[int] = []
        self.stop_reason = ""
        self.phase = "search"
        self._step_new = 0
        self.new_obj_hist: list[int] = []

    # ------------------------------------------------------------ perception
    def _apply_correction(self, pid, dT):
        e = self.est[pid]
        e[:3] = dT[:3, :3] @ e[:3] + dT[:3, 3]
        e[3] = wrap(e[3] + np.arctan2(dT[1, 0], dT[0, 0]))

    def scan_here(self, world, pid):
        m = self.models[pid]
        for i in range(len(m.sensors)):
            pts_l, miss_l, cfg = world.scan(pid, i)
            rec = dict(t=world.time, platform=pid, sensor=m.sensors[i]["name"], n_points=len(pts_l))
            T = m.sensor_T(self.est[pid], i)
            P = pts_l @ T[:3, :3].T + T[:3, 3]
            ok = False
            if len(P) >= self.p["min_loc_points"]:
                dT, fit, rmse, dof = self.loc.refine(P)
                ang = abs(np.arctan2(dT[1, 0], dT[0, 0]))
                shift = float(np.linalg.norm(dT[:3, 3]))
                ok = fit >= self.p["min_loc_fitness"] and shift < 1.5 and ang < np.deg2rad(8)
                rec.update(loc_fitness=float(fit), loc_rmse=float(rmse), loc_shift_m=shift, loc_dof=dof)
                if ok:
                    self._apply_correction(pid, dT)
                    T = m.sensor_T(self.est[pid], i)
                    P = pts_l @ T[:3, :3].T + T[:3, 3]
            rec["localized"] = bool(ok)
            if not ok:                      # never map from an unverified pose
                self.scan_log.append(rec)
                continue
            # Optional quality gate: only trust object points from tightly registered scans.
            gate = (rec["loc_fitness"] >= self.p.get("obj_gate_fitness", 0.0)
                    and rec["loc_rmse"] <= self.p.get("obj_gate_rmse", 1e9)
                    and rec["loc_dof"] >= self.p.get("obj_gate_dof", 0))
            rec["gated_out"] = not gate
            if not gate:
                self.scan_log.append(rec)
                continue

            R, o = T[:3, :3], T[:3, 3]
            d_h = distance(self.hscene, P)
            objP = P[d_h > self.p["tau_object_m"]]
            objP = self.obj.add(objP, refine=self.p["stitch_refine"])
            rec["n_object_points"] = int(len(objP))

            # occupancy update (subsampled rays)
            ranges = np.linalg.norm(P - o, axis=1)
            cap = self.p["max_map_rays"]
            idx = self.rng.choice(len(P), cap, replace=False) if len(P) > cap else np.arange(len(P))
            hit_dirs = (P[idx] - o) / np.maximum(ranges[idx, None], 1e-6)
            self.grid.integrate_free(o, hit_dirs, ranges[idx] - 0.7 * self.grid.res)
            if len(miss_l):
                self.grid.integrate_free(o, miss_l @ R.T, np.full(len(miss_l), 0.7 * cfg.max_m))
            self._step_new += self.grid.mark_obj(objP)
            self.scan_log.append(rec)

    # --------------------------------------------------------------- motion
    def apply_odometry(self, pid, res):
        e = self.est[pid]
        e += res.odo
        e[3] = wrap(e[3])
        if res.ok:
            self.trail[pid].append(e.copy())

    def _path_ok(self, m, s0, s1):
        g, margin = self.grid, self.p["safety_margin_m"]
        L = np.linalg.norm(s1[:3] - s0[:3])
        n = max(2, int(L / (0.5 * g.res)) + 1)
        ts = np.linspace(0, 1, n)
        P = s0[:3] + (s1[:3] - s0[:3]) * ts[:, None]
        st = g.get(P)
        if (st >= OBJ).any() or (st == FREE).mean() < 0.85:
            return False
        for i in np.unique(np.linspace(0, n - 1, int(L / 2) + 2).astype(int)):
            s = s1.copy()
            s[:3] = P[i]
            c, r = m.spheres(s)
            if (g.clear_at(c) < r + margin).any():
                return False
        return True

    def _state_safe(self, m, s):
        c, r = m.spheres(s)
        return bool((self.grid.clear_at(c) >= r + self.p["safety_margin_m"]).all()
                    and self.grid.get(s[None, :3])[0] == FREE)

    def _return_home_and_charge(self, world, pid):
        m = self.models[pid]
        for wp in reversed(self.trail[pid][:-1]):       # retrace our own breadcrumbs
            if np.linalg.norm(wp[:3] - self.est[pid][:3]) < 0.5:
                continue
            r = world.move(pid, wp)
            self.apply_odometry(pid, r)
            if not r.ok:
                self.inactive.add(pid)
                return False
        if world.charge(pid):
            self.est[pid] = m.home.copy()
            self.trail[pid] = [m.home.copy()]
            return True
        self.inactive.add(pid)
        return False

    def _energy_ok(self, world, pid, goal):
        m = self.models[pid]
        b = m.battery
        if not b:
            return True
        t_go = m.travel_time(self.est[pid], goal)
        t_home = m.travel_time(goal, m.home)
        need = m.energy_wh(t_go + t_home, True) + m.energy_wh(
            sum(s["scan_time_s"] for s in m.sensors), False)
        have = world.soc(pid) * b["capacity_wh"] - b.get("reserve_frac", 0.2) * b["capacity_wh"]
        return need <= have

    # ------------------------------------------------------------- planning
    def _frontier(self):
        g = self.grid
        free_near = ndi.binary_dilation(g.s == FREE)
        fr = (g.s == UNKNOWN) & free_near & (g.clear >= self.p["frontier_clear_m"])
        occ = np.argwhere(g.s == OBJ)
        roi = np.zeros(g.shape, bool)
        zmax = int((self.p["search_z_max"] - g.lo[2]) / g.res)
        if len(occ) >= self.p["min_obj_voxels"]:
            pad = int(self.p["roi_pad_m"] / g.res)
            lo = np.maximum(occ.min(0) - pad, 0)
            hi = occ.max(0) + pad + 1
            roi[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
            self.phase = "inspect"
        else:
            roi[:, :, :zmax] = True
            self.phase = "search"
        return np.argwhere(fr & roi)

    def select_view(self):
        g = self.grid
        F = self._frontier()
        self.frontier_hist.append(len(F))
        if len(F) == 0:
            self.stop_reason = "no frontier left"
            return None
        if len(F) > self.p["max_frontier_eval"]:
            F = F[self.rng.choice(len(F), self.p["max_frontier_eval"], replace=False)]
        Fc = g.lo + (F + 0.5) * g.res
        best = None
        self.funnel = dict(sampled=0, free_and_clear=0, state_safe=0, path_ok=0, in_fov=0, visible=0)
        for pid, m in self.models.items():
            if pid in self.inactive:
                continue
            R = max(s["cfg"].max_m for s in m.sensors)
            K = self.p["n_samples"]
            f = Fc[self.rng.integers(len(Fc), size=K)]
            u = self.rng.normal(size=(K, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            P = f + u * (self.rng.uniform(0.2, 0.85, size=(K, 1)) * R)
            P = np.array([m.project(p) for p in P])
            keep = (g.get(P) == FREE) & (g.clear_at(P) >= self.p["safety_margin_m"] + m.body["radius_m"])
            self.funnel["sampled"] += K
            self.funnel["free_and_clear"] += int(keep.sum())
            P, f = P[keep][: self.p["n_eval"]], f[keep][: self.p["n_eval"]]
            for p, tgt in zip(P, f):
                dz = tgt[2] - p[2]
                tilt = float(np.clip(np.arctan2(dz, np.linalg.norm(tgt[:2] - p[:2]) + 1e-6),
                                     *m.tilt_lim))
                s = np.array([p[0], p[1], p[2], np.arctan2(tgt[1] - p[1], tgt[0] - p[0]), tilt])
                if not self._state_safe(m, s):
                    continue
                self.funnel["state_safe"] += 1
                if not self._path_ok(m, self.est[pid], s):
                    continue
                self.funnel["path_ok"] += 1
                seen = np.zeros(len(Fc), bool)
                for i, sn in enumerate(m.sensors):
                    T = m.sensor_T(s, i)
                    loc = (Fc - T[:3, 3]) @ T[:3, :3]
                    seen |= _in_fov(sn["cfg"], loc)
                if not seen.any():
                    continue
                self.funnel["in_fov"] += 1
                vis = np.flatnonzero(seen)
                vis = vis[~g.blocked_line(s[:3], Fc[vis])]
                gain = len(vis) / len(Fc)
                if len(vis) < self.p["min_gain_voxels"]:
                    continue
                self.funnel["visible"] += 1
                cost = m.travel_time(self.est[pid], s) + sum(x["scan_time_s"] for x in m.sensors)
                score = gain / cost
                if best is None or score > best["score"]:
                    best = dict(pid=pid, state=s, gain=gain, score=score, phase=self.phase,
                                frontier=int(len(F)))
        if best is None:
            self.stop_reason = "no reachable view with information gain " + str(self.funnel)
        return best

    def step(self, world, choice):
        pid, goal = choice["pid"], choice["state"]
        if not self._energy_ok(world, pid, goal):
            self._return_home_and_charge(world, pid)
            if pid in self.inactive:
                return
            if not self._path_ok(self.models[pid], self.est[pid], goal):
                return                                  # re-plan next iteration
        start = self.est[pid].copy()
        res = world.move(pid, goal)
        self.apply_odometry(pid, res)
        if res.collision:                               # contact sensor: remember the obstacle
            d = goal[:3] - start[:3]
            d /= (np.linalg.norm(d) + 1e-9)
            self.grid.mark_obj((self.est[pid][:3] + d * (self.models[pid].body["radius_m"] + 0.3))[None])
        self._step_new = 0
        self.scan_here(world, pid)
        self.new_obj_hist.append(self._step_new)
        self.decisions.append(dict(t=world.time, platform=pid, ok=res.ok, reason=res.reason,
                                   gain=choice["gain"], phase=choice["phase"],
                                   frontier=choice["frontier"]))

    def converged(self, window=8, tol=0.01):
        """Stop when the last `window` views added < tol of all object voxels seen."""
        h = self.new_obj_hist
        total = int((self.grid.s == OBJ).sum())
        if len(h) < window or self.phase != "inspect" or total == 0:
            return False
        return sum(h[-window:]) < tol * total
