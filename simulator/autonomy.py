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

import hashlib
import heapq
from pathlib import Path
from typing import NamedTuple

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
class Reg(NamedTuple):
    T: np.ndarray        # world-frame correction
    fitness: float
    rmse: float
    dof: int             # directions where the data beats the prior by >10x
    cov: np.ndarray      # posterior covariance of [yaw (rad), x, y, z (m)]


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


class HangarLocalizer:
    """Registers scans to the known hangar STL.

    The reference cloud contains only surfaces visible from INSIDE the hangar. Sampling
    the whole mesh is wrong: a 0.5 m wall has an invisible outer face, and a scan of the
    inner face can lock onto it, giving a convincing alignment that is 0.5 m off.
    """

    def __init__(self, hangar_mesh: trimesh.Trimesh, voxel=0.25, use_cache=True):
        self.mesh, self.voxel = hangar_mesh, voxel
        self.target = self._visible_target(hangar_mesh, voxel, use_cache)
        self._target_full = None

    # ---- reference clouds
    @staticmethod
    def _build_visible(mesh, voxel, n_dirs=6000):
        scene = make_scene(mesh)
        lo, hi = mesh.bounds
        V = np.array(np.meshgrid(np.linspace(lo[0] + 3, hi[0] - 3, 9), np.linspace(lo[1] + 3, hi[1] - 3, 9),
                                 np.linspace(1.5, min(hi[2] - 2.5, 24.0), 7), indexing="ij")).reshape(3, -1).T
        V = V[distance(scene, V) > 0.8]
        axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        rays = np.concatenate([np.repeat(V, 6, 0), np.tile(axes, (len(V), 1))], 1)
        t = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        V = V[np.isfinite(t).reshape(-1, 6).all(1)]            # keep viewpoints enclosed by the hangar
        dirs = _fibonacci_sphere(n_dirs)
        pts, nrm = [], []
        for v in V:
            ans = scene.cast_rays(o3d.core.Tensor(
                np.concatenate([np.broadcast_to(v, dirs.shape), dirs], 1).astype(np.float32)))
            th, n = ans["t_hit"].numpy(), ans["primitive_normals"].numpy()
            ok = np.isfinite(th)
            n = n[ok]
            n[(n * dirs[ok]).sum(1) > 0] *= -1                    # orient toward the viewpoint
            pts.append(v + dirs[ok] * th[ok, None])
            nrm.append(n)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(pts)))
        pcd.normals = o3d.utility.Vector3dVector(np.concatenate(nrm))
        pcd = pcd.voxel_down_sample(voxel)
        nn = np.asarray(pcd.normals)
        pcd.normals = o3d.utility.Vector3dVector(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9))
        return pcd

    def _visible_target(self, mesh, voxel, use_cache):
        key = hashlib.sha1(np.ascontiguousarray(mesh.vertices, np.float32).tobytes()
                           + np.ascontiguousarray(mesh.faces, np.int32).tobytes()
                           + f"v2-{voxel}".encode()).hexdigest()[:16]
        f = CACHE_DIR / f"hangar_target_{key}.npz"
        if use_cache and f.exists():
            d = np.load(f)
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(d["p"]))
            pcd.normals = o3d.utility.Vector3dVector(d["n"])
            return pcd
        pcd = self._build_visible(mesh, voxel)
        if use_cache:
            CACHE_DIR.mkdir(exist_ok=True)
            np.savez_compressed(f, p=np.asarray(pcd.points), n=np.asarray(pcd.normals))
        return pcd

    @property
    def target_full(self):
        """Old-style reference: every mesh face, including invisible ones (benchmark only)."""
        if self._target_full is None:
            pts, fi = self.mesh.sample(200_000, return_index=True)
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
            pcd.normals = o3d.utility.Vector3dVector(self.mesh.face_normals[fi])
            self._target_full = pcd.voxel_down_sample(0.3)
        return self._target_full

    @staticmethod
    def _prep(P):
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.3)
        if len(src.points) > 15000:      # seeded subsample so runs are reproducible
            src = src.select_by_index(np.random.default_rng(0).choice(len(src.points), 15000, replace=False))
        return src

    # ---- registration
    def refine(self, P, origin, prior_cov, target=None, sigma_r=0.08):
        """MAP estimate of the pose correction (yaw, x, y, z about the sensor origin).

        Minimises robustly-weighted point-to-plane residuals plus a Gaussian prior
        (`prior_cov`, 4x4 over [yaw rad, x, y, z m]) describing how uncertain the current
        pose is. Directions the scan does not constrain stay at the prior mean instead of
        sliding, the correspondence radius follows the prior, and the returned posterior
        covariance can seed the next registration.  `target` defaults to the hangar.
        """
        tgt = self.target if target is None else target
        src = self._prep(P)
        sp = np.asarray(src.points)
        tp, tn = np.asarray(tgt.points), np.asarray(tgt.normals)
        o = np.asarray(origin, float)
        L = max(float(np.sqrt(((sp - o) ** 2).sum(1).mean())), 1.0)       # lever arm for yaw
        D = np.diag([L, 1.0, 1.0, 1.0])
        prior_s = D @ prior_cov @ D                                       # params [yaw*L, x, y, z]
        Lam = np.linalg.inv(prior_s)
        sig_t = float(np.sqrt(np.max(np.diag(prior_cov)[1:])))
        d0 = float(np.clip(3 * sig_t + 0.25, 0.5, 2.0))
        schedule = [(d0, 6), (max(0.4 * d0, 0.35), 6), (0.25, 8)]
        T, H = np.eye(4), np.zeros((4, 4))
        for dist, iters in schedule:
            for _ in range(iters):
                r = o3d.pipelines.registration.evaluate_registration(src, tgt, dist, T)
                corr = np.asarray(r.correspondence_set)
                if len(corr) < 50:
                    return Reg(np.eye(4), float(r.fitness), float(r.inlier_rmse), 0, prior_cov)
                p = sp[corr[:, 0]] @ T[:3, :3].T + T[:3, 3]
                q, n = tp[corr[:, 1]], tn[corr[:, 1]]
                res = np.einsum("ij,ij->i", p - q, n)
                c = 3.0 * max(sigma_r, 1.4826 * np.median(np.abs(res)))      # Tukey cut-off
                w = np.where(np.abs(res) < c, (1 - (res / c) ** 2) ** 2, 0.0)
                J = np.hstack([np.cross(p - o, n)[:, 2:3] / L, n])
                Jw = J * w[:, None]
                H = Jw.T @ J / sigma_r ** 2
                g = Jw.T @ res / sigma_r ** 2
                x = np.concatenate([[np.arctan2(T[1, 0], T[0, 0]) * L], T[:3, :3] @ o + T[:3, 3] - o])
                dx = -np.linalg.solve(H + Lam, g + Lam @ x)
                Rz = rz(dx[0] / L)
                dT = np.eye(4)
                dT[:3, :3] = Rz
                dT[:3, 3] = o - Rz @ o + dx[1:]
                T = dT @ T
                if np.linalg.norm(dx[1:]) < 1e-3 and abs(dx[0] / L) < 1e-4:
                    break
        r = o3d.pipelines.registration.evaluate_registration(src, tgt, schedule[-1][0], T)
        post_s = np.linalg.inv(H + Lam)
        cov = np.linalg.inv(D) @ post_s @ np.linalg.inv(D)
        Lc = np.linalg.cholesky(prior_s)
        dof = int((np.linalg.eigvalsh(Lc.T @ H @ Lc) > 10).sum())
        return Reg(T, float(r.fitness), float(r.inlier_rmse), dof, 0.5 * (cov + cov.T))

    def refine_legacy(self, P, schedule=((1.5, 8), (0.6, 8), (0.25, 10)), min_eig=0.05):
        """Previous solver (full-mesh reference, truncated pseudo-inverse); kept for the benchmark."""
        src = self._prep(P)
        sp = np.asarray(src.points)
        tgt = self.target_full
        tp, tn = np.asarray(tgt.points), np.asarray(tgt.normals)
        T, dof = np.eye(4), 0
        for dist, iters in schedule:
            for _ in range(iters):
                r = o3d.pipelines.registration.evaluate_registration(src, tgt, dist, T)
                corr = np.asarray(r.correspondence_set)
                if len(corr) < 50:
                    return np.eye(4), float(r.fitness), float(r.inlier_rmse), 0
                p = sp[corr[:, 0]] @ T[:3, :3].T + T[:3, 3]
                q, n = tp[corr[:, 1]], tn[corr[:, 1]]
                res = np.einsum("ij,ij->i", p - q, n)
                c = p.mean(0)
                L = max(np.sqrt(((p - c) ** 2).sum(1).mean()), 1.0)
                J = np.hstack([np.cross(p - c, n)[:, 2:3] / L, n])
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
        r = o3d.pipelines.registration.evaluate_registration(src, tgt, schedule[-1][0], T)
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

    def snapshot(self, voxel=0.2):
        """Down-sampled object cloud with normals, usable as a registration target."""
        n = len(self.pcd.points)
        if n < 1:
            return None
        if getattr(self, "_snap_n", -1) != n:
            snap = self.pcd.voxel_down_sample(voxel)
            snap.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
            self._snap, self._snap_n = snap, n
        return self._snap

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


def _voxel_thin(P, v):
    """One point per v-metre voxel (deterministic: first point in each voxel)."""
    if len(P) == 0:
        return P
    k = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[np.sort(idx)]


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
        self.cov = {pid: self._initial_cov() for pid in models}     # pose uncertainty [yaw, x, y, z]
        self.fixable = {pid: True for pid in models}                # did the last scan pin the pose down?
        self.trail = {pid: [m.home.copy()] for pid, m in models.items()}
        self.inactive: set[str] = set()
        self.scan_log: list[dict] = []
        self.decisions: list[dict] = []
        self.replay: list[tuple[float, np.ndarray]] = []     # (mission time, points added by that scan)
        self.frontier_hist: list[int] = []
        self.stop_reason = ""
        self.phase = "search"
        self._step_new = 0
        self.new_obj_hist: list[int] = []
        self.new_pts_hist: list[int] = []
        self.tried = np.zeros(self.grid.shape, np.int16)      # times a view aimed at this voxel for densification
        self.unreachable: list[np.ndarray] = []              # goals a route could not be found for

    # ------------------------------------------------------------ perception
    @staticmethod
    def _initial_cov():
        return np.diag([np.deg2rad(0.2) ** 2, 0.02 ** 2, 0.02 ** 2, 0.02 ** 2])

    @staticmethod
    def _displacement(dT, origin):
        """How far the correction moves the sensor itself (not the raw transform translation,
        which grows with distance from the world origin whenever there is a small rotation)."""
        return float(np.linalg.norm(dT[:3, :3] @ origin + dT[:3, 3] - origin))

    def _localize_to_model(self, pid, T, P):
        """Second-stage fix against the object cloud built so far, for views where the hangar
        alone leaves the pose weakly constrained. Uses the first stage's posterior as prior."""
        snap = self.obj.snapshot()
        if snap is None or len(snap.points) < 5000:
            return None
        cand = P[distance(self.hscene, P) > self.p["tau_object_m"]]
        if len(cand) < 500:
            return None
        reg = self.loc.refine(cand, T[:3, 3], self.cov[pid], target=snap)
        ang = abs(np.arctan2(reg.T[1, 0], reg.T[0, 0]))
        if reg.fitness >= 0.4 and self._displacement(reg.T, T[:3, 3]) < 1.0 and ang < np.deg2rad(5):
            return reg
        return None

    def _process_noise(self, pid, dist, dyaw):
        o, k = self.models[pid].odo, 2.5                  # inflate sigma: odometry error is not white
        sp = k * o.get("pos_sigma_frac", 0.01) * dist
        sy = np.deg2rad(k * (o.get("yaw_sigma_deg_per_m", 0.05) * dist
                             + o.get("yaw_sigma_frac", 0.01) * abs(np.rad2deg(dyaw))))
        return np.diag([sy ** 2, sp ** 2, sp ** 2, sp ** 2])

    def _point_sigma(self, cov, rms_range):
        """1-sigma position error of a mapped point caused by pose uncertainty."""
        return float(np.sqrt(np.max(np.diag(cov)[1:]) + cov[0, 0] * rms_range ** 2))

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
                reg = self.loc.refine(P, T[:3, 3], self.cov[pid])
                ang = abs(np.arctan2(reg.T[1, 0], reg.T[0, 0]))
                shift = self._displacement(reg.T, T[:3, 3])
                # Accept a correction up to a few sigma of the dead-reckoning uncertainty built up since
                # the last fix (a fixed 1.5 m limit rejects good fixes after a long drive).
                c = self.cov[pid]
                k = self.p.get("shift_gate_sigma", 4.0)
                shift_lim = float(np.clip(k * np.sqrt(np.max(np.diag(c)[1:])), 1.5, self.p.get("max_shift_m", 4.0)))
                ang_lim = float(np.clip(k * np.sqrt(c[0, 0]), np.deg2rad(8), np.deg2rad(20)))
                ok = reg.fitness >= self.p["min_loc_fitness"] and shift < shift_lim and ang < ang_lim
                if ok and (shift >= 1.5 or ang >= np.deg2rad(8)):     # a big jump needs a clearly good match
                    ok = reg.fitness >= self.p.get("big_shift_fitness", 0.85) and reg.dof >= 4
                rec.update(loc_fitness=reg.fitness, loc_rmse=reg.rmse, loc_shift_m=shift, loc_dof=reg.dof)
                if ok:
                    self._apply_correction(pid, reg.T)
                    self.cov[pid] = reg.cov
                    T = m.sensor_T(self.est[pid], i)
                    P = pts_l @ T[:3, :3].T + T[:3, 3]
                    if reg.dof < 4 and self.p.get("model_localization", True):
                        reg2 = self._localize_to_model(pid, T, P)
                        if reg2 is not None:
                            self._apply_correction(pid, reg2.T)
                            self.cov[pid] = reg2.cov
                            T = m.sensor_T(self.est[pid], i)
                            P = pts_l @ T[:3, :3].T + T[:3, 3]
                            rec["model_loc"] = dict(fitness=reg2.fitness, dof=reg2.dof,
                                                    shift_m=self._displacement(reg2.T, T[:3, 3]))
            rec["localized"] = bool(ok)
            self.fixable[pid] = bool(ok and rec.get("loc_dof", 0) >= 4)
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
            sig_pts = self._point_sigma(self.cov[pid], float(np.sqrt((pts_l ** 2).sum(1).mean())))
            rec["pose_sigma_pts_m"] = sig_pts
            if sig_pts > self.p.get("max_map_sigma_m", 0.15):     # too uncertain to add to the map
                rec["uncertain"] = True
                self.scan_log.append(rec)
                continue
            d_h = distance(self.hscene, P)
            objP = P[d_h > self.p["tau_object_m"]]
            objP = self.obj.add(objP, refine=self.p["stitch_refine"])
            rec["n_object_points"] = int(len(objP))
            if len(objP):
                self.replay.append((float(rec["t"]), _voxel_thin(objP, 0.25)))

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
        if res.tilt_reading is not None:
            e[4] = res.tilt_reading                     # absolute encoder: no accumulated drift
        self.cov[pid] = self.cov[pid] + self._process_noise(pid, float(np.linalg.norm(res.odo[:3])), res.odo[3])
        if res.ok:
            self.trail[pid].append(e.copy())


    # ------------------------------------------------------------ routing
    def _trav_mask(self, m):
        g = self.grid
        return (g.s == FREE) & (g.clear >= m.body["radius_m"] + self.p["safety_margin_m"])

    def _reach(self, m, s0):
        """Connected component of traversable space the platform is in: (label grid, own label).
        Ground robots use the slice at their driving height, others the full volume."""
        g = self.grid
        T = self._trav_mask(m)
        planar = m.kind == "rover"
        if planar:
            k = int(g.to_idx(np.array([0.0, 0.0, m.home[2]]))[2])
            lab, _ = ndi.label(T[:, :, k], structure=np.ones((3, 3)))
        else:
            lab, _ = ndi.label(T, structure=np.ones((3, 3, 3)))
        i0 = g.to_idx(s0[:3])
        i0 = i0[:2] if planar else i0
        win = lab[tuple(slice(max(a - 2, 0), a + 3) for a in i0)]
        vals = win[win > 0]
        own = int(np.bincount(vals).argmax()) if len(vals) else 0
        return lab, own, planar

    def _reachable(self, reach, s1):
        lab, own, planar = reach
        if own == 0:
            return False
        ii = self.grid.to_idx(s1[:3])
        ii = ii[:2] if planar else ii
        if not self.grid.valid(self.grid.to_idx(s1[:3])[None])[0]:
            return False
        return int(lab[tuple(ii)]) == own

    def _astar(self, lab, own, start, goal, planar):
        nd = 2 if planar else 3
        offs = [o for o in np.ndindex(*(3,) * nd) if any(x != 1 for x in o)]
        offs = [tuple(x - 1 for x in o) for o in offs]
        step_cost = {o: float(np.linalg.norm(o)) for o in offs}
        start, goal = tuple(start), tuple(goal)
        shape = lab.shape
        def h(a):
            return float(np.linalg.norm(np.subtract(a, goal)))
        openq = [(h(start), 0.0, start)]
        best, prev = {start: 0.0}, {}
        expanded = 0
        while openq and expanded < 400_000:
            _, gc, cur = heapq.heappop(openq)
            if cur == goal:
                path = [cur]
                while cur in prev:
                    cur = prev[cur]
                    path.append(cur)
                return path[::-1]
            if gc > best.get(cur, 1e18):
                continue
            expanded += 1
            for o in offs:
                nb = tuple(c + d for c, d in zip(cur, o))
                if any(c < 0 or c >= n for c, n in zip(nb, shape)) or lab[nb] != own:
                    continue
                ng = gc + step_cost[o]
                if ng < best.get(nb, 1e18):
                    best[nb] = ng
                    prev[nb] = cur
                    heapq.heappush(openq, (ng + h(nb), ng, nb))
        return None

    def _route(self, pid, goal):
        """Waypoint states from the current estimate to `goal` through space known to be free,
        or None. Straight segments are re-checked with the full collision proxy."""
        m, g = self.models[pid], self.grid
        s0 = self.est[pid]
        lab, own, planar = self._reach(m, s0)
        if own == 0 or not self._reachable((lab, own, planar), goal):
            return None
        def cell(p):
            ii = g.to_idx(p)
            return ii[:2] if planar else ii
        # start at the nearest cell of our own component
        i0 = cell(s0[:3])
        if lab[tuple(i0)] != own:
            r = 2
            win = np.argwhere(lab[tuple(slice(max(a - r, 0), a + r + 1) for a in i0)] == own)
            if not len(win):
                return None
            lo = np.maximum(i0 - r, 0)
            i0 = lo + win[np.argmin(np.linalg.norm(lo + win - i0, axis=1))]
        cells = self._astar(lab, own, i0, cell(goal[:3]), planar)
        if cells is None:
            return None
        pts = []
        for c in cells:
            c = np.asarray(c)
            xyz = g.lo[:2] + (c[:2] + 0.5) * g.res if planar else g.lo + (c + 0.5) * g.res
            pts.append(np.array([xyz[0], xyz[1], s0[2] if planar else xyz[2]]))
        pts[0], pts[-1] = s0[:3].copy(), goal[:3].copy()
        def state(p, last):
            st = (goal if last else s0).copy()
            st[:3] = p
            return st
        out, i, last = [], 0, len(pts) - 1
        while i < last:
            j = min(last, i + 60)
            while j > i + 1 and not self._path_ok(m, state(pts[i], False), state(pts[j], j == last)):
                j -= 1
            if j == i + 1 and not self._path_ok(m, state(pts[i], False), state(pts[j], j == last)):
                if not (g.get(pts[j][None])[0] == FREE):     # even the grid step is blocked
                    return None
            out.append(state(pts[j], j == last))
            i = j
        return out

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
            self.cov[pid] = self._initial_cov()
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

    # ---- density-aware planning ------------------------------------------------------------
    @staticmethod
    def _ang_res(cfg):
        """Coarsest angular step of a sensor (rad): sets how sparse its points are at range."""
        if cfg.type == "scanning":
            s = cfg.raw["scanning"]
            return float(np.deg2rad(max(s["azimuth_res_deg"], s["elevation_res_deg"])))
        d = cfg.raw["depth_camera"]
        return float(max(np.deg2rad(d["hfov_deg"]) / d["width_px"], np.deg2rad(d["vfov_deg"]) / d["height_px"]))

    def _dens_targets(self):
        """Object voxels whose surface is still thinly sampled -> (voxel indices, need in 0..1).
        'need' falls as points accumulate, and decays for voxels we have already tried to improve
        (a voxel clipped by a corner may never reach the target density)."""
        g = self.grid
        occ = np.argwhere(g.s == OBJ)
        if len(occ) < self.p["min_obj_voxels"]:
            return occ[:0], np.zeros(0)
        P = np.asarray(self.obj.pcd.points)
        ii = g.to_idx(P)
        ii = ii[g.valid(ii)]
        cnt = np.zeros(g.shape, np.int32)
        np.add.at(cnt, tuple(ii.T), 1)
        n_target = max(2.0, 0.5 * (g.res / self.p["target_spacing_m"]) ** 2)
        need = np.clip(1.0 - cnt[tuple(occ.T)] / n_target, 0.0, 1.0)
        need = need * 0.6 ** self.tried[tuple(occ.T)]
        keep = need > 0.2
        return occ[keep], need[keep]

    def select_view(self):
        g, P_ = self.grid, self.p
        dens_on = P_.get("density_planner", True)
        F = self._frontier()
        self.frontier_hist.append(len(F))
        Di, Dneed = self._dens_targets() if dens_on and self.phase == "inspect" else (np.zeros((0, 3), int), np.zeros(0))
        if len(F) == 0 and len(Di) == 0:
            self.stop_reason = "no frontier left" if not dens_on else "no frontier left and surface sampled"
            return None
        cap = P_["max_frontier_eval"]
        if len(F) > cap:
            F = F[self.rng.choice(len(F), cap, replace=False)]
        if len(Di) > cap:
            k = self.rng.choice(len(Di), cap, replace=False)
            Di, Dneed = Di[k], Dneed[k]
        Fc = g.lo + (F + 0.5) * g.res
        Dc = g.lo + (Di + 0.5) * g.res
        Tc = np.concatenate([Fc, Dc])                              # everything a view could be worth seeing
        val = np.concatenate([np.full(len(Fc), 1.0 / max(len(Fc), 1)),
                              P_.get("densify_weight", 1.0) * Dneed / max(Dneed.sum(), 1e-9)])
        best = None
        self.funnel = {}                                  # per platform: how many candidates survive each filter
        spacing = P_.get("target_spacing_m", 0.12)
        for pid, m in self.models.items():
            if pid in self.inactive:
                continue
            fn = self.funnel[pid] = dict(sampled=0, free_and_clear=0, state_safe=0, path_ok=0,
                                         in_fov=0, visible=0)
            reach = self._reach(m, self.est[pid]) if P_.get("route_planner", False) else None
            ang = [self._ang_res(sn["cfg"]) for sn in m.sensors]
            R = max(s["cfg"].max_m for s in m.sensors)
            K = P_["n_samples"]
            f = Tc[self.rng.integers(len(Tc), size=K)]
            u = self.rng.normal(size=(K, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            rr = self.rng.uniform(0.2, 0.85, size=(K, 1)) * R
            if dens_on:                                    # most candidates close enough to sample densely
                r_dense = min(0.85 * R, spacing / min(ang))
                lo = max(1.5 * min(s["cfg"].min_m for s in m.sensors), 0.25 * r_dense)
                near = self.rng.random((K, 1)) < P_.get("near_sample_frac", 0.7)
                rr = np.where(near, self.rng.uniform(lo, max(r_dense, lo * 1.01), size=(K, 1)), rr)
            P = f + u * rr
            P = np.array([m.project(p) for p in P])
            keep = (g.get(P) == FREE) & (g.clear_at(P) >= P_["safety_margin_m"] + m.body["radius_m"])
            fn["sampled"] += K
            fn["free_and_clear"] += int(keep.sum())
            P, f = P[keep][: P_["n_eval"]], f[keep][: P_["n_eval"]]
            for p, tgt in zip(P, f):
                dz = tgt[2] - p[2]
                tilt = float(np.clip(np.arctan2(dz, np.linalg.norm(tgt[:2] - p[:2]) + 1e-6),
                                     *m.tilt_lim))
                s = np.array([p[0], p[1], p[2], np.arctan2(tgt[1] - p[1], tgt[0] - p[0]), tilt])
                if not self._state_safe(m, s):
                    continue
                if not self.fixable[pid]:
                    pred = self.cov[pid] + self._process_noise(
                        pid, float(np.linalg.norm(s[:3] - self.est[pid][:3])), wrap(s[3] - self.est[pid][3]))
                    if self._point_sigma(pred, 15.0) > P_.get("max_map_sigma_m", 0.15):
                        fn["rejected_uncertain_pose"] = fn.get("rejected_uncertain_pose", 0) + 1
                        continue
                fn["state_safe"] += 1
                straight = self._path_ok(m, self.est[pid], s)
                if not straight:
                    if reach is None or not self._reachable(reach, s):
                        continue
                    if any(np.linalg.norm(s[:3] - u) < 1.5 for u in self.unreachable):
                        continue
                fn["path_ok"] += 1
                seen = np.zeros(len(Tc), bool)
                qual = np.zeros(len(Tc))                      # point-density factor of the best sensor, 0..1
                for i, sn in enumerate(m.sensors):
                    T = m.sensor_T(s, i)
                    loc = (Tc - T[:3, 3]) @ T[:3, :3]
                    vis_i = _in_fov(sn["cfg"], loc)
                    if dens_on:
                        q = np.clip(spacing / (ang[i] * np.maximum(np.linalg.norm(loc, axis=1), 1e-6)), 0.05, 1.0)
                        qual = np.maximum(qual, np.where(vis_i, q, 0.0))
                    seen |= vis_i
                if not seen.any():
                    continue
                fn["in_fov"] += 1
                vis = np.flatnonzero(seen)
                vis = vis[~g.blocked_line(s[:3], Tc[vis])]
                if len(vis) < P_["min_gain_voxels"]:
                    continue
                fn["visible"] += 1
                gain = float((val[vis] * (qual[vis] if dens_on else 1.0)).sum())
                cost = m.travel_time(self.est[pid], s) * (1.0 if straight else 1.5) + sum(x["scan_time_s"] for x in m.sensors)
                score = gain / cost
                if best is None or score > best["score"]:
                    dv = vis[vis >= len(Fc)] - len(Fc)
                    best = dict(pid=pid, state=s, gain=gain, score=score, phase=self.phase,
                                frontier=int(len(F)), dens_voxels=Di[dv] if len(Di) else None,
                                n_dens=int(len(Di)))
        if best is None:
            self.stop_reason = "no reachable view with information gain " + str(self.funnel)
        return best

    def step(self, world, choice):
        pid, goal = choice["pid"], choice["state"]
        if not self._energy_ok(world, pid, goal):
            self._return_home_and_charge(world, pid)
            if pid in self.inactive:
                return
        route = None
        if not self._path_ok(self.models[pid], self.est[pid], goal):
            route = self._route(pid, goal) if self.p.get("route_planner", False) else None
            if route is None:
                self.unreachable.append(goal[:3].copy())
                return                                  # re-plan next iteration
        for wp in (route or [goal]):
            start = self.est[pid].copy()
            res = world.move(pid, wp)
            self.apply_odometry(pid, res)
            if res.collision:                           # contact sensor: remember the obstacle
                d = wp[:3] - start[:3]
                d /= (np.linalg.norm(d) + 1e-9)
                self.grid.mark_obj((self.est[pid][:3] + d * (self.models[pid].body["radius_m"] + 0.3))[None])
            if not res.ok:
                break
        self._step_new = 0
        n0 = len(self.obj.pcd.points)
        self.scan_here(world, pid)
        self.new_obj_hist.append(self._step_new)
        self.new_pts_hist.append(len(self.obj.pcd.points) - n0)
        dv = choice.get("dens_voxels")
        if dv is not None and len(dv):
            self.tried[tuple(dv.T)] += 1
        self.decisions.append(dict(t=world.time, platform=pid, ok=res.ok, reason=res.reason,
                                   gain=choice["gain"], phase=choice["phase"],
                                   frontier=choice["frontier"]))

    def replay_points(self, cap=120_000):
        """(points float32 (N,3), times float32 (N,)) of everything mapped, in time order.
        Thinned for display only; the real output is the filtered cloud."""
        if not self.replay:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        P = np.concatenate([p for _, p in self.replay]).astype(np.float32)
        T = np.concatenate([np.full(len(p), t, np.float32) for t, p in self.replay])
        if len(P) > cap:
            keep = np.sort(np.random.default_rng(0).choice(len(P), cap, replace=False))
            P, T = P[keep], T[keep]
        return P, T

    def converged(self, window=8, tol=0.01):
        """Stop when the last `window` views added < tol of all object voxels seen."""
        if self.p.get("density_planner", True):          # judge progress by points gained, not just new voxels
            h, total = self.new_pts_hist, len(self.obj.pcd.points)
        else:
            h, total = self.new_obj_hist, int((self.grid.s == OBJ).sum())
        if len(h) < window or self.phase != "inspect" or total == 0:
            return False
        return sum(h[-window:]) < tol * total
