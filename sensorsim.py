"""Base sensor simulation: STL mesh + sensor YAML -> simulated point cloud.

Usage:
    python sensorsim.py model.stl configs/example_lidar.yaml -o out.ply \
        --units mm --poses 8 --radius 1.5
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import open3d as o3d
import trimesh
import yaml

UNIT_TO_M = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class SensorConfig:
    name: str
    type: str
    min_m: float
    max_m: float
    noise: dict
    raw: dict

    @classmethod
    def from_yaml(cls, path: str) -> "SensorConfig":
        with open(path) as f:
            c = yaml.safe_load(f)
        return cls(c["name"], c["type"], c["range"]["min_m"], c["range"]["max_m"],
                   c.get("noise", {}), c)


# --------------------------------------------------------------------------- #
# Mesh loading
# --------------------------------------------------------------------------- #
def load_mesh(path: str, units: str = "m") -> trimesh.Trimesh:
    """Load STL, scale to meters, and center at the origin."""
    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("File did not contain a valid triangle mesh")
    mesh.apply_scale(UNIT_TO_M[units])
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return mesh


# --------------------------------------------------------------------------- #
# Ray generation (sensor frame: +X forward, +Y left, +Z up)
# --------------------------------------------------------------------------- #
def generate_rays(cfg: SensorConfig) -> np.ndarray:
    """Return unit ray directions, shape (N, 3), in the sensor frame."""
    if cfg.type == "scanning":
        s = cfg.raw["scanning"]
        n_az = int(round(s["azimuth_fov_deg"] / s["azimuth_res_deg"]))
        az = np.deg2rad(np.arange(n_az) * s["azimuth_res_deg"] - s["azimuth_fov_deg"] / 2)
        el = np.deg2rad(np.arange(s["elevation_min_deg"],
                                  s["elevation_max_deg"] + 1e-9, s["elevation_res_deg"]))
        A, E = np.meshgrid(az, el)
        d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
        return d.reshape(-1, 3)

    if cfg.type == "depth_camera":
        s = cfg.raw["depth_camera"]
        w, h = s["width_px"], s["height_px"]
        fx = (w / 2) / np.tan(np.deg2rad(s["hfov_deg"]) / 2)
        fy = (h / 2) / np.tan(np.deg2rad(s["vfov_deg"]) / 2)
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        # Camera looks along +X; image right = -Y, image down = -Z
        d = np.stack([np.ones_like(u), -(u - w / 2) / fx, -(v - h / 2) / fy], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d.reshape(-1, 3)

    raise ValueError(f"Unknown sensor type: {cfg.type}")


# --------------------------------------------------------------------------- #
# Poses
# --------------------------------------------------------------------------- #
def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """4x4 sensor-to-world transform with sensor +X pointing at target."""
    x = target - position
    x /= np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0])
    if abs(x @ up) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = position
    return T


def orbit_poses(radius: float, n: int, elevations_deg=(0.0, 35.0, -35.0)) -> list[np.ndarray]:
    """Poses on rings around the origin, all looking at the origin."""
    poses = []
    for el in np.deg2rad(elevations_deg):
        for az in np.linspace(0, 2 * np.pi, n, endpoint=False):
            p = radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            poses.append(look_at(p, np.zeros(3)))
    return poses


# --------------------------------------------------------------------------- #
# Scan
# --------------------------------------------------------------------------- #
def scan(scene: o3d.t.geometry.RaycastingScene, cfg: SensorConfig,
         dirs_sensor: np.ndarray, T: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One scan from pose T. Returns world-frame points, shape (M, 3)."""
    R, origin = T[:3, :3], T[:3, 3]
    dirs_world = dirs_sensor @ R.T
    rays = np.concatenate([np.broadcast_to(origin, dirs_world.shape), dirs_world], axis=1)

    ans = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t_hit = ans["t_hit"].numpy()
    normals = ans["primitive_normals"].numpy()

    valid = np.isfinite(t_hit) & (t_hit >= cfg.min_m) & (t_hit <= cfg.max_m)

    # Grazing-angle rejection
    n_cfg = cfg.noise
    max_inc = n_cfg.get("max_incidence_deg", 90.0)
    cos_inc = np.abs(np.sum(normals * dirs_world, axis=1))
    valid &= cos_inc >= np.cos(np.deg2rad(max_inc))

    # Random dropout
    valid &= rng.random(len(t_hit)) >= n_cfg.get("dropout_prob", 0.0)

    t = t_hit[valid]
    d = dirs_world[valid]

    # Range noise (sigma grows with distance)
    sigma = n_cfg.get("range_sigma_m", 0.0) + n_cfg.get("range_sigma_per_m", 0.0) * t
    t = t + rng.normal(0.0, 1.0, size=t.shape) * sigma

    return origin + d * t[:, None]



def scan_local(scene, cfg: SensorConfig, dirs_sensor: np.ndarray, T: np.ndarray,
               rng: np.random.Generator):
    """What a real sensor reports: hit points in the *sensor frame*, plus the unit
    directions (sensor frame) of rays that returned nothing within max range.

    The caller never sees world-frame truth; it must use its own pose estimate to
    place these points in the world.
    """
    R, origin = T[:3, :3], T[:3, 3]
    dirs_world = dirs_sensor @ R.T
    rays = np.concatenate([np.broadcast_to(origin, dirs_world.shape), dirs_world], axis=1)
    ans = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t_hit = ans["t_hit"].numpy()
    normals = ans["primitive_normals"].numpy()

    no_return = ~np.isfinite(t_hit) | (t_hit > cfg.max_m)
    valid = ~no_return & (t_hit >= cfg.min_m)
    n_cfg = cfg.noise
    cos_inc = np.abs(np.sum(normals * dirs_world, axis=1))
    valid &= cos_inc >= np.cos(np.deg2rad(n_cfg.get("max_incidence_deg", 90.0)))
    valid &= rng.random(len(t_hit)) >= n_cfg.get("dropout_prob", 0.0)

    t = t_hit[valid]
    sigma = n_cfg.get("range_sigma_m", 0.0) + n_cfg.get("range_sigma_per_m", 0.0) * t
    t = t + rng.normal(0.0, 1.0, size=t.shape) * sigma
    return dirs_sensor[valid] * t[:, None], dirs_sensor[no_return]


def simulate(mesh: trimesh.Trimesh, cfg: SensorConfig, poses: list[np.ndarray]) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                  o3d.utility.Vector3iVector(mesh.faces))))
    dirs = generate_rays(cfg)
    rng = np.random.default_rng(cfg.noise.get("seed", 0))
    clouds = [scan(scene, cfg, dirs, T, rng) for T in poses]
    return np.concatenate(clouds, axis=0) if clouds else np.empty((0, 3))


# --------------------------------------------------------------------------- #
# Basic metrics (starting point; extend later)
# --------------------------------------------------------------------------- #
def basic_metrics(mesh: trimesh.Trimesh, pts: np.ndarray, coverage_tol_m: float = 0.01,
                  n_samples: int = 50_000) -> dict:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                  o3d.utility.Vector3iVector(mesh.faces))))
    # Point -> surface error
    d_pts = scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()

    # Surface -> point coverage
    samples = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mesh.sample(n_samples)))
    d_surf = np.asarray(samples.compute_point_cloud_distance(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))))

    return {
        "n_points": int(len(pts)),
        "mean_point_to_surface_m": float(d_pts.mean()),
        "rmse_point_to_surface_m": float(np.sqrt((d_pts ** 2).mean())),
        "coverage_fraction": float((d_surf <= coverage_tol_m).mean()),
        "coverage_tol_m": float(coverage_tol_m),
        "coverage_at_m": {f"{t:g}": float((d_surf <= t).mean()) for t in (0.05, 0.1, 0.2)},
        "surface_area_m2": float(mesh.area),
        "density_pts_per_m2": float(len(pts) / mesh.area),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stl")
    ap.add_argument("config")
    ap.add_argument("-o", "--out", default="out.ply")
    ap.add_argument("--units", choices=UNIT_TO_M, default="mm", help="units of the STL")
    ap.add_argument("--poses", type=int, default=8, help="poses per orbit ring")
    ap.add_argument("--radius", type=float, default=None,
                    help="orbit radius in m (default: 2x object bounding radius)")
    args = ap.parse_args()

    cfg = SensorConfig.from_yaml(args.config)
    mesh = load_mesh(args.stl, args.units)
    radius = args.radius or 2.0 * np.linalg.norm(mesh.extents) / 2
    pts = simulate(mesh, cfg, orbit_poses(radius, args.poses))

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    o3d.io.write_point_cloud(args.out, pcd)
    print(f"{cfg.name}: wrote {len(pts)} points to {args.out}")
    for k, v in basic_metrics(mesh, pts).items():
        print(f"  {k}: {v:.4g}")


if __name__ == "__main__":
    main()
