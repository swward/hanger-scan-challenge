"""Small geometry helpers shared by the world and the autonomy stack."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh


def make_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    legacy = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                       o3d.utility.Vector3iVector(mesh.faces))
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    return scene


def distance(scene: o3d.t.geometry.RaycastingScene, pts: np.ndarray) -> np.ndarray:
    """Unsigned distance from each point to the scene surface."""
    if len(pts) == 0:
        return np.empty(0, np.float32)
    return scene.compute_distance(o3d.core.Tensor(np.asarray(pts, np.float32))).numpy()
