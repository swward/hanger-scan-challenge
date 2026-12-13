"""Upper bound on achievable coverage: what fraction of each object's surface is exposed to the outside?
Samples the surface and casts rays from each sample; a sample counts as exposed if any ray escapes the
object (and is not heading into the floor). Interior walls, cavities and the underside against the floor
are not exposed, so no outside sensor can ever cover them.

    python tools/exposed_surface.py [name ...]
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simulator.mission import place_object  # noqa: E402

N_SAMPLES, N_DIRS, ESCAPE_M = 30_000, 48, 60.0


def exposed_fraction(mesh, seed=0):
    rng = np.random.default_rng(seed)
    pts, fidx = mesh.sample(N_SAMPLES, return_index=True)
    nrm = mesh.face_normals[fidx]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                  o3d.utility.Vector3iVector(mesh.faces))))
    exposed = np.zeros(len(pts), bool)
    for k in range(N_DIRS):
        d = rng.normal(size=(len(pts), 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        sgn = np.sign((d * nrm).sum(1, keepdims=True))      # face the ray out of whichever side it lies on
        d *= np.where(sgn == 0, 1, sgn)
        # surface normals of a hollow/inverted mesh can point inward, so test both sides of the sample:
        for side in (1.0, -1.0):
            dd = d * side
            o = pts + dd * 1e-3
            rays = np.concatenate([o, dd], 1).astype(np.float32)
            t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            heading_up = (o[:, 2] + dd[:, 2] * ESCAPE_M) >= 0.3
            exposed |= np.isinf(t) & heading_up
    return float(exposed.mean())


if __name__ == "__main__":
    suite = yaml.safe_load((ROOT / "tools/benchmark_suite.yaml").read_text())["objects"]
    want = set(sys.argv[1:])
    print(f"{'object':<12}{'faces':>9}{'watertight':>12}{'exposed surface':>17}")
    for o in suite:
        if want and o["name"] not in want:
            continue
        raw = trimesh.load(str(ROOT / "assets" / o["file"]), force="mesh")
        m = place_object(raw, o.get("units", "m"), fit_length_m=o.get("fit_length_m"))
        print(f"{o['name']:<12}{len(m.faces):>9}{str(m.is_watertight):>12}{exposed_fraction(m) * 100:>16.1f}%", flush=True)
