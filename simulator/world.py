"""The simulated physical world. This is the ONLY place that holds ground truth:
the placed object mesh, the true platform states and the true battery levels.

The autonomy stack interacts with it through a deliberately narrow interface:

    scan(pid, i)    -> sensor-frame measurements (hits + no-return directions)
    move(pid, goal) -> noisy odometry increment + whether a collision stopped the move
    soc(pid)        -> battery fuel-gauge reading
    charge(pid)     -> dock and recharge
    time            -> mission clock

`debug_true_state` exists for the evaluation harness only; the autonomy code must
never call it (tests/test_rules.py enforces this).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
import trimesh

import sensorsim as ss
from .geom import distance, make_scene
from .platforms import PlatformModel, wrap


@dataclass
class MoveResult:
    ok: bool
    odo: np.ndarray                 # noisy measured increment of the state vector
    duration: float
    collision: dict | None = None   # what the robot's contact sensor reports
    reason: str = ""
    tilt_reading: float | None = None   # absolute tilt-encoder reading (noisy, does not drift)


class World:
    def __init__(self, hangar_mesh: trimesh.Trimesh, object_mesh_world: trimesh.Trimesh,
                 models: dict[str, PlatformModel], seed: int = 0, step_m: float = 0.25):
        self._object_mesh = object_mesh_world
        self._hangar_scene = make_scene(hangar_mesh)
        self._object_scene = make_scene(object_mesh_world)
        self._both = o3d.t.geometry.RaycastingScene()
        for m in (hangar_mesh, object_mesh_world):
            legacy = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                               o3d.utility.Vector3iVector(m.faces))
            self._both.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
        self.models = models
        self._state = {pid: m.home.copy() for pid, m in models.items()}
        self._soc = {pid: 1.0 for pid in models}
        self._rng = np.random.default_rng(seed)
        self._dirs = {}
        self._step = step_m
        self.time = 0.0
        self.collisions: list[dict] = []
        self.events: list[dict] = []
        self.energy_wh = {pid: 0.0 for pid in models}
        self.charge_events: list[dict] = []
        # Keyframes (t, state) per platform for the viewer's playback. Piecewise-linear between
        # keyframes; a keyframe is written at the start and end of every action so that a
        # platform holds still while another one is working.
        self.track = {pid: [(0.0, m.home.copy())] for pid, m in models.items()}

    # ------------------------------------------------------------------ API
    def _key(self, pid):
        t, st = self.time, self._state[pid]
        last_t, last_s = self.track[pid][-1]
        if t == last_t and np.array_equal(st, last_s):
            return
        self.track[pid].append((t, st.copy()))

    def export_track(self) -> dict:
        """{platform: [[t, x, y, z, yaw, tilt], ...]} for the replay file."""
        return {pid: [[float(t), *map(float, st)] for t, st in kf] for pid, kf in self.track.items()}

    def soc(self, pid):
        return self._soc[pid] if self.models[pid].battery else 1.0

    def scan(self, pid, i):
        m = self.models[pid]
        sn = m.sensors[i]
        cfg = sn["cfg"]
        dirs = self._dirs.setdefault(cfg.name, ss.generate_rays(cfg))
        T = m.sensor_T(self._state[pid], i)
        pts, miss = ss.scan_local(self._both, cfg, dirs, T, self._rng)
        if len(miss) > 20000:
            miss = miss[self._rng.choice(len(miss), 20000, replace=False)]
        self._key(pid)
        self._advance(pid, sn["scan_time_s"], moving=False)
        self._key(pid)
        self.events.append(dict(t=self.time, type="scan", platform=pid, sensor=sn["name"],
                                sensor_index=i, n_points=int(len(pts))))
        return pts, miss, cfg

    def move(self, pid, target) -> MoveResult:
        m = self.models[pid]
        s0 = self._state[pid].copy()
        s1 = np.array(target, float)
        s1[3] = s0[3] + wrap(s1[3] - s0[3])
        if not m.in_workspace(s1):
            return MoveResult(False, np.zeros(5), 0.0, reason="target outside workspace")
        if self._soc[pid] <= 0 and m.battery:
            return MoveResult(False, np.zeros(5), 0.0, reason="battery depleted")

        n = max(1, int(np.ceil(max(np.linalg.norm(s1[:3] - s0[:3]) / self._step,
                                   abs(s1[3] - s0[3]) / 0.2))))
        s_prev, hit, done = s0, None, n
        for k in range(1, n + 1):
            s = s0 + (s1 - s0) * k / n
            hit = self._collision(pid, s)
            if hit:
                done = k - 1
                break
            s_prev = s
        if not hit:
            done = n
        dur = m.travel_time(s0, s_prev)
        self._key(pid)                                  # hold until the move starts
        self._state[pid] = s_prev
        self._advance(pid, dur, moving=True)
        self._key(pid)
        true_delta = s_prev - s0
        odo = m.odo_noise(true_delta, self._rng)
        tilt_reading = float(s_prev[4] + self._rng.normal() * np.deg2rad(m.odo.get("tilt_sigma_deg", 0.05)))

        self.events.append(dict(t=self.time, type="move", platform=pid, ok=hit is None,
                                duration=dur, from_=s0.tolist(), to=s_prev.tolist()))
        if hit:
            rec = dict(t=self.time, platform=pid, with_=hit["with"],
                       point=hit["point"].tolist(), penetration_m=float(hit["penetration"]),
                       state=s_prev.tolist(), commanded_target=s1.tolist())
            self.collisions.append(rec)
            return MoveResult(False, odo, dur, collision=dict(with_=hit["with"]),
                              reason=f"collision with {hit['with']}", tilt_reading=tilt_reading)
        return MoveResult(True, odo, dur, tilt_reading=tilt_reading)

    def charge(self, pid) -> bool:
        m = self.models[pid]
        if not m.battery:
            return True
        s, h = self._state[pid], m.home
        if np.linalg.norm(s[:2] - h[:2]) > 1.5 or abs(s[2] - h[2]) > 1.5:
            return False                       # missed the dock
        used = 1.0 - self._soc[pid]
        dt = used * m.battery["charge_time_h"] * 3600.0
        self._key(pid)
        self._state[pid] = h.copy()            # docking mechanism aligns the robot
        self._soc[pid] = 1.0
        self.time += dt
        self._key(pid)
        self.charge_events.append(dict(t=self.time, platform=pid, charge_time_s=dt))
        return True

    # ------------------------------------------------------ evaluation only
    def debug_true_state(self, pid):
        """EVALUATION ONLY - never call from autonomy code."""
        return self._state[pid].copy()

    def debug_object_mesh(self):
        """EVALUATION ONLY."""
        return self._object_mesh

    # ------------------------------------------------------------- internals
    def _advance(self, pid, dt, moving):
        m = self.models[pid]
        e = m.energy_wh(dt, moving)
        self.energy_wh[pid] += e
        if m.battery:
            self._soc[pid] = max(0.0, self._soc[pid] - e / m.battery["capacity_wh"])
        self.time += dt

    def _collision(self, pid, s):
        c, r = self.models[pid].spheres(s)
        for name, scene in (("object", self._object_scene), ("hangar", self._hangar_scene)):
            pen = r - distance(scene, c)
            j = int(np.argmax(pen))
            if pen[j] > 0:
                return {"with": name, "point": c[j], "penetration": pen[j]}
        for oid, om in self.models.items():
            if oid == pid:
                continue
            c2, r2 = om.spheres(self._state[oid])
            D = np.linalg.norm(c[:, None, :] - c2[None, :, :], axis=-1)
            gap = (r[:, None] + r2[None, :]) - D
            if gap.max() > 0:
                i = np.unravel_index(np.argmax(gap), gap.shape)[0]
                return {"with": f"robot:{oid}", "point": c[i], "penetration": gap.max()}
        return None
