"""Kinematic and power models of robotic platforms, derived purely from config.

State vector: [x, y, z, yaw, tilt]  (metres, radians), in the hangar frame.

    crane  - pod hanging from a bridge/trolley/hoist: x, y, z free within workspace;
             the cable is modelled as a vertical chain of collision spheres.
    drone  - x, y, z free within workspace.
    rover  - x, y free; z locked to the home height.

Nothing here knows about the world or the object.
"""
from __future__ import annotations

import numpy as np


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _axis_time(d, v, a):
    """Time to travel distance d with speed limit v and acceleration limit a."""
    d = abs(d)
    if d < 1e-9:
        return 0.0
    if d >= v * v / a:
        return d / v + v / a
    return 2.0 * np.sqrt(d / a)


class PlatformModel:
    def __init__(self, cfg: dict, sensor_cfgs: dict):
        self.cfg = cfg
        self.id = cfg["id"]
        self.kind = cfg["kind"]
        if self.kind not in ("crane", "drone", "rover"):
            raise ValueError(f"{self.id}: unknown platform kind '{self.kind}'")
        h = cfg["home"]
        self.home = np.array([h["x"], h["y"], h["z"], np.deg2rad(h.get("yaw_deg", 0.0)),
                              np.deg2rad(h.get("tilt_deg", 0.0))], float)
        ws = cfg["workspace"]
        self.ws = np.array([ws["x"], ws["y"], ws["z"]], float)          # (3, 2)
        self.tilt_lim = np.deg2rad(cfg.get("tilt_limits_deg", [-90.0, 90.0]))
        lim = cfg["limits"]
        self.v_xy, self.a_xy = lim["v_xy"], lim["a_xy"]
        self.v_z, self.a_z = lim.get("v_z", lim["v_xy"]), lim.get("a_z", lim["a_xy"])
        self.w_yaw = np.deg2rad(lim.get("yaw_rate_dps", 30.0))
        self.a_yaw = np.deg2rad(lim.get("yaw_accel_dps2", 60.0))
        self.w_tilt = np.deg2rad(lim.get("tilt_rate_dps", 30.0))
        self.body = cfg.get("body", {"radius_m": 0.5})
        self.cable = cfg.get("cable")
        self.odo = cfg.get("odometry", {})
        self.battery = cfg.get("battery")      # None = mains powered
        self.sensors = []
        for s in cfg["sensors"]:
            m = s.get("mount", {})
            rpy = np.deg2rad(m.get("rpy_deg", [0.0, 0.0, 0.0]))
            self.sensors.append(dict(
                name=s["sensor"], cfg=sensor_cfgs[s["sensor"]],
                xyz=np.array(m.get("xyz", [0, 0, 0]), float),
                R=rz(rpy[2]) @ ry(rpy[1]) @ rx(rpy[0]),
                power_w=s.get("power_w", 0.0), sphere_r=s.get("sphere_r", 0.15),
                scan_time_s=s.get("scan_time_s", 1.0), viewer_model=s.get("viewer_model")))

    # ---- geometry -------------------------------------------------------
    def sensor_T(self, s, i):
        sn = self.sensors[i]
        T = np.eye(4)
        T[:3, :3] = rz(s[3]) @ ry(-s[4]) @ sn["R"]
        T[:3, 3] = s[:3] + rz(s[3]) @ sn["xyz"]
        return T

    def spheres(self, s):
        """Collision proxy spheres (centres (n,3), radii (n,)) at state s."""
        R = rz(s[3])
        c = [s[:3] + R @ np.array(self.body.get("offset", [0, 0, 0]), float)]
        r = [self.body["radius_m"]]
        for e in self.body.get("extra", []):
            c.append(s[:3] + R @ np.array(e["xyz"], float))
            r.append(e["r"])
        for i, sn in enumerate(self.sensors):
            c.append(s[:3] + R @ sn["xyz"])
            r.append(sn["sphere_r"])
        if self.kind == "crane" and self.cable:
            z = s[2] + self.body["radius_m"]
            while z < self.cable["anchor_z"]:
                c.append(np.array([s[0], s[1], z]))
                r.append(self.cable.get("radius_m", 0.05))
                z += 1.0
        return np.array(c), np.array(r)

    # ---- workspace ------------------------------------------------------
    def in_workspace(self, s):
        p = np.asarray(s[:3])
        ok = np.all(p >= self.ws[:, 0] - 1e-6) and np.all(p <= self.ws[:, 1] + 1e-6)
        ok &= self.tilt_lim[0] - 1e-6 <= s[4] <= self.tilt_lim[1] + 1e-6
        if self.kind == "rover":
            ok &= abs(p[2] - self.home[2]) < 1e-6
        return bool(ok)

    def project(self, p):
        p = np.clip(p, self.ws[:, 0], self.ws[:, 1])
        if self.kind == "rover":
            p = p.copy()
            p[2] = self.home[2]
        return p

    # ---- motion & power -------------------------------------------------
    def travel_time(self, s0, s1):
        d = np.asarray(s1) - np.asarray(s0)
        return max(_axis_time(np.linalg.norm(d[:2]), self.v_xy, self.a_xy),
                   _axis_time(d[2], self.v_z, self.a_z),
                   _axis_time(wrap(d[3]), self.w_yaw, self.a_yaw),
                   _axis_time(d[4], self.w_tilt, self.w_tilt * 4))

    def odo_noise(self, delta, rng):
        """Noisy version of a true state increment (dead-reckoning error)."""
        o = self.odo
        dist = np.linalg.norm(delta[:3])
        pos_sig = o.get("pos_sigma_frac", 0.01) * dist
        yaw_sig = np.deg2rad(o.get("yaw_sigma_deg_per_m", 0.05) * dist
                             + o.get("yaw_sigma_frac", 0.01) * abs(np.rad2deg(delta[3])))
        d = np.array(delta, float)
        d[:3] += rng.normal(0, 1, 3) * pos_sig
        if self.kind == "rover":
            d[2] = 0.0
        d[3] += rng.normal() * yaw_sig
        # tilt is read from an absolute encoder (see World.move), so it is not integrated here
        return d

    def sensor_power_w(self):
        return sum(s["power_w"] for s in self.sensors)

    def energy_wh(self, dt, moving):
        b = self.battery
        if not b:
            return 0.0
        p = b.get("idle_w", 0.0) + self.sensor_power_w() + (b.get("motion_w", 0.0) if moving else 0.0)
        return p * dt / 3600.0
