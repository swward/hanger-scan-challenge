// Mission playback (rule 16): animates every platform along its recorded timeline, draws each sensor's
// field of view, shows points as they were scanned, and marks collisions when they happen.
// Models: URDF / glTF / STL from /models, with a labelled placeholder when none is configured.
import * as THREE from "three";

const D2R = Math.PI / 180;
const _rz = (a) => new THREE.Matrix4().makeRotationZ(a);
const _ry = (a) => new THREE.Matrix4().makeRotationY(a);

export class Replay {
  constructor(scene, theme, colorFor) {
    this.scene = scene; this.theme = theme; this.colorFor = colorFor;
    this.root = new THREE.Group(); scene.add(this.root);
    this.t = 0; this.duration = 0; this.playing = false; this.speed = 10;
    this.opts = { platforms: true, fov: true, fovRange: 15 };
    this.onTick = () => {};
    this.plat = {};
    this.finalPts = null; this.ptsOn = true;
  }

  clear() {
    this.root.traverse(o => { o.geometry?.dispose(); (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m?.dispose()); });
    this.root.clear(); this.plat = {}; this.pts = null; this.marks = []; this.rep = null;
  }

  load(rep, replayPts, replayTimes, finalPts) {
    this.clear();
    this.rep = rep; this.finalPts = finalPts;
    this.duration = Math.max(rep.duration_s, 1e-6);
    this.t = this.duration; this.playing = false;
    for (const [pid, p] of Object.entries(rep.platforms)) this._buildPlatform(pid, p, rep.timeline[pid] || []);
    this._buildPoints(replayPts, replayTimes);
    this.marks = (rep.collisions || []).map(k => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.9, 16, 12),
        new THREE.MeshBasicMaterial({ color: this.theme.collision, transparent: true, opacity: 0.9 }));
      m.position.set(...k.point); m.userData.t = k.t; this.root.add(m); return m;
    });
    this.seek(this.t);
  }

  // ---------- platforms ----------
  _buildPlatform(pid, p, keys) {
    const color = this.colorFor(pid);
    const g = new THREE.Group(); g.name = pid;
    const body = new THREE.Group(); g.add(body);

    // placeholder until a real model is loaded (or if none exists)
    const ph = new THREE.Group();
    const r = p.body_radius || 0.5;
    ph.add(new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14),
      new THREE.MeshStandardMaterial({ color, transparent: true, opacity: 0.35, wireframe: true })));
    ph.add(this._label(`${pid}  (PLACEHOLDER, no model)`, color, r + 0.6));
    body.add(ph);
    if (p.model && p.model.exists) this._loadModel(p.model, body).then(ok => { if (ok) ph.visible = false; });

    let cable = null;
    if (p.kind === "crane" && p.cable_anchor_z != null) {
      cable = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 1)]),
        new THREE.LineBasicMaterial({ color: this.theme.hangarEdges }));
      this.root.add(cable);
    }
    const sens = p.sensors.map(sn => {
      const m = new THREE.Matrix4().set(
        sn.mount_R[0], sn.mount_R[1], sn.mount_R[2], 0,
        sn.mount_R[3], sn.mount_R[4], sn.mount_R[5], 0,
        sn.mount_R[6], sn.mount_R[7], sn.mount_R[8], 0, 0, 0, 0, 1);
      const sg = new THREE.Group(); sg.matrixAutoUpdate = false;
      this.root.add(sg);
      const mount = new THREE.Group(); sg.add(mount);
      if (sn.model && sn.model.exists) this._loadModel(sn.model, mount);
      const fov = this._fov(sn, color); sg.add(fov);
      return { cfg: sn, R: m, group: sg, fov };
    });
    this.root.add(g);
    this.plat[pid] = { p, keys, group: g, cable, sens, color };
  }

  _label(text, color, z) {
    const c = document.createElement("canvas"); c.width = 512; c.height = 64;
    const x = c.getContext("2d"); x.font = "bold 26px system-ui,sans-serif";
    x.fillStyle = "rgba(252,250,246,.85)"; x.fillRect(0, 8, x.measureText(text).width + 20, 46);
    x.fillStyle = "#" + new THREE.Color(color).getHexString(); x.fillText(text, 10, 42);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
    sp.scale.set(8, 1, 1); sp.center.set(0, 0.5); sp.position.set(0, 0, z); sp.renderOrder = 5;
    return sp;
  }

  async _loadModel(m, parent) {
    try {
      const ext = m.file.split(".").pop().toLowerCase();
      const holder = new THREE.Group();
      if (ext === "urdf") {
        const { default: URDFLoader } = await import("urdf-loader");
        const robot = await new Promise((res, rej) => { const l = new URDFLoader(); l.load(m.url, res, undefined, rej); });
        robot.rotation.x = 0; holder.add(robot); holder.userData.robot = robot;   // joints: robot.joints[name].setJointValue(v)
      } else if (ext === "glb" || ext === "gltf") {
        const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
        const gltf = await new GLTFLoader().loadAsync(m.url); holder.add(gltf.scene);
      } else if (ext === "stl") {
        const { STLLoader } = await import("three/addons/loaders/STLLoader.js");
        const geo = await new STLLoader().loadAsync(m.url);
        holder.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x8b8178 })));
      } else return false;
      holder.scale.setScalar(m.scale || 1);
      holder.position.set(...(m.xyz || [0, 0, 0]));
      holder.rotation.set(...(m.rpy_deg || [0, 0, 0]).map(v => v * D2R));
      parent.add(holder); return true;
    } catch (e) { console.warn("model failed to load, using placeholder:", m.file, e); return false; }
  }

  // Joint hook: set joints by name on a platform's URDF, e.g. replay.setJoints("arm", {shoulder: 0.4}).
  setJoints(pid, values) {
    const robot = this.plat[pid]?.group.getObjectByProperty?.("isURDFRobot", true);
    if (robot) for (const [k, v] of Object.entries(values)) robot.joints?.[k]?.setJointValue(v);
  }

  // ---------- field of view ----------
  _fov(sn, color) {
    const R = Math.min(sn.range[1], this.opts.fovRange || sn.range[1]);
    const pts = [], seg = (a, b) => pts.push(a, b);
    const V = (x, y, z) => new THREE.Vector3(x, y, z);
    if (sn.type === "scanning") {
      const s = sn.scanning, half = s.azimuth_fov_deg / 2 * D2R, full = s.azimuth_fov_deg >= 359.9;
      const dir = (a, e) => V(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)).multiplyScalar(R);
      for (const e of [s.elevation_min_deg * D2R, s.elevation_max_deg * D2R]) {
        const n = 72, a0 = -half, a1 = half;
        for (let i = 0; i < n; i++) seg(dir(a0 + (a1 - a0) * i / n, e), dir(a0 + (a1 - a0) * (i + 1) / n, e));
      }
      const emin = s.elevation_min_deg * D2R, emax = s.elevation_max_deg * D2R;
      const azs = full ? [0, 90, 180, 270].map(d => (d - 180) * D2R) : [-half, half];
      for (const a of azs) { seg(V(0, 0, 0), dir(a, emin)); seg(V(0, 0, 0), dir(a, emax)); seg(dir(a, emin), dir(a, emax)); }
    } else {
      const d = sn.depth_camera, th = Math.tan(d.hfov_deg * D2R / 2), tv = Math.tan(d.vfov_deg * D2R / 2);
      const c = [[1, th, tv], [1, -th, tv], [1, -th, -tv], [1, th, -tv]].map(v => V(...v).normalize().multiplyScalar(R));
      for (let i = 0; i < 4; i++) { seg(V(0, 0, 0), c[i]); seg(c[i], c[(i + 1) % 4]); }
    }
    const l = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55 }));
    return l;
  }

  setFovRange(r) {
    this.opts.fovRange = r;
    for (const P of Object.values(this.plat)) for (const s of P.sens) {
      s.group.remove(s.fov); s.fov.geometry.dispose();
      s.fov = this._fov(s.cfg, P.color); s.group.add(s.fov);
    }
    this.seek(this.t);
  }

  // ---------- points as scanned ----------
  _buildPoints(P, T) {
    this.times = T; this.pts = null;
    if (!P || !P.length) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(P, 3));
    const col = new Float32Array(P.length);
    let zmin = Infinity, zmax = -Infinity;
    for (let i = 2; i < P.length; i += 3) { zmin = Math.min(zmin, P[i]); zmax = Math.max(zmax, P[i]); }
    const c0 = new THREE.Color(this.theme.ptsLow), c1 = new THREE.Color(this.theme.ptsHigh), c = new THREE.Color();
    for (let i = 0; i < P.length; i += 3) { c.copy(c0).lerp(c1, (P[i + 2] - zmin) / Math.max(zmax - zmin, 1e-6)); col.set([c.r, c.g, c.b], i); }
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.pts = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.18, vertexColors: true }));
    this.root.add(this.pts);
  }

  // ---------- time ----------
  static state(keys, t) {          // keys: [[t,x,y,z,yaw,tilt],...] -> interpolated [x,y,z,yaw,tilt]
    if (!keys.length) return [0, 0, 0, 0, 0];
    if (t <= keys[0][0]) return keys[0].slice(1);
    const n = keys.length; if (t >= keys[n - 1][0]) return keys[n - 1].slice(1);
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; (keys[m][0] <= t ? lo = m : hi = m); }
    const a = keys[lo], b = keys[hi], f = (t - a[0]) / Math.max(b[0] - a[0], 1e-9);
    const o = [];
    for (let i = 1; i < 6; i++) {
      let d = b[i] - a[i];
      if (i === 4) d = Math.atan2(Math.sin(d), Math.cos(d));      // shortest yaw
      o.push(a[i] + d * f);
    }
    return o;
  }

  static sensorMatrix(s, mountR, mountXyz) {     // exactly platforms.sensor_T
    const [x, y, z, yaw, tilt] = s;
    const Rm = _rz(yaw).multiply(_ry(-tilt)).multiply(mountR);
    const off = new THREE.Vector3(...mountXyz).applyMatrix4(_rz(yaw));
    Rm.setPosition(x + off.x, y + off.y, z + off.z);
    return Rm;
  }

  seek(t) {
    this.t = Math.min(Math.max(t, 0), this.duration);
    const t0 = this.t;
    for (const P of Object.values(this.plat)) {
      const s = Replay.state(P.keys, t0);
      P.group.visible = this.opts.platforms;
      P.group.position.set(s[0], s[1], s[2]); P.group.rotation.set(0, 0, s[3]);
      if (P.cable) {
        const a = P.cable.geometry.attributes.position;
        a.setXYZ(0, s[0], s[1], s[2]); a.setXYZ(1, s[0], s[1], P.p.cable_anchor_z); a.needsUpdate = true;
        P.cable.visible = this.opts.platforms;
      }
      for (const sn of P.sens) {
        const M = Replay.sensorMatrix(s, sn.R, sn.cfg.mount_xyz);
        sn.group.matrix.copy(M); sn.group.matrixWorldNeedsUpdate = true;
        sn.fov.visible = this.opts.fov;
      }
    }
    for (const m of this.marks) m.visible = m.userData.t <= t0 + 1e-6;
    const atEnd = t0 >= this.duration - 1e-6;
    if (this.pts) {
      let lo = 0, hi = this.times.length;                       // points are time-sorted
      while (lo < hi) { const m = (lo + hi) >> 1; (this.times[m] <= t0 ? lo = m + 1 : hi = m); }
      this.pts.geometry.setDrawRange(0, lo);
      this.pts.visible = this.ptsOn && (!atEnd || !this.finalPts);
    }
    if (this.finalPts) this.finalPts.visible = atEnd && this.ptsOn;
    this.onTick(this.t, this.duration);
  }

  setPtsOn(v) { this.ptsOn = v; if (this.rep) this.seek(this.t); }

  play() { if (this.t >= this.duration - 1e-6) this.t = 0; this.playing = true; this._last = performance.now(); }
  pause() { this.playing = false; }
  update(now) {
    if (!this.playing) return;
    const dt = (now - this._last) / 1000; this._last = now;
    this.seek(this.t + dt * this.speed);
    if (this.t >= this.duration - 1e-6) this.playing = false;
  }
}
