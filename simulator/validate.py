"""Validation of sensor and system YAML files, with clear aggregated error messages.

    python -m simulator.validate                      # check every file in configs/ and systems/
    python -m simulator.validate systems/my_robot.yaml configs/my_lidar.yaml

Errors stop a mission from starting; warnings do not (placeholder hardware, missing datasheet
links, unrecognised keys that look like typos, ...).
"""
from __future__ import annotations

import difflib
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
SYSTEMS_DIR = ROOT / "systems"
MAX_SENSORS = 20                      # rule 4
MODELS_DIR = ROOT / "assets" / "models"
MODEL_EXTS = (".urdf", ".glb", ".gltf", ".stl")
RAYS_WARN, RAYS_ERR = 400_000, 3_000_000

SENSOR_TYPES = ("scanning", "depth_camera")
PLATFORM_KINDS = ("crane", "drone", "rover")

# Autonomy parameters a system file may set: key -> (default, min, max, is_int)
AUTONOMY_KEYS = {
    "voxel_m": (0.5, 0.1, 2.0, False),
    "safety_margin_m": (1.2, 0.0, 10.0, False),
    "search_z_max": (20.0, 1.0, 100.0, False),
    "roi_pad_m": (5.0, 0.0, 50.0, False),
    "min_obj_voxels": (20, 1, 10_000, True),
    "min_loc_points": (800, 50, 1_000_000, True),
    "min_loc_fitness": (0.3, 0.0, 1.0, False),
    "model_localization": (True, None, None, False),
    "max_map_sigma_m": (0.15, 0.01, 5.0, False),
    "max_map_rays": (30000, 1000, 500_000, True),
    "frontier_clear_m": (0.75, 0.0, 10.0, False),
    "max_frontier_eval": (800, 50, 20_000, True),
    "n_samples": (600, 20, 20_000, True),
    "n_eval": (30, 1, 1_000, True),
    "min_gain_voxels": (3, 1, 1_000, True),
    "density_planner": (True, None, None, False),   # density-aware view scoring + densify phase (False = legacy frontier-only)
    "target_spacing_m": (0.12, 0.02, 1.0, False),   # desired point spacing on the object surface
    "densify_weight": (1.0, 0.0, 10.0, False),
    "near_sample_frac": (0.7, 0.0, 1.0, False),     # share of candidate views sampled within dense-scan range
    "shift_gate_sigma": (4.0, 1.0, 10.0, False),    # accept a pose fix up to this many sigma of accumulated drift
    "big_shift_fitness": (0.85, 0.3, 1.0, False),   # fitness needed to accept a correction beyond 1.5 m / 8 deg
    "max_shift_m": (4.0, 1.5, 20.0, False),         # hard cap on the size of an accepted pose correction
    "route_planner": (False, None, None, False),     # plan routes around obstacles (False = straight lines only)
    "max_views": (150, 1, 5_000, True),
    "time_limit_s": (28800, 60, 1_000_000, True),
}
AUTONOMY_DEFAULTS = {k: v[0] for k, v in AUTONOMY_KEYS.items()}

_SENSOR_KEYS = {"name", "type", "range", "scanning", "depth_camera", "noise", "datasheet",
                "notes", "vendor", "model", "price_usd", "weight_kg", "power_w"}
_NOISE_KEYS = {"range_sigma_m", "range_sigma_per_m", "dropout_prob", "max_incidence_deg", "seed"}
_MODEL_KEYS = {"file", "scale", "xyz", "rpy_deg"}
_PLATFORM_KEYS = {"viewer_model", "id", "kind", "placeholder", "datasheet", "home", "workspace", "limits",
                  "tilt_limits_deg", "body", "cable", "odometry", "battery", "sensors",
                  "notes", "vendor", "model", "price_usd", "weight_kg"}
_LIMIT_KEYS = {"v_xy", "a_xy", "v_z", "a_z", "yaw_rate_dps", "yaw_accel_dps2", "tilt_rate_dps"}
_ODO_KEYS = {"pos_sigma_frac", "yaw_sigma_deg_per_m", "yaw_sigma_frac", "tilt_sigma_deg"}
_BATTERY_KEYS = {"capacity_wh", "charge_time_h", "idle_w", "motion_w", "reserve_frac"}
_SENSOR_MOUNT_KEYS = {"viewer_model", "sensor", "mount", "power_w", "scan_time_s", "sphere_r", "notes", "price_usd"}


class ConfigError(ValueError):
    """Raised when a config file has errors. The message lists every problem found."""


class Report:
    def __init__(self, label: str):
        self.label = label
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    @property
    def ok(self):
        return not self.errors

    def message(self):
        return f"{self.label} has {len(self.errors)} problem(s):\n" + "\n".join(f"  - {e}" for e in self.errors)

    def raise_if_errors(self):
        if self.errors:
            raise ConfigError(self.message())


# ---------------------------------------------------------------- helpers
def _load(path, rep):
    try:
        d = yaml.safe_load(Path(path).read_text())
    except OSError as e:
        rep.err(f"cannot read file: {e}")
        return None
    except yaml.YAMLError as e:
        rep.err(f"not valid YAML: {e}")
        return None
    if not isinstance(d, dict):
        rep.err("the top level must be a mapping of keys to values")
        return None
    return d


def _suggest(word, options):
    m = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.6)
    return f" (did you mean '{m[0]}'?)" if m else ""


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _num(rep, d, key, where, lo=None, hi=None, required=True, integer=False, lo_open=False):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        if required:
            rep.err(f"{where}.{key}: required")
        return None
    v = d[key]
    if not _is_num(v):
        rep.err(f"{where}.{key}: must be a number, got {v!r}")
        return None
    if integer and float(v) != int(v):
        rep.err(f"{where}.{key}: must be a whole number, got {v!r}")
        return None
    if lo is not None and (v <= lo if lo_open else v < lo):
        rep.err(f"{where}.{key}: must be {'>' if lo_open else '>='} {lo}, got {v}")
        return None
    if hi is not None and v > hi:
        rep.err(f"{where}.{key}: must be <= {hi}, got {v}")
        return None
    return v


def _mapping(rep, d, key, where, required=True):
    v = d.get(key) if isinstance(d, dict) else None
    if v is None:
        if required:
            rep.err(f"{where}.{key}: required")
        return None
    if not isinstance(v, dict):
        rep.err(f"{where}.{key}: must be a mapping")
        return None
    return v


def _unknown_keys(rep, d, allowed, where):
    for k in d:
        if k not in allowed:
            rep.warn(f"{where}: unrecognised key '{k}' is ignored{_suggest(k, allowed)}")


def _vec(rep, v, n, where):
    if v is None:
        return None
    if not (isinstance(v, (list, tuple)) and len(v) == n and all(_is_num(x) for x in v)):
        rep.err(f"{where}: must be a list of {n} numbers")
        return None
    return v


# ---------------------------------------------------------------- 3D models (rule 16)
def normalize_model(spec) -> dict | None:
    """Model spec -> {file, url, exists, scale, xyz, rpy_deg}, or None if absent/invalid."""
    if not isinstance(spec, dict) or not isinstance(spec.get("file"), str):
        return None
    f = spec["file"].replace("\\", "/")
    if f.startswith("/") or ".." in f.split("/") or re.match(r"^[A-Za-z]:", f):
        return None
    return dict(file=f, url="/models/" + f, exists=(MODELS_DIR / f).is_file(),
                scale=float(spec.get("scale", 1.0)), xyz=list(spec.get("xyz", [0, 0, 0])),
                rpy_deg=list(spec.get("rpy_deg", [0, 0, 0])))


def _check_model(rep, spec, where):
    """Validate a model entry. Returns True if usable (valid and the file exists)."""
    if spec is None:
        return False
    if not isinstance(spec, dict):
        rep.err(f"{where}.viewer_model: must be a mapping with a file entry")
        return False
    _unknown_keys(rep, spec, _MODEL_KEYS, f"{where}.viewer_model")
    f = spec.get("file")
    if not isinstance(f, str) or not f:
        rep.err(f"{where}.viewer_model.file: required (path inside assets/models/, e.g. 'my_robot/robot.urdf')")
        return False
    if normalize_model(spec) is None:
        rep.err(f"{where}.viewer_model.file: must be a relative path inside assets/models/ (no '..', no drive letters)")
        return False
    if not f.lower().endswith(MODEL_EXTS):
        rep.err(f"{where}.viewer_model.file: unsupported type; use one of {list(MODEL_EXTS)}")
        return False
    _num(rep, spec, "scale", f"{where}.viewer_model", lo=0.0, lo_open=True, required=False)
    for key in ("xyz", "rpy_deg"):
        if key in spec:
            _vec(rep, spec[key], 3, f"{where}.viewer_model.{key}")
    if not (MODELS_DIR / f).is_file():
        rep.warn(f"{where}.viewer_model.file: '{f}' not found in assets/models/; the viewer will draw a placeholder")
        return False
    return True


# ---------------------------------------------------------------- sensors
def sensor_ray_count(d) -> int | None:
    try:
        if d["type"] == "scanning":
            s = d["scanning"]
            n_az = round(s["azimuth_fov_deg"] / s["azimuth_res_deg"])
            n_el = int((s["elevation_max_deg"] - s["elevation_min_deg"]) / s["elevation_res_deg"] + 1e-9) + 1
            return int(n_az * n_el)
        if d["type"] == "depth_camera":
            return int(d["depth_camera"]["width_px"] * d["depth_camera"]["height_px"])
    except (KeyError, TypeError, ZeroDivisionError):
        pass
    return None


def check_sensor(path) -> Report:
    path = Path(path)
    rep = Report(f"sensor file {path.name}")
    d = _load(path, rep)
    if d is None:
        return rep
    _unknown_keys(rep, d, _SENSOR_KEYS, "sensor")

    name = d.get("name")
    if not isinstance(name, str) or not name:
        rep.err("name: required text")
    elif name != path.stem:
        rep.warn(f"name '{name}' differs from the file name '{path.stem}'; systems refer to sensors by file name")

    t = d.get("type")
    if t not in SENSOR_TYPES:
        rep.err(f"type: must be one of {list(SENSOR_TYPES)}, got {t!r}{_suggest(t, SENSOR_TYPES) if t else ''}")

    rng = _mapping(rep, d, "range", "sensor")
    if rng:
        lo = _num(rep, rng, "min_m", "range", lo=0.0)
        hi = _num(rep, rng, "max_m", "range", lo=0.0, lo_open=True)
        if lo is not None and hi is not None and lo >= hi:
            rep.err(f"range: min_m ({lo}) must be less than max_m ({hi})")

    if t == "scanning":
        s = _mapping(rep, d, "scanning", "sensor")
        if s:
            fov = _num(rep, s, "azimuth_fov_deg", "scanning", lo=0.0, hi=360.0, lo_open=True)
            res = _num(rep, s, "azimuth_res_deg", "scanning", lo=0.0, lo_open=True)
            if fov and res and res > fov:
                rep.err("scanning: azimuth_res_deg cannot exceed azimuth_fov_deg")
            emin = _num(rep, s, "elevation_min_deg", "scanning", lo=-90.0, hi=90.0)
            emax = _num(rep, s, "elevation_max_deg", "scanning", lo=-90.0, hi=90.0)
            _num(rep, s, "elevation_res_deg", "scanning", lo=0.0, lo_open=True)
            if emin is not None and emax is not None and emin > emax:
                rep.err(f"scanning: elevation_min_deg ({emin}) must not exceed elevation_max_deg ({emax})")
    elif t == "depth_camera":
        s = _mapping(rep, d, "depth_camera", "sensor")
        if s:
            _num(rep, s, "width_px", "depth_camera", lo=1, integer=True)
            _num(rep, s, "height_px", "depth_camera", lo=1, integer=True)
            _num(rep, s, "hfov_deg", "depth_camera", lo=0.0, hi=179.0, lo_open=True)
            _num(rep, s, "vfov_deg", "depth_camera", lo=0.0, hi=179.0, lo_open=True)

    if rep.ok:
        n = sensor_ray_count(d)
        if n is not None and n > RAYS_ERR:
            rep.err(f"{n:,} rays per scan is too many (limit {RAYS_ERR:,}); coarsen the resolution")
        elif n is not None and n > RAYS_WARN:
            rep.warn(f"{n:,} rays per scan will make simulation slow")

    noise = d.get("noise") or {}
    if not isinstance(noise, dict):
        rep.err("noise: must be a mapping")
    else:
        _unknown_keys(rep, noise, _NOISE_KEYS, "noise")
        for k in ("range_sigma_m", "range_sigma_per_m"):
            _num(rep, noise, k, "noise", lo=0.0, required=False)
        _num(rep, noise, "dropout_prob", "noise", lo=0.0, hi=1.0, required=False)
        _num(rep, noise, "max_incidence_deg", "noise", lo=0.0, hi=90.0, lo_open=True, required=False)
        _num(rep, noise, "seed", "noise", required=False, integer=True)
        if not noise:
            rep.warn("noise: no noise model given; the sensor will be ideal (rule 2 requires real noise)")
    if not d.get("datasheet"):
        rep.warn("datasheet: no link given (rule 2 requires a datasheet link for each sensor)")
    return rep


# ---------------------------------------------------------------- systems
def check_system(path, config_dir=CONFIG_DIR):
    """Returns (Report, cfg-or-None)."""
    path = Path(path)
    rep = Report(f"system file {path.name}")
    d = _load(path, rep)
    if d is None:
        return rep, None
    from . import settings as _settings          # lazy: settings imports this module
    _unknown_keys(rep, d, {"name", "autonomy", "platforms", "notes"}, "system")
    if not isinstance(d.get("name"), str):
        rep.warn("name: no system name given")

    # autonomy block
    auto = d.get("autonomy") or {}
    if not isinstance(auto, dict):
        rep.err("autonomy: must be a mapping")
        auto = {}
    allowed = set(AUTONOMY_KEYS) | set(_settings.defaults())
    for k, v in auto.items():
        if k in AUTONOMY_KEYS:
            _, lo, hi, is_int = AUTONOMY_KEYS[k]
            if isinstance(AUTONOMY_KEYS[k][0], bool):
                if not isinstance(v, bool):
                    rep.err(f"autonomy.{k}: must be true or false")
            else:
                _num(rep, auto, k, "autonomy", lo=lo, hi=hi, integer=is_int)
        elif k in _settings.defaults():
            rep.warn(f"autonomy.{k}: overridden by settings/final.yaml, so this value is not used")
        else:
            rep.warn(f"autonomy: unrecognised key '{k}' is ignored{_suggest(k, allowed)}")

    # platforms
    plats = d.get("platforms")
    if not isinstance(plats, list) or not plats:
        rep.err("platforms: must be a non-empty list")
        return rep, d
    available = sorted(p.stem for p in Path(config_dir).glob("*.yaml"))
    sensor_reports: dict[str, Report] = {}
    seen_ids, n_sensors, n_no_model = set(), 0, 0

    for i, p in enumerate(plats):
        where = f"platform #{i + 1}"
        if not isinstance(p, dict):
            rep.err(f"{where}: must be a mapping")
            continue
        pid = p.get("id")
        if not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pid or ""):
            rep.err(f"{where}.id: required; letters, digits, '_' and '-' only")
            pid = f"#{i + 1}"
        elif pid in seen_ids:
            rep.err(f"{where}.id: '{pid}' is used twice")
        seen_ids.add(pid)
        where = f"platform '{pid}'"
        _unknown_keys(rep, p, _PLATFORM_KEYS, where)

        kind = p.get("kind")
        if kind not in PLATFORM_KINDS:
            rep.err(f"{where}.kind: must be one of {list(PLATFORM_KINDS)}, got {kind!r}"
                    f"{_suggest(kind, PLATFORM_KINDS) if kind else ''}. Arms, humanoids and quadrupeds "
                    f"are not modelled yet; a gantry can use 'crane'")
        if p.get("placeholder"):
            rep.warn(f"{where}: marked placeholder (not a real product yet)")
        elif not p.get("datasheet"):
            rep.warn(f"{where}: no datasheet link (rule 1/2: real hardware with real specs)")

        if p.get("viewer_model") is not None:
            _check_model(rep, p["viewer_model"], where)
        elif not p.get("placeholder"):
            rep.warn(f"{where}: no viewer_model entry; the viewer draws a placeholder (rule 16 needs a model of the real product)")

        # home + workspace
        home, ws = _mapping(rep, p, "home", where), _mapping(rep, p, "workspace", where)
        hv = {}
        if home:
            for k in "xyz":
                hv[k] = _num(rep, home, k, f"{where}.home")
            _num(rep, home, "yaw_deg", f"{where}.home", required=False)
            _num(rep, home, "tilt_deg", f"{where}.home", required=False)
        wv = {}
        if ws:
            for k in "xyz":
                v = _vec(rep, ws.get(k), 2, f"{where}.workspace.{k}") if k in ws else None
                if k not in ws:
                    rep.err(f"{where}.workspace.{k}: required [min, max]")
                elif v is not None:
                    if v[0] > v[1]:
                        rep.err(f"{where}.workspace.{k}: min ({v[0]}) is greater than max ({v[1]})")
                    else:
                        wv[k] = v
        for k in "xyz":
            if k in hv and hv[k] is not None and k in wv and not (wv[k][0] - 1e-6 <= hv[k] <= wv[k][1] + 1e-6):
                rep.err(f"{where}: home {k}={hv[k]} lies outside workspace.{k} {wv[k]}")
        if kind == "rover" and "z" in wv and wv["z"][0] != wv["z"][1]:
            rep.err(f"{where}.workspace.z: a rover is locked to one height; use [{hv.get('z', 'z')}, {hv.get('z', 'z')}]")

        # limits, tilt, body, cable, odometry, battery
        lim = _mapping(rep, p, "limits", where)
        if lim:
            _unknown_keys(rep, lim, _LIMIT_KEYS, f"{where}.limits")
            _num(rep, lim, "v_xy", f"{where}.limits", lo=0.0, lo_open=True)
            _num(rep, lim, "a_xy", f"{where}.limits", lo=0.0, lo_open=True)
            for k in ("v_z", "a_z", "yaw_rate_dps", "yaw_accel_dps2", "tilt_rate_dps"):
                _num(rep, lim, k, f"{where}.limits", lo=0.0, lo_open=True, required=False)
        tl = p.get("tilt_limits_deg")
        if tl is not None:
            tv = _vec(rep, tl, 2, f"{where}.tilt_limits_deg")
            if tv and not (-90 <= tv[0] < tv[1] <= 90):
                rep.err(f"{where}.tilt_limits_deg: needs -90 <= min < max <= 90, got {tv}")
        body = _mapping(rep, p, "body", where)
        if body:
            _num(rep, body, "radius_m", f"{where}.body", lo=0.0, lo_open=True)
            for j, e in enumerate(body.get("extra") or []):
                if not isinstance(e, dict):
                    rep.err(f"{where}.body.extra[{j}]: must be a mapping with xyz and r")
                    continue
                _vec(rep, e.get("xyz"), 3, f"{where}.body.extra[{j}].xyz") if "xyz" in e else rep.err(f"{where}.body.extra[{j}].xyz: required")
                _num(rep, e, "r", f"{where}.body.extra[{j}]", lo=0.0, lo_open=True)
        if kind == "crane":
            cab = p.get("cable")
            if not isinstance(cab, dict):
                rep.err(f"{where}.cable: a crane needs a cable mapping with anchor_z")
            else:
                az = _num(rep, cab, "anchor_z", f"{where}.cable", lo=0.0)
                _num(rep, cab, "radius_m", f"{where}.cable", lo=0.0, lo_open=True, required=False)
                if az is not None and "z" in wv and az <= wv["z"][1]:
                    rep.err(f"{where}.cable.anchor_z ({az}) must be above the top of workspace.z ({wv['z'][1]})")
        odo = p.get("odometry") or {}
        if not isinstance(odo, dict):
            rep.err(f"{where}.odometry: must be a mapping")
        else:
            _unknown_keys(rep, odo, _ODO_KEYS, f"{where}.odometry")
            for k in odo:
                if k in _ODO_KEYS:
                    _num(rep, odo, k, f"{where}.odometry", lo=0.0)
            if not odo:
                rep.warn(f"{where}.odometry: no noise given; dead reckoning will be perfect (rule 8 expects noisy odometry)")
        if "battery" not in p:
            rep.warn(f"{where}.battery: not given; set it to null for a mains-powered platform (rule 3)")
        elif p["battery"] is not None:
            b = p["battery"]
            if not isinstance(b, dict):
                rep.err(f"{where}.battery: must be null or a mapping")
            else:
                _unknown_keys(rep, b, _BATTERY_KEYS, f"{where}.battery")
                _num(rep, b, "capacity_wh", f"{where}.battery", lo=0.0, lo_open=True)
                _num(rep, b, "charge_time_h", f"{where}.battery", lo=0.0, lo_open=True)
                _num(rep, b, "idle_w", f"{where}.battery", lo=0.0)
                _num(rep, b, "motion_w", f"{where}.battery", lo=0.0)
                _num(rep, b, "reserve_frac", f"{where}.battery", lo=0.0, hi=0.95, required=False)

        # sensors
        sens = p.get("sensors")
        if not isinstance(sens, list) or not sens:
            rep.err(f"{where}.sensors: must list at least one mounted sensor")
            continue
        for j, s in enumerate(sens):
            sw = f"{where}.sensors[{j}]"
            if not isinstance(s, dict):
                rep.err(f"{sw}: must be a mapping")
                continue
            n_sensors += 1
            _unknown_keys(rep, s, _SENSOR_MOUNT_KEYS, sw)
            if s.get("viewer_model") is not None:
                _check_model(rep, s["viewer_model"], sw)
            else:
                n_no_model += 1
            ref = s.get("sensor")
            if not isinstance(ref, str):
                rep.err(f"{sw}.sensor: required (the file name in configs/ without .yaml)")
            elif ref not in available:
                rep.err(f"{sw}.sensor: '{ref}' not found in {Path(config_dir).name}/{_suggest(ref, available)}; "
                        f"available: {available}")
            else:
                if ref not in sensor_reports:
                    sensor_reports[ref] = check_sensor(Path(config_dir) / f"{ref}.yaml")
                if not sensor_reports[ref].ok:
                    rep.err(f"{sw}.sensor: '{ref}' has errors (run: python -m simulator.validate configs/{ref}.yaml)")
            m = s.get("mount") or {}
            if not isinstance(m, dict):
                rep.err(f"{sw}.mount: must be a mapping")
            else:
                for key, n in (("xyz", 3), ("rpy_deg", 3)):
                    if key in m:
                        _vec(rep, m[key], n, f"{sw}.mount.{key}")
            _num(rep, s, "power_w", sw, lo=0.0, required=False)
            _num(rep, s, "scan_time_s", sw, lo=0.0, lo_open=True, required=False)
            _num(rep, s, "sphere_r", sw, lo=0.0, lo_open=True, required=False)

    if n_no_model:
        rep.warn(f"{n_no_model} of {n_sensors} mounted sensors have no viewer_model entry; the viewer shows their "
                 f"field of view only (rule 16 asks for a model of each real sensor)")
    if n_sensors > MAX_SENSORS:
        rep.err(f"{n_sensors} perception sensors are mounted; rule 4 allows at most {MAX_SENSORS}")
    for ref, sr in sensor_reports.items():
        rep.warnings += [f"sensor '{ref}': {w}" for w in sr.warnings]
    return rep, d


# ---------------------------------------------------------------- CLI
def _print(rep: Report):
    print(f"{'OK  ' if rep.ok else 'FAIL'} {rep.label}")
    for e in rep.errors:
        print(f"      error:   {e}")
    for w in rep.warnings:
        print(f"      warning: {w}")


def main(argv=None):
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        paths = sorted(CONFIG_DIR.glob("*.yaml")) + sorted(SYSTEMS_DIR.glob("*.yaml"))
    bad = 0
    for p in paths:
        try:
            raw = yaml.safe_load(p.read_text())
        except (OSError, yaml.YAMLError):
            raw = None
        is_system = (isinstance(raw, dict) and "platforms" in raw) or p.resolve().parent.name == SYSTEMS_DIR.name
        rep = check_system(p)[0] if is_system else check_sensor(p)
        _print(rep)
        bad += not rep.ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
