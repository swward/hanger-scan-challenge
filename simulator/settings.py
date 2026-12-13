"""Tunable pipeline settings: schema, validation, and the saved 'final' settings file.

Precedence when a mission runs:
    systems/<system>.yaml  ->  settings/final.yaml  ->  per-run overrides (dev page only)

The final-submission page never accepts overrides: it always runs settings/final.yaml
(rule 10: no per-object tuning). The development page can try any valid combination and
save the best one back to settings/final.yaml.
"""
from __future__ import annotations

import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FINAL_PATH = ROOT / "settings" / "final.yaml"

SYSTEMS_DIR = ROOT / "systems"


def list_systems() -> list[str]:
    """Names (file stems) of the system files in systems/."""
    return sorted(f.stem for f in SYSTEMS_DIR.glob("*.yaml"))


FILTER_NAMES = ["raw", "radius_outlier", "persist", "cluster", "persist+cluster"]

SCHEMA = [
    dict(key="system", type="enum", options=[], default="example_system",
         group="Hardware", label="Robot system",
         help="Which file in systems/ to run. Options are read from that folder; the config is validated on selection."),
    dict(key="final_filter", type="enum", options=FILTER_NAMES, default="cluster",
         group="Output filter", label="Filter applied to the output cloud",
         help="raw = no filtering. cluster is the best coverage/cleanliness tradeoff on the stand-in tests."),
    dict(key="persist_min_scans", type="int", min=2, max=10, default=2,
         group="Output filter", label="Persistence: min distinct scans",
         help="Keep points only in 0.5 m cells seen by at least this many scans."),
    dict(key="cluster_eps_m", type="float", min=0.2, max=3.0, step=0.1, default=1.0,
         group="Output filter", label="Cluster: neighbour distance (m)",
         help="Large on purpose so sparse far-range surface stays connected."),
    dict(key="cluster_min_points", type="int", min=20, max=5000, default=300,
         group="Output filter", label="Cluster: min cluster size (points)",
         help="Clusters smaller than this are dropped as floating stragglers."),
    dict(key="radius_outlier_radius_m", type="float", min=0.05, max=2.0, step=0.05, default=0.3,
         group="Output filter", label="Radius outlier: radius (m)",
         help="Density-sensitive; removes real sparse surface too."),
    dict(key="radius_outlier_nb_points", type="int", min=2, max=100, default=10,
         group="Output filter", label="Radius outlier: min neighbours",
         help="Points with fewer neighbours inside the radius are dropped."),
    dict(key="tau_object_m", type="float", min=0.1, max=2.0, step=0.05, default=0.5,
         group="Pipeline", label="Object label threshold (m)",
         help="Scan points farther than this from the hangar STL are labelled object."),
    dict(key="stitch_refine", type="bool", default=False,
         group="Pipeline", label="Refine scan-to-model registration",
         help="Extra ICP of each scan against the growing object cloud. Off by default: with accurate "
              "localization it slid scans along smooth surfaces and added ~12% clutter in tests."),
]
_BY_KEY = {s["key"]: s for s in SCHEMA}


def _options(s):
    return list_systems() if s["key"] == "system" else s.get("options")


def schema() -> list[dict]:
    """SCHEMA with dynamic enum options filled in (what the dev page receives)."""
    return [{**s, "options": _options(s)} if s["type"] == "enum" else dict(s) for s in SCHEMA]


def defaults() -> dict:
    return {s["key"]: s["default"] for s in SCHEMA}


def validate(d: dict) -> dict:
    """Return a cleaned copy of d (only known keys, coerced types). Raises ValueError."""
    if not isinstance(d, dict):
        raise ValueError("settings must be an object")
    out, errors = {}, []
    for k, v in d.items():
        s = _BY_KEY.get(k)
        if s is None:
            errors.append(f"unknown setting '{k}'")
            continue
        try:
            if s["type"] == "enum":
                if v not in _options(s):
                    raise ValueError(f"must be one of {_options(s)}")
            elif s["type"] == "bool":
                if not isinstance(v, bool):
                    raise ValueError("must be true or false")
            else:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError("must be a number")
                if s["type"] == "int":
                    if float(v) != int(v):
                        raise ValueError("must be a whole number")
                    v = int(v)
                else:
                    v = float(v)
                if not (s["min"] <= v <= s["max"]):
                    raise ValueError(f"must be between {s['min']} and {s['max']}")
        except ValueError as e:
            errors.append(f"{k}: {e}")
            continue
        out[k] = v
    if errors:
        raise ValueError("; ".join(errors))
    return out


def load_final(path: Path | None = None) -> dict:
    """Defaults overlaid with the saved final settings (if the file exists)."""
    p = Path(path or FINAL_PATH)
    cfg = defaults()
    if p.exists():
        saved = yaml.safe_load(p.read_text()) or {}
        cfg.update(validate(saved))
    return cfg


def save_final(d: dict, path: Path | None = None) -> dict:
    """Merge validated settings into the final file and write it."""
    p = Path(path or FINAL_PATH)
    merged = load_final(p)
    merged.update(validate(d))
    p.parent.mkdir(parents=True, exist_ok=True)
    header = ("# FINAL submission settings. Used by the final page and by any run that does not\n"
              "# pass overrides. Edit via the dev page ('Save as final') or by hand.\n"
              f"# last saved: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    p.write_text(header + yaml.safe_dump(merged, sort_keys=False))
    return merged
