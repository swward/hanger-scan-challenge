"""Why does the mission stop early? Runs one object and prints, per platform, how many views it
took, whether its scans localized, and where candidate viewpoints were rejected.

    python tools/diagnose_planner.py horse            # name from tools/benchmark_suite.yaml
    python tools/diagnose_planner.py peterbilt --set voxel_m=0.25
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
ap.add_argument("--max-views", type=int, default=None)
ap.add_argument("--system", default=None)
a = ap.parse_args()

from benchmark import _coerce, _hangar            # noqa: E402  (tools/ is on sys.path when run as a script)
from simulator.mission import run                 # noqa: E402

o = next(x for x in yaml.safe_load((ROOT / "tools/benchmark_suite.yaml").read_text())["objects"] if x["name"] == a.name)
out = ROOT / "runs" / "diag" / a.name
ov = {k: _coerce(v) for k, v in (s.split("=", 1) for s in a.set)}
s = run(str(_hangar()), str(ROOT / "assets" / o["file"]), a.system, str(out), object_units=o.get("units", "m"),
        max_views=a.max_views, verbose=False, overrides=ov or None, fit_length_m=o.get("fit_length_m"))
log = json.loads((out / "run_log.json").read_text())
print(f"\n{a.name}: coverage@100mm {s['metrics']['coverage_at_m']['0.1'] * 100:.1f}%, {s['views']} views, "
      f"stop: {s['stop_reason'][:60]}")
print("views chosen per platform:", dict(Counter(d["platform"] for d in log["decisions"])))
print("phase per view:", "".join(d["phase"][0] for d in log["decisions"]))
print("frontier voxels per view:", [d["frontier"] for d in log["decisions"]][:25])
for pid in sorted({x["platform"] for x in log["scans"]}):
    sc = [x for x in log["scans"] if x["platform"] == pid]
    loc = sum(bool(x.get("localized")) for x in sc)
    unc = sum(bool(x.get("uncertain")) for x in sc)
    objn = sum(x.get("n_object_points", 0) for x in sc)
    fit = [x["loc_fitness"] for x in sc if "loc_fitness" in x]
    print(f"{pid:10s} scans {len(sc):3d}  localized {loc:3d}  too-uncertain-to-map {unc:3d}  "
          f"object points {objn:7d}  median loc fitness {sorted(fit)[len(fit) // 2] if fit else float('nan'):.2f}")
print("final candidate funnel:", s["stop_reason"].split("no reachable view with information gain")[-1].strip()
      or "(stopped for another reason)")
