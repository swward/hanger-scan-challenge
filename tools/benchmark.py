"""Run the whole mission over a suite of objects and report mean/spread, so no change is judged on
one object (the real test uses a variety of models).

    python tools/benchmark.py run baseline                    # every object in the suite
    python tools/benchmark.py run staged --set strategy=staged   # override autonomy settings
    python tools/benchmark.py run quick --only aircraft,horse --max-views 15
    python tools/benchmark.py table baseline
    python tools/benchmark.py compare baseline staged

Results: runs/bench/<label>/results.json (plus each run's full output folder).
Coverage is measured at 100 mm, the scoreboard's tolerance. Pose estimates come from the system's
own localization, never ground truth (ground truth is only used to score).
"""
import argparse
import json
import statistics as st
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SUITE = ROOT / "tools" / "benchmark_suite.yaml"
BENCH = ROOT / "runs" / "bench"


def _hangar():
    p = ROOT / "assets" / "hangar.stl"
    return p if p.exists() else ROOT / "assets" / "hangar_standin.stl"


def _coerce(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def run_one(job):
    """One object, in its own process (keeps Open3D/Embree state and memory isolated)."""
    from simulator.mission import run
    o, label, kw = job["obj"], job["label"], job["kw"]
    out = BENCH / label / o["name"]
    t0 = time.time()
    try:
        s = run(str(_hangar()), str(ROOT / "assets" / o["file"]), kw["system"], str(out),
                object_units=o.get("units", "m"), seed=kw["seed"], max_views=kw["max_views"],
                verbose=False, overrides=kw["overrides"] or None, fit_length_m=o.get("fit_length_m"))
        m = s["metrics"]
        return dict(name=o["name"], status="ok", views=s["views"], stop=s["stop_reason"].split(" {")[0],
                    time_min=s["mission_time_s"] / 60, wall_s=time.time() - t0,
                    coverage_100mm=m.get("coverage_at_m", {}).get("0.1", m.get("coverage_fraction", 0.0)),
                    coverage_50mm=m.get("coverage_at_m", {}).get("0.05"),
                    rmse_mm=m.get("rmse_point_to_surface_m", float("nan")) * 1000,
                    clutter=m.get("clutter_fraction_gt_0.3m"), n_points=m.get("n_points", 0),
                    collisions=s["n_collisions"], collisions_with_object=s["collisions_with_object"],
                    pose_err_mm=s["pose_error_m"]["mean"] * 1000 if s.get("pose_error_m") else None,
                    warnings=[w for w in s["warnings"] if "placeholder" not in w and "datasheet" not in w
                              and "viewer_model" not in w])
    except Exception as e:                                       # a failed object is a result, not a crash
        return dict(name=o["name"], status="error", error=f"{type(e).__name__}: {e}",
                    trace=traceback.format_exc(limit=3), coverage_100mm=0.0, wall_s=time.time() - t0)


def _stats(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None and r["status"] == "ok"]
    return (st.mean(v), st.pstdev(v)) if v else (float("nan"), float("nan"))


def table(label):
    d = json.loads((BENCH / label / "results.json").read_text())
    rows, ref = d["rows"], d["reference"]
    print(f"\n{label}  (system: {d['system']}, seed {d['seed']}, overrides: {d['overrides'] or 'none'})")
    print(f"{'object':<12}{'cov@100mm':>10}{'RMSE mm':>9}{'time min':>10}{'views':>7}{'coll':>6}  stop / note")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['name']:<12}{'-':>10}{'-':>9}{'-':>10}{'-':>7}{'-':>6}  ERROR {r['error'][:70]}")
            continue
        print(f"{r['name']:<12}{r['coverage_100mm'] * 100:>9.1f}%{r['rmse_mm']:>9.1f}{r['time_min']:>10.1f}"
              f"{r['views']:>7}{r['collisions']:>6}  {r['stop']}")
    for k, lab, scale in (("coverage_100mm", "coverage", 100), ("rmse_mm", "RMSE mm", 1), ("time_min", "time min", 1)):
        m, sd = _stats(rows, k)
        print(f"  mean {lab:<9}{m * scale:>8.1f}   sd {sd * scale:>6.1f}")
    print(f"  scoreboard mean: coverage {ref['coverage_100mm'] * 100:.1f}%, RMSE {ref['rmse_mm']} mm, "
          f"time {ref['time_min']} min   (failed/unscored objects count as 0% coverage)")


def compare(a, b):
    ra = {r["name"]: r for r in json.loads((BENCH / a / "results.json").read_text())["rows"]}
    rb = {r["name"]: r for r in json.loads((BENCH / b / "results.json").read_text())["rows"]}
    print(f"\n{'object':<12}{'cov ' + a:>14}{'cov ' + b:>14}{'Δ':>8}{'time ' + a:>13}{'time ' + b:>13}")
    for n in ra:
        if n not in rb:
            continue
        x, y = ra[n], rb[n]
        f = lambda r, k, s=1, w="": f"{r[k] * s:.1f}" if r.get(k) is not None and r["status"] == "ok" else "-"
        d = (y["coverage_100mm"] - x["coverage_100mm"]) * 100
        print(f"{n:<12}{f(x, 'coverage_100mm', 100):>13}%{f(y, 'coverage_100mm', 100):>13}%{d:>+8.1f}"
              f"{f(x, 'time_min'):>13}{f(y, 'time_min'):>13}")
    for lab, d in ((a, ra), (b, rb)):
        m, sd = _stats(list(d.values()), "coverage_100mm")
        print(f"  {lab}: mean coverage {m * 100:.1f}%  sd {sd * 100:.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("label")
    r.add_argument("--only", default=None, help="comma-separated object names")
    r.add_argument("--system", default=None); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-views", type=int, default=None)
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an autonomy setting")
    r.add_argument("--jobs", type=int, default=1, help="objects in parallel (memory heavy)")
    t = sub.add_parser("table"); t.add_argument("label")
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "table":
        return table(a.label)
    if a.cmd == "compare":
        return compare(a.a, a.b)

    suite = yaml.safe_load(SUITE.read_text())
    objs = suite["objects"]
    if a.only:
        want = a.only.split(",")
        missing = set(want) - {o["name"] for o in objs}
        if missing:
            raise SystemExit(f"unknown objects {sorted(missing)}; suite has {[o['name'] for o in objs]}")
        objs = [o for o in objs if o["name"] in want]
    absent = [o["file"] for o in objs if not (ROOT / "assets" / o["file"]).exists()]
    if absent:
        raise SystemExit(f"missing files in assets/: {absent}")
    overrides = {k: _coerce(v) for k, v in (s.split("=", 1) for s in a.set)}
    kw = dict(system=a.system, seed=a.seed, max_views=a.max_views, overrides=overrides)
    jobs = [dict(obj=o, label=a.label, kw=kw) for o in objs]
    (BENCH / a.label).mkdir(parents=True, exist_ok=True)
    print(f"running {len(jobs)} objects -> runs/bench/{a.label}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for row in ex.map(run_one, jobs):
            print(f"  {row['name']:<12}", f"{row['coverage_100mm'] * 100:5.1f}%" if row["status"] == "ok" else row["error"][:80],
                  f"{row.get('wall_s', 0):.0f}s", flush=True)
            rows.append(row)
    from simulator.mission import load_system
    sysname = load_system(a.system or __import__("simulator.settings", fromlist=["x"]).load_final()["system"])[0]["name"]
    (BENCH / a.label / "results.json").write_text(json.dumps(
        dict(label=a.label, system=sysname, seed=a.seed, overrides=overrides, max_views=a.max_views,
             reference=suite["reference"], rows=rows), indent=1))
    table(a.label)


if __name__ == "__main__":
    main()
