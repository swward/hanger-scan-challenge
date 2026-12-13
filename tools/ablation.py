"""Compare output filters / localization gates on the stand-in (or real) assets.

    python tools/ablation.py <config-name>      # run one config, append to runs/ablation.json
    python tools/ablation.py --table            # print the comparison table
Configs are defined in CONFIGS below.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "ablation.json"

CONFIGS = {
    "baseline": {},
    "no_refine": {"stitch_refine": False},
    # NOTE: an obj_gate_* quality gate was tried and dropped: registration fitness/rmse/shift
    # did not discriminate well-localized from badly-localized scans (see docs/ablation notes).
}


def table():
    data = json.loads(OUT.read_text())
    print(f"{'config':<10}{'filter':<17}{'points':>9}{'coverage':>10}{'clutter':>9}{'RMSE mm':>9}{'views':>7}")
    for cfg, d in data.items():
        for name, q in d["variants"].items():
            print(f"{cfg:<10}{name:<17}{q.get('n_points', 0):>9}"
                  f"{q.get('coverage_fraction', 0) * 100:>9.1f}%"
                  f"{q.get('clutter_fraction_gt_0.3m', 0) * 100:>8.1f}%"
                  f"{q.get('rmse_point_to_surface_m', 0) * 1000:>9.0f}{d['views']:>7}")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--table":
        table()
        sys.exit()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(CONFIGS))
    ap.add_argument("--system", default=None, help="system name or path (default: saved final setting)")
    ap.add_argument("--hangar", default=str(ROOT / "assets/hangar_standin.stl"))
    ap.add_argument("--object", default=str(ROOT / "assets/aircraft_standin.stl"))
    ap.add_argument("--object-units", default="m")
    a = ap.parse_args()
    name = a.name
    from simulator.mission import run
    s = run(a.hangar, a.object, a.system, str(ROOT / "runs" / f"abl_{name}"), object_units=a.object_units,
            overrides=CONFIGS[name], verbose=False, compare_filters=True)
    log = json.loads((ROOT / "runs" / f"abl_{name}" / "run_log.json").read_text())
    gated = sum(bool(x.get("gated_out")) for x in log["scans"])
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[name] = dict(variants=s["filter_ablation"], views=s["views"], gated=gated,
                      stop=s["stop_reason"].split(" {")[0], collisions=s["n_collisions"])
    OUT.write_text(json.dumps(data, indent=1))
    print(name, "done:", data[name]["stop"], "views", s["views"], "gated scans", gated)
