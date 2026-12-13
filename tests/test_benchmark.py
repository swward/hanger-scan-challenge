"""The benchmark suite must point at real files and run end to end on a small case."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_suite_entries_are_well_formed():
    suite = yaml.safe_load((ROOT / "tools/benchmark_suite.yaml").read_text())
    names = [o["name"] for o in suite["objects"]]
    assert len(names) == len(set(names)) >= 2
    for o in suite["objects"]:
        assert set(o) <= {"name", "file", "units", "fit_length_m", "note"}
        assert o.get("units", "m") in ("m", "mm", "cm", "in")


def test_benchmark_runs_and_reports(tmp_path):
    label = "pytest_tmp"
    r = subprocess.run([sys.executable, "tools/benchmark.py", "run", label, "--only", "aircraft",
                        "--max-views", "3"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    d = json.loads((ROOT / "runs/bench" / label / "results.json").read_text())
    row = d["rows"][0]
    assert row["status"] == "ok" and 0 <= row["coverage_100mm"] <= 1 and row["views"] <= 3
    assert "scoreboard mean" in r.stdout
    import shutil
    shutil.rmtree(ROOT / "runs/bench" / label, ignore_errors=True)
