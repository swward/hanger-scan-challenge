"""Build the hangar reference cloud into .cache/ (run during the Docker build, or by hand)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import time  # noqa: E402

import trimesh  # noqa: E402

from app.main import _hangar_path  # noqa: E402
from simulator.autonomy import HangarLocalizer  # noqa: E402

p = _hangar_path()
t = time.time()
HangarLocalizer(trimesh.load(str(p), force="mesh"))
print(f"hangar reference cloud ready for {p.name} ({time.time() - t:.1f}s)")
