"""Do the smoke tests genuinely fail when something is broken? Run from the project folder:
    python evidence/break_check.py
Builds two deliberately broken copies of the artefact in a temporary folder and runs the same tests on each."""
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
good = joblib.load(ROOT / "artefact" / "model.joblib")
tmp = Path(tempfile.mkdtemp())

# Break 1: the scaler "not saved". The fitted StandardScaler for the 11 standard numeric columns is reset to
# mean 0 and scale 1, which is what a predictor rebuilt without its fitted scaler would use.
b1 = copy.deepcopy(good)
scaler = b1["model"].named_steps["pre"].named_transformers_["standard"].steps[-1][1]
scaler.mean_, scaler.scale_ = np.zeros_like(scaler.mean_), np.ones_like(scaler.scale_)
joblib.dump(b1, tmp / "broken_scaler.joblib")

# Break 2: the class ordering lost. The two class names are swapped.
b2 = copy.deepcopy(good)
b2["classes"] = b2["classes"][::-1]
joblib.dump(b2, tmp / "broken_classes.joblib")

for name, path in [("scaler reset, as if not saved", tmp / "broken_scaler.joblib"),
                   ("class names swapped", tmp / "broken_classes.joblib")]:
    print(f"=== python test_service.py --model <artefact with {name}>")
    out = subprocess.run([sys.executable, str(ROOT / "test_service.py"), "--model", str(path)],
                         capture_output=True, text=True)
    print("\n".join(l for l in out.stdout.splitlines() if l.startswith(("FAIL", "PASS")) or "checks passed" in l))
    print(f"(exit code {out.returncode})\n")
