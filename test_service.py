"""
Smoke tests. One command:   python test_service.py            (or: python test_service.py --model other.joblib)
Prints PASS/FAIL per check and exits non-zero if any check fails.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--model", default=str(HERE / "artefact" / "model.joblib"))
ARTEFACT = Path(parser.parse_args().model).resolve()

from service import InvalidInput, load_bundle, predict_rows, validate   # noqa: E402

RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))

expected = json.loads((HERE / "artefact" / "expected_predictions.json").read_text())
batch = json.loads((HERE / "examples" / "batch_100.json").read_text())
good = expected["inputs"][0]

# 1. the artefact loads, and carries everything needed to rebuild the predictor
bundle = load_bundle(ARTEFACT)
needed = ["model", "columns", "contract", "classes", "threshold", "calibration_note", "metrics", "split", "seed", "versions"]
check("1. artefact loads and is complete", all(k in bundle for k in needed) and len(bundle["version"]) == 12,
      f"version {bundle['version']}, {len(bundle['columns'])} columns")

# 2. a FRESH process, which cannot see the training code, reproduces the stored predictions exactly
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(HERE / "service.py", tmp)
    os.makedirs(Path(tmp) / "artefact")
    shutil.copy(ARTEFACT, Path(tmp) / "artefact" / "model.joblib")
    shutil.copy(HERE / "artefact" / "expected_predictions.json", Path(tmp) / "artefact")
    script = (
        "import json, sys\n"
        "from service import load_bundle, predict_rows\n"
        "e = json.load(open('artefact/expected_predictions.json'))\n"
        "r = predict_rows(load_bundle('artefact/model.joblib'), e['inputs'])\n"
        "got = [x.get('probability_high_risk') for x in r]\n"
        "labels = [x.get('label') for x in r]\n"
        "assert 'pipeline' not in sys.modules and 'common' not in sys.modules, 'training code was imported'\n"
        "print(json.dumps({'same': got == e['probability_high_risk'] and labels == e['label'], 'n': len(got)}))\n")
    proc = subprocess.run([sys.executable, "-c", script], cwd=tmp, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": ""})
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        out = {"same": False, "n": 0}
    check("2. fresh process, no training code, reproduces 10 stored probabilities and labels exactly",
          proc.returncode == 0 and out["same"], f"{out['n']} rows" if proc.returncode == 0 else proc.stderr.strip()[-200:])

# 3. a stored known input gives its stored expected output (in this process too)
r = predict_rows(bundle, [good])[0]
check("3. known input -> stored expected output (probability and readable label)",
      r.get("probability_high_risk") == expected["probability_high_risk"][0] and r.get("label") == expected["label"][0],
      f"{r.get('label')}, p = {r.get('probability_high_risk')}")

# 4-8. the five kinds of invalid input, each handled as documented
def rejected(row, words):
    try:
        validate(bundle, row)
        return False, "accepted"
    except InvalidInput as exc:
        return words in str(exc), str(exc)[:90]

ok, msg = rejected({k: v for k, v in good.items() if k != "annual_income"}, "missing required field")
check("4. missing required field -> rejected with a message", ok, msg)
ok, msg = rejected({**good, "loan_amount": "fifteen thousand"}, "must be a number")
check("5. wrong type -> rejected with a message", ok, msg)
res = predict_rows(bundle, [{**good, "annual_income": 25_000_000}])[0]
check("6. out of training range -> clipped, flagged, still predicted",
      "error" not in res and res["imputed_or_clipped"] and any("clipped" in f for f in res["flags"]), res.get("flags"))
ok, msg = rejected({**good, "homeownership": "BOAT"}, "not an allowed value")
res_state = predict_rows(bundle, [{**good, "state": "PR"}])[0]
check("7. unseen category -> rejected (homeownership); unseen state accepted and flagged",
      ok and res_state.get("imputed_or_clipped") and any("not seen in training" in f for f in res_state["flags"]), msg)
ok, msg = rejected({**good, "annual_income": float("nan")}, "is missing")
res_imputed = predict_rows(bundle, [{**good, "emp_length": float("nan")}])[0]
res_design = predict_rows(bundle, [{**good, "months_since_last_delinq": float("nan")}])[0]
check("8. NaN -> rejected if never missing in training; imputed and flagged (emp_length); "
      "accepted unflagged where null has a meaning (never delinquent)",
      ok and res_imputed.get("imputed_or_clipped") and any("emp_length" in f for f in res_imputed["flags"])
      and "months_since_last_delinq" in res_design.get("null_by_design", [])
      and not any("months_since_last_delinq" in f for f in res_design["flags"]), msg)

# 9. a batch of 100 returns 100 predictions in the right order
out = predict_rows(bundle, batch)
singles = [predict_rows(bundle, [row])[0]["probability_high_risk"] for row in batch]
check("9. batch of 100 -> 100 predictions, same order as one at a time",
      len(out) == 100 and [o["row"] for o in out] == list(range(100)) and
      [o["probability_high_risk"] for o in out] == singles)

# 10. probabilities are valid and sum to 1
check("10. probabilities lie in [0, 1] and sum to 1",
      all(0 <= o["probability_high_risk"] <= 1 and abs(sum(o["probabilities"].values()) - 1) < 1e-12 for o in out))

# 11. the command-line tool: works on one row and a batch, refuses bad input with JSON and no traceback
one = subprocess.run([sys.executable, str(HERE / "predict.py"), "--input", str(HERE / "examples" / "one_row.json"),
                      "--model", str(ARTEFACT)], capture_output=True, text=True)
many = subprocess.run([sys.executable, str(HERE / "predict.py"), "--input", str(HERE / "examples" / "batch_100.json"),
                       "--model", str(ARTEFACT)], capture_output=True, text=True)
bad = subprocess.run([sys.executable, str(HERE / "predict.py"), "--input", str(HERE / "examples" / "bad_wrong_type.json"),
                      "--model", str(ARTEFACT)], capture_output=True, text=True)
check("11. CLI: one row and a batch of 100 succeed; bad input exits 1 with a JSON error and no traceback",
      one.returncode == 0 and len(many.stdout.strip().splitlines()) == 100 and bad.returncode == 1
      and "error" in bad.stdout and "Traceback" not in bad.stdout + bad.stderr)

print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed.")
sys.exit(0 if all(RESULTS) else 1)
