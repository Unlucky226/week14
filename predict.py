"""
Command-line predictor.

    python predict.py --input examples/one_row.json        # one row (a JSON object)
    python predict.py --input examples/batch_100.json      # a batch (a JSON list of objects)

Prints one JSON result per line, in input order. A row that breaks the contract prints {"row": i, "error": ...}
instead of a prediction, and the exit code is 1 if any row was rejected. No traceback is ever shown for bad input.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from service import DEFAULT_ARTEFACT, load_bundle, predict_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score loan applications: probability of grade D-G")
    parser.add_argument("--input", required=True, help="JSON file holding one row (an object) or a list of rows")
    parser.add_argument("--model", default=str(DEFAULT_ARTEFACT), help="path to model.joblib")
    args = parser.parse_args(argv)

    try:
        payload = json.loads(Path(args.input).read_text())
    except FileNotFoundError:
        print(json.dumps({"error": f"input file not found: {args.input}"}))
        return 2
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": f"input is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"}))
        return 2
    try:
        bundle = load_bundle(args.model)
    except (FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2

    rows = payload if isinstance(payload, list) else [payload]
    results = predict_rows(bundle, rows)
    try:
        for r in results:
            print(json.dumps(r), flush=True)
    except BrokenPipeError:                      # e.g. piped into head: the reader stopped, not an error of ours
        sys.stdout = open(os.devnull, "w")
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
