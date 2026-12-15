"""
The serving core: load the artefact, validate each row against the contract, predict, answer honestly.
It imports nothing from the training code; everything it needs is inside artefact/model.joblib.

    from service import load_bundle, predict_rows
    bundle = load_bundle()                     # artefact/model.joblib by default
    results = predict_rows(bundle, [row1, row2, ...])

Each result is either a prediction or {"row": i, "error": "..."}, in the same order as the input rows.
"""
import hashlib
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

DEFAULT_ARTEFACT = Path(__file__).resolve().parent / "artefact" / "model.joblib"


class InvalidInput(ValueError):
    """A row that breaks the contract. The message is meant for the caller, not a developer."""


def load_bundle(path=DEFAULT_ARTEFACT):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model artefact not found: {path}")
    bundle = joblib.load(path)
    for key in ("model", "columns", "contract", "classes", "threshold", "calibration_note", "versions"):
        if key not in bundle:
            raise ValueError(f"artefact is incomplete: no '{key}'")
    # hashing the file lets every response name the exact artefact that served it
    bundle["version"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    trained_with = bundle["versions"]["scikit-learn"]
    bundle["environment_warning"] = (None if sklearn.__version__ == trained_with else
                                     f"scikit-learn {sklearn.__version__} is installed but the model was saved "
                                     f"with {trained_with}; install requirements.txt")
    return bundle


def _is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value)) or \
        (isinstance(value, str) and value.strip().lower() in ("nan", "null", ""))


def validate(bundle, row):
    """Check one row against the contract. Returns (clean values, flags, nulls-by-design). Raises InvalidInput.
    flags lists everything the service or the model had to fill in or change: clipping, imputation, unseen state."""
    if not isinstance(row, dict):
        raise InvalidInput(f"each row must be a JSON object of field: value pairs, got {type(row).__name__}")
    columns, contract = bundle["columns"], bundle["contract"]
    missing = [c for c in columns if c not in row]
    if missing:
        raise InvalidInput(f"missing required field(s): {missing}. Send every field; use null where a value "
                           f"does not apply and the contract allows it")
    unexpected = [c for c in row if c not in contract]
    if unexpected:
        raise InvalidInput(f"unexpected field(s): {unexpected}")

    clean, flags, by_design = {}, [], []
    for c in columns:
        spec, value = contract[c], row[c]
        if _is_missing(value):
            if not spec["nullable"]:
                raise InvalidInput(f"{c} is missing (null or NaN) but is required; the model never saw it missing")
            clean[c] = np.nan
            joint_field = c.endswith("_joint")
            if spec.get("null_means") and not (joint_field and row.get("application_type") == "joint"):
                by_design.append(c)                    # a null with a documented meaning: information, not a gap
            else:
                flags.append(f"{c} is missing; the model imputes it (as it did for the few such training rows)")
            continue

        if spec["kind"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidInput(f"{c} must be a number ({spec['units']}), got {value!r}")
            if not math.isfinite(value):
                raise InvalidInput(f"{c} must be finite, got {value}")
            if spec["integer"] and float(value) != int(value):
                raise InvalidInput(f"{c} must be a whole number, got {value}")
            if "allowed" in spec and value not in spec["allowed"]:
                raise InvalidInput(f"{c} must be one of {spec['allowed']}, got {value}")
            value = float(value)
            if value < spec["min"] or value > spec["max"]:
                clipped = min(max(value, spec["min"]), spec["max"])
                flags.append(f"{c} = {value:g} is outside the training range {spec['min']:g} to {spec['max']:g}; "
                             f"clipped to {clipped:g}")
                value = clipped
            clean[c] = value
        else:
            if not isinstance(value, str):
                raise InvalidInput(f"{c} must be text, one of {spec['allowed']}, got {value!r}")
            if value not in spec["allowed"]:
                if spec.get("unseen") == "accept_as_other":
                    flags.append(f"{c} = {value!r} was not seen in training; treated as one of the rare values")
                else:
                    raise InvalidInput(f"{c} = {value!r} is not an allowed value; allowed: {spec['allowed']}")
            clean[c] = value
    return clean, flags, by_design


def predict_rows(bundle, rows):
    """Validate every row, predict all the valid ones in one call, return results in input order."""
    results, valid, valid_at = [None] * len(rows), [], []
    for i, row in enumerate(rows):
        try:
            clean, flags, by_design = validate(bundle, row)
            valid.append(clean)
            valid_at.append((i, flags, by_design))
        except InvalidInput as exc:
            results[i] = {"row": i, "error": str(exc)}
    if valid:
        frame = pd.DataFrame(valid, columns=bundle["columns"])
        for c in bundle["columns"]:
            frame[c] = frame[c].astype(float) if bundle["contract"][c]["kind"] == "number" else frame[c].astype(object)
        p_high = bundle["model"].predict_proba(frame)[:, 1]
        for (i, flags, by_design), p in zip(valid_at, p_high):
            p = float(p)
            high = p >= bundle["threshold"]
            results[i] = {
                "row": i,
                "label": bundle["classes"][int(high)],
                "action": bundle["decision"]["at_or_above" if high else "below"],
                "probability_high_risk": p,
                "probabilities": {bundle["classes"][0]: 1.0 - p, bundle["classes"][1]: p},
                "threshold": bundle["threshold"],
                "calibrated": bundle["calibrated"],
                "calibration_note": bundle["calibration_note"],
                "model_version": bundle["version"],
                "flags": flags,
                "imputed_or_clipped": bool(flags),
                "null_by_design": by_design,
            }
            if bundle["environment_warning"]:
                results[i]["warning"] = bundle["environment_warning"]
    return results
