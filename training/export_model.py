"""
Builds the deployment artefact for Project 7's chosen model. Run once, from the training folder:

    python export_model.py

Project 7 saved its winning configuration (chosen_model.json) but not the fitted object. Its procedure is
deterministic (fixed data, fixed split, random_state 42), so this script refits exactly that configuration on
exactly the same training rows and then PROVES it is the same model: it must reproduce Project 7's reported
test average precision to the last digit. Nothing is tuned here.

Two custom functions in Project 4's pipeline (log1p_nonneg, as_object) are swapped for numpy/functools
equivalents before fitting, so the saved file needs no project code to load. The script asserts that the
swap changes no prediction.

Writes, into ../artefact/:
    model.joblib               the complete bundle: fitted pipeline, column order, contract, class names,
                               threshold, calibration statement, metrics, split, seed, library versions
    expected_predictions.json  10 stored inputs and their exact predicted probabilities (for the fresh-process test)
    contract.md                the input contract as a table (generated from the same contract the code enforces)
and ../examples/ (one row, a batch of 100, and five invalid rows).
"""
import functools
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import common as K          # Project 7: data loading, time split, model builder
import pipeline as P        # Project 4: preprocessing

HERE = Path(__file__).resolve().parent
OUT, EXAMPLES = HERE.parent / "artefact", HERE.parent / "examples"
OUT.mkdir(exist_ok=True)
EXAMPLES.mkdir(exist_ok=True)

chosen = json.load(open(HERE / "chosen_model.json"))
df, X, y, month = K.load()
X_train, X_test, y_train, y_test = K.time_split(X, y, month)
COLUMNS = list(P.USED_COLUMNS)


# ---------------------------------------------------------------- the model, refitted and proven identical
def library_only(pipe):
    """Replace project functions with numpy/functools equivalents, so unpickling needs no project code."""
    for _, transformer, _ in pipe.named_steps["pre"].transformers:
        if not isinstance(transformer, Pipeline):
            continue
        for i, (name, step) in enumerate(transformer.steps):
            if isinstance(step, FunctionTransformer) and step.func is P.log1p_nonneg:
                transformer.steps[i] = (name, Pipeline([
                    ("clip_at_zero", FunctionTransformer(functools.partial(np.maximum, 0.0), feature_names_out="one-to-one")),
                    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]))
            elif isinstance(step, FunctionTransformer) and step.func is P.as_object:
                transformer.steps[i] = (name, FunctionTransformer(functools.partial(np.asarray, dtype=object),
                                                                  feature_names_out="one-to-one"))
    return pipe

original = K.build(chosen["family"]).set_params(**chosen["params"]).fit(X_train, y_train)
model = library_only(K.build(chosen["family"]).set_params(**chosen["params"])).fit(X_train, y_train)

p_original = original.predict_proba(X_test)[:, 1]
p_model = model.predict_proba(X_test)[:, 1]
assert np.array_equal(p_original, p_model), "the library-only swap changed a prediction"
test_ap = average_precision_score(y_test, p_model)
assert test_ap == chosen["test_AP"], f"not Project 7's model: test AP {test_ap} vs {chosen['test_AP']}"
print(f"refitted Project 7's model: test AP {test_ap:.10f} == reported {chosen['test_AP']:.10f}; "
      f"library-only version identical on all {len(X_test):,} test rows")


# ---------------------------------------------------------------- the contract, derived from the training rows
UNITS = {
    "annual_income_joint": "US$ per year, both applicants (joint applications only)",
    "debt_to_income_joint": "percent, both applicants (joint applications only)",
    "verification_income_joint": "category (joint applications only)",
    "months_since_last_delinq": "months (null = never delinquent)",
    "months_since_90d_late": "months (null = never 90 days late)",
    "months_since_last_credit_inquiry": "months (null = no inquiry on record)",
    "emp_length": "years in current job (10 means 10 or more)",
    "num_accounts_120d_past_due": "count (null = not reported)",
    "debt_to_income": "percent (18.5 means 18.5%, not 0.185)",
    "annual_income": "US$ per year",
    "total_credit_utilized": "US$ owed on revolving credit",
    "total_credit_limit": "US$, all credit lines",
    "total_debit_limit": "US$",
    "total_collection_amount_ever": "US$",
    "earliest_credit_line": "calendar year of first credit line",
    "loan_amount": "US$ requested",
    "term": "months",
    "account_never_delinq_percent": "percent of accounts never delinquent",
}
ALLOWED_NUMBERS = {"term": [36, 60]}
# Where a null has a documented meaning, the model was built to read it (an indicator column or a fixed fill),
# so a null there is information, not a gap to be imputed. Elsewhere a null is imputed by the model and flagged.
NULL_MEANS = {
    "annual_income_joint": "individual application", "debt_to_income_joint": "individual application",
    "verification_income_joint": "individual application",
    "months_since_last_delinq": "never delinquent", "months_since_90d_late": "never 90 days late",
    "months_since_last_credit_inquiry": "no inquiry on record",
    "num_accounts_120d_past_due": "not reported (the model uses only whether it is reported)",
}
contract = {}
for c in COLUMNS:
    s = X_train[c]
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        spec = {"kind": "number", "integer": bool(np.all(np.mod(v, 1) == 0)),
                "min": float(v.min()), "max": float(v.max()), "nullable": bool(s.isna().any()),
                "units": UNITS.get(c, "count"), "null_means": NULL_MEANS.get(c)}
        if c in ALLOWED_NUMBERS:
            spec["allowed"] = ALLOWED_NUMBERS[c]
    else:
        spec = {"kind": "category", "allowed": sorted(s.dropna().unique().tolist()), "nullable": bool(s.isna().any()),
                "units": UNITS.get(c, "category"), "null_means": NULL_MEANS.get(c),
                "unseen": "accept_as_other" if c == "state" else "reject"}
    contract[c] = spec

# ---------------------------------------------------------------- stored predictions and examples (March rows)
def to_json_row(r):
    out = {}
    for c in COLUMNS:
        v = r[c]
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            out[c] = None
        elif isinstance(v, (np.integer,)):
            out[c] = int(v)
        elif isinstance(v, (np.floating,)):
            out[c] = float(v)
        else:
            out[c] = v if not (isinstance(v, float) and np.isnan(v)) else None
    return out

rows = [to_json_row(X_test.iloc[i]) for i in range(100)]
frame = pd.DataFrame(rows, columns=COLUMNS)          # exactly how the service will build its input
for c in COLUMNS:
    frame[c] = frame[c].astype(float) if contract[c]["kind"] == "number" else frame[c].astype(object)
p_rows = model.predict_proba(frame)[:, 1]
assert np.array_equal(p_rows, p_model[:100]), "JSON round trip of the inputs changed a prediction"

bundle = {
    "model": model,
    "columns": COLUMNS,
    "contract": contract,
    "classes": ["low-risk (grade A-C)", "high-risk (grade D-G)"],
    "threshold": chosen["threshold"],
    "decision": {"below": "fast track", "at_or_above": "send to manual review"},
    "calibrated": True,
    "calibration_note": ("measured in Project 7: out-of-fold calibration error 0.009 over 10 equal-count buckets "
                         "on the Jan-Feb 2018 training loans; not re-measured on later months, so treat as "
                         "approximately calibrated"),
    "metrics": {"cv_average_precision": chosen["cv_AP"], "cv_average_precision_sd": chosen["cv_AP_sd"],
                "test_average_precision": chosen["test_AP"], "base_rate_train": float(y_train.mean())},
    "split": "train: loans issued Jan and Feb 2018 (6,383); test: Mar 2018 (3,617), scored once in Project 7",
    "seed": 42,
    "source": "Project 7, p07-lucky (chosen_model.json), refitted deterministically by export_model.py",
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
}
joblib.dump(bundle, OUT / "model.joblib")

json.dump({"inputs": rows[:10], "probability_high_risk": [float(p) for p in p_rows[:10]],
           "label": [bundle["classes"][int(p >= bundle["threshold"])] for p in p_rows[:10]]},
          open(OUT / "expected_predictions.json", "w"), indent=1)
json.dump(rows[0], open(EXAMPLES / "one_row.json", "w"), indent=1)
json.dump(rows, open(EXAMPLES / "batch_100.json", "w"))
bad = {
    "bad_missing_field.json": {k: v for k, v in rows[0].items() if k != "annual_income"},
    "bad_wrong_type.json": {**rows[0], "loan_amount": "fifteen thousand"},
    "bad_out_of_range.json": {**rows[0], "annual_income": 25_000_000},
    "bad_unseen_category.json": {**rows[0], "homeownership": "BOAT"},
    "bad_nan.json": {**rows[0], "annual_income": float("nan")},
}
for name, row in bad.items():
    (EXAMPLES / name).write_text(json.dumps(row))       # json writes the NaN token, which Python's json reads back

# ---------------------------------------------------------------- the contract as a table
lines = ["# Input contract", "",
         "One JSON object per row. All 38 fields are required as keys; extra keys are rejected. Ranges are the "
         "minimum and maximum seen in the training loans (January and February 2018).", "",
         "| Field | Type | Units | Allowed values or range | Can be null? |", "|---|---|---|---|---|"]
def null_text(s):
    if not s["nullable"]:
        return "no"
    return f"yes: null means {s['null_means']}" if s["null_means"] else "yes, but imputed by the model and flagged"
for c in COLUMNS:
    s = contract[c]
    if s["kind"] == "number":
        typ = "integer" if s["integer"] else "number"
        allowed = ("one of " + ", ".join(str(a) for a in s["allowed"])) if "allowed" in s else \
                  f"{s['min']:,.10g} to {s['max']:,.10g}"
    else:
        typ = "text"
        allowed = ", ".join(s["allowed"]) if len(s["allowed"]) <= 12 else f"{len(s['allowed'])} US state codes seen in training"
    lines.append(f"| {c} | {typ} | {s['units']} | {allowed} | {null_text(s)} |")
lines += ["", "What happens when a row breaks the contract is in README.md (section 'Bad input')."]
(OUT / "contract.md").write_text("\n".join(lines) + "\n")
print(f"saved {OUT / 'model.joblib'} ({(OUT / 'model.joblib').stat().st_size / 1024:.0f} KB), contract for "
      f"{len(COLUMNS)} fields, 10 stored predictions, examples")
