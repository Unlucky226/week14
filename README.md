# Loan-risk scorer: Project 7's model, served

**What it does:** given one loan application (or a list of them) as JSON, it returns the probability that Lending Club would grade the loan D to G (high risk), a readable label, and the action at the chosen operating point: **send to manual review** if the probability is 0.12 or more, otherwise **fast track**.

**The model** is Project 7's gradient-boosted trees with Project 4's preprocessing, reused, not retuned.
- **Training data:** loans issued in January and February 2018.
- **Results:** average precision 0.515 (cross-validated, sd 0.020) on those months, and **0.508 on March 2018 loans** (scored once, in Project 7). The base rate is 0.185.
- **Seed:** 42.

## Install and run (written by following it in a clean environment; see evidence/)

You need Python 3.12 or 3.13. From this folder:

macOS or Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python test_service.py
    python predict.py --input examples/one_row.json
    python predict.py --input examples/batch_100.json

Windows (PowerShell):

    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python test_service.py
    python predict.py --input examples\one_row.json
    python predict.py --input examples\batch_100.json

test_service.py runs all 11 smoke tests in one command and prints "11 of 11 checks passed." Each predict.py command prints one JSON line per row, in input order.

Your own input: a JSON file holding one object (one application) or a list of objects. Every field, with its type, units, allowed range and whether it can be null, is in **artefact/contract.md**.

## What is in the artefact (artefact/model.joblib)

**One file holds everything needed to rebuild the predictor:**
- the fitted pipeline: every imputer, scaler, missing-value indicator and one-hot encoder (with its categories), plus the boosted trees;
- the column order;
- the full input contract;
- the class names, in output order (index 0 = "low-risk (grade A-C)", index 1 = "high-risk (grade D-G)");
- the 0.12 threshold;
- the calibration statement;
- the training metrics, split, seed and library versions.

**It needs no project code to load.** Project 4's two custom functions were replaced by numpy and functools equivalents before saving, and the export script asserts that the swap changes no prediction. Test 2 proves the file is complete: it copies only service.py and the artefact into an empty folder, loads them in a fresh Python process that cannot see the training code, and reproduces 10 stored predictions exactly.

**To rebuild it** (not needed to run the service): cd training, then python export_model.py. The script refits Project 7's saved configuration on the same rows with the same seed, and refuses to save unless the result reproduces Project 7's reported test score to the last digit.

## Bad input: what happens and why

Validation runs in service.py before anything reaches the model. A rejected row returns {"row": i, "error": "..."}, never a traceback, and predict.py exits with code 1.

| Input | What the service does | Why |
|---|---|---|
| A required field is missing (key absent) | **Reject**, naming the field | A missing key is usually a renamed or misspelled field upstream; guessing a value would hide that bug |
| Wrong type (text in a number field, a number in a text field, true/false) | **Reject**, stating the expected type and units | "fifteen thousand" has no safe numeric reading |
| A number outside the training range | **Clip** to the nearest training limit, **predict**, and add a flag | An extreme value is often real (a very high income); clipping keeps the trees inside the region they learned, and the flag tells the caller |
| A number not in a field's allowed set (term other than 36 or 60) | **Reject** | Lending Club only offers those two terms |
| An unseen category | **Reject** for homeownership, verified_income, loan_purpose and application_type, listing the allowed values. **Accept and flag** for state | A new value in a short fixed list is almost always a typo. A US state missing from training is legitimate, and the model already groups rare states together |
| NaN or null in a field that was never missing in training | **Reject** | The model has no defensible way to fill it |
| NaN or null where a null has a meaning (joint fields on an individual application; months since a delinquency that never happened) | **Accept**, listed under null_by_design, no flag | It is information the model was built to read |
| NaN or null in a field that was occasionally missing for no stated reason (emp_length, debt_to_income), or a joint field on a joint application | **Accept**; the model imputes it as it did in training. **Flagged** | An honest imputation, made visible |
| Extra fields | **Reject** | They usually mean the caller is sending a different schema |

## The output

Each successful row returns:
- **label** (readable) and **action**;
- **probability_high_risk**, and both class probabilities, which sum to 1;
- **threshold**;
- **calibrated** and **calibration_note**, both explained below;
- **model_version**: the first 12 characters of the artefact's SHA-256;
- **flags**: anything clipped, imputed or unseen, with **imputed_or_clipped** true if there is any;
- **null_by_design**;
- **warning**, only if the installed scikit-learn differs from the one that saved the model.

**Calibration:** measured in Project 7 as an out-of-fold calibration error of 0.009 (10 equal-count buckets) on the training months. It has not been re-measured on later months, so treat the probabilities as approximately calibrated.

## Files

- **service.py:** the core: load, validate, predict.
- **predict.py:** the command-line tool.
- **test_service.py:** the 11 smoke tests.
- **latency.py:** the optional stretch.
- **requirements.txt**
- **artefact/:** model.joblib, contract.md, expected_predictions.json.
- **examples/:** one row, 100 rows, and five invalid rows.
- **training/:** export_model.py with the Project 4 and 7 code it reuses.
- **evidence/:** the clean-environment transcript, and proof that the tests fail on a broken artefact.
- **writeup.md**
