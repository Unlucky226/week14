# Project 14 write-up: serving the loan-risk model

## What I deployed

**The model:** Project 7's gradient-boosted trees with Project 4's preprocessing. It predicts the probability that Lending Club grades a loan application D to G. Average precision is 0.508 on the March 2018 test loans (scored once in Project 7) and 0.515 ± 0.020 in cross-validation on January and February; seed 42.

**How it is served:** a command-line tool (predict.py) that takes one row or a list of rows as JSON and prints one JSON result per row, in order.

**Reuse, not retraining:** Project 7 saved its configuration but not the fitted object. Its procedure is deterministic, so export_model.py refits that configuration on the same rows with the same seed, and refuses to save unless it reproduces Project 7's test average precision to every digit. Serving never trains.

**The artefact** (artefact/model.joblib) holds the fitted pipeline (every imputer, scaler, indicator and encoder with its categories, and the trees), the column order, the contract, the class names, the 0.12 threshold, the calibration statement, the metrics, split, seed and library versions.

**It loads without project code.** Project 4's two custom functions were swapped for numpy and functools equivalents, and the export script asserts this changes no test prediction. The completeness test copies only service.py and the artefact into an empty folder, loads them in a new Python process, checks that no training module was imported, and reproduces 10 stored probabilities and labels exactly.

## The contract

artefact/contract.md lists all 38 fields with type, units, allowed range or values, and whether null is allowed. It is generated from the same dictionary that validation enforces, so the document and the code cannot drift apart. Ranges come from the training loans.

## Decisions about invalid input

- **Missing or extra field: rejected.** Both usually mean the caller's schema changed, and a guessed value would hide that.
- **Wrong type: rejected**, with the expected type and units.
- **Outside the training range: clipped to the nearest limit, predicted, and flagged.** An extreme income is often genuine, and trees cannot extrapolate past their training range anyway.
- **Unseen category: rejected for the four short fixed lists, but accepted with a flag for state.** A new value in a short list is almost certainly a typo; a new state is legitimate, and the model already pools rare states.
- **NaN or null, depending on the field:**
  - rejected if the field was never missing in training;
  - accepted silently (listed under null_by_design) where a null has a meaning, such as "never delinquent" or joint fields on an individual application;
  - imputed by the model and flagged in the two fields that were missing for no stated reason.

**My first version flagged every individual application as "imputed"**, which made the flag useless; the contract now separates nulls with a meaning from real gaps.

**The tests also found a gap in themselves.** At first they passed on an artefact with its class names swapped, because they compared probabilities only. The stored outputs now include labels, and evidence/tests_fail_when_broken.txt shows a reset scaler and swapped class names each failing two tests.

## With more time

- **Cross-field checks:** a joint application with blank joint fields still passes field-by-field validation.
- **Calibration on recent loans:** it has only been measured on the training months.
- **A classmate's run on Windows:** my evidence is a clean virtual environment on Linux.
- **Request logging:** it would make the failure below detectable.

## The one thing most likely to break

**debt_to_income arriving as a fraction instead of a percentage.** The field is in percent (18.5 means 18.5%), but many systems store ratios as 0.185. A value of 0.185 is inside the training range (0 to 469), so it is accepted with no flag. The model then reads every applicant as almost debt-free, high-risk probabilities fall across the board, and more risky loans reach the fast track, with nothing reported as wrong. Validation one row at a time cannot catch this.

**The check that would:** alert when a day's median debt_to_income falls below 1 against a training median near 18. A 100-fold unit error cannot hide from that.

## Stretch: latency

Measured with latency.py: five runs per batch size, median, on a 2-CPU Linux cloud machine with Python 3.13.

| Batch size | Median per call | Per row |
|---|---|---|
| 1 | 21.0 ms | 21.0 ms |
| 10 | 21.1 ms | 2.1 ms |
| 100 | 23.5 ms | 0.24 ms |

Almost all of the cost is fixed per call, so 100 rows cost about the same as one.
