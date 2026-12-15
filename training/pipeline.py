"""
Leak-proof preprocessing for the Lending Club loans data (openintro::loans_full_schema).

    from pipeline import build_pipeline, load_data, split_xy

    df = load_data()                  # raw DataFrame, straight from the source
    X, y = split_xy(df)               # y = interest_rate; X is everything else, untouched
    model = build_pipeline()          # unfitted Pipeline: preprocessing + Ridge
    model.fit(X_train, y_train)
    model.predict(X_test)

Pass the RAW DataFrame. Nothing needs cleaning first: columns that should not be used
are dropped inside the ColumnTransformer (remainder="drop"), every imputer and scaler is
fitted inside the pipeline, and unseen categories are handled at predict time.

To use a different estimator (week 5 onwards):  build_pipeline(LinearRegression())

Every decision below is justified in justification.md and evidenced in audit.ipynb.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder,
                                   RobustScaler, StandardScaler)

DATA_URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
            "master/csv/openintro/loans_full_schema.csv")
TARGET = "interest_rate"


# --------------------------------------------------------------------------------------
# Column decisions. One source of truth: the audit table in audit.ipynb is generated
# from these lists, so the notebook and the pipeline cannot disagree.
# --------------------------------------------------------------------------------------

# Never used. Dropped by remainder="drop", not by hand.
EXCLUDED = {
    "rownames":                  "export artefact, not data",
    "grade":                     "assigned from the interest rate itself (eta^2 = 0.95): leakage",
    "sub_grade":                 "finer version of grade: leakage",
    "installment":               "computed from rate x amount x term: leakage",
    "paid_total":                "recorded after the loan was made: leakage",
    "paid_principal":            "recorded after the loan was made: leakage",
    "paid_interest":             "recorded after the loan was made: leakage",
    "paid_late_fees":            "recorded after the loan was made: leakage",
    "balance":                   "recorded after the loan was made: leakage",
    "loan_status":               "recorded after the loan was made: leakage",
    "issue_month":               "3 months in the data; every future loan would be an unseen month",
    "initial_listing_status":    "platform decision after approval, not known at application",
    "disbursement_method":       "decided at funding, not known at application",
    "emp_title":                 "free text, 4,741 distinct values with typos and synonyms",
    "num_satisfactory_accounts": "duplicate of open_credit_lines (equal in 98% of rows, r = 0.9995)",
    "current_accounts_delinq":   "a single non-zero value in 10,000 rows",
    "num_accounts_30d_past_due": "a single non-zero value in 10,000 rows",
}

# --- Missing values, grouped by mechanism (evidence in audit.ipynb section 3) ---------

# Structurally not applicable: missing in every individual application, never in a joint
# one. The indicator would duplicate application_type exactly, so it is not added.
JOINT_INCOME = ["annual_income_joint"]          # fill 0, then log-scale
JOINT_DTI = ["debt_to_income_joint"]            # fill 0, then standardise
JOINT_CATEGORICAL = ["verification_income_joint"]   # fill "not_applicable"

# Missing because the event never happened (MNAR). The fill value is a placeholder, not an
# estimate; the indicator carries the information.
NEVER_HAPPENED = ["months_since_last_delinq", "months_since_90d_late"]

# Missing when there was no inquiry inside the 24-month window. Filled with 25, i.e.
# "beyond the window". Indicator kept: zero inquiries does not imply missing.
NO_INQUIRY_IN_WINDOW = ["months_since_last_credit_inquiry"]
INQUIRY_FILL = 25

# Missing when income is much lower (MAR on income; plausibly MNAR: no current job).
EMPLOYMENT = ["emp_length"]

# Every observed value is 0, so the column carries nothing; only its missingness does.
INDICATOR_ONLY = ["num_accounts_120d_past_due"]

# Undefined (annual income = 0) in 23 of 24 missing rows. Too rare for an indicator.
RATIO_WITH_OUTLIERS = ["debt_to_income"]

# --- Complete numeric columns, grouped by shape (evidence in audit.ipynb section 4) ---

# Right skew > 2 with p99 far below the max: log1p, then standardise.
LOG_SCALE = [
    "annual_income", "total_credit_utilized", "total_credit_limit", "total_debit_limit",
    "total_collection_amount_ever", "current_installment_accounts", "inquiries_last_12m",
    "delinq_2y", "tax_liens", "num_historical_failed_to_pay", "num_collections_last_12m",
    "public_record_bankrupt",
]

# |skew| <= 2: standardise directly.
STANDARD = [
    "loan_amount", "term", "earliest_credit_line", "total_credit_lines",
    "open_credit_lines", "num_active_debit_accounts", "num_total_cc_accounts",
    "num_open_cc_accounts", "num_cc_carrying_balance", "num_mort_accounts",
    "accounts_opened_24m",
]

# Bounded 0-100 with most mass at the ceiling: keep the bounded scale.
BOUNDED_PERCENT = ["account_never_delinq_percent"]

# --- Categorical ----------------------------------------------------------------------

# Nominal, fewer than ~12 levels: one-hot, unknown categories ignored.
ONE_HOT = ["homeownership", "verified_income", "loan_purpose", "application_type"]

# 50 levels, 8 with fewer than 30 loans, and only 0.6% of the target's variance between
# states. Rare states are grouped, unseen states fall into the same group. Never sees y.
HIGH_CARDINALITY = ["state"]
MIN_STATE_COUNT = 30


def log1p_nonneg(X):
    """log(1 + x), with negatives clipped to 0 so a bad value cannot become NaN."""
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))


def as_object(X):
    """Cast categorical input to object dtype. A categorical column that is entirely NaN
    arrives as float64, and a text fill value cannot be imputed into a float array."""
    return np.asarray(X, dtype=object)


def _cat(fill, encoder):
    """Categorical sub-pipeline: cast to object, fill missing with a label, encode."""
    return make_pipeline(FunctionTransformer(as_object, feature_names_out="one-to-one"),
                         _constant(fill), encoder)


def _num(imputer, *steps):
    """Numeric sub-pipeline. keep_empty_features=True keeps the output shape stable even
    when a column is entirely NaN in a fold."""
    return make_pipeline(imputer, *steps)


def _median():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _constant(value):
    return SimpleImputer(strategy="constant", fill_value=value, keep_empty_features=True)


def _log():
    return FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")


def build_preprocessor():
    """The ColumnTransformer on its own, unfitted."""
    return ColumnTransformer(
        transformers=[
            # missing values, by mechanism
            ("joint_income", _num(_constant(0), _log(), StandardScaler()), JOINT_INCOME),
            ("joint_dti", _num(_constant(0), StandardScaler()), JOINT_DTI),
            ("never_happened", _num(_median(), StandardScaler()), NEVER_HAPPENED),
            ("never_happened_missing", MissingIndicator(features="all"), NEVER_HAPPENED),
            ("inquiry", _num(_constant(INQUIRY_FILL), StandardScaler()), NO_INQUIRY_IN_WINDOW),
            ("inquiry_missing", MissingIndicator(features="all"), NO_INQUIRY_IN_WINDOW),
            ("employment", _num(_median(), StandardScaler()), EMPLOYMENT),
            ("employment_missing", MissingIndicator(features="all"), EMPLOYMENT),
            ("past_due_120d_missing", MissingIndicator(features="all"), INDICATOR_ONLY),
            ("dti", _num(_median(), RobustScaler()), RATIO_WITH_OUTLIERS),
            # complete numerics, by shape (median imputer as a safety net for new data)
            ("log_scaled", _num(_median(), _log(), StandardScaler()), LOG_SCALE),
            ("standard", _num(_median(), StandardScaler()), STANDARD),
            ("bounded", _num(_median(), MinMaxScaler()), BOUNDED_PERCENT),
            # categorical
            ("one_hot", _cat("missing", OneHotEncoder(handle_unknown="ignore")), ONE_HOT),
            ("joint_cat", _cat("not_applicable", OneHotEncoder(handle_unknown="ignore")),
             JOINT_CATEGORICAL),
            ("state", _cat("missing", OneHotEncoder(min_frequency=MIN_STATE_COUNT,
                                                    handle_unknown="infrequent_if_exist")),
             HIGH_CARDINALITY),
        ],
        remainder="drop",          # anything not listed above (EXCLUDED, the target) is dropped
        verbose_feature_names_out=True,
    )


def build_pipeline(estimator=None):
    """Unfitted Pipeline: preprocessing then an estimator (Ridge by default)."""
    return Pipeline([
        ("pre", build_preprocessor()),
        ("model", estimator if estimator is not None else Ridge(alpha=1.0)),
    ])


def load_data(url=DATA_URL):
    """The raw DataFrame, exactly as published."""
    return pd.read_csv(url)


def split_xy(df):
    """Separate the target. X keeps every other column, untouched."""
    return df.drop(columns=[TARGET]), df[TARGET]


USED_COLUMNS = (JOINT_INCOME + JOINT_DTI + JOINT_CATEGORICAL + NEVER_HAPPENED
                + NO_INQUIRY_IN_WINDOW + EMPLOYMENT + INDICATOR_ONLY + RATIO_WITH_OUTLIERS
                + LOG_SCALE + STANDARD + BOUNDED_PERCENT + ONE_HOT + HIGH_CARDINALITY)
