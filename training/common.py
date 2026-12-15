"""
Shared pieces for analysis.ipynb and checks.ipynb, so both notebooks run the same procedure.

Nothing here fits anything at import time.
"""
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import pipeline as P                 # Project 4 preprocessing, unchanged

SEED = 42
TEST_MONTH = "Mar-2018"              # the latest month is held out as the test set
HIGH_RISK = ["D", "E", "F", "G"]
COST_FP, COST_FN = 90.0, 600.0       # US$, justified in analysis.ipynb section 1 (from Project 6)
N_CANDIDATES = 25                    # per model family
N_FOLDS = 5
SCORING = {"AP": "average_precision", "ROC_AUC": "roc_auc", "log_loss": "neg_log_loss"}


def load():
    """Raw loans, the features Project 4 allows, the label, and the issue month."""
    df = P.load_data()
    X, _ = P.split_xy(df)            # drops the interest rate and every column P4 marked as leakage
    y = df["grade"].isin(HIGH_RISK).astype(int)
    return df, X, y, df["issue_month"]


def time_split(X, y, month):
    """Train on January and February, test on March: the model is always used on later loans."""
    test = (month == TEST_MONTH).to_numpy()
    return X[~test], X[test], y[~test], y[test]


# Preprocessing choices tuned as hyperparameters: how to fill the two numeric blocks that have
# real missing values (months since last delinquency / 90-day late; employment length).
PREPROCESSING_SPACE = {
    "pre__never_happened__simpleimputer__strategy": ["median", "mean"],
    "pre__employment__simpleimputer__strategy": ["median", "mean"],
}

FAMILIES = {
    "logistic": (
        lambda: LogisticRegression(max_iter=5000),
        {"model__C": loguniform(1e-4, 1e2)},
    ),
    "boosting": (
        lambda: HistGradientBoostingClassifier(random_state=SEED),
        {"model__learning_rate": loguniform(1e-2, 3e-1),
         "model__max_leaf_nodes": randint(8, 64),
         "model__min_samples_leaf": randint(10, 200),
         "model__l2_regularization": loguniform(1e-4, 10),
         "model__max_iter": randint(100, 400)},
    ),
}


def build(family):
    return P.build_pipeline(FAMILIES[family][0]())


def search(family, X_train, y_train, seed=SEED):
    """The whole tuning procedure for one family: randomised search, 5-fold CV, training rows only."""
    space = {**PREPROCESSING_SPACE, **FAMILIES[family][1]}
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return RandomizedSearchCV(build(family), space, n_iter=N_CANDIDATES, scoring=SCORING,
                              refit="AP", cv=cv, random_state=seed, n_jobs=-1).fit(X_train, y_train)


def capacity_table(y, scores, budgets_per_1000=(50, 100, 150, 200, 300, 400, 500)):
    """For each review budget (applications reviewed per 1,000), how many high-risk found and how many wasted."""
    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    rows = []
    for b in budgets_per_1000:
        k = int(round(b * len(y) / 1000))
        found = int(y[order[:k]].sum())
        scale = 1000 / len(y)
        rows.append({"reviews per 1,000": b,
                     "high-risk found": found * scale,
                     "reviews wasted on low-risk": (k - found) * scale,
                     "share of high-risk caught": found / y.sum(),
                     "hit rate of reviews": found / k,
                     "expected cost per 1,000 (US$)": (COST_FP * (k - found) + COST_FN * (y.sum() - found)) * scale})
    return rows
