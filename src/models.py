"""The three candidates: a business rule, a linear model and gradient-boosted trees."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Money, counts and day spans are all heavily right-skewed; log1p keeps a handful of huge
# wholesale buyers from dominating the linear model. is_uk is 0/1 and needs no transform.
SKEWED = [
    "recency_days",
    "tenure_days",
    "orders",
    "avg_order_value",
    "orders_last_90d",
    "orders_prev_90d",
    "revenue_last_90d",
    "orders_same_window_last_year",
    "distinct_products",
    "cancelled_orders",
]


class RecencyRule:
    """What a team would do without a model: contact whoever has been quiet the longest.

    This is the R of RFM on its own. Any model has to beat it to be worth running.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # Map recency onto 0..1 so it can share the probability-based reporting code; the
        # ranking, which is all that matters for this baseline, is unchanged.
        p = np.clip(X["recency_days"].to_numpy(dtype=float) / 180, 0, 1)
        return np.column_stack([1 - p, p])


def _log_skewed(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X[SKEWED] = np.log1p(X[SKEWED].clip(lower=0))
    return X


def logistic() -> object:
    return make_pipeline(
        FunctionTransformer(_log_skewed),
        # No feature is missing today, but a median fill keeps one bad row from crashing scoring.
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1_000),
    )


def boosted_trees(seed: int = 0) -> HistGradientBoostingClassifier:
    # Trees split on thresholds, so they need no log transform or scaling. A small learning
    # rate, small leaves and early stopping keep them from memorising individual customers.
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )


def candidates() -> dict:
    return {
        "recency rule": RecencyRule(),
        "logistic regression": logistic(),
        "gradient boosting": boosted_trees(),
    }
