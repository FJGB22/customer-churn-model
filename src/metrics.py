"""Scores that answer the business question, not just the modelling one."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def recall_at_share(y_true, score, share: float) -> float:
    """Share of all churners found when only the top `share` of customers by score is contacted."""
    y_true = np.asarray(y_true)
    score = np.asarray(score, dtype=float)
    k = int(round(share * len(y_true)))
    if k == 0 or y_true.sum() == 0:
        return 0.0
    # Stable sort on the negated score keeps ties in their original order, so results are
    # reproducible; ties are common for the rule baseline.
    top = np.argsort(-score, kind="stable")[:k]
    return float(y_true[top].sum() / y_true.sum())


def precision_at_share(y_true, score, share: float) -> float:
    """Of the customers contacted (the top `share` by score), the fraction who really churn."""
    y_true = np.asarray(y_true)
    k = int(round(share * len(y_true)))
    if k == 0:
        return 0.0
    top = np.argsort(-np.asarray(score, dtype=float), kind="stable")[:k]
    return float(y_true[top].mean())


def lift_at_share(y_true, score, share: float) -> float:
    """How many times better than contacting the same number of customers at random."""
    return recall_at_share(y_true, score, share) / share


def evaluate(y_true, score, share: float = 0.2) -> dict:
    """All headline numbers for one set of predictions.

    `score` must be a probability for the Brier score to mean anything; the rule baseline
    gives 0/1 scores, so its Brier score is reported but should not be compared closely.
    """
    return {
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "brier": float(brier_score_loss(y_true, np.clip(score, 0, 1))),
        f"recall_top{int(share * 100)}": recall_at_share(y_true, score, share),
        f"lift_top{int(share * 100)}": lift_at_share(y_true, score, share),
        f"precision_top{int(share * 100)}": precision_at_share(y_true, score, share),
        "churn_rate": float(np.mean(y_true)),
        "mean_score": float(np.mean(score)),
    }


def bootstrap_auc_ci(
    y_true, score, n_boot: int = 1_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for ROC-AUC: resample customers, rescore, repeat."""
    y_true = np.asarray(y_true)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue  # a resample with one class has no AUC
        aucs.append(roc_auc_score(y_true[idx], score[idx]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(aucs, [tail, 100 - tail])
    return float(low), float(high)


def gain_curve(y_true, score, points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Share of churners found (y) against share of customers contacted (x), best score first."""
    shares = np.linspace(0, 1, points)
    return shares, np.array([recall_at_share(y_true, score, s) for s in shares])
