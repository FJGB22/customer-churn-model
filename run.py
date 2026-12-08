"""Which customers will stop buying? Train on past snapshots, pick a model, test once on the future.

python run.py data/online_retail_II.xlsx      (or the .parquet made on the first run)
"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from src import dataset as ds  # noqa: E402
from src import metrics, models  # noqa: E402
from src.db import connect  # noqa: E402

# Features look back up to a year (orders_same_window_last_year), and the data starts in
# December 2009, so the first cutoff with a full year behind it is December 2010.
FIRST_CUTOFF = date(2010, 12, 1)
VALID_CUTOFF = date(2011, 6, 1)  # used to choose the model
TEST_CUTOFF = date(2011, 9, 1)  # used once, at the end; its 90-day window ends 30 Nov 2011
CONTACT_SHARE = 0.2  # the retention team can reach one customer in five


def fit_score(model, train: pd.DataFrame, target: pd.DataFrame):
    model.fit(train[ds.FEATURES], train["churned"])
    return model.predict_proba(target[ds.FEATURES])[:, 1]


def table(rows: dict) -> list[str]:
    top = int(CONTACT_SHARE * 100)
    lines = [
        f"| Model | ROC-AUC | PR-AUC | Churners found in top {top}% | Precision in top {top}% "
        f"| Mean predicted vs actual churn |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        auc = f"{r['roc_auc']:.3f}"
        if "auc_ci" in r:
            auc += f" [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}]"
        lines.append(
            f"| {name} | {auc} | {r['pr_auc']:.3f} | {r[f'recall_top{top}']:.1%} "
            f"| {r[f'precision_top{top}']:.1%} | {r['mean_score']:.1%} vs {r['churn_rate']:.1%} |"
        )
    return lines


def gain_chart(y, scores: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colours = {
        "recency rule": "#7f8c8d",
        "logistic regression": "#2c6fbb",
        "gradient boosting": "#e67e22",
    }
    for name, s in scores.items():
        x, g = metrics.gain_curve(y, s)
        ax.plot(x * 100, g * 100, label=name, color=colours[name], linewidth=2)
    ax.plot([0, 100], [0, 100], linestyle="--", color="#bbbbbb", label="random")
    ax.axvline(CONTACT_SHARE * 100, color="#555555", linewidth=0.8)
    ax.set_xlabel("Customers contacted, highest risk first (%)")
    ax.set_ylabel("Churners found (%)")
    ax.set_title(f"Test set: {TEST_CUTOFF:%d %b %Y}, next 90 days", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def importance_chart(imp: pd.Series, path: Path) -> None:
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh(imp.index, imp.values, color="#2c6fbb")
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    ax.set_title("What the chosen model relies on", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="path to online_retail_II.xlsx or .parquet")
    args = parser.parse_args()
    con = connect(args.data)
    top = f"recall_top{int(CONTACT_SHARE * 100)}"

    # 1. Choose a model on a validation snapshot, training only on labels known before it.
    train_v = ds.stack(con, ds.train_cutoffs_before(VALID_CUTOFF, FIRST_CUTOFF))
    valid = ds.snapshot(con, VALID_CUTOFF)
    valid_rows = {}
    for name, model in models.candidates().items():
        valid_rows[name] = metrics.evaluate(valid["churned"], fit_score(model, train_v, valid))
    learned = {k: v for k, v in valid_rows.items() if k != "recency rule"}
    chosen = max(learned, key=lambda k: learned[k]["roc_auc"])

    # 2. Refit on everything known before the test cutoff and score the test snapshot once.
    train_t = ds.stack(con, ds.train_cutoffs_before(TEST_CUTOFF, FIRST_CUTOFF))
    test = ds.snapshot(con, TEST_CUTOFF)
    test_rows, test_scores, fitted = {}, {}, {}
    for name, model in models.candidates().items():
        s = fit_score(model, train_t, test)
        test_scores[name], fitted[name] = s, model
        test_rows[name] = metrics.evaluate(test["churned"], s)
        test_rows[name]["auc_ci"] = metrics.bootstrap_auc_ci(test["churned"], s)

    # 3. What the chosen model relies on, measured on the test snapshot.
    perm = permutation_importance(
        fitted[chosen],
        test[ds.FEATURES],
        test["churned"],
        scoring="roc_auc",
        n_repeats=20,
        random_state=0,
    )
    imp = pd.Series(perm.importances_mean, index=ds.FEATURES)

    lines = [
        "# Results",
        "",
        "## Data",
        f"- Training snapshots for validation: {train_v['cutoff'].nunique()} monthly cutoffs, "
        f"{len(train_v):,} customer-months",
        f"- Validation snapshot {VALID_CUTOFF}: {len(valid):,} active customers, "
        f"{valid['churned'].mean():.1%} churned",
        f"- Training snapshots for test: {train_t['cutoff'].nunique()} monthly cutoffs, "
        f"{len(train_t):,} customer-months",
        f"- Test snapshot {TEST_CUTOFF}: {len(test):,} active customers, "
        f"{test['churned'].mean():.1%} churned",
        "",
        f"## Validation ({VALID_CUTOFF}), used to choose the model",
        "",
        *table(valid_rows),
        "",
        f"Chosen: **{chosen}** (highest validation ROC-AUC).",
        "",
        f"## Test ({TEST_CUTOFF}), scored once; ROC-AUC with bootstrap 95% CI",
        "",
        *table(test_rows),
        "",
        f"## Permutation importance of the {chosen} model on the test snapshot",
        "",
        "| Feature | Drop in ROC-AUC |",
        "|---|---:|",
        *[f"| {f} | {v:.4f} |" for f, v in imp.sort_values(ascending=False).items()],
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    print(
        f"{chosen} finds {test_rows[chosen][top]:.1%} of churners in the top "
        f"{CONTACT_SHARE:.0%}; the recency rule finds {test_rows['recency rule'][top]:.1%}."
    )

    out = Path("report")
    out.mkdir(exist_ok=True)
    (out / "results.md").write_text(report, encoding="utf-8")
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    gain_chart(test["churned"], test_scores, docs / "gain_curve.png")
    importance_chart(imp, docs / "feature_importance.png")
    print("saved report/results.md, docs/gain_curve.png and docs/feature_importance.png")


if __name__ == "__main__":
    main()
