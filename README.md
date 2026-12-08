# Customer churn model: who will stop buying?

A UK online retailer wants to win back customers before they drift away. This project predicts, for
every customer who bought in the last six months, whether they will **buy nothing in the next 90 days**,
so a retention team can contact the most at-risk customers first.

![Share of churners found against share of customers contacted, test set](docs/gain_curve.png)

**Result.** On a test month the models never saw (1 September 2011), a logistic regression ranks
customers with ROC-AUC **0.762** (95% CI 0.745 to 0.780). The simple rule "contact whoever has been
quiet the longest" scores 0.657. If the team can contact one customer in five, the model's list
finds 35.3% of the churners and 69.3% of the people it picks really do churn, against 31.2% and
61.2% for the rule. With a budget of 40% of customers, the gap widens to 62.2% against 53.8%.

## Set-up

| Decision | Choice | Why |
|---|---|---|
| Who is scored | Customers with a purchase in the 180 days before the cutoff | Customers gone for a year are not worth a model; anyone could flag them. |
| Churn | No purchase in the 90 days after the cutoff | 83% of repeat orders come within 90 days of the previous one (median gap 25 days), so 90 quiet days is unusual. |
| Features | 11 numbers per customer, built in SQL from purchases **before** the cutoff only | Order counts and spend, recency, tenure, seasonality, cancellations, country. |
| Training data | Monthly snapshots from December 2010 | Features look back a year, and the data starts in December 2009. |
| Validation | 1 June 2011, used once to choose the model | Training labels end before it, so the model never sees the validation period. |
| Test | 1 September 2011, scored once at the end | Its 90-day window ends on 30 November, inside the data. |

Splitting by time, not at random, matters here. A random split would put a customer's September
snapshot in training and their August snapshot in test, so the model would be graded on a future
it had already seen.

## Results

| Test, 1 Sep 2011 | ROC-AUC [95% CI] | PR-AUC | Churners found in top 20% | Precision in top 20% |
|---|---|---:|---:|---:|
| Recency rule | 0.657 [0.635, 0.678] | 0.543 | 31.2% | 61.2% |
| **Logistic regression** | **0.762 [0.745, 0.780]** | **0.650** | **35.3%** | **69.3%** |
| Gradient boosting | 0.760 [0.743, 0.779] | 0.643 | 35.1% | 69.0% |

2,768 active customers, 39.3% of whom churned. Because only 39.3% churn, contacting 20% of customers
can find at most 51% of the churners, so 35.3% is about two thirds of the way to perfect.

- **Logistic regression was chosen on the validation month** (ROC-AUC 0.773 against 0.761 for gradient
  boosting) and held up on test. Gradient boosting was no better on this data: with 11 smooth, mostly
  monotonic features there is little non-linear structure left for trees to find.
- **The probabilities are too high.** The model predicts 52.0% churn on average where 39.3% happened.
  Training snapshots include the slow months after Christmas, while the test window (September to
  November) is the busiest buying season. The ranking still works; before using the numbers as
  probabilities, for example to estimate revenue at risk, they need recalibrating on recent months.

![Permutation importance of the logistic regression on the test set](docs/feature_importance.png)

**What drives the predictions.** Shuffling the total number of orders costs 0.12 ROC-AUC, far more
than anything else: customers who have ordered many times keep ordering. Orders in the last 90 days,
tenure and orders in the same season last year come next. Recency on its own looks unimportant here,
but only because orders in the last 90 days already carries most of the same signal; permutation
importance shows what a feature adds on top of the others, not how useful it is alone.

## Pitfalls handled

- **Leakage.** Every feature is built from purchases before the cutoff, and a test adds a large
  order after the cutoff to check that no feature changes. Training labels never reach past the
  validation or test cutoff.
- **Redundant features.** Total revenue is exactly orders times average order value, so it is not
  fed to the model; keeping all three split one signal across them and made revenue look like the
  most important feature by far.
- **Features the data cannot see.** Last year's same-season orders are always zero before December
  2010, because the data starts in December 2009, so earlier snapshots are not used for training.
- **Reproducibility.** Money is summed and rounded to pennies in SQL, and ties in a customer's home
  country are broken by name, so two runs give identical numbers.

## How it is organised

| File | What it does |
|---|---|
| `sql/01_clean_sales.sql` | `clean_sales`: real product sales only; same rules as the two retail projects below |
| `sql/02_customer_features.sql` | `customer_features(cutoff)`: a DuckDB table macro, one row of features per customer |
| `sql/03_churn_label.sql` | `churn_label(cutoff, horizon_days)`: 1 if the customer did not come back in time |
| `src/dataset.py` | labelled snapshots, monthly training cutoffs that stop before the evaluation date |
| `src/models.py` | recency rule, logistic regression pipeline, gradient boosting |
| `src/metrics.py` | ROC-AUC, PR-AUC, churners found and precision at a contact budget, bootstrap CI |
| `run.py` | chooses a model on validation, scores test once, writes `report/` and `docs/` |
| `tests/` | 21 tests on hand-made transactions: features, labels, leakage, time splits, metrics |

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    python -m pytest -q
    python run.py data/online_retail_II.xlsx

The first run converts the Excel file to `data/online_retail_II.parquet` (about a minute); later runs
take about 20 seconds. Passing the `.parquet` path directly also works.

## Data

*Online Retail II*, UCI Machine Learning Repository: real invoice lines from a UK online retailer,
December 2009 to December 2011. See the dataset page for its citation and license. The data file is not
included in this repo; put `online_retail_II.xlsx` in `data/`.

Related projects on the same data:
[retail-forecast-check](https://github.com/FJGB22/retail-forecast-check) (weekly demand forecasts) and
[retail-customer-sql](https://github.com/FJGB22/retail-customer-sql) (RFM segments and cohorts in SQL).
