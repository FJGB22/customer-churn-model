-- churn_label(cutoff, horizon_days): 1 if a customer who bought before `cutoff` makes no purchase
-- in the `horizon_days` days that follow, else 0.
CREATE OR REPLACE MACRO churn_label(cutoff, horizon_days) AS TABLE
WITH known AS (
    SELECT DISTINCT customer_id
    FROM clean_sales
    WHERE customer_id IS NOT NULL AND invoice_date < cutoff::TIMESTAMP
),
came_back AS (
    SELECT DISTINCT customer_id
    FROM clean_sales
    WHERE customer_id IS NOT NULL
      AND invoice_date >= cutoff::TIMESTAMP
      AND invoice_date < cutoff::TIMESTAMP + to_days(horizon_days::INTEGER)
)
SELECT k.customer_id, (b.customer_id IS NULL)::INTEGER AS churned
FROM known k
LEFT JOIN came_back b USING (customer_id);
