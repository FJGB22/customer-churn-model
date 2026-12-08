-- customer_features(cutoff): one row per known customer who bought before `cutoff`, built only
-- from what was known at that moment. Nothing on or after the cutoff may leak in.
CREATE OR REPLACE MACRO customer_features(cutoff) AS TABLE
WITH history AS (
    SELECT * FROM clean_sales
    WHERE customer_id IS NOT NULL AND invoice_date < cutoff::TIMESTAMP
),
orders AS (                                   -- one row per invoice
    SELECT
        customer_id,
        invoice,
        min(invoice_date) AS order_time,
        -- Rounded to pennies: DuckDB adds doubles in parallel, in no fixed order, so an
        -- unrounded sum can differ in the 13th decimal between runs and change the model.
        round(sum(revenue), 2) AS order_value
    FROM history
    GROUP BY customer_id, invoice
),
dated AS (                                    -- how many days before the cutoff each order was
    SELECT *, date_diff('day', order_time, cutoff::TIMESTAMP) AS days_ago
    FROM orders
),
per_customer AS (
    SELECT
        customer_id,
        min(days_ago) AS recency_days,
        max(days_ago) AS tenure_days,
        count(*) AS orders,
        round(sum(order_value), 2) AS revenue,
        round(avg(order_value), 2) AS avg_order_value,
        count(*) FILTER (WHERE days_ago < 90) AS orders_last_90d,
        count(*) FILTER (WHERE days_ago >= 90 AND days_ago < 180) AS orders_prev_90d,
        round(coalesce(sum(order_value) FILTER (WHERE days_ago < 90), 0), 2) AS revenue_last_90d,
        -- Orders in the same 90 days one year earlier as the window being predicted: retail is
        -- seasonal, and a customer who bought every autumn is likely to buy this autumn too.
        count(*) FILTER (WHERE days_ago >= 275 AND days_ago < 365) AS orders_same_window_last_year
    FROM dated
    GROUP BY customer_id
),
products AS (
    SELECT customer_id, count(DISTINCT stock_code) AS distinct_products
    FROM history
    GROUP BY customer_id
),
cancellations AS (                            -- cancelled invoices live in raw, not clean_sales
    SELECT customer_id, count(DISTINCT invoice) AS cancelled_orders
    FROM raw
    WHERE starts_with(invoice, 'C') AND customer_id IS NOT NULL AND invoice_date < cutoff::TIMESTAMP
    GROUP BY customer_id
),
home_country AS (                             -- the country on most of the customer's lines
    -- arg_max with a tie-break on the name gives the same answer on every run; mode() does not.
    SELECT customer_id, arg_max(country, lines_and_name) AS country
    FROM (
        SELECT customer_id, country, (count(*), country) AS lines_and_name
        FROM history
        GROUP BY customer_id, country
    )
    GROUP BY customer_id
)
SELECT
    p.customer_id,
    p.recency_days,
    p.tenure_days,
    p.orders,
    p.revenue,
    p.avg_order_value,
    p.orders_last_90d,
    p.orders_prev_90d,
    p.revenue_last_90d,
    p.orders_same_window_last_year,
    pr.distinct_products,
    coalesce(c.cancelled_orders, 0) AS cancelled_orders,
    (h.country = 'United Kingdom')::INTEGER AS is_uk
FROM per_customer p
JOIN products pr USING (customer_id)
JOIN home_country h USING (customer_id)
LEFT JOIN cancellations c USING (customer_id);
