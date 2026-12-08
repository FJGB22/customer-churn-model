-- clean_sales: one row per real product sale. Every other query reads from this view.
-- Same rules as retail-forecast-check, so both projects agree on 1,003,213 rows.

CREATE OR REPLACE VIEW clean_sales AS
SELECT DISTINCT                         -- exact duplicate lines count once
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,                        -- NULL for guest orders; kept here, filtered where a customer is needed
    country,
    quantity * price AS revenue
FROM raw
WHERE NOT starts_with(invoice, 'C')                      -- cancelled invoices start with C
  AND regexp_matches(stock_code, '^\d{5}[A-Za-z]*$')     -- real products: 5 digits, optional letter
  AND quantity > 0
  AND price > 0
  AND invoice_date IS NOT NULL;
