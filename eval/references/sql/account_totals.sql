WITH contract_totals AS (
    SELECT count(*) AS active_contracts, coalesce(sum(annual_value_usd), 0.00) AS account_acv_usd
    FROM public.contracts
    WHERE account_id = %(account_id)s
        AND start_date <= %(reference_date)s::date AND end_date > %(reference_date)s::date
), ticket_totals AS (
    SELECT count(*) AS recorded_tickets,
           count(*) FILTER (WHERE opened_on <= %(reference_date)s::date
               AND (closed_on IS NULL OR closed_on > %(reference_date)s::date)) AS open_tickets
    FROM public.support_tickets WHERE account_id = %(account_id)s
)
SELECT %(account_id)s::text AS account_id, c.*, t.*
FROM contract_totals c CROSS JOIN ticket_totals t;
