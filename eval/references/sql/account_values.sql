SELECT a.account_id, count(c.contract_id) AS active_contracts,
       coalesce(sum(c.annual_value_usd), 0.00) AS account_acv_usd
FROM public.accounts a
LEFT JOIN public.contracts c ON c.account_id = a.account_id
    AND c.start_date <= %(reference_date)s::date AND c.end_date > %(reference_date)s::date
WHERE a.account_id = ANY(%(account_ids)s)
GROUP BY a.account_id
ORDER BY a.account_id;
