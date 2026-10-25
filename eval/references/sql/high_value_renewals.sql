SELECT contract_id, account_id, annual_value_usd
FROM public.contracts
WHERE account_id = ANY(%(account_ids)s)
    AND start_date <= %(reference_date)s::date AND end_date > %(reference_date)s::date
    AND renewal_date >= %(quarter_start)s::date AND renewal_date < %(quarter_end)s::date
    AND annual_value_usd > %(threshold)s::numeric
ORDER BY contract_id;
