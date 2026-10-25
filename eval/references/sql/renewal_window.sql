SELECT contract_id, account_id, renewal_date
FROM public.contracts
WHERE account_id = ANY(%(account_ids)s)
    AND start_date <= %(reference_date)s::date AND end_date > %(reference_date)s::date
    AND renewal_date >= %(quarter_start)s::date AND renewal_date < %(quarter_end)s::date
ORDER BY contract_id;
