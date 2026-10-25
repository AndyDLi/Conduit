SELECT contract_id, annual_value_usd
FROM public.contracts
WHERE account_id = ANY(%(account_ids)s) AND annual_value_usd > %(threshold)s::numeric
ORDER BY contract_id;
