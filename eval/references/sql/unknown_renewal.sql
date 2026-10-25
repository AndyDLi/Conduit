SELECT contract_id, end_date, renewal_date
FROM public.contracts
WHERE account_id = %(account_id)s AND renewal_date IS NULL
ORDER BY contract_id;
