SELECT coalesce(industry, 'unknown') AS industry, count(*) AS account_count
FROM public.accounts
GROUP BY industry
ORDER BY industry;
