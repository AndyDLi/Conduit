SELECT ticket_id, opened_on, closed_on
FROM public.support_tickets
WHERE account_id = %(account_id)s AND opened_on <= %(reference_date)s::date
    AND (closed_on IS NULL OR closed_on > %(reference_date)s::date)
ORDER BY ticket_id;
