CREATE EXTENSION vector;

CREATE TABLE public.accounts (
    account_id text PRIMARY KEY,
    name text NOT NULL CHECK (name ~ '[^[:space:]]'),
    industry text CHECK (industry ~ '[^[:space:]]')
);

CREATE TABLE public.contracts (
    contract_id text PRIMARY KEY,
    account_id text NOT NULL REFERENCES public.accounts,
    annual_value_usd numeric(12,2) NOT NULL CHECK (annual_value_usd >= 0 AND annual_value_usd <> 'NaN'),
    start_date date NOT NULL CHECK (isfinite(start_date)),
    end_date date NOT NULL CHECK (isfinite(end_date)),
    renewal_date date,
    CHECK (start_date < end_date),
    CHECK (renewal_date = end_date)
);

CREATE TABLE public.support_tickets (
    ticket_id text PRIMARY KEY,
    account_id text NOT NULL REFERENCES public.accounts,
    subject text NOT NULL CHECK (subject ~ '[^[:space:]]'),
    opened_on date NOT NULL CHECK (isfinite(opened_on)),
    closed_on date CHECK (isfinite(closed_on)),
    CHECK (closed_on >= opened_on)
);

CREATE TABLE public.documents (
    document_id text PRIMARY KEY,
    account_id text NOT NULL REFERENCES public.accounts,
    title text NOT NULL CHECK (title ~ '[^[:space:]]'),
    document_type text NOT NULL CHECK (document_type IN ('account_note', 'meeting_summary', 'support_document')),
    source_date date NOT NULL CHECK (isfinite(source_date))
);

CREATE TABLE public.document_passages (
    document_id text NOT NULL REFERENCES public.documents,
    passage_number integer NOT NULL CHECK (passage_number > 0),
    text text NOT NULL CHECK (text ~ '[^[:space:]]'),
    PRIMARY KEY (document_id, passage_number)
);

CREATE INDEX contracts_account_id_idx ON public.contracts (account_id);
CREATE INDEX contracts_renewal_date_idx ON public.contracts (renewal_date);
CREATE INDEX support_tickets_account_id_idx ON public.support_tickets (account_id);
CREATE INDEX documents_account_id_idx ON public.documents (account_id);
