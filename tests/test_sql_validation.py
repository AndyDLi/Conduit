import unittest

from conduit.sql_validation import validate_sql


class SqlValidationTests(unittest.TestCase):
    def test_accepts_supported_reads(self):
        for sql in (
            '''SELECT a.account_id, COUNT(c.contract_id), COALESCE(SUM(c.annual_value_usd), 0)
               FROM "public"."accounts" AS a
               LEFT JOIN public.contracts AS c ON c.account_id = a.account_id
               WHERE a.name <> 'A;B' GROUP BY a.account_id ORDER BY a.account_id; -- ;''',
            '''WITH c AS (
                   SELECT COUNT(*) AS contracts, SUM(annual_value_usd) AS acv
                   FROM public.contracts WHERE start_date <= DATE '2026-10-20'
               ), t AS (
                   SELECT COUNT(*) FILTER (WHERE closed_on IS NULL) AS open_tickets
                   FROM public.support_tickets
               ) SELECT c.*, t.* FROM c CROSS JOIN t''',
            '''WITH "Scoped" AS (SELECT account_id FROM public.accounts),
                    matched AS (SELECT account_id FROM "Scoped")
               SELECT account_id FROM matched WHERE EXISTS (
                   WITH tickets AS (SELECT account_id FROM public.support_tickets)
                   SELECT 1 FROM tickets JOIN "Scoped" USING (account_id)
               )''',
            '''SELECT pg_catalog.count(*) FROM public.contracts
               WHERE CAST(annual_value_usd AS numeric(12,2)) > 50000
                 AND account_id IN ('A000001', 'A000002')''',
        ):
            with self.subTest(sql=sql):
                self.assertEqual(validate_sql(sql), 'valid')

    def test_rejects_prohibited_query_structures(self):
        for sql in (
            'SELECT account_id FROM public.accounts; SELECT account_id FROM public.accounts',
            'DELETE FROM public.accounts',
            'WITH changed AS (DELETE FROM public.accounts RETURNING *) SELECT 1',
            'WITH RECURSIVE a AS (SELECT account_id FROM public.accounts) SELECT * FROM a',
            'SELECT * INTO TEMP copied_accounts FROM public.accounts',
            'SELECT account_id FROM public.accounts FOR UPDATE',
            'SELECT 1 WHERE EXISTS (SELECT 1 FROM public.documents)',
            'SELECT * FROM pg_catalog.pg_class',
            'SELECT * FROM public."Accounts"',
            'SELECT * FROM accounts',
            'WITH "Scoped" AS (SELECT * FROM public.accounts) SELECT * FROM scoped',
            'WITH a AS (SELECT * FROM b), b AS (SELECT * FROM public.accounts) SELECT * FROM a',
            '''SELECT * FROM (WITH internal AS (SELECT * FROM public.accounts)
               SELECT * FROM internal) AS visible JOIN internal ON TRUE''',
            'SELECT account_id FROM public.accounts ORDER BY pg_catalog.pg_sleep(1)',
            'SELECT public.count(account_id) FROM public.accounts',
            'SELECT * FROM generate_series(1, 5)',
            'SELECT account_id::public.custom_type FROM public.accounts',
            "SELECT account_id FROM public.accounts WHERE account_id OPERATOR(public.=) 'A000001'",
            'SELECT account_id FROM public.accounts ORDER BY account_id USING OPERATOR(public.<)',
        ):
            with self.subTest(sql=sql):
                self.assertEqual(validate_sql(sql), 'prohibited')

    def test_invalid_sql_has_a_distinct_result(self):
        for sql in ('SELECT account_id FROM', '-- nothing to parse'):
            with self.subTest(sql=sql):
                self.assertEqual(validate_sql(sql), 'invalid_sql')

    def test_rejects_empty_statement_before_a_read(self):
        self.assertEqual(validate_sql('; SELECT 1'), 'prohibited')
        self.assertEqual(validate_sql('/* comment ; */ SELECT 1; -- trailing comment'), 'valid')

    def test_checks_operators_used_by_subqueries(self):
        self.assertEqual(validate_sql('SELECT 1 WHERE 1 = ANY (SELECT 1)'), 'valid')
        self.assertEqual(validate_sql('SELECT 1 WHERE 1 OPERATOR(public.=) ANY (SELECT 1)'), 'prohibited')

    def test_rejects_implicit_function_calls_in_qualified_column_references(self):
        for sql in (
            'SELECT a.row_to_json FROM public.accounts AS a',
            'SELECT public.accounts.pg_typeof FROM public.accounts',
        ):
            with self.subTest(sql=sql):
                self.assertEqual(validate_sql(sql), 'prohibited')

    def test_input_is_bounded_before_parsing(self):
        prefix = 'SELECT account_id FROM public.accounts -- '
        padding = 8192 - len(prefix)
        at_limit = prefix + 'é' * (padding // 2) + 'x' * (padding % 2)
        self.assertEqual(validate_sql(at_limit), 'valid')
        self.assertEqual(validate_sql(at_limit + 'é'), 'prohibited')
        self.assertEqual(validate_sql('SELECT account_id FROM public.accounts\0'), 'prohibited')
        self.assertEqual(validate_sql(prefix + '\ud800'), 'prohibited')
