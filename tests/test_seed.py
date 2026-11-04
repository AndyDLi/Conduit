from datetime import date
from decimal import Decimal
from pathlib import Path
import tempfile
import json
import unittest
from uuid import uuid4
from unittest.mock import patch

import psycopg
from psycopg import sql

from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.seed.generate import generate
from conduit.seed.artifacts import read_dataset, write_dataset
from conduit.seed.load import load_dataset


class GenerationTests(unittest.TestCase):
    def test_reproducible_records_and_stable_ids(self):
        records = generate()
        self.assertEqual(len(records['accounts']), 3000)
        names = [row['name'] for row in records['accounts']]
        self.assertEqual(len({name.casefold() for name in names}), 3000)
        self.assertEqual(records, generate())
        other = generate(seed=43)
        self.assertNotEqual(records, other)
        for table, rows in records.items():
            key = next(iter(rows[0]))
            ids = [row[key] for row in rows]
            self.assertEqual(len(ids), len(set(ids)))
            if table == 'accounts':
                self.assertEqual(ids, [row[key] for row in other[table]])
        accounts = {row['account_id'] for row in records['accounts']}
        for row in records['contracts']:
            self.assertIn(row['account_id'], accounts)
            self.assertIsInstance(row['annual_value_usd'], str)
            self.assertGreaterEqual(Decimal(row['annual_value_usd']), 0)
            self.assertLess(date.fromisoformat(row['start_date']), date.fromisoformat(row['end_date']))
            self.assertLessEqual(row['start_date'], '2026-10-20')
            self.assertIn(row['renewal_date'], (None, row['end_date']))
        for row in records['support_tickets']:
            self.assertIn(row['account_id'], accounts)
            self.assertLessEqual(row['opened_on'], row['closed_on'] or '2026-10-20')
            self.assertLessEqual(row['closed_on'] or row['opened_on'], '2026-10-20')

    def test_explicit_business_edges(self):
        records = generate()
        self.assertEqual(
            [row['name'] for row in records['accounts'][:3]],
            ['Microsoft', 'Apple', 'Google'],
        )
        self.assertIsNone(records['accounts'][0]['industry'])
        contracts = records['contracts']
        first = [row for row in contracts if row['account_id'] == 'A000001']
        self.assertEqual(len(first), 2)
        self.assertEqual(sum(Decimal(row['annual_value_usd']) for row in first), Decimal('80000.00'))
        self.assertEqual({row['renewal_date'] for row in first}, {'2027-01-01', '2027-04-01'})
        self.assertEqual(len([r for r in records['support_tickets'] if r['account_id'] == 'A000001']), 3)
        self.assertEqual(next(r for r in contracts if r['account_id'] == 'A000003')['end_date'], '2026-10-20')
        fourth = next(r for r in contracts if r['account_id'] == 'A000004')
        self.assertEqual(fourth['start_date'], '2026-10-20')
        self.assertEqual(fourth['annual_value_usd'], '0.00')
        self.assertIsNone(fourth['renewal_date'])
        self.assertFalse(any(r['account_id'] == 'A000005' for r in contracts))

    def test_artifacts_round_trip_and_safe_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'relational'
            records = generate(count=7)
            write_dataset(target, records)
            write_dataset(target, records)
            loaded, manifest = read_dataset(target)
            self.assertEqual(loaded, records)
            self.assertEqual(manifest['dataset_version'], 'synthetic-v2')
            path = target / 'accounts.jsonl'
            path.write_bytes(path.read_bytes() + b'{}\n')
            with self.assertRaisesRegex(ValueError, 'count'):
                read_dataset(target)
            with self.assertRaises(ValueError):
                write_dataset(target, records)

    def test_catalog_rejects_invalid_or_insufficient_names(self):
        valid = ['Microsoft', 'Apple', 'Google', 'NVIDIA', 'Samsung', 'Costco', 'Nike']
        for names in (valid[:-1], valid[:-1] + [' '], valid[:-1] + ['microsoft']):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'names.json'
                path.write_text(json.dumps({'names': names}))
                with patch('conduit.seed.generate.COMPANY_NAMES', path, create=True):
                    with self.assertRaisesRegex(ValueError, 'catalog'):
                        generate(count=7)


class LoadingTests(unittest.TestCase):
    def setUp(self):
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        name = 'conduit_test_' + uuid4().hex
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
        self.db = psycopg.connect(dbname=name, connect_timeout=5)
        self.addCleanup(self.db.close)
        bootstrap(self.db)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.target = Path(self.temp.name) / 'relational'

    def test_load_repeat_and_join_values(self):
        write_dataset(self.target, generate())
        result = load_dataset(self.db, self.target)
        self.assertEqual(result['status'], 'loaded')
        self.assertEqual(result['counts']['accounts'], 3000)
        self.assertEqual(load_dataset(self.db, self.target)['status'], 'unchanged')
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(*) FROM accounts').fetchone()[0], 3000)
            value = self.db.execute("SELECT sum(annual_value_usd) FROM contracts WHERE account_id='A000001'")
            self.assertEqual(value.fetchone()[0], Decimal('80000.00'))
            joined = self.db.execute("""
                SELECT count(*) FROM contracts c JOIN support_tickets t USING (account_id)
                WHERE c.account_id='A000001'
            """)
            self.assertEqual(joined.fetchone()[0], 6)

    def test_conflicting_and_partial_database_is_preserved(self):
        write_dataset(self.target, generate(count=7))
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('existing', 'Keep me', NULL)")
        with self.assertRaisesRegex(RuntimeError, 'Existing relational data differs'):
            load_dataset(self.db, self.target)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT name FROM accounts').fetchall(), [('Keep me',)])

    def test_invalid_child_rolls_back_and_connection_recovers(self):
        records = generate(count=7)
        records['support_tickets'][0]['account_id'] = 'missing'
        write_dataset(self.target, records)
        with self.assertRaises(psycopg.errors.ForeignKeyViolation):
            load_dataset(self.db, self.target)
        with self.db.transaction():
            for table in ('accounts', 'contracts', 'support_tickets'):
                count = self.db.execute(sql.SQL('SELECT count(*) FROM {}').format(sql.Identifier(table))).fetchone()[0]
                self.assertEqual(count, 0)
        good = Path(self.temp.name) / 'good'
        write_dataset(good, generate(count=7))
        self.assertEqual(load_dataset(self.db, good)['status'], 'loaded')
