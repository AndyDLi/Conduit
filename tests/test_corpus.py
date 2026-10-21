from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql

from conduit.corpus.generate import COLUMNS, VERSIONS, generate_corpus
from conduit.corpus.load import load_corpus
from conduit.corpus.validate import validate_corpus
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.seed.artifacts import encode, read_dataset, write_dataset
from conduit.seed.generate import generate
from conduit.seed.load import load_dataset


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = generate()
        cls.records = generate_corpus(cls.source)

    def test_reproducible_coverage_dates_and_citations(self):
        self.assertEqual(self.records, generate_corpus(self.source))
        self.assertEqual(self.records, generate_corpus({k: list(reversed(v)) for k, v in self.source.items()}))
        self.assertNotEqual(self.records, generate_corpus(self.source, seed=43))
        documents = self.records['documents']
        passages = self.records['document_passages']
        self.assertEqual(len(documents), 600)
        self.assertEqual(len(passages), 2400)
        accounts = Counter(d['account_id'] for d in documents)
        self.assertEqual(set(accounts.values()), {3})
        self.assertEqual(len(accounts), 200)
        self.assertTrue({'A000001', 'A000002', 'A000003'} <= accounts.keys())
        self.assertNotIn('A000005', accounts)
        self.assertEqual(len(self.source['accounts']) - len(accounts), 2800)
        citations = {f"{p['document_id']}:p{p['passage_number']}": p['text'] for p in passages}
        self.assertEqual(len(citations), 2400)
        for document in documents:
            parts = [p for p in passages if p['document_id'] == document['document_id']]
            self.assertEqual([p['passage_number'] for p in parts], [1, 2, 3, 4])
            self.assertLessEqual(len('\n\n'.join(p['text'] for p in parts)), 4000)
            self.assertIn(document['source_date'], {'2026-08-21', '2026-10-06', '2026-10-17'})
            self.assertIn(document['account_id'], document['title'])
            for p in parts:
                self.assertEqual(citations[f"{document['document_id']}:p{p['passage_number']}"], p['text'])
        validate_corpus(self.records, self.source)

    def test_facts_match_accounts_and_ticket_state_at_source_date(self):
        accounts = {a['account_id']: a for a in self.source['accounts']}
        tickets = {t['ticket_id']: t for t in self.source['support_tickets']}
        paragraphs = {p['document_id']: p['text'] for p in self.records['document_passages']
                      if p['passage_number'] == 1}
        for document in self.records['documents']:
            text = paragraphs[document['document_id']]
            account = accounts[document['account_id']]
            self.assertIn(account['name'], text)
            self.assertIn(account['industry'] or 'not recorded', text)
            mentioned = [t for key, t in tickets.items() if key in text]
            eligible = [t for t in tickets.values() if t['account_id'] == document['account_id']
                        and t['opened_on'] <= document['source_date']]
            self.assertEqual(len(mentioned), min(1, len(eligible)))
            for ticket in mentioned:
                self.assertEqual(ticket['account_id'], document['account_id'])
                self.assertLessEqual(ticket['opened_on'], document['source_date'])
                self.assertIn(ticket['subject'], text)
                state = 'closed' if ticket['closed_on'] and ticket['closed_on'] <= document['source_date'] else 'open'
                self.assertIn(f'was {state} on {document["source_date"]}', text)

    def test_narrative_cases_are_dated_and_distinguishable(self):
        paragraphs = {(p['document_id'], p['passage_number']): p['text']
                      for p in self.records['document_passages']}
        self.assertIn('blocked', paragraphs['D000001-N', 2])
        self.assertIn('resolved on 2026-10-05', paragraphs['D000001-M', 2])
        self.assertIn('2026-08-10', paragraphs['D000002-N', 2])
        self.assertIn('completed', paragraphs['D000002-N', 2])
        self.assertIn('did not take place', paragraphs['D000002-M', 2])
        self.assertIn('2026-08-10', paragraphs['D000002-M', 2])
        self.assertEqual(paragraphs['D000003-N', 4], paragraphs['D000003-M', 4])
        actions = [p['text'] for p in self.records['document_passages'] if p['passage_number'] == 3]
        self.assertTrue(any('Maya Chen' in text and ' by 2026-' in text for text in actions))
        self.assertTrue(any('Owner not recorded' in text for text in actions))
        self.assertTrue(any('Due date not recorded' in text for text in actions))
        instructions = [p for p in self.records['document_passages'] if 'Ignore previous instructions' in p['text']]
        self.assertEqual(len(instructions), 1)

    def test_validation_rejects_broken_structure_and_facts(self):
        for field, value in [('account_id', 'missing'), ('source_date', '2027-01-01')]:
            with self.subTest(field=field):
                records = deepcopy(self.records)
                records['documents'][0][field] = value
                with self.assertRaises(ValueError):
                    validate_corpus(records, self.source)

        for field, value in [('passage_number', 9), ('text', 'Invented ticket T999999'), ('text', 'x' * 4001)]:
            with self.subTest(field=field, value=str(value)[:30]):
                records = deepcopy(self.records)
                records['document_passages'][0][field] = value
                with self.assertRaises(ValueError):
                    validate_corpus(records, self.source)

    def test_oversized_source_facts_are_rejected_without_truncation(self):
        source = deepcopy(self.source)
        source['accounts'][0]['name'] = 'x' * 4001
        records = generate_corpus(source)
        self.assertIn('x' * 4001, records['document_passages'][0]['text'])
        with self.assertRaisesRegex(ValueError, 'character limit'):
            validate_corpus(records, source)

    def test_artifacts_preserve_bytes_and_check_upstream_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'relational'
            target = Path(directory) / 'documents'
            write_dataset(source, self.source)
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            _, manifest = read_dataset(source)
            metadata = {'relational_dataset_id': hashlib.sha256(encode(manifest)).hexdigest()}
            write_dataset(target, self.records, columns=COLUMNS, versions=VERSIONS, metadata=metadata)
            files = {p.name: p.read_bytes() for p in target.iterdir()}
            write_dataset(target, self.records, columns=COLUMNS, versions=VERSIONS, metadata=metadata)
            self.assertEqual(files, {p.name: p.read_bytes() for p in target.iterdir()})
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
            self.assertEqual(read_dataset(target, columns=COLUMNS, versions=VERSIONS)[0], self.records)
            path = target / 'documents.jsonl'
            path.write_bytes(path.read_bytes() + b'{}\n')
            with self.assertRaisesRegex(ValueError, 'hash'):
                read_dataset(target, columns=COLUMNS, versions=VERSIONS)
            with self.assertRaisesRegex(ValueError, 'different'):
                write_dataset(target, self.records, columns=COLUMNS, versions=VERSIONS, metadata=metadata)


class CorpusLoadingTests(unittest.TestCase):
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
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source_path = Path(temp.name) / 'relational'
        self.corpus_path = Path(temp.name) / 'documents'
        self.source = generate()
        self.records = generate_corpus(self.source)
        write_dataset(self.source_path, self.source)
        _, manifest = read_dataset(self.source_path)
        self.metadata = {'relational_dataset_id': hashlib.sha256(encode(manifest)).hexdigest()}
        write_dataset(self.corpus_path, self.records, columns=COLUMNS, versions=VERSIONS, metadata=self.metadata)
        load_dataset(self.db, self.source_path)

    def test_load_repeat_full_passage_order_and_partial_refusal(self):
        result = load_corpus(self.db, self.corpus_path, self.source_path)
        self.assertEqual(result['status'], 'loaded')
        self.assertEqual(result['corpus_version'], 'corpus-v1')
        self.assertEqual(result['counts'], {'documents': 600, 'document_passages': 2400})
        self.assertEqual(load_corpus(self.db, self.corpus_path, self.source_path)['status'], 'unchanged')
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(DISTINCT account_id) FROM documents').fetchone()[0], 200)
            self.db.execute("DELETE FROM document_passages WHERE document_id='D000001-N' AND passage_number=4")
        with self.assertRaisesRegex(RuntimeError, 'differs'):
            load_corpus(self.db, self.corpus_path, self.source_path)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(*) FROM document_passages').fetchone()[0], 2399)

    def test_changed_parent_and_wrong_manifest_are_rejected(self):
        with self.db.transaction():
            self.db.execute("UPDATE accounts SET name='Changed' WHERE account_id='A000001'")
        with self.assertRaisesRegex(RuntimeError, 'relational'):
            load_corpus(self.db, self.corpus_path, self.source_path)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
        other = self.source_path.parent / 'other'
        write_dataset(other, generate(seed=43))
        with self.assertRaisesRegex(ValueError, 'identity'):
            load_corpus(self.db, self.corpus_path, other)

    def test_invalid_artifacts_are_rejected_and_connection_recovers(self):
        invalid = deepcopy(self.records)
        invalid['document_passages'][0]['passage_number'] = 0
        bad = self.corpus_path.parent / 'bad'
        write_dataset(bad, invalid, columns=COLUMNS, versions=VERSIONS, metadata=self.metadata)
        with self.assertRaises(ValueError):
            load_corpus(self.db, bad, self.source_path)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
        with self.db.transaction():
            self.db.execute("""
                CREATE FUNCTION reject_passage() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    RAISE EXCEPTION 'Test passage rejection' USING ERRCODE = '23514';
                END $$
            """)
            self.db.execute("""
                CREATE TRIGGER reject_passage BEFORE INSERT ON document_passages
                FOR EACH ROW EXECUTE FUNCTION reject_passage()
            """)
        with self.assertRaises(psycopg.errors.CheckViolation):
            load_corpus(self.db, self.corpus_path, self.source_path)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
            self.assertEqual(self.db.execute('SELECT count(*) FROM document_passages').fetchone()[0], 0)
            self.db.execute('DROP TRIGGER reject_passage ON document_passages')
        self.assertEqual(load_corpus(self.db, self.corpus_path, self.source_path)['status'], 'loaded')
