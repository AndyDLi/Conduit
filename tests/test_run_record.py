import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

from conduit.run_record import RunRecord


class RunRecordTests(unittest.TestCase):
    def test_request_clock_terminal_evidence_and_exclusive_save(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch('conduit.run_record.perf_counter', side_effect=[10, 15]),
        ):
            record = RunRecord('model-smoke')
            UUID(record.data['request_id'])
            with self.assertRaisesRegex(RuntimeError, 'finished'):
                record.save(Path(directory))
            record.finish(ValueError('private-provider-detail'))
            record.finish()
            self.assertEqual(record.data['request_seconds'], 5)
            self.assertEqual(record.data['outcome'], 'failure')
            self.assertEqual(record.data['error'], 'ValueError')
            target = record.save(Path(directory))
            self.assertEqual(target.name, record.data['request_id'] + '.json')
            saved = json.loads(target.read_text(encoding='utf-8'))
            self.assertEqual(saved, record.data)
            self.assertNotIn('private-provider-detail', target.read_text())
            self.assertNotIn(b'\r', target.read_bytes())
            with self.assertRaises(FileExistsError):
                record.save(Path(directory))
            self.assertEqual(json.loads(target.read_text()), saved)
            with self.assertRaisesRegex(RuntimeError, 'finished'):
                record.start_attempt('Hello', {'model': 'test'})

    def test_attempts_and_requests_are_independent_and_settings_are_allowlisted(self):
        first = RunRecord('model-smoke')
        one = first.start_attempt('  Hello  ', {'model': 'test', 'api_key': 'private-key'})
        two = first.start_attempt('Second', {'model': 'test'})
        second = RunRecord('model-smoke')
        first.finish()
        second.finish()
        self.assertNotEqual(one['attempt_id'], two['attempt_id'])
        self.assertNotEqual(first.data['request_id'], second.data['request_id'])
        self.assertEqual(one['prompt'], '  Hello  ')
        self.assertEqual(one['settings'], {'model': 'test'})
        self.assertIsNone(one['usage_metadata'])
        self.assertEqual(second.data['attempts'], [])
        self.assertNotIn('private-key', json.dumps(first.data))
