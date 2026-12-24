"""Journal tests without writes to the real event log."""

import tempfile
from pathlib import Path
import unittest
from unittest import mock

import journal


class JournalTest(unittest.TestCase):

    def test_timeline(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                journal, 'ROOT', Path(tmp)), mock.patch.object(
                    journal.subprocess, 'check_output', return_value='abc\n'):
            journal.append_event('02', 'Engineer', 'start', 'H3')
            journal.append_event('02', 'Verifier', 'review', 'RGB OK', 'Engineer')
            journal.append_event('02', 'Engineer', 'handoff', 'Готово')
            events = journal.timeline('02')
            self.assertEqual([e['message'] for e in events], ['H3', 'RGB OK', 'Готово'])
            self.assertEqual(events[1]['target'], 'Engineer')
            self.assertEqual(events[0]['head'], 'abc')

    def test_reject_unsafe_paths(self):
        with self.assertRaises(ValueError):
            journal.folder('../02')
        with self.assertRaises(ValueError):
            journal.append_event('02', 'Engineer', 'run', 'H3', artifact='/tmp/a')
