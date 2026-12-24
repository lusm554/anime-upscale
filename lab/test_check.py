"""Regression tests for the two-order RGB latency decision."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import check

LAB = Path(__file__).resolve().parent


class DecisionTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        results = LAB / 'results'
        base = json.loads((results / 'gpu.json').read_text())
        self.report = json.loads((results / 'verify-gpu.json').read_text())
        self.report['runs'][0].update(method='h3', ms=[18] * 50)
        self.report['runs'][1].update(method='gpu', ms=[20] * 50)
        (self.directory / 'gpu.json').write_text(json.dumps(base))
        (self.directory / 'h3.json').write_text(json.dumps(self.report['runs'][0]))

    def decide(self):
        (self.directory / 'verify-h3.json').write_text(json.dumps(self.report))
        argv = ['check.py', str(LAB.parent), '--results', str(self.directory),
                '--method', 'h3']
        with mock.patch('sys.argv', argv), mock.patch('builtins.print'):
            check.main()

    def test_both_orders(self):
        self.decide()

    def test_reject_slow_repeat_even_if_summary_claims_win(self):
        self.report['runs'][0].update(ms=[21] * 50, mean_ms=17)
        with self.assertRaises(SystemExit):
            self.decide()

    def test_reject_slow_extra_series(self):
        self.decide()
        extra = self.directory / 'repeat'
        extra.mkdir()
        for path in self.directory.glob('*.json'):
            shutil.copyfile(path, extra / path.name)
        self.report['runs'][0]['ms'] = [21] * 50
        (extra / 'verify-h3.json').write_text(json.dumps(self.report))
        with self.assertRaises(SystemExit):
            self.decide()

    def test_reject_bad_probe(self):
        self.report['runs'][0]['probe_sha256'] = 'mismatch'
        with self.assertRaisesRegex(ValueError, 'differences'):
            self.decide()

    def test_reject_incomplete_run(self):
        self.report['runs'][0]['ms'].pop()
        with self.assertRaisesRegex(ValueError, 'Invalid samples'):
            self.decide()
