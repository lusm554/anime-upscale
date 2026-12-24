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

    def test_four_ordered_pairs(self):
        """Full protocols require AB BA BA AB."""
        for method in ('h4', 'h6', 'h7', 'h8', 'h9', 'h10', 'h11', 'h12'):
            with self.subTest(method=method):
                self._four_pairs(method)

    def _four_pairs(self, candidate):
        baseline = {'h9': 'h8', 'h10': 'h8', 'h11': 'h8', 'h12': 'h8'}.get(candidate, 'gpu')

        def run(method, step):
            src = self.report['runs'][int(method == baseline)]
            return dict(src, method=method, started_ns=2*step, ended_ns=2*step+1)

        def series(folder, first, reverse):
            for method, step in [(baseline, first), (candidate, first + 1)]:
                (folder / f'{method}.json').write_text(json.dumps(run(method, step)))
            pair = [run(candidate, reverse), run(baseline, reverse + 1)]
            path = folder / f'verify-{candidate}.json'
            path.write_text(json.dumps(dict(self.report, runs=pair)))

        argv = ['check.py', str(LAB.parent), '--results', str(self.directory),
                '--method', candidate]
        with mock.patch('sys.argv', argv), mock.patch('builtins.print'):
            series(self.directory, 1, 3)
            with self.assertRaises(FileNotFoundError):
                check.main()
            extra = self.directory / 'repeat'
            extra.mkdir(exist_ok=True)
            series(extra, 7, 5)
            check.main()
            series(extra, 5, 7)
            with self.assertRaisesRegex(ValueError, 'misordered'):
                check.main()

    def test_reject_bad_probe(self):
        self.report['runs'][0]['probe_sha256'] = 'mismatch'
        with self.assertRaisesRegex(ValueError, 'differences'):
            self.decide()

    def test_reject_incomplete_run(self):
        self.report['runs'][0]['ms'].pop()
        with self.assertRaisesRegex(ValueError, 'Invalid samples'):
            self.decide()

    def test_h5_stops_on_loss_but_never_accepts_one_win(self):
        """A losing first pair needs no verifier. A win needs all four."""
        base = dict(self.report['runs'][1], started_ns=1, ended_ns=2)
        (self.directory / 'gpu.json').write_text(json.dumps(base))
        trial = dict(base, method='h5', started_ns=3, ended_ns=4)
        path = self.directory / 'h5.json'
        argv = ['check.py', str(LAB.parent), '--results', str(self.directory),
                '--method', 'h5']
        with mock.patch('sys.argv', argv), mock.patch('builtins.print'):
            path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(SystemExit, 'STOP h5 pair 1'):
                check.main()
            trial['ms'] = [18] * 50
            path.write_text(json.dumps(trial))
            with self.assertRaises(FileNotFoundError):
                check.main()

    def test_screen_stops_on_tie_and_only_advances_a_win(self):
        """One win allows a verifier run without accepting the candidate."""
        for method in ('h6', 'h7', 'h8', 'h9', 'h10', 'h11', 'h12'):
            with self.subTest(method=method):
                self._screen(method)

    def _screen(self, method):
        base = dict(self.report['runs'][1], started_ns=1, ended_ns=2)
        base['method'] = {'h9': 'h8', 'h10': 'h8', 'h11': 'h8', 'h12': 'h8'}.get(method, 'gpu')
        path = self.directory / (base['method'] + '.json')
        path.write_text(json.dumps(base))
        trial = dict(base, method=method, started_ns=3, ended_ns=4)
        path = self.directory / f'{method}.json'
        argv = ['check.py', str(LAB.parent), '--results', str(self.directory),
                '--method', method, '--through', '1']
        with mock.patch('sys.argv', argv), mock.patch('builtins.print') as output:
            path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(SystemExit, f'STOP {method} pair 1'):
                check.main()
            trial['ms'] = [18] * 50
            path.write_text(json.dumps(trial))
            check.main()
            output.assert_called_with(f'CONTINUE {method} pair 2')
            trial['sha256'] = ['bad'] * 10
            path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError, 'differs from repository'):
                check.main()
