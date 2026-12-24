"""Tests for Near-lossless elimination."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import near


class NearTest(unittest.TestCase):

    def setUp(self):
        self.runs = [dict(method=name, mean_ms=ms, sha256=['rgb'] * 10,
                          probe_sha256='changed', probe=dict(max_error=1),
                          frames=[dict(max_error=1) for _ in range(10)])
                     for name, ms in [('h12', 15), ('h13', 14)]]

    def test_tie_and_errors_stop(self):
        self.assertTrue(near.won(self.runs))
        candidate = self.runs[1]
        candidate['mean_ms'] = 15
        self.assertFalse(near.won(self.runs))
        candidate['mean_ms'] = 14
        candidate['frames'][-1]['max_error'] = 2
        self.assertFalse(near.won(self.runs))
        candidate['frames'][-1]['max_error'] = 1
        candidate['probe']['max_error'] = 2
        self.assertFalse(near.won(self.runs))

    def test_new_leader_and_reverse_order(self):
        methods = ('h13', 'h14')
        for run, name in zip(self.runs, methods, strict=True):
            run['method'] = name
        self.assertEqual(near.order(2, methods), ('h14', 'h13'))
        self.assertTrue(near.won(self.runs[::-1], methods))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'pair-1.json').write_text(json.dumps(dict(runs=self.runs)))
            near.check_history(directory, 2, methods)
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                near.check_history(directory, 2)

    def test_pair_history(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaises(FileNotFoundError):
                near.check_history(directory, 2)
            for index, reverse in enumerate([False, True, True, False], 1):
                runs = self.runs[::-1] if reverse else self.runs
                self.assertEqual(near.order(index), tuple(r['method'] for r in runs))
                near.check_history(directory, index)
                path = directory / f'pair-{index}.json'
                path.write_text(json.dumps(dict(runs=runs)))
            self.runs[1]['probe_sha256'] = 'unstable'
            path = directory / 'pair-3.json'
            path.write_text(json.dumps(dict(runs=self.runs[::-1])))
            with self.assertRaisesRegex(ValueError, 'Unstable'):
                near.check_history(directory, 4)
            self.runs[1]['mean_ms'] = 16
            path.write_text(json.dumps(dict(runs=self.runs[::-1])))
            with self.assertRaisesRegex(ValueError, 'lost'):
                near.check_history(directory, 4)

    def test_compare_to_original_not_leader(self):
        with tempfile.TemporaryDirectory() as temp:
            args = mock.Mock(directory=Path(temp), repo=Path(temp), number=1,
                             methods=('h12', 'h13'))
            original = np.zeros((1, 1, 3), dtype=np.uint8)
            exact = mock.Mock()
            exact.build.return_value.return_value = original
            results = [(run, [original + offset] * 10 + [original])
                       for offset, run in enumerate(self.runs, 1)]
            for run in self.runs:
                run['p95_ms'] = run['mean_ms']
            with (mock.patch.dict('sys.modules', candidate=exact),
                  mock.patch.object(near.sys, 'path', []),
                  mock.patch.object(near, '_rgb', return_value=original),
                  mock.patch.object(near.verify, '_fresh_run', side_effect=results)):
                runs = near.measure(args)
            self.assertEqual(runs[1]['frames'][0]['max_error'], 2)
            self.assertFalse(near.won(runs))
