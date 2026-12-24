"""Check noise calibration and the parallel screening protocol."""

import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import calibrate
import gpu_queue
import journal
import screen


class ScreeningTest(unittest.TestCase):

    def _decision(self, changes, error=1):
        pairs = []
        for i, delta in enumerate(changes):
            runs = [dict(method=name, mean_ms=ms, ms=[ms] * 50, sha256=['rgb'] * 10,
                         probe_sha256='probe', probe=dict(max_error=error),
                         frames=[dict(max_error=1)] * 10)
                    for name, ms in [('a', 100), ('b', 100 + delta)]]
            pairs.append(runs[::-1] if i in (1, 2) else runs)
        return screen.decide(pairs, ('a', 'b'), dict(single_pct=5, four_pct=2))

    def test_gates(self):
        for deltas, expected in [([6], 'STOP_SLOW'), ([-6], 'VERIFY'),
                                 ([1], 'REVERSE'), ([1, -2], 'VERIFY'),
                                 ([-1, 2], 'STOP_SLOW'), ([-1, 0, 1], 'FINAL'),
                                 ([-1] * 4, 'STOP_NOISE'), ([-4] * 4, 'PASS'),
                                 ([-8, 1, 1, -8], 'STOP_ORDER')]:
            with self.subTest(deltas=deltas):
                self.assertEqual(self._decision(deltas), expected)
        self.assertEqual(self._decision([-8], error=2), 'STOP_RGB')

    def test_balanced_constant_second_run_bias(self):
        limits = calibrate.thresholds([[dict(mean_ms=100), dict(mean_ms=107)]] * 12)
        self.assertAlmostEqual(limits['single_pct'], 7)
        self.assertEqual(limits['four_pct'], 0)
        with self.assertRaises(ValueError):
            calibrate.thresholds([])

    def test_independent_logs(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                journal, 'ROOT', Path(tmp)), mock.patch.object(
                    journal.subprocess, 'check_output', return_value='abc'):
            for lane in 'ABC':
                journal.append_event('18', 'Engineer' + lane, 'start', lane)
            self.assertEqual({r['message'] for r in journal.timeline('18')}, set('ABC'))

    def test_exclusive_gpu(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                gpu_queue.subprocess, 'check_output', return_value=tmp):
            with gpu_queue.reserve():
                with (Path(tmp) / 'anime-gpu.lock').open('a') as second:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with gpu_queue.reserve():
                pass
