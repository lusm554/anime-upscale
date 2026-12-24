"""Verify run ordering and failure reports without using a GPU."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import verify


class VerifyTest(unittest.TestCase):

    def test_strip_probe_keeps_original_patch_and_crosses_both_edges(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        verify._change_input(frame, False)
        self.assertEqual(np.count_nonzero(frame), 32 * 32 * 3)
        verify._change_input(frame, True)
        expected = np.zeros_like(frame)
        expected[144:176] = 255
        expected[304:336] = 255
        np.testing.assert_array_equal(frame, expected)

    def test_reverse_order_and_changed_probe(self):
        for method, base in [('metal', 'esr'), ('gpu', 'esr'),
                             ('h3', 'gpu'), ('h4', 'gpu'), ('h6', 'gpu'),
                             ('h8', 'gpu'), ('h10', 'h8'), ('h11', 'h8')]:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'report.json'
                argv = ['verify.py', '.', '.', method, '--output', str(path)]
                pixels = np.zeros((11, 1, 1, 3), dtype=np.uint8)
                changed = pixels.copy()
                changed[-1, 0, 0, 0] = 255

                def measure(args, name):
                    ms = 1 if name == method else 2
                    stats = dict(method=name, mean_ms=ms, p95_ms=ms)
                    return stats, changed if name == method else pixels

                with (
                    mock.patch.object(sys, 'argv', argv),
                    mock.patch.object(verify, '_fresh_run', side_effect=measure) as calls,
                    mock.patch('builtins.print'),
                ):
                    with self.assertRaises(SystemExit) as failure:
                        verify.main()
                self.assertEqual(failure.exception.code, 1)
                self.assertEqual([c.args[1] for c in calls.call_args_list], [method, base])
                report = json.loads(path.read_text())
                self.assertEqual([r['method'] for r in report['runs']], [method, base])
                self.assertEqual(report['speedup'], 2)
                self.assertEqual(report['different_bytes'], 0)
                self.assertEqual(report['probe']['different_bytes'], 1)
