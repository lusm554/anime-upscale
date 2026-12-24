"""Verify the on-device traces and histogram interpretation without a GPU."""

import json
from pathlib import Path
import unittest

import h14_bandwidth


class BandwidthTest(unittest.TestCase):

    def test_midpoints_and_saturation(self):
        self.assertEqual(h14_bandwidth.bandwidth({'16GB/s': 1, '32GB/s': 3, '48GB/s': 0}), 20)
        for invalid in ({'16GB/s': 0, '32GB/s': 1}, {'16GB/s': 1, '48GB/s': 0},
                        {'16GB/s': 0, '32GB/s': 0}):
            with self.assertRaises(ValueError):
                h14_bandwidth.bandwidth(invalid)

    def test_replay(self):
        root = Path(__file__).parent / 'results'
        reference = json.loads((root / '13/pair-1.json').read_text())['runs'][1]['sha256']
        for name, count in [('bandwidth', 28), ('sweep', 20)]:
            report = json.loads((root / f'19/h14-{name}.json').read_text())
            self.assertEqual(len(report['rows']), count)
            for row in report['rows']:
                values = h14_bandwidth.metrics(row['counters'], row['seconds'])
                for key, value in values.items():
                    self.assertAlmostEqual(row[key], value)
                if row['mode'] == 'h14':
                    self.assertEqual(row['sha256'], reference)
                    self.assertEqual(len(row['ms']), 60)
            summary = h14_bandwidth.summarize(report['rows'])
            self.assertEqual(len(summary), len(report['summary']))
            for actual, stored in zip(summary, report['summary'], strict=True):
                for key in actual:
                    if isinstance(stored[key], float):
                        self.assertAlmostEqual(actual[key], stored[key])
                    else:
                        self.assertEqual(actual[key], stored[key])
