"""Validate arithmetic counts, balance and control hashes."""

import collections
import itertools
import json
from pathlib import Path
import unittest

import h14_mac


class ArithmeticTest(unittest.TestCase):

    def test_design(self):
        passes = list(h14_mac.schedule())
        cases = set(passes[0])
        self.assertEqual(len(cases), 8)
        for position in zip(*passes, strict=True):
            self.assertEqual(set(position), cases)
        pairs = collections.Counter(pair for order in passes for pair in itertools.pairwise(order))
        self.assertEqual(pairs, collections.Counter(itertools.permutations(cases, 2)))

    def test_arithmetic(self):
        for case, count in [('point', 0), ('quarter', 4), ('half', 8),
                            ('three_quarters', 12), ('h14', 16)]:
            self.assertEqual(len(h14_mac.kernels(case)), 16)
            self.assertEqual(h14_mac.kernels(case).count((3, 3)), count)
            macs = h14_mac.macs(case)
            self.assertEqual(macs['inner'], 640 * 480 * (16 + 8 * count) * 64**2)
            self.assertEqual(macs['total'] - macs['inner'], 640 * 480 * 9 * 64 * 51)
        self.assertEqual(h14_mac.macs('point')['inner'] * 9, h14_mac.macs('h14')['inner'])
        self.assertEqual(h14_mac.macs('quarter'), h14_mac.macs('row'))
        self.assertEqual(h14_mac.macs('row'), h14_mac.macs('column'))
        self.assertEqual(h14_mac.macs('masked'), h14_mac.macs('h14'))

    def test_replay(self):
        root = Path(__file__).parent / 'results'
        data = json.loads((root / '19/h14-mac.json').read_text())
        reference = json.loads((root / '13/pair-1.json').read_text())['runs'][1]
        self.assertEqual(data['sha256']['h14'], reference['sha256'])
        self.assertEqual(data['sha256']['point'], data['sha256']['masked'])
        self.assertEqual(len(data['traffic']), 36)
        self.assertEqual(len(data['rows']), 64)
        for row in data['rows']:
            for key in ('frame', 'graph', 'inner'):
                self.assertEqual(len(row[key]), 10)
        for case, stats in h14_mac.summarize(data['rows']).items():
            stored = data['summary'][case]
            self.assertEqual(stats['macs'], stored['macs'])
            for key in ('frame', 'graph', 'inner'):
                for metric, value in stats[key].items():
                    self.assertAlmostEqual(value, stored[key][metric])
