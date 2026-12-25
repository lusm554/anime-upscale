"""Regression tests for the D21A schedule and overflow exclusion."""

import unittest

from lab import d21a


class BodyDiagnosticPlanTest(unittest.TestCase):

    def test_balanced_order_keeps_pairs_and_controls_adjacent(self):
        rows = d21a.conditions()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({row['id'] for row in rows}), 32)
        base = [row['id'] for row in rows]
        self.assertEqual(base[-4:], ['G16P', 'T16P', 'G16split', 'T16wrap'])
        for graph, tensor in zip(base[0:30:2], base[1:30:2], strict=True):
            self.assertEqual(graph, 'G' + tensor[1:])
        self.assertEqual(d21a.block_orders(rows), [base, base[::-1], base[::-1], base])

    def test_overflow_excludes_both_engines_from_first_invalid_prefix(self):
        rows = d21a.conditions()
        checks = [
            dict(condition='G16B', frame=1, nonfinite=2),
            dict(condition='T8B', frame=2, nonfinite=1),
            dict(condition='T4C', frame=4, nonfinite=0),
        ]
        skips = d21a._skips(rows, checks)
        self.assertEqual(len(skips), 1)
        self.assertEqual(skips[0]['first_invalid_n'], 8)
        omitted = ['G8B', 'T8B', 'G16B', 'T16B']
        self.assertEqual(skips[0]['conditions'], omitted)
        forward, backward, reversed_again, forward_again = d21a.block_orders(rows, omitted)
        self.assertTrue(set(omitted).isdisjoint(forward))
        self.assertEqual(len(forward), 28)
        self.assertEqual(forward[-4:], ['G16P', 'T16P', 'G16split', 'T16wrap'])
        self.assertEqual(backward, forward[::-1])
        self.assertEqual(reversed_again, backward)
        self.assertEqual(forward_again, forward)

    def test_summary_retains_outlying_sample(self):
        rows = [dict(condition='G1C', ms={'gpu_span': value}) for value in (1, 1, 1, 100)]
        result = d21a.summarize(rows)['G1C']['gpu_span']
        self.assertEqual(result['mean'], 25.75)
        self.assertAlmostEqual(result['p95'], 85.15)
