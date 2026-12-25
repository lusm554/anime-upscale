"""Regression tests for the D22A crossover schedule and FP16 audits."""

from collections import Counter
import unittest

import numpy as np

from lab import d22a


class SlopeDiagnosticPlanTest(unittest.TestCase):

    def test_schedule_rotates_in_both_directions_and_balances_positions(self):
        blocks = d22a.block_orders()
        self.assertEqual(len(blocks), 16)
        for shift in range(8):
            first, second = blocks[2 * shift:2 * shift + 2]
            self.assertEqual([first['block'], second['block']], [2 * shift + 1, 2 * shift + 2])
            self.assertEqual([first['shift'], second['shift']], [shift, shift])
            directions = ('forward', 'reverse') if shift % 2 == 0 else ('reverse', 'forward')
            self.assertEqual((first['direction'], second['direction']), directions)
            rotation = d22a.ORDER[shift:] + d22a.ORDER[:shift]
            self.assertEqual(first['order'], rotation if shift % 2 == 0 else rotation[::-1])
            self.assertEqual(second['order'], first['order'][::-1])
        for direction in ('forward', 'reverse'):
            for position in range(8):
                self.assertEqual(Counter(row['order'][position] for row in blocks
                                         if row['direction'] == direction), Counter(d22a.ORDER))

    def test_aa_reuses_one_actual_mode_per_engine(self):
        self.assertEqual([d22a.slot_mode('aa', slot) for slot in d22a.ORDER],
                         ['TP'] * 4 + ['GP'] * 4)
        self.assertEqual(tuple(d22a.slot_mode('experiment', slot) for slot in d22a.ORDER),
                         d22a.ORDER)

    def test_half_audit_counts_signed_zero_separately(self):
        left = np.array([[[[0.0, -0.0, 1.5, 1.0]]]], dtype=np.float16).view(np.uint16)
        right = np.array([[[[-0.0, -0.0, 2.0, 1.0]]]], dtype=np.float16).view(np.uint16)
        self.assertEqual(d22a.compare_half(left, right),
                         dict(bit_mismatches=2, value_mismatches=1, signed_zero_mismatches=1,
                              max_abs=0.5, relative_l2=(0.25 / 5) ** 0.5))
