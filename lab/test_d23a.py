"""Regression tests for the D23A A/A control and transition gate."""

import unittest

from lab import d23a


class CompactSlopePlanTest(unittest.TestCase):

    def test_crossover_uses_identical_schedules_and_tp_in_both_control_slots(self):
        self.assertEqual(d23a.BLOCK_ORDERS, ('AB', 'BA', 'BA', 'AB') * 4)
        self.assertEqual([d23a.slot_mode('aa', slot) for slot in 'AB'], ['TP', 'TP'])
        self.assertEqual([d23a.slot_mode('experiment', slot) for slot in 'AB'], ['TP', 'TC'])

    def test_transition_requires_mean_strictly_above_linear_p95_noise(self):
        gate = d23a.transition(_samples([0.0] * 15 + [4.0], [1.0] * 16))
        self.assertEqual(gate['noise_p95_ms'], 1)
        self.assertEqual(gate['mean_d_ms'], 1)
        self.assertFalse(gate['signal'])
        gate = d23a.transition(_samples([0.0] * 15 + [4.0], [1.125] * 16))
        self.assertTrue(gate['signal'])

    def test_transition_requires_both_orders_positive(self):
        experiment = [2 if order == 'AB' else 1 for order in d23a.BLOCK_ORDERS]
        for index in [1, 2, 5, 6]:
            experiment[index] = -1
        gate = d23a.transition(_samples([0] * 16, experiment))
        self.assertEqual(gate['mean_d_by_order_ms'], {'AB': 2.0, 'BA': 0.0})
        self.assertEqual(gate['positive_blocks'], 12)
        self.assertFalse(gate['signal'])

    def test_transition_requires_at_least_twelve_positive_blocks(self):
        gate = d23a.transition(_samples([0] * 16, [1] * 11 + [0] * 5))
        self.assertFalse(gate['signal'])
        gate = d23a.transition(_samples([0] * 16, [1] * 12 + [0] * 4))
        self.assertTrue(gate['signal'])


def _samples(control, experiment):
    return [
        dict(phase=phase, block=block, order=order, slot=slot, frame=frame,
             ms={'gpu_span': 8 + differences[block - 1] if slot == 'A' else 8})
        for phase, differences in zip(d23a.PHASES, (control, experiment), strict=True)
        for block, order in enumerate(d23a.BLOCK_ORDERS, 1)
        for slot in order
        for frame in range(1, 11)
    ]
