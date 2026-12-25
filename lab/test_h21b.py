"""Check H21b filter packing independently of MPSGraph."""

import unittest

import torch

from lab import h12


class TransposedFilterTest(unittest.TestCase):

    def test_packing_reverses_taps_and_swaps_channels_bitwise(self):
        """Use distinct channels and preserve all FP16 bit patterns on round trip."""
        original = torch.arange(3 * 5 * 3 * 3, dtype=torch.int16).reshape(3, 5, 3, 3)
        original[2, 4, 0, 2] = -32768  # Negative zero.
        original[1, 3, 2, 0] = 0x7E01  # NaN payload.
        packed = h12._transpose_convolution_filter(original.view(torch.float16))
        self.assertEqual(packed.shape, (5, 3, 3, 3))
        self.assertTrue(packed.is_contiguous())
        self.assertEqual(packed.view(torch.int16)[4, 2, 2, 0].item(), -32768)
        self.assertEqual(packed.view(torch.int16)[3, 1, 0, 2].item(), 0x7E01)
        restored = h12._transpose_convolution_filter(packed).view(torch.int16)
        self.assertTrue(torch.equal(restored, original))
