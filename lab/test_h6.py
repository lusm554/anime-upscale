"""Check candidates against their baselines and the frame 4 RGB reference."""

import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
class FrameFourTest(unittest.TestCase):

    def test_h6(self):
        self._check_frame('h6')

    def test_h7(self):
        self._check_frame('h7')

    def test_h8(self):
        """Check that reversing rows preserves RGB bytes."""
        self._check_frame('h8')

    def test_h9(self):
        """Check that reversing blocks preserves H8 and reference RGB bytes."""
        self._check_frame('h9', baseline_method='h8')

    def test_h10(self):
        """Check that 256-thread groups preserve H8 and reference RGB bytes."""
        self._check_frame('h10', baseline_method='h8')

    def test_h11(self):
        """Check that shared RGB8 input preserves H8 and reference RGB bytes."""
        self._check_frame('h11', baseline_method='h8')

    def _check_frame(self, method, baseline_method='gpu'):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        from lab import candidate

        frames = Path(__file__).resolve().parents[1] / 'frames'
        weights = Path(os.environ['ANIME_WEIGHTS']).parent
        with Image.open(frames / '480-04.png') as image:
            source = np.array(image.convert('RGB'))
        with Image.open(frames / 'ai-04.png') as image:
            expected = np.array(image.convert('RGB'))
        baseline = candidate.build(weights, baseline_method)(source)
        np.testing.assert_array_equal(baseline, expected, strict=True)
        result = candidate.build(weights, method)(source)
        np.testing.assert_array_equal(result, baseline, strict=True)
        np.testing.assert_array_equal(result, expected, strict=True)
