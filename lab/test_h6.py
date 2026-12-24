"""Check H6 against both H2 and the frame 4 RGB reference."""

import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image


class H6Test(unittest.TestCase):

    @unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
    def test_frame_four_matches_h2_and_png(self):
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
        baseline = candidate.build(weights, 'gpu')(source)
        np.testing.assert_array_equal(baseline, expected, strict=True)
        result = candidate.build(weights, 'h6')(source)
        np.testing.assert_array_equal(result, baseline, strict=True)
        np.testing.assert_array_equal(result, expected, strict=True)
