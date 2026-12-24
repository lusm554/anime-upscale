"""Check native Metal frame RGB accuracy and ownership across calls."""

import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
class FrameTest(unittest.TestCase):

    def test_frame_accuracy_and_reuse(self):
        """Keep returned RGB independent when the same input storage changes."""
        for method in ('h14', 'h15', 'h19a'):
            with self.subTest(method=method):
                self._check_frame(method)

    def _check_frame(self, method):
        import numpy as np
        from PIL import Image
        import torch

        from lab import candidate

        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        frames = Path(__file__).resolve().parents[1] / 'frames'
        with Image.open(frames / '480-04.png') as image:
            rgb = np.array(image.convert('RGB'))
        with Image.open(frames / 'ai-04.png') as image:
            expected = np.array(image.convert('RGB'))

        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory)
            (weights / 'anime.pth').symlink_to(Path(os.environ['ANIME_WEIGHTS']).resolve())
            run = candidate.build(weights, method)

            baseline = candidate.build(weights, 'h14') if method == 'h19a' else None

        output = run(rgb)
        if baseline is not None:
            np.testing.assert_array_equal(output, baseline(rgb))
        self.assertEqual(output.shape, (720, 960, 3))
        self.assertEqual(output.dtype, np.uint8)
        self.assertLessEqual(np.abs(output.astype(np.int16) - expected).max(), 1)
        snapshot = output.copy()
        rgb[180:212, 310:342] ^= 255
        changed = run(rgb)
        self.assertFalse(np.array_equal(changed, snapshot))
        if baseline is not None:
            np.testing.assert_array_equal(changed, baseline(rgb))
        np.testing.assert_array_equal(output, snapshot)
        rgb[180:212, 310:342] ^= 255
        np.testing.assert_array_equal(run(np.asfortranarray(rgb)), snapshot)
