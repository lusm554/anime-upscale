"""Check that H16 preserves the first convolution's taps and zero padding."""

import os
import unittest


@unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
class WindowFrameTest(unittest.TestCase):

    def test_sparse_taps_and_skip_match_h14(self):
        """Compare exact FP16 taps across all offsets, channels, and borders."""
        import numpy as np
        import torch
        from torch import nn

        from lab import candidate
        from lab import h12

        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(16):
            layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
        layers.append(nn.Conv2d(64, 48, 3, padding=1))
        body = nn.Sequential(*layers).to(dtype=torch.float16)
        with torch.inference_mode():
            for layer in body[::2]:
                layer.weight.zero_()
                layer.bias.zero_()
            for row in range(3):
                for column in range(3):
                    for channel in range(3):
                        tap = 3 * (3 * row + column) + channel
                        body[0].weight[tap, channel, row, column] = -0.5
                        for layer in body[2::2]:
                            layer.weight[tap, tap, 1, 1] = 1
            for activation in body[1::2]:
                activation.weight.fill_(1)
            body[1].weight.fill_(0.5)
            # Positive skip and negative taps ensure a changed tap can affect RGB.
            body[0].bias.fill_(0.25)
            rgb = np.random.default_rng(16).integers(0, 2, (480, 640, 3), dtype=np.uint8)
            rgb *= 255
            results = []
            for window_input in (False, True):
                run = h12.build_frame(
                    body, candidate._FINISH + candidate._RESIZE,
                    candidate._table(2560, 960), candidate._table(1920, 720),
                    window_input=window_input,
                )
                results.append(run(rgb))
            np.testing.assert_array_equal(*results)
