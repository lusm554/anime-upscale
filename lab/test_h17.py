"""Check tiled TensorOps convolutions and zero borders on synthetic RGB."""

import os
import unittest


@unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
class TensorFrameTest(unittest.TestCase):

    def test_sparse_convolutions_match_h14_across_frames(self):
        """Compare exact FP16 taps, signed activation, seam, and buffer reuse."""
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
            for activation in body[1::2]:
                activation.weight.fill_(1)
            for channel in range(64):
                body[0].weight[channel, channel % 3, 1, 1] = -0.5
                body[0].bias[channel] = 0.25
                for layer in range(1, 17):
                    conv = body[2 * layer]
                    source = (channel + layer) % 64
                    conv.weight[channel, source, 1, 1] = 1
                    if layer == 4:
                        row, column = divmod(channel % 9, 3)
                        conv.weight[channel, (source + 1) % 64, row, column] = 0.5
                        conv.bias[channel] = (channel % 3 - 1) * 0.125
                        body[2 * layer + 1].weight[channel] = 0.25 * (channel % 3 + 1)
            for channel in range(48):
                row, column = divmod(channel % 9, 3)
                body[-1].weight[channel, (channel + 16) % 64, row, column] = 1

        horizontal = candidate._table(2560, 960)
        vertical = candidate._table(1920, 720)
        shader = candidate._FINISH + candidate._RESIZE
        baseline = h12.build_frame(body, shader, horizontal, vertical)
        rgb = np.random.default_rng(17).integers(0, 2, (480, 640, 3), dtype=np.uint8)
        rgb *= 255
        expected = baseline(rgb)
        for method in ('h17', 'h18', 'h27a'):
            with self.subTest(method=method):
                actual = h12.build_frame(body, shader, horizontal, vertical, tensor_body=method)
                probe = rgb.copy()
                np.testing.assert_array_equal(actual(probe), expected)
                if method == 'h18':
                    # Change only the two columns on either side of the phase/contiguous seam.
                    probe[:, 575:577] ^= 255
                else:
                    probe ^= 255
                changed = baseline(probe)
                self.assertFalse(np.array_equal(changed, expected))
                np.testing.assert_array_equal(actual(probe), changed)
                probe[:] = rgb
                np.testing.assert_array_equal(actual(probe), expected)

    def test_half_accumulator_rounds_between_taps(self):
        """Distinguish accumulated half from float under cancellation."""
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
            for activation in body[1::2]:
                activation.weight.fill_(1)
            body[0].bias[0] = 1
            body[2].weight[0, 0, 0, 0] = 2048
            body[2].weight[0, 0, 0, 1] = 0.25
            body[2].weight[0, 0, 0, 2] = -2048
            for layer in body[4:-1:2]:
                layer.weight[0, 0, 1, 1] = 1
            body[-1].weight[:, 0, 1, 1] = 1

        horizontal = candidate._table(2560, 960)
        vertical = candidate._table(1920, 720)
        shader = candidate._FINISH + candidate._RESIZE
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        # Stay clear of the input padding and the Lanczos filter support.
        for method, expected in (('h17', 64), ('h27a', 0)):
            with self.subTest(method=method):
                run = h12.build_frame(body, shader, horizontal, vertical, tensor_body=method)
                np.testing.assert_array_equal(run(rgb)[8:-8, 8:-8], expected)
