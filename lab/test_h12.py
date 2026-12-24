"""Verify both MPSGraph parameter modes with exact FP16 inputs and weights."""

import os
import unittest

@unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
class GraphTest(unittest.TestCase):

    def test_padding_prelu_and_nhwc_output(self):
        """Check padded taps, per-channel slopes, bias, and graph reuse."""
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        with torch.inference_mode():
            for constant_parameters in (False, True):
                with self.subTest(constant_parameters=constant_parameters):
                    self._check_graph(constant_parameters)

    def _check_graph(self, constant_parameters):
        import torch
        from torch import nn

        from lab import h12

        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(16):
            layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
        layers.append(nn.Conv2d(64, 48, 3, padding=1))
        body = nn.Sequential(*layers).to(dtype=torch.float16, memory_format=torch.channels_last)
        for convolution in body[::2]:
            convolution.weight.zero_()
            convolution.bias.zero_()
        for activation in body[1::2]:
            activation.weight.fill_(1)
        body[0].weight[0, 0, 1, 0] = 2
        body[0].bias[0] = -1
        body[0].weight[1, 2, 1, 1] = -1
        body[1].weight[0] = 0.25
        body[1].weight[1] = -0.5
        for convolution in body[2:-1:2]:
            convolution.weight[0, 0, 1, 1] = 1
            convolution.weight[1, 1, 1, 1] = 1
        body[-1].weight[47, 0, 1, 1] = 1
        body[-1].weight[3, 1, 1, 1] = 1
        body[-1].bias[3] = 0.125
        run = h12.build_body(body.to('mps'), constant_parameters=constant_parameters)

        source = torch.empty((1, 3, 480, 640), dtype=torch.float16, device='mps',
                             memory_format=torch.channels_last).zero_()
        source[:, 0] = 1
        for value in (1, -2):
            source[:, 2] = value
            expected = torch.zeros((1, 48, 480, 640), dtype=torch.float16)
            expected[:, 47] = 1
            expected[:, 47, :, 0] = -0.25
            expected[:, 3] = (0.5 if value == 1 else 2) + 0.125
            actual = run(source)
            self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
