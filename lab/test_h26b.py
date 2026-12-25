"""Check H26b folding after PReLU and both layers' zero padding."""

import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from lab import candidate
from lab import h12
from lab import h26b


def _body() -> nn.Sequential:
    layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
    for _ in range(16):
        layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
    layers.append(nn.Conv2d(64, 48, 3, padding=1))
    body = nn.Sequential(*layers).to(dtype=torch.float16)
    for layer in body[::2]:
        layer.weight.zero_()
        layer.bias.zero_()
    for activation in body[1::2]:
        activation.weight.fill_(1)
    # Two identical outputs, both crossing zero. Conv2 reads them at different offsets.
    body[0].weight[[0, 63], 2, 0, 2] = -0.5
    body[0].bias[[0, 63]] = 0.25
    body[1].weight[[0, 63]] = 0.5
    body[2].weight[0, 0, 2, 0] = 0.5
    body[2].weight[0, 63, 0, 2] = 0.25
    for layer in body[4::2]:
        layer.weight[0, 0, 1, 1] = 1
    return body


class NarrowFirstLayerTest(unittest.TestCase):

    def test_pivot_tie_and_rank_deficiency(self):
        """Choose the first duplicate, even when the requested rank is too high."""
        activations = np.array([[2., 2., 0., 0.], [0., 0., 1., 0.]])
        selected, reconstruction = h26b._fit(activations, 3)
        self.assertEqual(selected, [0, 2, 1])
        np.testing.assert_allclose(activations[:, selected] @ reconstruction, activations)

    @torch.inference_mode()
    def test_duplicate_channels_and_padding(self):
        """Rebuild Conv2 on a small frame including all four zero-padded edges."""
        body = _body()
        weights, biases, slopes = h12._parameters(body, True)
        self.assertLess(h26b.narrow_input_pair(weights, biases, slopes), 1e-12)
        self.assertEqual(weights[0].shape, (32, 3, 3, 3))
        self.assertEqual(weights[1].shape, (64, 32, 3, 3))
        self.assertEqual(biases[0].shape, (32,))
        self.assertEqual(slopes[0].shape, (32,))
        self.assertEqual(weights[1].dtype, torch.float16)
        self.assertTrue(weights[1].is_contiguous())

        rgb = torch.rand((1, 3, 5, 7), generator=torch.Generator().manual_seed(25))
        expected = body[:3].float()(rgb)
        hidden = functional.conv2d(rgb, weights[0].float(), biases[0].float(), padding=1)
        hidden = functional.prelu(hidden, slopes[0].float())
        actual = functional.conv2d(hidden, weights[1].float(), biases[1].float(), padding=1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_narrow_graph_matches_dense_duplicate_channels(self):
        """Run both Metal frame executors on the same padded test network."""
        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        body = _body()
        rgb = np.random.default_rng(26).integers(0, 2, (480, 640, 3), dtype=np.uint8)
        rgb *= 255
        results = []
        for narrow_first_layer in (False, True):
            run = h12.build_frame(
                body, candidate._FINISH + candidate._RESIZE,
                candidate._table(2560, 960), candidate._table(1920, 720),
                narrow_first_layer=narrow_first_layer,
            )
            results.append(run(rgb))
        np.testing.assert_array_equal(*results)
