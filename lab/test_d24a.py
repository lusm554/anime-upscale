"""Check the D24A frame layout adapters and comparison summary."""

import unittest

import numpy as np

from lab import d24a
from lab import d24a_model


class LayoutTests(unittest.TestCase):
    def test_input_uses_lut_in_rgb_channel_order(self):
        levels = np.arange(256, dtype=np.float16) / 256
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[7, 9] = [255, 157, 23]
        packed = d24a.pack_input(rgb[:, ::-1], levels)
        self.assertEqual(packed.dtype, np.float16)
        self.assertEqual(packed.shape, d24a_model.INPUT_SHAPE)
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(packed[0, :, 7, 630], levels[[255, 157, 23]])

    def test_residual_uses_actual_strides_and_preserves_channels_and_phases(self):
        residual = np.zeros(d24a_model.OUTPUT_SHAPE, dtype=np.float32)
        residual[0, :, 4, 1] = np.arange(48, dtype=np.float32) / 64
        strided = residual[:, :, :, ::-1]
        packed = d24a.pack_residual(strided)
        self.assertEqual(packed.dtype, np.float16)
        self.assertEqual(packed.shape, (1, 480, 640, 48))
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(packed[0, 4, 638], residual[0, :, 4, 1])
        self.assertTrue(d24a._audit_residual(strided, packed)['fp16_roundtrip'])

    def test_layout_rejects_wrong_output(self):
        with self.assertRaisesRegex(ValueError, 'residual'):
            d24a.pack_residual(np.empty((48, 480, 640), dtype=np.float16))


class SummaryTests(unittest.TestCase):
    def test_pooled_percentile_and_incomplete_block_contrast(self):
        rows = [
            dict(status='complete', block=1, mode='H', stable=True, max_error=1,
                 probe={'sha256': 'probe'}, timing=[
                     dict(frame=1, sha256='first', ms=dict(total=10)),
                     dict(frame=2, sha256='second', ms=dict(total=20))]),
            dict(status='complete', block=1, mode='N', stable=True, max_error=2,
                 probe={'sha256': 'other'}, timing=[
                     dict(frame=1, sha256='third', ms=dict(total=5)),
                     dict(frame=2, sha256='fourth', ms=dict(total=9))]),
            dict(status='complete', block=2, mode='H', stable=True, max_error=1,
                 probe={'sha256': 'probe'}, timing=[
                     dict(frame=1, sha256='changed', ms=dict(total=30))]),
        ]
        result = d24a.summarize(rows)
        self.assertFalse(result['complete'])
        self.assertFalse(result['methods']['H']['stable'])
        self.assertEqual(result['methods']['H']['ms']['total'], dict(mean=20, p95=29))
        self.assertEqual(result['methods']['N']['quality'], 'Rejected')
        self.assertEqual(result['blocks'][0]['delta_ms']['NH'], -8)
        self.assertIsNone(result['blocks'][1]['delta_ms']['NH'])
        self.assertEqual(result['pooled_delta_ms']['NH'], -13)
