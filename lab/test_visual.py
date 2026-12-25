"""Check Visually Lossless limits, temporal coverage and screening boundaries."""

import copy
import json
from pathlib import Path
import unittest

import numpy as np

import screen
import visual


class VisualTest(unittest.TestCase):

    def setUp(self):
        root = Path(__file__).resolve().parent
        self.report = json.loads((root / 'results/25/h14.json').read_text())

    def test_each_limit_is_inclusive_and_independent(self):
        row = dict(max_error=5, psnr_db=50, ssim=0.999, lpips=0.001)
        self.assertTrue(visual.passes(row))
        for key, value in [('max_error', 6), ('psnr_db', 49.99999), ('ssim', 0.998999),
                           ('lpips', 0.001001), ('psnr_db', None), ('lpips', float('nan'))]:
            with self.subTest(key=key):
                self.assertFalse(visual.passes(dict(row, **{key: value})))
        self.assertTrue(visual.passes(dict(row, psnr_db=None, max_error=0)))

    def test_flicker_uses_signed_error_and_requires_all_frames(self):
        error = np.full((3, 4, 3), -1, dtype=np.int16)
        self.assertEqual(visual.temporal_rmse(error, error), 0)
        self.assertEqual(visual.temporal_rmse(error, -error), 2)
        self.assertTrue(visual.accepted(self.report))
        self.report['video'][1]['temporal_rmse'] = 2
        self.assertFalse(visual.accepted(self.report))
        self.report['video'][1]['temporal_rmse'] = visual.LIMITS['temporal_rmse']
        self.assertTrue(visual.accepted(self.report))
        self.report['video'].pop()
        self.assertFalse(visual.accepted(self.report))

    def test_probe_and_bad_single_frame_cannot_hide_in_mean(self):
        for key in ('probe', 'frames', 'video'):
            report = copy.deepcopy(self.report)
            row = report[key] if key == 'probe' else report[key][-1]
            row['ssim'] = 0.98
            self.assertFalse(visual.accepted(report))

    def test_visual_gate_is_bound_to_hashes_and_keeps_near_strict(self):
        reports = {}
        pair = []
        for method, ms in [('h14', 100), ('trial', 92)]:
            report = dict(copy.deepcopy(self.report), method=method)
            reports[method] = report
            if method == 'trial':
                report['frames'][1]['max_error'] = 5
            pair.append(dict(method=method, mean_ms=ms, ms=[ms] * 50,
                             sha256=[r['sha256'] for r in report['frames']],
                             probe_sha256=report['probe']['sha256'],
                             probe=report['probe'], frames=report['frames']))
        args = ([pair], ('h14', 'trial'), dict(single_pct=5, four_pct=2))
        self.assertEqual(screen.decide(*args), 'STOP_RGB')
        self.assertEqual(screen.decide(*args, reports), 'VERIFY')
        pair[1]['sha256'][2] = 'changed'
        with self.assertRaises(ValueError):
            screen.decide(*args, reports)
