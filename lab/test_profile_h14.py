"""Regression coverage for H14 timing order, samples and RGB."""

import collections
import os
from pathlib import Path
import tempfile
import unittest

import profile_h14


class ProfileTest(unittest.TestCase):

    def test_balanced_schedule(self):
        calls = list(profile_h14.schedule())
        self.assertEqual(len(calls), 180)
        counts = collections.Counter((frame, mode, position % 3)
                                     for position, (frame, mode) in enumerate(calls))
        self.assertEqual(len(counts), 90)
        self.assertEqual(set(counts.values()), {2})

    @unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Requires ANIME_WEIGHTS')
    def test_profile_matches_plain(self):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('Requires MPS')
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory)
            (weights / 'anime.pth').symlink_to(Path(os.environ['ANIME_WEIGHTS']).resolve())
            report = profile_h14.measure(Path(__file__).resolve().parents[1], weights)
        self.assertEqual(len(report['samples']), 180)
        self.assertEqual(len(report['sha256']), 10)
        for row in report['samples']:
            times = row['ms']
            self.assertGreater(times['wall'], 0)
            if row['mode'] == 'plain':
                continue
            graph = ['graph'] if row['mode'] == 'full' else ['conv1', 'conv2_17', 'conv18']
            stages = ['normalize', *graph, 'finish', 'horizontal', 'vertical']
            self.assertTrue(all(times[key] > 0 for key in stages))
            self.assertAlmostEqual(times['gpu_span'], times['gap_minus_overlap']
                                   + sum(times[key] for key in stages))
