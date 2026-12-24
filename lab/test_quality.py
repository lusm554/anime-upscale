"""Regression tests for RGB quality boundaries."""

import unittest

import numpy as np

import quality


class QualityTest(unittest.TestCase):

    def test_quality_boundaries(self):
        for error, expected in [(0, 'Exact'), (1, 'Near-lossless'),
                                (2, 'Rejected'), (255, 'Rejected')]:
            self.assertEqual(quality.classify(error), expected)

    def test_channels_pixels_and_wraparound(self):
        reference = np.array([[[255, 0, 7], [255, 0, 0]]], dtype=np.uint8)
        actual = np.array([[[254, 1, 7], [0, 0, 0]]], dtype=np.uint8)
        stats = quality.difference(actual, reference)
        self.assertEqual(stats['different_pixels'], 2)
        self.assertEqual(stats['different_bytes'], 3)
        self.assertEqual(stats['over_one'], 1)
        self.assertEqual(stats['max_error'], 255)
        self.assertEqual(stats['mean_error'], 257 / 6)
