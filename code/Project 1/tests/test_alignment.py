"""Behavioral tests with independent, known translations and numeric scores."""
import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from alignment import (Settings, align_channels, common_bounds, compose_rgb,
                       find_best_shift, l2_score, ncc_score, shift_channel, split_channels)


class AlignmentTests(unittest.TestCase):
    def test_axes_and_composition(self):
        a = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(shift_channel(a, 0, 1), [[2, 0, 1], [5, 3, 4]])
        np.testing.assert_array_equal(shift_channel(a, 1, 0), [[3, 4, 5], [0, 1, 2]])

    def test_uint16_and_remainder(self):
        scan = np.zeros((13, 7), dtype=np.uint16)
        scan[:4], scan[4:8], scan[8:12], scan[12] = 65535, 32768, 0, 12345
        b, g, r = split_channels(scan)
        self.assertEqual(b.shape, (4, 7))
        self.assertEqual(b.dtype, np.float32)
        np.testing.assert_allclose(b, 1)
        np.testing.assert_allclose(g, 32768/65535, atol=1e-7)
        np.testing.assert_allclose(r, 0)

    def test_metric_values_and_brightness_invariance(self):
        a = np.array([[1., 2.], [3., 4.]])
        b = np.array([[1., 5.], [3., 8.]])
        self.assertEqual(l2_score(a, b), 5)
        self.assertAlmostEqual(ncc_score(a, 2*a+3), 1)
        with self.assertRaises(ValueError):
            ncc_score(a, np.ones_like(a))

    def test_known_shift_both_metrics(self):
        a = np.random.default_rng(8).random((99, 123)).astype(np.float32)
        b = np.roll(a, (4, -7), axis=(0, 1))
        for metric in ("l2", "ncc"):
            with self.subTest(metric=metric):
                shift, score, count = find_best_shift(a, b, 10, metric=metric)
                self.assertEqual(shift, (-4, 7))
                self.assertLess(score, 1e-6)
                self.assertEqual(count, 441)

    def test_large_shift_pyramid_odd_dimensions_and_brightness(self):
        rng = np.random.default_rng(11)
        a = gaussian_filter(rng.random((513, 607)), 2).astype(np.float32)
        g = np.roll(a, (37, -51), axis=(0, 1)) * 0.7 + 0.15
        r = np.roll(a, (-23, 44), axis=(0, 1)) * 0.8 + 0.05
        result = align_channels(a, g, r, settings=Settings(smallest_side=140))
        self.assertEqual(result["green_dy_dx"], [-37, 51])
        self.assertEqual(result["red_dy_dx"], [23, -44])
        self.assertEqual(result["green_xy"], [51, -37])
        self.assertGreater(len(result["green_trace"]), 1)

    def test_centered_search_and_overlap(self):
        a = np.random.default_rng(12).random((81, 93)).astype(np.float32)
        b = np.roll(a, (-16, 12), axis=(0, 1))
        shift, _, _ = find_best_shift(a, b, 2, center=(15, -13), metric="l2")
        self.assertEqual(shift, (16, -12))
        rgb, bounds = compose_rgb(a, b, a, shift, (0, 0))
        self.assertEqual(bounds, common_bounds(a.shape, [shift, (0, 0)]))
        np.testing.assert_allclose(rgb[:, :, 0], rgb[:, :, 1])
        np.testing.assert_allclose(rgb[:, :, 1], rgb[:, :, 2])

    def test_small_image_and_invalid_inputs(self):
        a = np.random.default_rng(4).random((18, 20)).astype(np.float32)
        self.assertEqual(find_best_shift(a, a, 0)[0], (0, 0))
        with self.assertRaises(ValueError):
            find_best_shift(a, a, 15)
        with self.assertRaises(ValueError):
            find_best_shift(a, a[:10], 2)
        with self.assertRaises(ValueError):
            find_best_shift(np.ones((50, 50)), np.ones((50, 50)), 3)


if __name__ == "__main__":
    unittest.main()
