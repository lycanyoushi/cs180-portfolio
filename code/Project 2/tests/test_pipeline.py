"""Alignment checks that protect hybrid images from padded warp borders."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

import main as project


def exhaustive_rectangle_area(valid):
    """Small brute-force oracle, independent of the histogram implementation."""
    best = 0
    height, width = valid.shape
    for top in range(height):
        for bottom in range(top + 1, height + 1):
            for left in range(width):
                for right in range(left + 1, width + 1):
                    if valid[top:bottom, left:right].all():
                        best = max(best, (bottom - top) * (right - left))
    return best


class AlignmentTests(unittest.TestCase):
    def test_landmarks_determine_known_rotation_scale_translation(self):
        yy, xx = np.mgrid[:8, :9]
        image = (10 * yy + xx).astype(float)
        source_points = [(1, 1), (3, 1)]
        destination_points = [(6, 9), (6, 13)]
        warped, valid, matrix = project.warp_points(
            image, source_points, destination_points, shape=(25, 25))
        # 90-degree rotation, scale two, and translation (8, 7).
        assert_allclose(matrix, [[0, -2, 8], [2, 0, 7]], rtol=0, atol=1e-14)
        homogeneous = np.column_stack((source_points, [1, 1]))
        assert_allclose(homogeneous @ matrix.T, destination_points, rtol=0, atol=1e-14)
        # Source (x=3,y=2) maps to (x=4,y=13); this is an integer sample.
        self.assertTrue(valid[13, 4])
        self.assertEqual(warped[13, 4], image[2, 3])
        self.assertFalse(valid[24, 24])

    def test_repeated_source_landmark_is_rejected(self):
        with self.assertRaises(ValueError):
            project.warp_points(np.ones((4, 4)), [(1, 1), (1, 1)],
                                [(0, 0), (2, 0)], (4, 4))

    def test_largest_rectangle_matches_exhaustive_oracle(self):
        hole = np.ones((5, 7), dtype=bool)
        hole[2, 3] = False
        asymmetric = np.array([
            [0, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 0, 1, 1],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 0],
        ], dtype=bool)
        rng = np.random.default_rng(180)
        masks = [np.ones((3, 7), dtype=bool), hole, asymmetric]
        masks += [rng.random((5, 6)) > 0.35 for _ in range(10)]
        for number, valid in enumerate(masks):
            with self.subTest(mask=number):
                region, bounds = project.largest_rectangle(valid)
                top, bottom, left, right = bounds
                self.assertTrue(valid[region].all())
                self.assertEqual(valid[region].size, exhaustive_rectangle_area(valid))
                self.assertEqual(valid[region].shape, (bottom - top, right - left))
        with self.assertRaises(ValueError):
            project.largest_rectangle(np.zeros((3, 5), dtype=bool))

    def test_common_crop_excludes_all_partial_and_zero_warp_support(self):
        # A constant nonzero image makes even partial black-border contamination
        # observable. Different angles and extents create a nonrectangular overlap.
        low = np.full((24, 25, 3), 0.3)
        high = np.full((22, 27, 3), 0.7)
        low_points = [(3, 7), (18, 7)]
        high_points = [(4, 6), (18, 9)]
        shape = (280, 300)
        with patch.object(project, "load", side_effect=[low, high]):
            original_low, original_high, cropped_low, cropped_high, metadata = (
                project.align_faces("low.jpg", low_points, "high.jpg", high_points,
                                    shape=shape))
        self.assertIs(original_low, low)
        self.assertIs(original_high, high)
        self.assertEqual(cropped_low.shape, cropped_high.shape)
        self.assertGreater(cropped_low.size, 0)
        assert_allclose(cropped_low, 0.3, rtol=0, atol=1e-15)
        assert_allclose(cropped_high, 0.7, rtol=0, atol=1e-15)
        _, support_low, _ = project.warp_points(
            low, low_points, metadata["target_points_xy"], shape)
        _, support_high, _ = project.warp_points(
            high, high_points, metadata["target_points_xy"], shape)
        top, bottom, left, right = metadata["common_crop_top_bottom_left_right"]
        common = support_low & support_high
        self.assertTrue(common[top:bottom, left:right].all())
        self.assertFalse(common.all())
        self.assertEqual(cropped_low.shape[:2], (bottom - top, right - left))


if __name__ == "__main__":
    unittest.main()
