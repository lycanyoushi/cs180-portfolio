"""Independent numerical checks with analytic or planted ground truth."""
import unittest
import numpy as np
from geometry import computeH, project, sample_pixels, warp, canvas_bounds, mosaic
from features import anms, descriptors, match_features, ransac
from manual_refine import refine_landmarks


class Numerics(unittest.TestCase):
    def test_manual_landmark_refinement_known_translation(self):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(7)
        im = gaussian_filter(rng.random((140, 160, 3)), sigma=(1, 1, 0))
        shifted = np.zeros_like(im)
        shifted[7:, 5:] = im[:-7, :-5]
        source = np.array([[35,35],[80,35],[120,35],[35,75],[80,75],[120,75],[35,110],[120,110]], float)
        truth = source+np.array([5, 7])
        seeds = truth+rng.integers(-3, 4, truth.shape)
        result, _ = refine_landmarks([im, shifted], source, seeds)
        self.assertLess(np.max(np.linalg.norm(result-truth, axis=1)), .4)

    def test_known_homography_large_coordinates(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(1000, 4000, (20, 2))
        H = np.array([[1.1, .05, 40], [-.03, .92, -50], [1e-5, -2e-5, 1.]])
        q = project(H, p)
        np.testing.assert_allclose(project(computeH(p, q), p), q, atol=1e-8)

    def test_collinear_rejected(self):
        p = np.array([[0, 0], [1, 1], [2, 2], [3, 3.]])
        with self.assertRaises(ValueError):
            computeH(p, p)

    def test_bilinear_linear_ramp_and_boundaries(self):
        y, x = np.mgrid[:5, :7]
        im = 2*x+3*y
        xx, yy = np.array([.25, 3.5, 6, -.01]), np.array([.5, 2.25, 4, 1])
        val, mask = sample_pixels(im, xx, yy)
        np.testing.assert_allclose(val[:3], (2*xx+3*yy)[:3])
        self.assertEqual(mask.tolist(), [True, True, True, False])
        val, _ = sample_pixels(im, [.5], [.5], 'nearest')
        self.assertEqual(val[0], 5)

    def test_identity_translation_and_black_support(self):
        im = np.zeros((7, 9, 3));im[3, 4] = 1
        H = np.array([[1, 0, -6], [0, 1, 2], [0, 0, 1.]])
        result, mask, origin = warp(im, H)
        np.testing.assert_allclose(result, im)
        self.assertTrue(mask.all())
        self.assertEqual(origin, (-6, 2))
        merged, _, _ = mosaic([im, im], [np.eye(3), np.eye(3)])
        np.testing.assert_allclose(merged, im)

    def test_horizon_rejected(self):
        H = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -3.]])
        with self.assertRaises(ValueError):
            canvas_bounds([np.zeros((8, 8, 3))], [H])

    def test_anms_stronger_neighbor_direction(self):
        pts = np.array([[0, 0], [1, 0], [10, 0.]])
        ids, radii = anms(pts, np.array([10., 8., 7.]), 2)
        self.assertEqual(ids.tolist(), [0, 2])
        self.assertTrue(np.isinf(radii[0]))
        self.assertEqual(radii[1], 9.)

    def test_descriptor_gain_bias_and_duplicate_ratio(self):
        rng = np.random.default_rng(12)
        im = rng.random((80, 80, 3))*.4
        p = np.array([[30., 30], [45, 45]])
        _, d = descriptors(im, p)
        _, e = descriptors(im*1.7+.12, p)
        np.testing.assert_allclose(d, e, atol=1e-10)
        np.testing.assert_allclose(d.mean(axis=1), 0, atol=1e-10)
        np.testing.assert_allclose(d.std(axis=1), 1, atol=1e-10)
        pairs, _ = match_features(d[:1], np.repeat(d[:1], 2, axis=0))
        self.assertEqual(len(pairs), 0)

    def test_ransac_planted_outliers(self):
        rng = np.random.default_rng(91)
        p = rng.uniform(0, 600, (120, 2))
        H = np.array([[1.03, .05, 85], [-.02, .98, -12], [8e-5, -5e-5, 1.]])
        truth = project(H, p)
        q = truth+rng.normal(0, .25, truth.shape)
        q[50:] = rng.uniform(0, 700, (70, 2))
        found, mask, _ = ransac(p, q, threshold=2., max_trials=5000)
        self.assertGreaterEqual(mask[:50].sum(), 49)
        self.assertLessEqual(mask[50:].sum(), 1)
        self.assertLess(np.median(np.linalg.norm(project(found, p[:50])-truth[:50], axis=1)), .3)
        np.testing.assert_array_equal(mask, np.linalg.norm(project(found, p)-q, axis=1)<2.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
