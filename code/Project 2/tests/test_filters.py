"""Known-answer numerical checks for the Project 2 filtering algorithms."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.signal import convolve2d

from filters import (
    convolve_four_loops, convolve_two_loops, dog_comparison, gaussian_blur,
    gaussian_kernel, gaussian_stack, gradient_orientation_hsv,
    laplacian_stack, multiresolution_blend, unsharp_mask,
)


class ConvolutionTests(unittest.TestCase):
    def test_asymmetric_even_and_odd_kernels_match_scipy(self):
        image = np.arange(20, dtype=np.uint8).reshape(4, 5)
        kernels = [np.array([[2, -3]]), np.array([[1], [-2]]),
                   np.array([[1, 2], [4, -3]]),
                   np.array([[1, 2, 0], [-3, 1, 4], [2, 0, 5]]),
                   np.arange(24).reshape(6, 4) - 7]
        for implementation in (convolve_four_loops, convolve_two_loops):
            for kernel in kernels:
                with self.subTest(method=implementation.__name__, shape=kernel.shape):
                    expected = convolve2d(image.astype(float), kernel,
                                          mode="same", boundary="fill")
                    assert_allclose(implementation(image, kernel), expected,
                                    rtol=0, atol=1e-12)

    def test_direction_and_signed_output(self):
        image = np.array([[0, 1, 3, 2]], dtype=np.uint8)
        for implementation in (convolve_four_loops, convolve_two_loops):
            assert_allclose(implementation(image, [[1, -1]]), [[0, 1, 2, -1]])


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(180)

    def test_gaussian_separable_and_direct_agree_at_boundaries(self):
        image = self.rng.random((15, 17))
        kernel = gaussian_kernel(1.3)
        self.assertAlmostEqual(float(kernel.sum()), 1)
        for boundary in ("symm", "fill", "wrap"):
            expected = convolve2d(image, kernel, mode="same", boundary=boundary)
            assert_allclose(gaussian_blur(image, 1.3, boundary=boundary), expected,
                            rtol=0, atol=1e-14)

    def test_dog_agrees_in_valid_interior_but_not_cropped_boundary(self):
        result = dog_comparison(self.rng.random((40, 43)), sigma=1.2)
        self.assertLess(result["interior_max_error"], 1e-14)
        self.assertGreater(result["full_max_error"], 1e-3)
        self.assertEqual(result["dog_x"].shape, (9, 10))
        self.assertEqual(result["dog_y"].shape, (10, 9))

    def test_unsharp_single_filter_matches_signed_arithmetic(self):
        image = self.rng.random((20, 23, 3))
        for boundary in ("symm", "fill"):
            result = unsharp_mask(image, sigma=1.2, amount=1.7, boundary=boundary)
            assert_allclose(result["single_convolution"], result["sharpened"],
                            rtol=0, atol=5e-15)
            self.assertLess(result["high_frequency"].min(), 0)
            self.assertGreater(result["sharpened"].max(), 1)
            self.assertAlmostEqual(float(result["kernel"].sum()), 1)

    def test_stack_shape_and_telescoping_reconstruction(self):
        image = self.rng.random((21, 25, 3))
        gaussian = gaussian_stack(image, levels=5, sigma=1)
        laplacian = laplacian_stack(image, levels=5, sigma=1)
        self.assertEqual(gaussian.shape, (5, 21, 25, 3))
        assert_allclose(gaussian[0], image, rtol=0, atol=0)
        assert_allclose(laplacian.sum(axis=0), image, rtol=0, atol=3e-16)
        assert_allclose(laplacian[-1], gaussian[-1], rtol=0, atol=0)

    def test_blend_constant_masks_and_identical_inputs(self):
        a = self.rng.random((24, 26, 3))
        b = self.rng.random(a.shape)
        for value in (0, 0.3, 1):
            mask = np.full(a.shape[:2], value)
            result = multiresolution_blend(a, b, mask, levels=4, sigma=1)
            assert_allclose(result["blended"], value * a + (1 - value) * b,
                            rtol=0, atol=5e-16)
        mask = self.rng.random(a.shape[:2])
        assert_allclose(multiresolution_blend(a, a, mask, levels=4)["blended"], a,
                        rtol=0, atol=5e-16)

    def test_orientation_agrees_with_reference_in_every_quadrant(self):
        # The builtin is only a test oracle; the implementation uses arithmetic.
        angles = np.linspace(-np.pi, np.pi, 10001).reshape(1, -1)
        dx, dy = np.cos(angles), np.sin(angles)
        hue = gradient_orientation_hsv(dx, dy)[..., 0]
        reference = (np.arctan2(dy, dx) / (2 * np.pi)) % 1
        circular_error = np.abs((hue - reference + 0.5) % 1 - 0.5)
        self.assertLess(float(circular_error.max()), 2e-11)
        zero = np.zeros((2, 3))
        hsv = gradient_orientation_hsv(zero, zero)
        self.assertTrue(np.isfinite(hsv).all())
        assert_allclose(hsv[..., 2], zero)


if __name__ == "__main__":
    unittest.main()
