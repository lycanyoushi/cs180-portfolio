"""Numerical building blocks for CS180 Project 2.

All computation uses signed floating point; clipping belongs only in display code.
The two teaching convolutions are NumPy-only, flip the kernel, and use the exact
zero-filled ``same`` convention of scipy.signal.convolve2d, including even kernels.
Application filters use symmetric boundaries unless explicitly requested otherwise.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d


DX = np.array([[1.0, -1.0]])
DY = DX.T.copy()


def _image(image: np.ndarray) -> np.ndarray:
    result = np.asarray(image, dtype=np.float64)
    if result.ndim not in (2, 3) or any(n == 0 for n in result.shape):
        raise ValueError("Expected a nonempty grayscale or channel-last color image.")
    if not np.isfinite(result).all():
        raise ValueError("Image values must be finite.")
    return result


def _convolution_inputs(image: np.ndarray, kernel: np.ndarray):
    source = _image(image)
    weights = np.asarray(kernel, dtype=np.float64)
    if source.ndim != 2:
        raise ValueError("The NumPy teaching convolutions accept grayscale images.")
    if weights.ndim != 2 or 0 in weights.shape or not np.isfinite(weights).all():
        raise ValueError("Expected a nonempty finite 2D kernel.")
    height, width = weights.shape
    # scipy takes full[(k-1)//2 : (k-1)//2 + n]. After flipping, an even
    # kernel therefore needs its extra padded pixel on the top/left.
    padded = np.pad(source, ((height // 2, (height - 1) // 2),
                             (width // 2, (width - 1) // 2)), mode="constant")
    return source, padded, weights[::-1, ::-1]


def convolve_four_loops(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """True 2D convolution with four loops and zero-filled SAME padding."""
    source, padded, flipped = _convolution_inputs(image, kernel)
    output = np.zeros_like(source)
    for row in range(source.shape[0]):
        for column in range(source.shape[1]):
            for kernel_row in range(flipped.shape[0]):
                for kernel_column in range(flipped.shape[1]):
                    output[row, column] += (
                        padded[row + kernel_row, column + kernel_column]
                        * flipped[kernel_row, kernel_column]
                    )
    return output


def convolve_two_loops(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """True 2D convolution using two loops and a NumPy window dot product."""
    source, padded, flipped = _convolution_inputs(image, kernel)
    output = np.zeros_like(source)
    height, width = flipped.shape
    for row in range(source.shape[0]):
        for column in range(source.shape[1]):
            window = padded[row:row + height, column:column + width]
            output[row, column] = np.sum(window * flipped)
    return output


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """Normalized outer product of cv2.getGaussianKernel, truncated at 3 sigma."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite.")
    if size is None:
        size = 2 * math.ceil(3 * sigma) + 1
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 != 1:
        raise ValueError("Gaussian size must be a positive odd integer.")
    one_dimensional = cv2.getGaussianKernel(int(size), float(sigma), cv2.CV_64F)
    return one_dimensional @ one_dimensional.T


def filter_image(image: np.ndarray, kernel: np.ndarray,
                 boundary: str = "symm") -> np.ndarray:
    """SAME convolution per color channel with an explicit SciPy boundary rule."""
    source = _image(image)
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2 or 0 in weights.shape or not np.isfinite(weights).all():
        raise ValueError("Expected a nonempty finite 2D kernel.")
    if source.ndim == 2:
        return convolve2d(source, weights, mode="same", boundary=boundary)
    return np.stack([convolve2d(source[..., channel], weights, mode="same",
                               boundary=boundary)
                     for channel in range(source.shape[2])], axis=-1)


def gaussian_blur(image: np.ndarray, sigma: float, size: int | None = None,
                  boundary: str = "symm") -> np.ndarray:
    """Efficient separable convolution, using the same cv2-derived Gaussian."""
    source = _image(image)
    kernel = gaussian_kernel(sigma, size)
    one_dimensional = kernel.sum(axis=0)
    modes = {"symm": "reflect", "fill": "constant", "wrap": "wrap"}
    if boundary not in modes:
        raise ValueError("boundary must be 'symm', 'fill', or 'wrap'.")
    result = convolve1d(source, one_dimensional, axis=0,
                        mode=modes[boundary], cval=0.0)
    return convolve1d(result, one_dimensional, axis=1,
                      mode=modes[boundary], cval=0.0)


def finite_difference(image: np.ndarray, boundary: str = "symm") -> dict:
    dx = filter_image(image, DX, boundary)
    dy = filter_image(image, DY, boundary)
    return {"dx": dx, "dy": dy, "magnitude": np.hypot(dx, dy)}


def dog_comparison(image: np.ndarray, sigma: float = 1.4,
                   size: int | None = None, boundary: str = "fill") -> dict:
    """Compare G then D with one full-support DoG convolution.

    Combining the filters uses FULL convolution, preserving the extra derivative
    sample. Sequential SAME convolutions discard intermediate values outside the
    frame, so associativity only guarantees equality in the valid interior. Both
    full-frame and interior errors are returned to make that distinction explicit.
    """
    source = _image(image)
    kernel = gaussian_kernel(sigma, size)
    blurred = gaussian_blur(source, sigma, size, boundary)
    sequential = finite_difference(blurred, boundary)
    dog_x = convolve2d(kernel, DX, mode="full")
    dog_y = convolve2d(kernel, DY, mode="full")
    direct_dx = filter_image(source, dog_x, boundary)
    direct_dy = filter_image(source, dog_y, boundary)
    margin = kernel.shape[0] // 2 + 1
    if min(source.shape[:2]) <= 2 * margin:
        raise ValueError("Image is too small for a valid-interior DoG comparison.")
    interior = np.s_[margin:-margin, margin:-margin]
    error_x = np.abs(sequential["dx"] - direct_dx)
    error_y = np.abs(sequential["dy"] - direct_dy)
    return {
        "gaussian": kernel, "blurred": blurred, "dog_x": dog_x, "dog_y": dog_y,
        "sequential_dx": sequential["dx"], "sequential_dy": sequential["dy"],
        "sequential_magnitude": sequential["magnitude"],
        "direct_dx": direct_dx, "direct_dy": direct_dy,
        "direct_magnitude": np.hypot(direct_dx, direct_dy),
        "interior_margin": margin,
        "interior_max_error": float(max(error_x[interior].max(),
                                        error_y[interior].max())),
        "full_max_error": float(max(error_x.max(), error_y.max())),
    }


def unsharp_mask(image: np.ndarray, sigma: float = 1.0, amount: float = 1.0,
                 size: int | None = None, boundary: str = "symm") -> dict:
    """I + amount*(I - G*I), and its equivalent single convolution kernel."""
    source = _image(image)
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Sharpening amount must be finite and nonnegative.")
    gaussian = gaussian_kernel(sigma, size)
    blurred = gaussian_blur(source, sigma, size, boundary)
    high_frequency = source - blurred
    kernel = -amount * gaussian
    center = kernel.shape[0] // 2
    kernel[center, center] += 1 + amount
    sharpened = source + amount * high_frequency
    return {"blurred": blurred, "high_frequency": high_frequency,
            "sharpened": sharpened, "kernel": kernel,
            "single_convolution": filter_image(source, kernel, boundary)}


def hybrid_image(low_image: np.ndarray, high_image: np.ndarray,
                 sigma_low: float = 4.0, sigma_high: float = 2.0,
                 high_weight: float = 1.0) -> dict:
    """Combine aligned low frequencies from one image and high from the other."""
    low_source, high_source = _image(low_image), _image(high_image)
    if low_source.shape != high_source.shape:
        raise ValueError("Hybrid inputs must already be aligned to the same shape.")
    if not np.isfinite(high_weight):
        raise ValueError("high_weight must be finite.")
    low = gaussian_blur(low_source, sigma_low)
    high = high_source - gaussian_blur(high_source, sigma_high)
    return {"low": low, "high": high, "hybrid": low + high_weight * high}


def gaussian_stack(image: np.ndarray, levels: int = 5,
                   sigma: float = 2.0) -> np.ndarray:
    """Same-size stack including the original at level zero.

    Each successive image smooths the previous level with sigma*2**(level-1).
    Effective variances add: level k has variance sigma**2*(4**k-1)/3.
    No resampling or built-in pyramid routines are used.
    """
    if not isinstance(levels, (int, np.integer)) or levels < 1:
        raise ValueError("levels must be a positive integer.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite.")
    stack = [_image(image).copy()]
    for level in range(1, levels):
        stack.append(gaussian_blur(stack[-1], sigma * 2 ** (level - 1)))
    return np.stack(stack)


def _laplacian_from_gaussian(gaussian: np.ndarray) -> np.ndarray:
    return np.concatenate((gaussian[:-1] - gaussian[1:], gaussian[-1:]), axis=0)


def laplacian_stack(image: np.ndarray, levels: int = 5,
                    sigma: float = 2.0) -> np.ndarray:
    """Consecutive Gaussian differences, with the coarsest residual last."""
    return _laplacian_from_gaussian(gaussian_stack(image, levels, sigma))


def multiresolution_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray,
                          levels: int = 5, sigma: float = 2.0) -> dict:
    """Blend Laplacian bands with a matching Gaussian mask stack.

    A mask value of one selects a, and zero selects b. A 2D mask is broadcast
    to color channels only after constructing the Gaussian mask stack.
    """
    a, b = _image(a), _image(b)
    mask = _image(mask)
    if a.shape != b.shape or mask.ndim != 2 or mask.shape != a.shape[:2]:
        raise ValueError("Inputs must share a shape; mask must be matching 2D.")
    if np.min(mask) < 0 or np.max(mask) > 1:
        raise ValueError("Mask values must lie between zero and one.")
    gaussian_a = gaussian_stack(a, levels, sigma)
    gaussian_b = gaussian_stack(b, levels, sigma)
    gaussian_mask = gaussian_stack(mask, levels, sigma)
    laplacian_a = _laplacian_from_gaussian(gaussian_a)
    laplacian_b = _laplacian_from_gaussian(gaussian_b)
    weights = gaussian_mask[..., None] if a.ndim == 3 else gaussian_mask
    weighted_a = weights * laplacian_a
    weighted_b = (1 - weights) * laplacian_b
    blended_stack = weighted_a + weighted_b
    return {"blended": blended_stack.sum(axis=0), "gaussian_a": gaussian_a,
            "gaussian_b": gaussian_b, "gaussian_mask": gaussian_mask,
            "laplacian_a": laplacian_a, "laplacian_b": laplacian_b,
            "weighted_a": weighted_a, "weighted_b": weighted_b,
            "blended_stack": blended_stack}


def gradient_orientation_hsv(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Encode orientation in hue and normalized magnitude in value.

    No angle or arctangent builtin is used. Reduce |dy/dx| to [0, 1], then
    use atan(r)=pi/4+atan((r-1)/(r+1)) when r>tan(pi/8). The resulting
    argument has magnitude at most sqrt(2)-1. Eleven terms of the alternating
    atan Taylor series have error below 7e-11 radians. Quadrants are restored
    explicitly. Since image y increases downward, hue increases clockwise.
    """
    dx, dy = np.asarray(dx, dtype=np.float64), np.asarray(dy, dtype=np.float64)
    if dx.ndim != 2 or dx.shape != dy.shape or not (
            np.isfinite(dx).all() and np.isfinite(dy).all()):
        raise ValueError("dx and dy must be matching finite 2D arrays.")
    abs_x, abs_y = np.abs(dx), np.abs(dy)
    denominator = np.maximum(abs_x, abs_y)
    ratio = np.divide(np.minimum(abs_x, abs_y), denominator,
                      out=np.zeros_like(dx), where=denominator != 0)
    shifted = ratio > math.sqrt(2) - 1
    z = np.where(shifted, (ratio - 1) / (ratio + 1), ratio)
    squared = z * z
    polynomial = np.zeros_like(z)
    for index in range(10, -1, -1):
        polynomial = polynomial * squared + (-1.0) ** index / (2 * index + 1)
    theta = z * polynomial + shifted * (np.pi / 4)
    theta = np.where(abs_y > abs_x, np.pi / 2 - theta, theta)
    theta = np.where(dx < 0, np.pi - theta, theta)
    theta = np.where(dy < 0, 2 * np.pi - theta, theta)
    hue = (theta / (2 * np.pi)) % 1.0
    magnitude = np.hypot(dx, dy)
    value = magnitude / max(float(magnitude.max()), np.finfo(float).tiny)
    return np.stack((hue, np.ones_like(hue), value), axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert normalized HSV to RGB for saving the orientation visualization."""
    hsv = np.asarray(hsv, dtype=np.float32).copy()
    if hsv.ndim != 3 or hsv.shape[2] != 3:
        raise ValueError("Expected an H x W x 3 HSV image.")
    hsv[..., 0] *= 360
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float64)


def fft_log_magnitude(image: np.ndarray) -> np.ndarray:
    """Centered log(1+|FFT|), safely defined at zero, on grayscale luminance."""
    source = _image(image)
    if source.ndim == 3:
        if source.shape[-1] != 3:
            raise ValueError("Color Fourier input must have three RGB channels.")
        source = source @ np.array([0.2126, 0.7152, 0.0722])
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(source))))
