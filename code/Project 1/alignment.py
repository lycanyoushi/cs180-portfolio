"""CS180 Project 1: translation alignment, implemented with NumPy.

Internal shifts are (dy, dx): positive values move DOWN and RIGHT.
The CLI/report also export (x, y) = (dx, dy), as requested by the assignment.
No registration, correlation-search, or pyramid-building library is used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import img_as_float32, io
from skimage.transform import rescale


@dataclass(frozen=True)
class Settings:
    metric: str = "ncc"
    features: str = "intensity"
    crop_fraction: float = 0.10
    coarse_radius: int = 15
    refine_radius: int = 3
    smallest_side: int = 300

    def __post_init__(self):
        if self.metric not in {"l2", "ncc"}:
            raise ValueError("metric must be l2 or ncc")
        if self.features not in {"intensity", "gradient"}:
            raise ValueError("features must be intensity or gradient")
        if not 0 <= self.crop_fraction < 0.45:
            raise ValueError("crop_fraction must be in [0, 0.45)")
        if self.coarse_radius < 0 or self.refine_radius < 0:
            raise ValueError("search radii must be nonnegative")
        if self.smallest_side < 4 * self.coarse_radius + 8:
            raise ValueError("smallest_side is too small for the coarse search")


def split_channels(scan: np.ndarray):
    """Convert uint8/uint16 to [0, 1] floats and split stacked B, G, R."""
    if scan.ndim != 2 or min(scan.shape) < 3:
        raise ValueError("Expected a 2D grayscale scan with three vertical exposures")
    image = img_as_float32(scan)
    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite pixels")
    height = image.shape[0] // 3
    return image[:height], image[height:2 * height], image[2 * height:3 * height]


def load_channels(path: str | Path):
    return split_channels(io.imread(path))


def shift_channel(channel: np.ndarray, dy: int, dx: int):
    return np.roll(channel, shift=(int(dy), int(dx)), axis=(0, 1))


def l2_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    difference = np.asarray(reference, dtype=np.float32) - np.asarray(candidate, dtype=np.float32)
    return sqrt(float(np.einsum("ij,ij->", difference, difference, dtype=np.float64)))


def ncc_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Mean-subtracted normalized cross-correlation; larger is better."""
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    denominator = sqrt(float(np.sum(a * a) * np.sum(b * b)))
    if denominator <= 1e-14:
        raise ValueError("NCC is undefined for a constant image region")
    return float(np.clip(np.sum(a * b) / denominator, -1, 1))


def gradient_magnitude(image: np.ndarray):
    """Optional feature: central differences, with one-sided image boundaries."""
    dy = np.empty_like(image)
    dx = np.empty_like(image)
    dy[1:-1] = (image[2:] - image[:-2]) * 0.5
    dy[0], dy[-1] = image[1] - image[0], image[-1] - image[-2]
    dx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) * 0.5
    dx[:, 0], dx[:, -1] = image[:, 1] - image[:, 0], image[:, -1] - image[:, -2]
    return np.hypot(dy, dx)


def build_pyramid(image: np.ndarray, smallest_side: int = 300):
    """Explicit list: original, half size, quarter size, ... ."""
    levels = [image]
    while min(levels[-1].shape) > smallest_side:
        smaller = rescale(levels[-1], 0.5, anti_aliasing=True, preserve_range=True)
        levels.append(np.asarray(smaller, dtype=np.float32))
    return levels


def comparison_bounds(shape, center, radius, crop_fraction):
    """One fixed reference rectangle valid for EVERY trial in this search.

    After shifting by (dy, dx), a reference pixel (y, x) corresponds to
    moving[y-dy, x-dx]. Bounds exclude a reference-image margin and all
    wrapped pixels. Moving-image margins vary with each trial's displacement.
    The same number of pixels is scored for every candidate.
    """
    h, w = shape
    cy, cx = center
    my, mx = int(h * crop_fraction), int(w * crop_fraction)
    y0 = max(my, cy + radius, 0)
    x0 = max(mx, cx + radius, 0)
    y1 = min(h - my, h + cy - radius, h)
    x1 = min(w - mx, w + cx - radius, w)
    if y1 - y0 < 4 or x1 - x0 < 4:
        raise ValueError("Search window leaves too little common interior; reduce radius/center")
    return y0, y1, x0, x1


def find_best_shift(reference, moving, radius=15, *, center=(0, 0),
                    metric="ncc", crop_fraction=0.10):
    """Exhaustively search a square around an ABSOLUTE (dy, dx) estimate.

    Moving-image slices are equivalent to rolling then cropping, but avoid
    copying a full-resolution image for each candidate. NCC uses the algebraic
    expansion of centered dot products; this is the same metric as ncc_score.
    Returns (best_shift, minimized_score, number_of_candidates).
    """
    if reference.ndim != 2 or reference.shape != moving.shape:
        raise ValueError("Reference and moving images must have equal 2D shapes")
    if radius < 0 or metric not in {"l2", "ncc"} or not 0 <= crop_fraction < 0.45:
        raise ValueError("Invalid search parameters")
    reference = np.asarray(reference, dtype=np.float32)
    moving = np.asarray(moving, dtype=np.float32)
    cy, cx = map(int, center)
    y0, y1, x0, x1 = comparison_bounds(reference.shape, (cy, cx), radius, crop_fraction)
    a = reference[y0:y1, x0:x1]
    n = a.size
    if metric == "ncc":
        sum_a = float(np.sum(a, dtype=np.float64))
        var_a = float(np.einsum("ij,ij->", a, a, dtype=np.float64)) - sum_a * sum_a / n
        if var_a <= 1e-14:
            raise ValueError("Reference interior has no contrast for NCC")
    best_shift, best_score, best_distance = None, float("inf"), float("inf")
    for dy in range(cy - radius, cy + radius + 1):
        for dx in range(cx - radius, cx + radius + 1):
            b = moving[y0-dy:y1-dy, x0-dx:x1-dx]
            if metric == "l2":
                score = l2_score(a, b)
            else:
                sum_b = float(np.sum(b, dtype=np.float64))
                var_b = float(np.einsum("ij,ij->", b, b, dtype=np.float64)) - sum_b * sum_b / n
                if var_b <= 1e-14:
                    continue
                cross = float(np.einsum("ij,ij->", a, b, dtype=np.float64)) - sum_a * sum_b / n
                score = 1.0 - float(np.clip(cross / sqrt(var_a * var_b), -1, 1))
            distance = (dy-cy)**2 + (dx-cx)**2
            if score < best_score - 1e-12 or (abs(score-best_score) <= 1e-12 and distance < best_distance):
                best_shift, best_score, best_distance = (dy, dx), score, distance
    if best_shift is None or not np.isfinite(best_score):
        raise ValueError("No finite alignment score was found")
    return best_shift, best_score, (2 * radius + 1)**2


def align_pyramids(reference_levels, moving_levels, settings: Settings):
    """Coarse-to-fine search; carry an estimate toward level zero."""
    if len(reference_levels) != len(moving_levels):
        raise ValueError("Pyramid level counts differ")
    shift = (0, 0)
    trace = []
    previous_shape = None
    for level in range(len(reference_levels) - 1, -1, -1):
        reference, moving = reference_levels[level], moving_levels[level]
        if previous_shape is None:
            center, radius = (0, 0), settings.coarse_radius
        else:
            # Actual ratios account for odd image dimensions rounded by resizing.
            center = tuple(int(round(shift[i] * reference.shape[i] / previous_shape[i])) for i in (0, 1))
            radius = settings.refine_radius
        shift, score, count = find_best_shift(
            reference, moving, radius, center=center, metric=settings.metric,
            crop_fraction=settings.crop_fraction
        )
        trace.append({"level": level, "shape": list(reference.shape), "center_dy_dx": list(center),
                      "shift_dy_dx": list(shift), "correction_dy_dx": [shift[i]-center[i] for i in (0, 1)],
                      "radius": radius, "score": score, "candidates": count,
                      "at_search_boundary": any(abs(shift[i]-center[i]) == radius for i in (0, 1)) if radius else False})
        previous_shape = reference.shape
    return shift, trace


def align_channels(blue, green, red, *, settings=None, method="pyramid"):
    settings = settings or Settings()
    if method not in {"single", "pyramid"}:
        raise ValueError("method must be single or pyramid")
    start = perf_counter()
    pyramid_start = perf_counter()
    channels = (blue, green, red)
    pyramids = [build_pyramid(c, settings.smallest_side) if method == "pyramid" else [c] for c in channels]
    if settings.features == "gradient":
        pyramids = [[gradient_magnitude(level) for level in p] for p in pyramids]
    pyramid_seconds = perf_counter() - pyramid_start
    g_shift, g_trace = align_pyramids(pyramids[0], pyramids[1], settings)
    r_shift, r_trace = align_pyramids(pyramids[0], pyramids[2], settings)
    return {"method": method, "settings": asdict(settings), "channel_shape": list(blue.shape),
            "green_dy_dx": list(g_shift), "red_dy_dx": list(r_shift),
            "green_xy": [g_shift[1], g_shift[0]], "red_xy": [r_shift[1], r_shift[0]],
            "green_trace": g_trace, "red_trace": r_trace,
            "pyramid_seconds": pyramid_seconds, "alignment_seconds": perf_counter()-start}


def common_bounds(shape, shifts):
    """Rectangle where all shifted channels contain original, unwrapped pixels."""
    h, w = shape
    shifts = [(0, 0), *shifts]
    y0, x0 = max(s[0] for s in shifts), max(s[1] for s in shifts)
    y1, x1 = min(h+s[0] for s in shifts), min(w+s[1] for s in shifts)
    if y1 <= y0 or x1 <= x0:
        raise ValueError("The shifted channels have no common overlap")
    return y0, y1, x0, x1


def compose_rgb(blue, green, red, green_shift, red_shift):
    """Roll original intensity channels, then remove only invalid overlap."""
    bounds = common_bounds(blue.shape, (green_shift, red_shift))
    y0, y1, x0, x1 = bounds
    rgb = np.stack((shift_channel(red, *red_shift)[y0:y1, x0:x1],
                    shift_channel(green, *green_shift)[y0:y1, x0:x1],
                    blue[y0:y1, x0:x1]), axis=-1)
    return rgb, bounds
