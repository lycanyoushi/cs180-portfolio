"""Harris -> ANMS -> 8x8 patch descriptors -> ratio matching -> RANSAC."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from skimage.feature import corner_harris
from geometry import computeH, project, sample_pixels


def grayscale(im):
    return np.asarray(im, dtype=float) @ np.array([.2126, .7152, .0722])


def detect_corners(im, max_candidates=4000, border=22):
    gray = grayscale(im)
    response = corner_harris(gray, method='k', k=.04, sigma=1.5)
    keep = (response == maximum_filter(response, size=3)) & (response > .005*response.max())
    keep[:border] = False
    keep[-border:] = False
    keep[:, :border] = False
    keep[:, -border:] = False
    y, x = np.nonzero(keep)
    values = response[y, x]
    order = np.argsort(-values, kind='stable')[:max_candidates]
    return np.column_stack((x[order], y[order])), values[order]


def anms(points, strengths, count=250, robustness=.9):
    """r_i = min ||p_i-p_j|| for f_i < .9 f_j; rank by largest radius."""
    points = np.asarray(points, dtype=float)
    radii2 = np.full(len(points), np.inf)
    for start in range(0, len(points), 256):
        p = points[start:start+256]
        distance2 = np.sum((p[:, None]-points[None])**2, axis=2)
        stronger = strengths[start:start+len(p), None] < robustness*strengths[None]
        distance2[~stronger] = np.inf
        radii2[start:start+len(p)] = distance2.min(axis=1)
    selected = np.argsort(-radii2, kind='stable')[:count]
    return selected, np.sqrt(radii2[selected])


def descriptors(im, points):
    """Blur then sample 8x8 over a 40x40 support at 5 pixel spacing."""
    gray = gaussian_filter(grayscale(im), sigma=2.)
    dy, dx = np.meshgrid(np.arange(8)*5-17.5, np.arange(8)*5-17.5, indexing='ij')
    samples, mask = sample_pixels(gray, points[:, 0, None, None]+dx, points[:, 1, None, None]+dy)
    desc = samples.reshape(-1, 64)
    std = desc.std(axis=1)
    valid = mask.all(axis=(1, 2)) & (std > 1e-6)
    return points[valid], (desc[valid]-desc[valid].mean(axis=1, keepdims=True))/std[valid, None]


def extract(im):
    candidates, strengths = detect_corners(im)
    if len(candidates) < 4:
        raise ValueError('Insufficient textured corners')
    selected, radii = anms(candidates, strengths)
    points, desc = descriptors(im, candidates[selected])
    return {'candidates': candidates, 'strengths': strengths, 'points': points, 'descriptors': desc, 'radii': radii}


def match_features(a, b, ratio_threshold=.65):
    """SSD ratio (squared distances), plus mutual nearest-neighbor check."""
    if len(a) == 0 or len(b) < 2:
        return np.empty((0, 2), int), np.empty(0)
    distance = np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None]-2*a@b.T, 0)
    order = np.argsort(distance, axis=1)[:, :2]
    first, second = distance[np.arange(len(a)), order[:, 0]], distance[np.arange(len(a)), order[:, 1]]
    ratio = np.divide(first, second, out=np.ones_like(first), where=second > 1e-10)
    mutual = np.argmin(distance, axis=0)[order[:, 0]] == np.arange(len(a))
    keep = (ratio < ratio_threshold) & mutual
    return np.column_stack((np.arange(len(a))[keep], order[keep, 0])), ratio[keep]


def ransac(source, target, threshold=3., seed=180, max_trials=5000, confidence=.999):
    source, target = np.asarray(source), np.asarray(target)
    if len(source) < 4:
        raise ValueError('RANSAC requires >=4 matches')
    rng = np.random.default_rng(seed)
    best = np.zeros(len(source), dtype=bool)
    best_error = np.inf
    limit, trial = max_trials, 0
    while trial < max(64, limit) and trial < max_trials:
        trial += 1
        ids = rng.choice(len(source), 4, replace=False)
        try:
            H = computeH(source[ids], target[ids])
            error = np.linalg.norm(project(H, source)-target, axis=1)
        except (ValueError, np.linalg.LinAlgError):
            continue
        inliers = error < threshold
        med = np.median(error[inliers]) if inliers.any() else np.inf
        if inliers.sum() > best.sum() or (inliers.sum() == best.sum() and med < best_error):
            best, best_error = inliers, med
            success = (best.mean())**4
            if success > 0:
                limit = min(limit, 1 if success >= 1 else math.ceil(math.log(1-confidence)/math.log1p(-success)))
    if best.sum() < 4:
        raise ValueError('No homography consensus')
    # Refine and reclassify. Return mask computed from the final H itself.
    for _ in range(8):
        H = computeH(source[best], target[best])
        error = np.linalg.norm(project(H, source)-target, axis=1)
        updated = error < threshold
        if np.array_equal(updated, best):
            break
        if updated.sum() < 4:
            raise ValueError('Refinement lost consensus')
        best = updated
    error = np.linalg.norm(project(H, source)-target, axis=1)
    best = error < threshold
    return H, best, {'trials': trial, 'matches': len(source), 'inliers': int(best.sum()), 'inlier_fraction': float(best.mean()), 'median_error_px': float(np.median(error[best])), 'threshold_px': threshold, 'seed': seed}
