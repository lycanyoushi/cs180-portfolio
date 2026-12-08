"""Refine visually chosen landmark pairs using local normalized image patches.

This routine uses only the manual seeds and their least-squares homography.
It never reads Part B keypoints, descriptors, matches or RANSAC outputs.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from geometry import computeH, project, sample_pixels


def refine_landmarks(images, source, target, radius=12, iterations=2):
    source, target = np.asarray(source, float), np.asarray(target, float)
    raw_target = target.copy()
    gray = [gaussian_filter(im @ np.array([.2126, .7152, .0722]), .7) for im in images]
    yy, xx = np.mgrid[-8:9, -8:9]
    offsets = np.column_stack((xx.ravel(), yy.ravel()))
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    shifts = np.column_stack((dx.ravel(), dy.ravel()))
    H = computeH(source, target)
    scores = []
    for iteration in range(iterations):
        updated, scores = [], []
        for i, (p, q) in enumerate(zip(source, target)):
            template, valid = sample_pixels(gray[0], p[0]+offsets[:, 0], p[1]+offsets[:, 1])
            if not valid.all() or template.std() < 1e-5:
                raise ValueError('Manual landmark lacks valid textured support')
            template = (template-template.mean())/template.std()
            footprint = project(H, p[None]+offsets)-project(H, p[None])
            # Bound every candidate relative to the original visual selection.
            centers = raw_target[i]+shifts
            def evaluate(centers):
                patch, valid = sample_pixels(gray[1], centers[:, 0, None]+footprint[:, 0], centers[:, 1, None]+footprint[:, 1])
                std = patch.std(1)
                normalized = (patch-patch.mean(1, keepdims=True))/np.maximum(std[:, None], 1e-8)
                ssd = np.mean((normalized-template[None])**2, axis=1)
                ssd[~valid.all(1) | (std < 1e-5)] = np.inf
                return ssd
            ssd = evaluate(centers)
            best = centers[np.argmin(ssd)]
            # Fractional-pixel search around the best integer candidate.
            fy, fx = np.meshgrid(np.arange(-.75, 1, .25), np.arange(-.75, 1, .25), indexing='ij')
            fine = best+np.column_stack((fx.ravel(), fy.ravel()))
            inside = (np.abs(fine-raw_target[i]) <= radius).all(1)
            fine = fine[inside]
            error = evaluate(fine)
            j = np.argmin(error)
            if not np.isfinite(error[j]):
                raise ValueError('Manual landmark refinement failed')
            updated.append(fine[j])
            scores.append(float(error[j]))
        target = np.array(updated)
        H = computeH(source, target)
    return target, {'method': 'Visually selected seeds, 17x17 normalized local patches, manual-H footprint, +/-12px target search, 0.25px fine step, two least-squares iterations', 'radius_px': radius, 'iterations': iterations, 'target_shifts_px': (target-raw_target).tolist(), 'normalized_patch_ssd': scores}
