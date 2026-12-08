"""Projective geometry and pixel sampling, implemented with NumPy.

Points are (x,y) pixel centers. H maps source -> destination. Images use
float RGB [0,1]. A separate boolean support mask preserves valid black pixels.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def project(H, points):
    points = np.asarray(points, dtype=np.float64)
    q = np.column_stack((points, np.ones(len(points)))) @ np.asarray(H).T
    if np.any(np.abs(q[:, 2]) < 1e-12):
        raise ValueError('Point maps to infinity')
    return q[:, :2] / q[:, 2:3]


def _normalize(points):
    center = points.mean(axis=0)
    radius = np.linalg.norm(points-center, axis=1).mean()
    if radius < 1e-10:
        raise ValueError('Coincident points')
    s = np.sqrt(2)/radius
    T = np.array([[s, 0, -s*center[0]], [0, s, -s*center[1]], [0, 0, 1.]])
    return project(T, points), T


def computeH(im1_pts, im2_pts):
    """Normalized, overdetermined eight-unknown least-squares homography."""
    p = np.asarray(im1_pts, dtype=np.float64)
    q = np.asarray(im2_pts, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 2 or len(p) < 4:
        raise ValueError('Need matching N-by-2 arrays, N>=4')
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('Nonfinite points')
    p, T1 = _normalize(p)
    q, T2 = _normalize(q)
    x, y = p.T
    u, v = q.T
    A = np.zeros((2*len(p), 8))
    A[0::2] = np.column_stack((x, y, np.ones(len(p)), np.zeros((len(p), 3)), -u*x, -u*y))
    A[1::2] = np.column_stack((np.zeros((len(p), 3)), x, y, np.ones(len(p)), -v*x, -v*y))
    h, _, rank, _ = np.linalg.lstsq(A, q.reshape(-1), rcond=None)
    if rank < 8:
        raise ValueError('Degenerate correspondences')
    H = np.linalg.inv(T2) @ np.append(h, 1).reshape(3, 3) @ T1
    if abs(H[2, 2]) < 1e-12 or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError('Singular homography')
    return H/H[2, 2]


def sample_pixels(im, x, y, method='bilinear'):
    """Manual nearest/bilinear sampling; outside pixel-center extent is invalid."""
    im = np.asarray(im)
    h, w = im.shape[:2]
    x, y = np.asarray(x), np.asarray(y)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= -1e-7) & (x <= w-1+1e-7) & (y >= -1e-7) & (y <= h-1+1e-7)
    xx = np.clip(np.nan_to_num(x), 0, w-1)
    yy = np.clip(np.nan_to_num(y), 0, h-1)
    if method == 'nearest':
        values = im[np.floor(yy+.5).astype(int), np.floor(xx+.5).astype(int)]
    elif method == 'bilinear':
        x0, y0 = np.floor(xx).astype(int), np.floor(yy).astype(int)
        x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
        dx, dy = xx-x0, yy-y0
        if im.ndim == 3:
            dx, dy = dx[..., None], dy[..., None]
        values = (1-dx)*(1-dy)*im[y0, x0]+dx*(1-dy)*im[y0, x1]+(1-dx)*dy*im[y1, x0]+dx*dy*im[y1, x1]
    else:
        raise ValueError('Unknown interpolation method')
    return np.where(valid[..., None] if im.ndim == 3 else valid, values, 0), valid


def corners(im):
    h, w = im.shape[:2]
    return np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)


def canvas_bounds(images, homographies, max_pixels=24_000_000):
    points = []
    for im, H in zip(images, homographies):
        c = corners(im)
        denominator = np.column_stack((c, np.ones(4))) @ H[2]
        if denominator.min() <= 0 <= denominator.max():
            raise ValueError('Projective horizon crosses source; unbounded canvas')
        points.append(project(H, c))
    points = np.concatenate(points)
    lo, hi = np.floor(points.min(axis=0)).astype(int), np.ceil(points.max(axis=0)).astype(int)
    shape = (int(hi[1]-lo[1]+1), int(hi[0]-lo[0]+1))
    if min(shape) <= 0 or np.prod(shape) > max_pixels:
        raise ValueError('Unsafe canvas size')
    return shape, tuple(int(v) for v in lo)


def warp(im, H, method='bilinear', shape=None, origin=None):
    if shape is None:
        shape, origin = canvas_bounds([im], [H])
    if origin is None:
        origin = (0, 0)
    if min(shape) <= 0 or np.prod(shape) > 24_000_000:
        raise ValueError('Unsafe canvas size')
    output = np.zeros((*shape, *im.shape[2:]), dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    inv = np.linalg.inv(H)
    # Chunk rows to bound memory usage for large panoramas.
    for start in range(0, shape[0], 128):
        yy, xx = np.mgrid[start:min(start+128, shape[0]), :shape[1]]
        p = np.stack((xx+origin[0], yy+origin[1], np.ones_like(xx)), axis=-1) @ inv.T
        den = p[..., 2]
        ok = np.abs(den) > 1e-12
        x = np.divide(p[..., 0], den, out=np.full_like(den, np.nan, dtype=float), where=ok)
        y = np.divide(p[..., 1], den, out=np.full_like(den, np.nan, dtype=float), where=ok)
        values, valid = sample_pixels(im, x, y, method)
        output[start:start+len(yy)] = values
        mask[start:start+len(yy)] = valid & ok
    return output, mask, origin


def warpImageNearestNeighbor(im, H, **kwargs):
    """Return the warped image; use warp() when mask/origin are also needed."""
    return warp(im, H, method='nearest', **kwargs)[0]


def warpImageBilinear(im, H, **kwargs):
    """Return the warped image; use warp() when mask/origin are also needed."""
    return warp(im, H, method='bilinear', **kwargs)[0]


def mosaic(images, homographies):
    shape, origin = canvas_bounds(images, homographies)
    warped, masks = [], []
    for im, H in zip(images, homographies):
        a, m, _ = warp(im, H, shape=shape, origin=origin)
        warped.append(a)
        masks.append(m)
    weights = [distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] for m in masks]
    total = np.sum(weights, axis=0)
    blend = sum(a*w[..., None] for a, w in zip(warped, weights))/np.maximum(total[..., None], 1e-12)
    overwrite = np.zeros_like(blend)
    for a, m in zip(warped, masks):
        overwrite[m] = a[m]
    overlap = masks[0] & masks[1]
    overlap_mae = float(np.abs(warped[0][overlap]-warped[1][overlap]).mean()) if overlap.any() else None
    return blend, overwrite, {'origin': list(origin), 'shape': list(shape), 'overlap_pixels': int(overlap.sum()), 'overlap_mae': overlap_mae}


def cylindrical(im, focal):
    """Inverse cylindrical sampling, with user-selected focal length in pixels."""
    h, w = im.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    cx, cy = (w-1)/2, (h-1)/2
    theta = (xx-cx)/focal
    x = focal*np.tan(theta)+cx
    y = (yy-cy)/np.cos(theta)+cy
    return sample_pixels(im, x, y)
