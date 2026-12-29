"""Measure a box from a depth map: reference solution"""
import numpy as np


def to_depth(disparity, f, baseline):
    """Disparity in pixels -> distance in metres, f * baseline / d. nan where d <= 0."""
    d = np.asarray(disparity, float)
    out = np.full(d.shape, np.nan)
    ok = d > 0
    out[ok] = f * baseline / d[ok]
    return out


def to_points(depth_mm, f, cx, cy):
    """Depth map (H, W) in millimetres -> points (n, 3) in metres: x right, y down, z forward. Pixels at 0 are skipped."""
    z = np.asarray(depth_mm, float) / 1000
    v, u = np.mgrid[:z.shape[0], :z.shape[1]]
    ok = z > 0
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1)[ok]


def find_plane(points, tolerance=0.005, tries=200, seed=0):
    """RANSAC. Returns (normal, point, on): unit vector, a point of the plane, boolean array of the points within tolerance."""
    rng, best = np.random.default_rng(seed), None
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        on = np.abs((points - a) @ n) < tolerance
        if best is None or on.sum() > best[2].sum():
            best = n, a, on
    return best


def box_height(depth_mm, f, cx, cy, tolerance=0.005):
    """Height in metres of the box standing on the main plane: median of the distances of the points off the plane."""
    points = to_points(depth_mm, f, cx, cy)
    n, a, on = find_plane(points, tolerance)
    return float(np.median(np.abs((points - a) @ n)[~on]))
