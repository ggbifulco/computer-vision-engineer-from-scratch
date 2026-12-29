"""Measure a box from a depth map

Instructions in README.md. Check your work with: python learn.py check 29
"""
import numpy as np


def to_depth(disparity, f, baseline):
    """Disparity in pixels -> distance in metres, f * baseline / d. nan where d <= 0."""
    raise NotImplementedError("your turn")


def to_points(depth_mm, f, cx, cy):
    """Depth map (H, W) in millimetres -> points (n, 3) in metres: x right, y down, z forward. Pixels at 0 are skipped."""
    raise NotImplementedError("your turn")


def find_plane(points, tolerance=0.005, tries=200, seed=0):
    """RANSAC. Returns (normal, point, on): unit vector, a point of the plane, boolean array of the points within tolerance."""
    raise NotImplementedError("your turn")


def box_height(depth_mm, f, cx, cy, tolerance=0.005):
    """Height in metres of the box standing on the main plane: median of the distances of the points off the plane."""
    raise NotImplementedError("your turn")
