"""From two photos to a map: reference solution"""
import numpy as np


def distance(E, a, b):
    """Already written: how far each b falls from the line where E says it should be."""
    A, B = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    lines = A @ E.T
    return np.abs((B * lines).sum(1)) / np.maximum(np.linalg.norm(lines[:, :2], axis=1), 1e-12)


def essential(a, b):
    """a, b: (n, 2) directions of the same points in two photos, n >= 8. E (3, 3) with b' E a = 0 and singular values 1, 1, 0."""
    rows = np.stack([np.outer(np.r_[q, 1], np.r_[p, 1]).ravel() for p, q in zip(a, b)])
    U, _, V = np.linalg.svd(np.linalg.svd(rows)[2][-1].reshape(3, 3))
    return U @ np.diag([1.0, 1, 0]) @ V


def triangulate(p, q, R, t):
    """The point seen as p by a camera at the origin and as q by a camera with x' = R x + t. (3,) seen from the first."""
    A, B = np.eye(3, 4), np.c_[R, t]
    X = np.linalg.svd(np.stack([p[0] * A[2] - A[0], p[1] * A[2] - A[1], q[0] * B[2] - B[0], q[1] * B[2] - B[1]]))[2][-1]
    return X[:3] / X[3]


def ransac(a, b, limit, tries, rng):
    """The E most pairs agree with (distance < limit), computed again from all of them. (E, boolean mask of the pairs kept)."""
    best = np.zeros(len(a), bool)
    for _ in range(tries):
        i = rng.choice(len(a), 8, replace=False)
        ok = distance(essential(a[i], b[i]), a, b) < limit
        if ok.sum() > best.sum():
            best = ok
    return essential(a[best], b[best]), best


def compose(p, m):
    """Pose p = (x, y, angle), then a movement m = (forward, left, turn) as seen from p. The new pose."""
    c, s = np.cos(p[2]), np.sin(p[2])
    a = (p[2] + m[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([p[0] + c * m[0] - s * m[1], p[1] + s * m[0] + c * m[1], a])


def relative(p, q):
    """The movement m such that compose(p, m) is q, with the turn between -pi and pi."""
    c, s = np.cos(p[2]), np.sin(p[2])
    dx, dy = q[0] - p[0], q[1] - p[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, (q[2] - p[2] + np.pi) % (2 * np.pi) - np.pi])


def close_loop(path, end):
    """path (n, 2): estimated positions; the last one is known to be at `end`. Spread the correction evenly along the path."""
    return path + np.linspace(0, 1, len(path))[:, None] * (np.asarray(end) - path[-1])


def ate(found, true):
    """Both (n, 2). Root mean square distance after the rotation and the shift (no scale, no mirror) that fit best."""
    f, g = found - found.mean(0), true - true.mean(0)
    U, _, V = np.linalg.svd(f.T @ g)
    R = V.T @ np.diag([1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T
    return float(np.sqrt(((f @ R.T - g) ** 2).sum(1).mean()))
