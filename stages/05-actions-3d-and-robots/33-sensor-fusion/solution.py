"""An honest filter: reference solution"""
import numpy as np


def fuse(a, Pa, b, Pb):
    """Two estimates (n,) with covariances (n, n). (best estimate, its covariance)."""
    K = Pa @ np.linalg.inv(Pa + Pb)
    return a + K @ (b - a), Pa - K @ Pa


def align(a, b):
    """Matching points (n, 3). (R, t) such that a @ R.T + t is as close as possible to b. R is a true rotation."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, V = np.linalg.svd((a - ca).T @ (b - cb))
    R = V.T @ np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def predict(x, P, accel, dt, noise):
    """State x = (place, speed). accel is constant during dt; noise is its standard deviation.

    New place = place + speed dt + accel dt^2 / 2. Covariance: F P F' + G G' noise^2 with G = (dt^2 / 2, dt).
    """
    F, G = np.array([[1, dt], [0, 1]]), np.array([dt * dt / 2, dt])
    return F @ x + G * accel, F @ P @ F.T + np.outer(G, G) * noise**2


def correct(x, P, z, H, r, gate=9.0):
    """z: one number measured, expected to be H @ x, with standard deviation r. (x, P, True if it was used)."""
    miss, S = z - H @ x, H @ P @ H + r**2
    if miss**2 / S > gate:
        return x, P, False
    K = P @ H / S
    return x + K * miss, P - np.outer(K, H @ P), True


def replay(states, accels, dt, noise, when, z, H, r):
    """states[i] = (x, P) after i predictions; accels[i] leads from states[i] to states[i + 1].

    z was measured at states[when] but arrives now. Returns the corrected (x, P) of now.
    """
    x, P, _ = correct(*states[when], z, H, r)
    for a in accels[when:]:
        x, P = predict(x, P, a, dt, noise)
    return x, P


def honest(errors, variances):
    """Share of the errors whose size is at most twice the declared standard deviation."""
    return float(np.mean(np.abs(errors) <= 2 * np.sqrt(variances)))
