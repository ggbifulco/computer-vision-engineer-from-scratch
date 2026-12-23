"""Camera geometry

From world to pixel and back: projection, calibration, homographies.
https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry
"""
import numpy as np
rng = np.random.default_rng(0)

# Camera 6 m above the road, tilted down by 20 degrees
f, cx, cy = 1000, 640, 360
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
a = np.deg2rad(20)
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

def project(ground):                                   # ground = (x right, z forward) in metres
    P = np.c_[ground[:, 0], np.full(len(ground), 6.0), ground[:, 1]]   # y points down, road at +6
    q = P @ R.T @ K.T
    return q[:, :2] / q[:, 2:]                         # perspective division

def homography(src, dst):                              # direct linear transform with normalisation
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
        return np.c_[p, np.ones(len(p))] @ T.T, T
    (s, Ts), (d, Td) = norm(src), norm(dst)
    A = []
    for (x, y, _), (u, v, _) in zip(s, d):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)     # the null direction
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]

def apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]

def ransac(src, dst, tol, tries=500):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        i = rng.choice(len(src), 4, replace=False)
        ok = np.linalg.norm(apply(homography(src[i], dst[i]), src) - dst, axis=1) < tol
        if ok.sum() > best.sum(): best = ok
    return homography(src[best], dst[best]), best

ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(ground) + rng.normal(0, 0.5, (30, 2))
pixels[:6] += rng.uniform(80, 200, (6, 2))              # six wrong correspondences

car = project(np.array([[1.0, 40.0], [1.0, 30.0]]))     # 10 m in 0.5 s = 72 km/h
def speed(H): p = apply(H, car); return np.linalg.norm(p[1] - p[0]) / 0.5 * 3.6

H_all = homography(pixels, ground)
H, inliers = ransac(pixels, ground, tol=0.5)
print("car moved", np.linalg.norm(car[1] - car[0]).round(), "pixels")
print(f"true 72.0 km/h | all points {speed(H_all):.1f} | RANSAC {speed(H):.1f} using {inliers.sum()} of 30 points")
