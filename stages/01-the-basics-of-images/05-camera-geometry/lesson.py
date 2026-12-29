"""Camera geometry: from pixels to metres

A camera above a road sees a car move by 51 pixels. How many kilometres per hour was it doing? You learn how the world ends up in an image, and how to go back with four measured points.
https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry
"""
import numpy as np
rng = np.random.default_rng(0)

f = 1000                                               # focal length, in pixels
for z in (5, 10, 20, 40):
    print(f"a person 1.8 m tall at {z:>2} m is {f * 1.8 / z:.0f} pixels tall")
print("a doll 0.18 m tall at 1 m:", round(f * 0.18 / 1), "pixels")

K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])      # the camera
a = np.deg2rad(20)                                     # looking down by 20 degrees
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
HEIGHT = 6.0                                           # metres above the road

def project(world):
    """World points (x right, y down, z forward), in metres -> pixels"""
    p = np.asarray(world, float) @ R.T @ K.T
    return p[:, :2] / p[:, 2:]                         # the division that makes perspective

def on_road(x, z):
    return np.c_[x, np.full(len(x), HEIGHT), z]

for z in (10, 20, 40):
    left, right = project(on_road(np.array([-1.75, 1.75]), np.array([z, z])))
    print(f"at {z} m the lane is {right[0] - left[0]:.0f} pixels wide, on row {left[1]:.0f}")

def homography(src, dst):
    """The 3 x 3 matrix that takes src to dst, from at least four pairs of points"""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0], 1).reshape(3, 3)

def move(H, points):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]

marks = np.array([[-1.75, 12], [1.75, 12], [-1.75, 30], [1.75, 30.0]])      # measured with a tape
seen = project(on_road(marks[:, 0], marks[:, 1]))
H = homography(seen, marks)
print("pixels of the four marks:\n", seen.round())
print("pixel (640, 375) is on the road at", move(H, [[640, 375]]).round(1)[0], "metres")

before, after = project(on_road(np.array([1.0, 1.0]), np.array([40.0, 30.0])))
metres = np.linalg.norm(np.subtract(*move(H, [before, after])))
print(f"the car moved {np.linalg.norm(after - before):.0f} pixels, that is {metres:.1f} metres")
print(f"in 0.5 seconds: {metres / 0.5 * 3.6:.0f} km/h")

print("one pixel lower is worth, on the road:")
for z in (10, 20, 40, 80):
    p = project(on_road(np.array([0.0]), np.array([z])))
    print(f"  at {z} m: {np.linalg.norm(move(H, p + [0, 1]) - move(H, p)):.2f} m")

ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(on_road(*ground.T)) + rng.normal(0, 0.5, (30, 2)) # half a pixel off
pixels[:6] += rng.uniform(80, 200, (6, 2))                                  # six wrong pairs

def ransac(src, dst, tolerance, tries=300):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        four = rng.choice(len(src), 4, replace=False)
        miss = np.linalg.norm(move(homography(src[four], dst[four]), src) - dst, axis=1)
        if (miss < tolerance).sum() > best.sum():
            best = miss < tolerance
    return homography(src[best], dst[best]), best

def speed(H):
    return np.linalg.norm(np.subtract(*move(H, [before, after]))) / 0.5 * 3.6

H_all = homography(ground, pixels)                                       # from the road to pixels
H_ransac, good = ransac(ground, pixels, tolerance=3)                        # 3 pixels of tolerance
print(f"with all 30 points: {speed(np.linalg.inv(H_all)):.0f} km/h")
print(f"with RANSAC: {speed(np.linalg.inv(H_ransac)):.0f} km/h, keeping {good.sum()}",
      f"and dropping {np.flatnonzero(~good)}")

v, u = np.mgrid[:720, :1280]
road = move(H, np.c_[u.ravel(), v.ravel()]).reshape(720, 1280, 2)           # metres of each pixel
x, z = road[..., 0], road[..., 1]
view = np.full((720, 1280), 95.0)
view[(abs(abs(x) - 1.75) < 0.1) & (z % 6 < 3)] = 235                        # dashed lines
view[(abs(x) < 1.2) & (abs(z - 18) < 0.5)] = 235                            # a stop line
view[(v < 5) | (z < 0) | (z > 60)] = 40

def warp(img, H_back, shape):
    """For each new pixel, ask where it comes from: this way there are no holes"""
    v, u = np.mgrid[:shape[0], :shape[1]]
    p = move(H_back, np.c_[u.ravel(), v.ravel()]).round().astype(int)
    ok = (p >= 0).all(1) & (p[:, 0] < img.shape[1]) & (p[:, 1] < img.shape[0])
    out = np.zeros(len(p))
    out[ok] = img[p[ok, 1], p[ok, 0]]
    return out.reshape(shape)

S = 20                                                                      # pixels per metre
to_road = np.array([[1 / S, 0, -5], [0, -1 / S, 36], [0, 0, 1]])            # top view -> metres
top = warp(view, np.linalg.inv(H) @ to_road, (26 * S, 10 * S))
columns = np.flatnonzero((top > 200).mean(0) > 0.3)
print("lines in the top view at", (columns / S - 5).round(1)[[0, -1]], "metres")

def distort(pixels, k):
    """What a wide lens does: points far from the centre move inwards"""
    p = (pixels - K[:2, 2]) / f
    return p * (1 + k * (p ** 2).sum(1, keepdims=True)) * f + K[:2, 2]

def undistort(pixels, k, rounds=20):
    p = q = (pixels - K[:2, 2]) / f
    for _ in range(rounds):
        q = p / (1 + k * (q ** 2).sum(1, keepdims=True))
    return q * f + K[:2, 2]

lens = distort(project(on_road(np.array([5.0]), np.array([10.0]))), k=-0.25)
print("true position [5, 10] | ignoring the lens", move(H, lens).round(2)[0],
      "| correcting it", move(H, undistort(lens, -0.25)).round(2)[0])

BASE = 0.12                                                        # metres between the two eyes
for z in (1, 2, 5, 10, 20):
    shift = f * BASE / z
    wrong = f * BASE / (shift - 1)                                          # one pixel of mistake
    print(f"at {z:>2} m | shift {shift:5.1f} px | one pixel wrong: {wrong:.2f} m")
