"""Visual odometry and SLAM: knowing where you are without GPS

Two photos are enough to understand how you moved. You learn to get the movement from images, to reject wrong matches, to build a map and to correct it when you recognise a place already seen.
https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-odometry-slam
"""
import numpy as np

def about_y(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def view(P, R, t):
    """Points in the world -> directions seen by a camera. R, t: from world to camera"""
    q = P @ R.T + t; return q[:, :2] / q[:, 2:]

def motion(a, b):
    """The essential matrix from at least eight matching points (8-point algorithm)"""
    A = np.stack([np.outer(np.r_[q, 1], np.r_[p, 1]).ravel() for p, q in zip(a, b)])
    U, _, V = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    return U @ np.diag([1, 1, 0]) @ V

def off_line(E, a, b):
    """How far each point falls from the line where it should be"""
    A, B = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]; line = A @ E.T
    return abs((B * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1)

def place(a, b, Ra, ta, Rb, tb):
    """Triangulation: the 3D point where two lines of sight meet"""
    Pa, Pb = np.c_[Ra, ta], np.c_[Rb, tb]
    rows = np.stack([a[0] * Pa[2] - Pa[0], a[1] * Pa[2] - Pa[1],
                     b[0] * Pb[2] - Pb[0], b[1] * Pb[2] - Pb[1]])
    X = np.linalg.svd(rows)[2][-1]; return X[:3] / X[3]

def unpack(E, a, b):
    """Four movements explain E: only one puts the points in front of both cameras"""
    U, _, V = np.linalg.svd(E); W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    U, V = U * np.sign(np.linalg.det(U)), V * np.sign(np.linalg.det(V))
    best, win, I, o = -1, None, np.eye(3), np.zeros(3)
    for R, t in ((r, t) for r in (U @ W @ V, U @ W.T @ V) for t in (U[:, 2], -U[:, 2])):
        X = np.array([place(p, q, I, o, R, t) for p, q in zip(a[:20], b[:20])])
        front = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).sum()
        if front > best: best, win = front, (R, t)
    return win

def degrees(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

rng = np.random.default_rng(0); P = rng.uniform((-6, -5, 3), (6, 5, 15), (300, 3))
R, t = about_y(np.radians(-4)), np.array([-0.9, 0.1, -0.3])     # the camera turned and moved 95 cm
a = view(P, np.eye(3), np.zeros(3)) + rng.normal(0, 0.0005, (300, 2))      # half a pixel of noise
b = view(P, R, t) + rng.normal(0, 0.0005, (300, 2))
r, d = unpack(motion(a, b), a, b)
turned = np.degrees(np.arccos((np.trace(r) - 1) / 2))
print(f"rotation {turned:.2f} degrees (true 4.00), direction wrong by {degrees(d, t):.1f} degrees")
print(f"length of the step: found {np.linalg.norm(d):.2f}, true {np.linalg.norm(t):.2f}")

def ransac(a, b, tries=300, limit=0.002, seed=0):
    """Many attempts with 8 random pairs: the movement most of the others agree with wins"""
    r = np.random.default_rng(seed); best = np.zeros(len(a), bool)
    for _ in range(tries):
        i = r.choice(len(a), 8, replace=False); ok = off_line(motion(a[i], b[i]), a, b) < limit
        if ok.sum() > best.sum(): best = ok
    for _ in range(5): best = off_line(motion(a[best], b[best]), a, b) < limit         # refine
    return motion(a[best], b[best]), best

wrong = b.copy(); bad = rng.permutation(300)[:90]                # 30% of the matches are wrong
wrong[bad] = rng.uniform(-0.6, 0.6, (90, 2))
_, d1 = unpack(motion(a, wrong), a, wrong)
E, ok = ransac(a, wrong); _, d2 = unpack(E, a[ok], wrong[ok])
print(f"direction wrong by {degrees(d1, t):.0f} degrees, {degrees(d2, t):.1f} with RANSAC")
print(f"kept {ok.sum()} pairs out of 300, wrong ones among them: {ok[bad].sum()}")

def along(d, w=40, h=24):
    """The robot's true path: a rectangle of corridors, walked in circles. d = metres walked"""
    d = d % (2 * (w + h)); q = np.pi / 2
    for length, x, y, a in ((w, 0, 0, 0), (h, w, 0, q), (w, w, h, 2 * q), (h, 0, h, 3 * q)):
        if d < length: return np.array([x + d * np.cos(a), y + d * np.sin(a), a])
        d -= length

def join(p, m):
    """Pose p (x, y, angle), then a movement m seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * m[0] - s * m[1], p[1] + s * m[0] + c * m[1], p[2] + m[2]])

def between(p, q):
    """The movement that leads from p to q, seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2]); d = q[:2] - p[:2]
    a = (q[2] - p[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], a])

rng = np.random.default_rng(1); steps = np.arange(0, 256, 0.5)   # two laps, 2 photos a metre
truth = np.array([along(d) for d in steps])
spot = rng.uniform(0, 128, 900); side = rng.choice([-1.5, 1.5], 900) + rng.normal(0, 0.1, 900)
word = rng.integers(0, 5000, 900)                                # what each mark looks like
twin = np.flatnonzero((spot > 10) & (spot < 22))                 # a hotel: two identical corridors
spot[(spot > 74) & (spot < 86)] = 200
spot = np.r_[spot, spot[twin] + 64]; side = np.r_[side, side[twin]]; word = np.r_[word, word[twin]]
keep = spot < 150; spot, side, word = spot[keep], side[keep], word[keep]
near = np.array([along(d) for d in spot])                        # posters, doors, corners
marks = near[:, :2] + side[:, None] * np.c_[-np.sin(near[:, 2]), np.cos(near[:, 2])]

def look(p):
    """Which marks the robot sees, and where, from itself. The farther, the less precise"""
    d = marks - p[:2]; c, s = np.cos(p[2]), np.sin(p[2])
    q = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    seen = (q[:, 0] > 0.5) & (q[:, 0] < 8) & (abs(q[:, 1]) < q[:, 0] + 1) & (abs(q[:, 1]) < 3)
    w, first = np.unique(word[seen], return_index=True); z = q[seen][first]
    return w, z + rng.normal(0, 0.015, z.shape) * np.linalg.norm(z, axis=1, keepdims=True)

def moved(A, B):
    """The movement between two photos, from the marks visible in both"""
    _, i, j = np.intersect1d(A[0], B[0], return_indices=True); a, b = B[1][j], A[1][i]
    ca, cb = a.mean(0), b.mean(0); u, v = a - ca, b - cb
    th = np.arctan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum())
    c, s = np.cos(th), np.sin(th)
    return np.array([*(cb - np.array([[c, -s], [s, c]]) @ ca), th])

photos = [look(p) for p in truth]; path = [truth[0]]
for A, B in zip(photos, photos[1:]): path.append(join(path[-1], moved(A, B)))
path = np.array(path); error = np.linalg.norm(path[:, :2] - truth[:, :2], axis=1)
for m in (10, 40, 128): print(f"after {m:3} metres: {error[steps == m][0]:.2f} m of error")
print(f"over the two laps: {error.mean():.2f} m on average, at worst {error.max():.2f} m")

def alike(A, B): return len(np.intersect1d(A[0], B[0])) / len(np.union1d(A[0], B[0]))

loops = []
for j in range(60, len(photos), 4):                              # one in four, against the old ones
    score = [alike(photos[i], photos[j]) for i in range(j - 50)]; i = int(np.argmax(score))
    if score[i] > 0.5: loops.append((i, j))
real = [np.linalg.norm(truth[i][:2] - truth[j][:2]) < 3 for i, j in loops]
print(f"places recognised: {len(loops)}, true {sum(real)}, false {len(real) - sum(real)}")
i, j = loops[real.index(False)]
print(f"photo {j} looks like photo {i} ({alike(photos[i], photos[j]):.0%}), "
      f"but they are {np.linalg.norm(truth[i][:2] - truth[j][:2]):.0f} m apart")

def tidy(path, edges, robust=False, turns=15):
    """Moves all the poses together until the movements between them agree as much as possible"""
    x = path.copy(); n = len(x)
    for _ in range(turns):
        H = np.zeros((3 * n, 3 * n)); g = np.zeros(3 * n); H[:3, :3] = np.eye(3) * 1e9    # anchor
        for i, j, m, w in edges:
            c, s = np.cos(x[i, 2]), np.sin(x[i, 2]); d = x[j, :2] - x[i, :2]
            e = between(x[i], x[j]) - m; e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
            A = np.array([[-c, -s, c * d[1] - s * d[0]], [s, -c, -c * d[0] - s * d[1]], [0, 0, -1]])
            B = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]); W = np.diag(w)
            if robust: W = W / (1 + e @ W @ e / 10) ** 2         # who disagrees a lot counts little
            I, J = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            H[I, I] += A.T @ W @ A; H[I, J] += A.T @ W @ B; g[I] += A.T @ W @ e
            H[J, I] += B.T @ W @ A; H[J, J] += B.T @ W @ B; g[J] += B.T @ W @ e
        x -= np.linalg.solve(H, g).reshape(n, 3)
    return x

def mistake(x): return np.linalg.norm(x[:, :2] - truth[:, :2], axis=1)

walk = [(k, k + 1, moved(photos[k], photos[k + 1]), (1e4, 1e4, 1e5))
        for k in range(len(photos) - 1)]
close = [(i, j, moved(photos[i], photos[j]), (1e3, 1e3, 1e4)) for i, j in loops]
good = [e for e, ok in zip(close, real) if ok]
fixed = tidy(path, walk + good); print(f"odometry only: {mistake(path).mean():.2f} m on average")
print(f"with {len(good)} true loops: {mistake(fixed).mean():.2f} m")

broken = tidy(path, walk + close); saved = tidy(path, walk + close, robust=True)
print(f"with the false ones too: {mistake(broken).mean():.2f} m")
print(f"false ones included, but with a robust weight: {mistake(saved).mean():.2f} m")

def doubled(x):
    """The same mark drawn on lap one and on lap two: how far apart are the two copies?"""
    spots = [{}, {}]
    for k, (w, z) in enumerate(photos):
        c, s = np.cos(x[k, 2]), np.sin(x[k, 2]); here = z @ np.array([[c, s], [-s, c]]) + x[k, :2]
        for name, q in zip(w, here):
            spots[k >= 256].setdefault(name, []).append(q)
    gap = [np.linalg.norm(np.median(spots[0][w], 0) - np.median(spots[1][w], 0))
           for w in spots[0] if w in spots[1] and w not in set(word[twin])]
    return np.median(gap)

for name, x in (("odometry only", path), ("after closing the loops", fixed)):
    print(f"{name}: each wall is drawn twice, {100 * doubled(x):.0f} cm apart")
