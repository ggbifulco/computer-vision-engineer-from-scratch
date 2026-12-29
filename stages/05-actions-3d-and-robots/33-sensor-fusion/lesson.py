"""Sensor fusion: camera, LiDAR, radar and IMU together

The camera knows in which direction a pedestrian is, the radar knows how far away. You learn to combine them according to how reliable they are, to calibrate them, to reject false measures and to use those that arrive late.
https://futureintelligence.space/academy/paths/computer-vision-engineer/sensor-fusion
"""
import numpy as np

def fuse(a, Pa, b, Pb):
    """Two estimates and their uncertainty -> one. Each counts as much as it is precise"""
    K = Pa @ np.linalg.inv(Pa + Pb); return a + K @ (b - a), Pa - K @ Pa

def spread(P): return [f"{v:.2f}" for v in np.sqrt(np.diag(P))]

rng = np.random.default_rng(0); true = np.array([0.5, 20.0])      # a pedestrian: 20 m ahead
camera = np.diag([0.08, 1.5]) ** 2                               # good sideways, poor in depth
radar = np.diag([1.0, 0.15]) ** 2                                # the opposite
one, P = fuse(np.zeros(2), camera, np.zeros(2), radar)
print("typical error (sideways, ahead) in metres:")
print("camera", spread(camera), "| radar", spread(radar), "| together", spread(P))

errors = {"camera": [], "radar": [], "average": [], "weighted": []}
for _ in range(4000):
    c = rng.multivariate_normal(true, camera); r = rng.multivariate_normal(true, radar)
    for k, v in (("camera", c), ("radar", r), ("average", (c + r) / 2),
                 ("weighted", fuse(c, camera, r, radar)[0])):
        errors[k].append(np.linalg.norm(v - true))
print({k: f"{np.mean(v):.2f} m" for k, v in errors.items()})

def turn(yaw, pitch=0.0, roll=0.0):
    """A rotation, from three angles in degrees: left-right, up-down, sideways tilt"""
    y, p, r = np.radians([yaw, pitch, roll]); c, s = np.cos, np.sin
    Ry = np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]])
    Rx = np.array([[1, 0, 0], [0, c(p), -s(p)], [0, s(p), c(p)]])
    return Ry @ Rx @ np.array([[c(r), -s(r), 0], [s(r), c(r), 0], [0, 0, 1]])

R, t = turn(2, -3, 1), np.array([0.05, -0.30, 0.10])           # where the lidar is, for the camera
def to_pixels(points, R, t, f=1000):
    """Lidar points in metres -> camera axes -> pixels of a 1920 x 1080 image"""
    q = points @ R.T + t; return f * q[:, :2] / q[:, 2:] + (960, 540)

for far in (5, 20, 60):
    p = np.array([[0.0, 0, far]]); good = to_pixels(p, R, t)
    bent = np.linalg.norm(to_pixels(p, turn(2.5, -3, 1), t) - good)
    moved = np.linalg.norm(to_pixels(p, R, t + (0.02, 0, 0)) - good)
    print(f"at {far:2} m: half a degree wrong {bent:.1f} pixels, 2 centimetres wrong {moved:.1f}")

def align(a, b):
    """The rotation and shift that best bring points a onto points b (Kabsch)"""
    ca, cb = a.mean(0), b.mean(0); U, _, V = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]); R = V.T @ D @ U.T; return R, cb - R @ ca

def angle(A, B): return np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))

for boards in (1, 5, 20):                                        # a board shown in several places
    found = []
    for _ in range(200):
        centre = rng.uniform((-3, -1, 4), (3, 1, 12), (boards, 1, 3))
        corners = (centre + rng.uniform(-0.5, 0.5, (boards, 4, 3))).reshape(-1, 3)
        seen_l = corners + rng.normal(0, 0.02, corners.shape)
        seen_c = corners @ R.T + t + rng.normal(0, 0.02, corners.shape)
        found.append(angle(R, align(seen_l, seen_c)[0]))
    print(f"{boards:2} positions of the board: rotation wrong by {np.mean(found):.2f} degrees")

dt = 0.01; T = np.arange(0, 60, dt)                              # a robot, for one minute
accel = 0.6 * np.sin(T / 3) + 0.3 * np.sin(T * 1.1)
speed = np.cumsum(accel) * dt; place = np.cumsum(speed) * dt
imu = accel + 0.05 + rng.normal(0, 0.2, len(T))                  # 100 times a second, slightly off
blind = np.cumsum(np.cumsum(imu) * dt) * dt
every = 50; gps = place + rng.normal(0, 1.0, len(T))           # twice a second, one metre of noise
lost = {f"{s} s": f"{abs(blind - place)[s * 100 - 1]:.0f} m" for s in (5, 20, 60)}
print("accelerometer alone:", lost)
print(f"GPS alone: {abs(gps - place)[::every].mean():.2f} m on average, twice a second")

def kalman(gps, know_bias=True, gate=None, use=lambda i: True, r=1.0):
    """State: place, speed, error of the accelerometer. Predicts always, corrects with GPS"""
    F = np.array([[1, dt, -dt * dt / 2], [0, 1, -dt], [0, 0, 1]]); H = np.array([[1.0, 0, 0]])
    Q = np.diag([1e-8, (0.2 * dt) ** 2, 1e-10]); x = np.zeros(3)
    P = np.diag([1.0, 1.0, 0.1**2 if know_bias else 1e-12]); out, thrown = [], 0
    for i in range(len(T)):
        x = F @ x + np.array([dt * dt / 2, dt, 0]) * imu[i]; P = F @ P @ F.T + Q
        if i % every == 0 and use(i):
            miss = gps[i] - x[0]; S = P[0, 0] + r**2             # how far it could reasonably be
            if gate and miss**2 / S > gate: thrown += 1
            else: K = P[:, 0] / S; x = x + K * miss; P = P - np.outer(K, H @ P)
        out.append(x.copy())
    return np.array(out), thrown

for name, know in (("ignoring the sensor's error", False), ("estimating it too", True)):
    est, _ = kalman(gps, know); print(f"fused, {name}: {abs(est[:, 0] - place).mean():.2f} m")
print(f"error of the accelerometer: true 0.050, estimated {est[-1, 2]:.3f}")

bad = gps.copy(); jump = (T % 10 > 4) & (T % 10 < 5)             # near tall buildings
bad[jump] += 25
for name, gate in (("believing everything", None), ("with a gate", 9)):
    est, thrown = kalman(bad, gate=gate)
    print(f"{name}: {abs(est[:, 0] - place).mean():.2f} m on average, "
          f"at worst {abs(est[:, 0] - place).max():.1f} m, {thrown} measures refused")
tunnel = lambda i: not 30 <= T[i] < 45
est, _ = kalman(gps, use=tunnel); worst = abs(est[:, 0] - place)[(T >= 30) & (T < 45)].max()
print(f"15 seconds in a tunnel, without GPS: at worst {worst:.1f} m")

late = np.roll(place, 30) + rng.normal(0, 0.05, len(T))          # a camera: precise, 0.3 s late
late[:30] = 0
def follow(delay):
    """Corrects the state of `delay` steps ago, then replays the accelerometer up to now"""
    x, P, err, hist = np.zeros(3), np.diag([1.0, 1, 0.01]), [], []
    F = np.array([[1, dt, -dt * dt / 2], [0, 1, -dt], [0, 0, 1]]); Q = np.diag([1e-8, 4e-6, 1e-10])
    push = np.array([dt * dt / 2, dt, 0])
    for i in range(len(T)):
        x = F @ x + push * imu[i]; P = F @ P @ F.T + Q; hist.append((x, P))
        if i % 10 == 0 and i > 100:
            x, P = hist[i - delay]; K = P[:, 0] / (P[0, 0] + 0.05**2)
            x = x + K * (late[i] - x[0]); P = P - np.outer(K, P[0]); hist[i - delay] = (x, P)
            for j in range(i - delay + 1, i + 1):
                x = F @ x + push * imu[j]; P = F @ P @ F.T + Q; hist[j] = (x, P)
        err.append(abs(x[0] - place[i]))
    return np.mean(err[300:])

print(f"used as if it were from now: {follow(0):.2f} m")
print(f"used at the moment it was taken: {follow(30):.2f} m")
