[Computer Vision Engineer from scratch](../../../README.md) / [Actions, 3D and robots](../README.md)

# Sensor fusion: camera, LiDAR, radar and IMU together

The camera knows in which direction a pedestrian is, the radar knows how far away. You learn to combine them according to how reliable they are, to calibrate them, to reject false measures and to use those that arrive late.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/33-sensor-fusion/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/sensor-fusion)

## Why you need it

A robot delivers parcels on pavements. In front of it a person crosses.

The **camera** recognises them at once, and knows precisely in which direction they are. But how far away? Ten metres or thirteen? From a single image it is a guess.

The **radar** knows the distance very well, and the speed too. But in which direction? Over there, more or less. And what is it, a person or a bin? It does not know.

The **LiDAR** measures thousands of precise distances with a laser. It costs more, sees poorly in fog, and does not read signs.

The **IMU** (accelerometer and gyroscope, as in your phone) feels every movement 100 or 1,000 times a second. But close your eyes and walk: after a minute you no longer know where you are. Neither does it.

None is enough alone, and each one fails at a **different** moment. **Sensor fusion** is the way of joining them into a single estimate, better than each, that also knows *how* sure it is. It is at the base of cars, drones, robots, augmented reality headsets.

## How it works

### Weighing by precision

Two scales say 70.0 and 71.0 kg. The first is usually off by 0.1 kg, the second by 1. Nobody would take the average. With two measures $a$ and $b$, which have variance $\sigma_a^2$ and $\sigma_b^2$ (the typical error squared), the best estimate is

$$x = a + K (b - a) \qquad K = \frac{\sigma_a^2}{\sigma_a^2 + \sigma_b^2}$$

In words: start from $a$ and move towards $b$ by a share $K$. If $a$ is very uncertain, $K$ is close to 1 and you trust $b$. If $a$ is precise, you hardly move.

In two dimensions uncertainty has a **shape**: an ellipse. The formula is the same, with matrices in place of numbers.

![The uncertainties of camera and radar](figures/ellipses.en.svg)

### Speaking the same language

Each sensor has its own axes. "5 metres ahead" for the LiDAR on the roof is not "5 metres ahead" for the camera behind the windscreen. You need two pieces of information, which together are called **extrinsic calibration**: how much one sensor is rotated with respect to the other, $R$, and how much it is shifted, $t$.

$$p_{\text{camera}} = R \, p_{\text{lidar}} + t$$

![LiDAR points on the image](figures/overlay.en.svg)

*The simplest check there is: draw the points on the photo and look.*

### Predicting and correcting

With time involved, the **Kalman filter** comes into play, which you have already used for tracking. It repeats two moves.

1. **Predict**: with the IMU, where should I be a hundredth of a second later? The uncertainty grows.
2. **Correct**: a measure arrives. You compare it with the prediction and move by a share $K$. The uncertainty drops.

The IMU is fast but drifts. GPS is slow and trembles, but does not drift. They are complementary, and the filter exploits it by itself.

### Three real complications

- Measures are sometimes **false**, not just imprecise. They must be refused.
- A sensor can **disappear**. The filter goes on, but it must know that it is less and less certain.
- Measures arrive **late**. A neural network takes 0.3 seconds to look at a photo, and meanwhile the robot has moved.

## Build it

### Step 1: one pedestrian, two sensors

The pedestrian is 20 metres away. The camera is off by 8 cm sideways and by a metre and a half in depth. The radar, the opposite.

```python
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
```
```text
typical error (sideways, ahead) in metres:
camera ['0.08', '1.50'] | radar ['1.00', '0.15'] | together ['0.08', '0.15']
{'camera': '1.20 m', 'radar': '0.83 m', 'average': '0.79 m', 'weighted': '0.15 m'}
```

Together they are **as precise as the better of the two in each direction**: 0.15 metres. The plain average gives 0.79, almost like the radar alone: joining two sensors badly can be useless.

### Step 2: half a degree

We project a LiDAR point onto the image. Then we get the calibration wrong on purpose: half a degree of rotation, or two centimetres of shift.

```python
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
```
```text
at  5 m: half a degree wrong 8.6 pixels, 2 centimetres wrong 3.9
at 20 m: half a degree wrong 8.7 pixels, 2 centimetres wrong 1.0
at 60 m: half a degree wrong 8.7 pixels, 2 centimetres wrong 0.3
```

Two errors with two different signatures. The wrong position is noticed up close and vanishes in the distance. The wrong rotation is worth about 9 pixels **everywhere**, and at 60 metres a whole pedestrian is about ten pixels wide: the laser point ends up on the wall behind.

So, when you check a calibration, look at far away objects.

### Step 3: finding the calibration

You show both sensors a panel with four clearly visible corners, in different places. You get pairs of matching 3D points. Kabsch's algorithm finds the rotation and the shift that make them fit best.

```python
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
```
```text
 1 positions of the board: rotation wrong by 4.67 degrees
 5 positions of the board: rotation wrong by 0.36 degrees
20 positions of the board: rotation wrong by 0.13 degrees
```

With a single place the error is almost 5 degrees: unusable. With twenty places, 0.13. What matters above all is that they are **spread out**: near, far, on the left, up high. Four points gathered in a corner say nothing about how the others rotate.

### Step 4: the accelerometer and the GPS

A robot moves along a road for a minute. The accelerometer has a small constant defect, 0.05 m/s², like all cheap ones.

```python
dt = 0.01; T = np.arange(0, 60, dt)                              # a robot, for one minute
accel = 0.6 * np.sin(T / 3) + 0.3 * np.sin(T * 1.1)
speed = np.cumsum(accel) * dt; place = np.cumsum(speed) * dt
imu = accel + 0.05 + rng.normal(0, 0.2, len(T))                  # 100 times a second, slightly off
blind = np.cumsum(np.cumsum(imu) * dt) * dt
every = 50; gps = place + rng.normal(0, 1.0, len(T))           # twice a second, one metre of noise
lost = {f"{s} s": f"{abs(blind - place)[s * 100 - 1]:.0f} m" for s in (5, 20, 60)}
print("accelerometer alone:", lost)
print(f"GPS alone: {abs(gps - place)[::every].mean():.2f} m on average, twice a second")
```
```text
accelerometer alone: {'5 s': '1 m', '20 s': '10 m', '60 s': '93 m'}
GPS alone: 0.73 m on average, twice a second
```

From 1 metre after 5 seconds to 93 after a minute. To get to the position you add up twice, and a constant error $b$ becomes $\frac{1}{2} b t^2$. GPS on the other hand is always off by the same amount, but it speaks twice a second and is silent in between.

### Step 5: together

The filter predicts with the accelerometer and corrects with GPS. In the state we keep three numbers: position, speed and, the decisive idea, **the accelerometer's defect**.

```python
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
```
```text
fused, ignoring the sensor's error: 1.47 m
fused, estimating it too: 0.32 m
error of the accelerometer: true 0.050, estimated 0.051
```

![The errors compared](figures/drift.en.svg)

The filter that pretends the accelerometer is perfect does **worse than GPS alone**: 1.47 metres against 0.73. The one that estimates its defect drops to 0.32. And it really finds it: 0.051 against 0.050. Nobody told it, it understood from the fact that the predictions always ended up on the same side.

The general rule: a filter is as good as its description of the errors is honest.

### Step 6: lies and tunnels

Near tall buildings the GPS signal bounces, and the position jumps by 25 metres. The **gate** asks: *is this measure plausible, given how uncertain I am?* The comparison is made in units of uncertainty: error squared divided by variance. Above 9, that is three times the typical error, it is refused.

```python
bad = gps.copy(); jump = (T % 10 > 4) & (T % 10 < 5)             # near tall buildings
bad[jump] += 25
for name, gate in (("believing everything", None), ("with a gate", 9)):
    est, thrown = kalman(bad, gate=gate)
    print(f"{name}: {abs(est[:, 0] - place).mean():.2f} m on average, "
          f"at worst {abs(est[:, 0] - place).max():.1f} m, {thrown} measures refused")
tunnel = lambda i: not 30 <= T[i] < 45
est, _ = kalman(gps, use=tunnel); worst = abs(est[:, 0] - place)[(T >= 30) & (T < 45)].max()
print(f"15 seconds in a tunnel, without GPS: at worst {worst:.1f} m")
```
```text
believing everything: 1.39 m on average, at worst 11.6 m, 0 measures refused
with a gate: 0.35 m on average, at worst 2.0 m, 6 measures refused
15 seconds in a tunnel, without GPS: at worst 3.0 m
```

![With and without a gate](figures/gate.en.svg)

Without a gate, the worst error is almost 12 metres: the robot is in the middle of the road. With the gate, 2.

And in a tunnel, 15 seconds without GPS, only 3 metres are lost, because the accelerometer's defect had already been estimated. The filter **knows** that it is less certain:

![The uncertainty in the tunnel](figures/band.en.svg)

*The band contains the true position about 95 times in 100. The robot can use it: if it exceeds the width of the pavement, it slows down.*

### Step 7: an old measure

A camera recognises a sign and gives a position precise to 5 centimetres. But the network takes 0.3 seconds. When the result arrives, it talks about the past.

```python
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
```
```text
used as if it were from now: 0.61 m
used at the moment it was taken: 0.02 m
```

![Going back and replaying](figures/late.en.svg)

The most precise sensor of all, used as if it were from now, is off by 0.61 metres. Used **at the moment of the photo**, 0.02: thirty times better, without changing sensor. The filter keeps the last states, goes back to the right one, corrects, and replays the accelerometer's moves up to now.

Run it: `python learn.py run 33`.

## In production

### At which point to join

| Fusion | What is joined | Advantage | Disadvantage |
|---|---|---|---|
| Late | The objects found by each sensor | If one breaks the others go on; easy to understand | An object nobody sees well gets lost |
| Intermediate | The networks' features, often in a view from above (*BEV*) | The best results on benchmarks | It needs much more training, with synchronised data |
| Early | The raw data: points coloured with the pixels | No information lost | Very sensitive to calibration |

Start from the late one. It works with the detectors you already have, and each piece can be tested on its own.

### Do not rewrite the filter

You write it once to understand it. Then in a robot you use a proven package. In **ROS 2**, the most common environment in robotics, `robot_localization` does what you did, in three dimensions.

```yaml
ekf_filter_node:
  ros__parameters:
    frequency: 50.0
    two_d_mode: true                  # a robot on the ground: ignores height and tilt
    odom_frame: odom
    base_link_frame: base_link
    world_frame: odom
    odom0: /wheel/odometry            # which fields to use: x y z, roll pitch yaw,
    odom0_config: [false, false, false, false, false, false,    # their speeds,
                   true,  true,  false, false, false, true,     # and accelerations
                   false, false, false]
    imu0: /imu/data
    imu0_config: [false, false, false, false, false, true,
                  false, false, false, false, false, true,
                  true,  false, false]
    imu0_remove_gravitational_acceleration: true
    odom0_twist_rejection_threshold: 4.0      # the gate, in units of uncertainty
```

Angles do not behave like normal numbers: 359° and 1° are 2 apart, not 358. This is why real filters are *extended* versions (EKF) or based on quaternions. It is the main reason not to make your own.

### Time first of all

1. The time is stamped **when the sensor measures**, not when the message arrives.
2. Everyone on the same clock (PTP, or a shared electrical signal).
3. A rotating LiDAR takes 100 ms to go round. At 50 km/h, the car moves 1.4 metres between the first and the last point: the clouds must be *straightened* with the IMU.

### Calibrating and staying calibrated

- **Intrinsic**: the lenses of each camera, with a chessboard.
- **Extrinsic**: between the sensors, as in step 3.
- **Continuous check**: the edges of objects in the LiDAR must land on the edges of the image. If the average distance grows, a bracket has moved.

Vibrations, heat and bumps move everything. Put the check in the system, not on a form to fill in, and write in the logs when the calibration was changed: you need it to understand, months later, why a recording does not add up.

### Deciding what to do when something is missing

| Missing | What can still be done |
|---|---|
| GPS | Go on, with growing uncertainty and reduced speed |
| Camera | Stop: nobody knows what the obstacles are |
| One LiDAR out of two | Return to base, slowly |
| IMU | Stop: everything else depends on it |

This table is written **beforehand** and tested by unplugging the cables one by one.

### Checking that the filter is not lying

If the filter says "I am sure to within 10 cm" and is off by a metre, it is worse than not having it. The check: divide each error by the declared uncertainty. About 95% of the values must be within 2. If they are far fewer, the filter is too sure of itself, and will end up refusing good measures.

## Where it breaks

- **The gate that shuts out the truth.** The filter is wrong, refuses GPS because it is "too far", and gets more and more wrong. After many refusals in a row, restart from GPS.
- **Counting the same evidence twice.** Two detectors on the same image are not two sensors. If they are wrong together, the filter becomes sure of something false.
- **Swapped axes.** For the camera z is forward, for the robot x is forward. Half of the "strange" problems are here.
- **A rotation the wrong way round.** "From LiDAR to camera" or "from camera to LiDAR"? Write it in the variable's name.
- **Noise chosen at random.** Measure it: leave the robot still for ten minutes and look at how much the sensors vary.
- **Testing only in the sun.** The camera gives up at night, the LiDAR in fog, the radar near metal. The cases in which two give up together are the ones to look for.

## Key terms

| Term | What it means |
|---|---|
| Sensor fusion | Joining several sensors into a single estimate |
| LiDAR | A laser that measures thousands of distances |
| IMU | Accelerometer and gyroscope together |
| Covariance | The shape and size of the uncertainty |
| Bias | A constant error of a sensor |
| Drift | An error that grows with time |
| Extrinsic calibration | Rotation and shift between two sensors |
| Gate | The threshold beyond which a measure is refused |
| Mahalanobis distance | A distance measured in units of uncertainty |
| EKF | The Kalman filter for movements that are not in a straight line |
| BEV | A representation of the scene seen from above |

## Exercise: An honest filter

Write the pieces of a filter that joins different sensors and knows how much to trust.

- **`fuse`** joins two estimates with their covariances. *Hint: `K = Pa @ inv(Pa + Pb)`.*
- **`align`** finds rotation and shift between two sensors. *Hint: subtract the centres, take the SVD of `a.T @ b`, and check that the determinant is +1.*
- **`predict`** moves the state with the measured acceleration and lets the uncertainty grow.
- **`correct`** uses a measure only if it is plausible. *Hint: the measure is a combination `H @ x`; compare `miss**2 / S` with the gate.*
- **`replay`** uses a measure that arrived late. *Hint: start again from the state saved at that moment, correct, then repeat the predictions.*
- **`honest`** says how often the error stayed within twice the declared uncertainty.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 33
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Is the filter lying?** Make `kalman` also return `P[0, 0]` and compute how often the error is within twice its square root. *Hint: it must be about 95%. Then set `r=0.3` and look at what happens.*
2. **A third sensor.** Add the wheels, which measure **speed** with an error of 0.1 m/s. *Hint: the correction uses `H = [0, 1, 0]`, so `K = P[:, 1] / (P[1, 1] + r**2)`. Try the tunnel again.*
3. **The stuck gate.** Make GPS jump by 25 metres for 10 seconds in a row, then bring it back. Does the filter recover? *Hint: count the consecutive refusals and, after 20, widen `P`.*
4. **Your phone.** Record accelerometer and GPS with a free app while you walk around a block, and fuse them. *Hint: remove gravity, and stand still for 30 seconds at the start to estimate the bias.*

**Done when** a fused estimate beats each sensor alone on real data, the declared uncertainty is honest, a false measure gets refused, the delay of each sensor is written somewhere, and you have a table of what to do when one is missing.

## Check your understanding

**1. Camera and radar give two different positions. What is the right way to join them?**

- **A.** Take the average
- **B.** Weigh each one by how precise it is, direction by direction
- **C.** Always use the more expensive sensor

<details>
<summary>Answer</summary>

**B.** In our example the average is off by 0.79 metres, almost like the radar alone. The weighted one by 0.15.

</details>

**2. The accelerometer alone is off by 1 metre after 5 seconds and by 93 after a minute. Why?**

- **A.** It heats up
- **B.** A small constant error, added up twice, grows with the square of time
- **C.** It measures only 100 times a second

<details>
<summary>Answer</summary>

**B.** From acceleration to speed, from speed to position: two sums, and the error never goes back.

</details>

**3. What is a gate for?**

- **A.** To refuse measures too far from what the filter considers possible
- **B.** To slow down fast sensors
- **C.** To save the data

<details>
<summary>Answer</summary>

**A.** Near tall buildings GPS can jump by 25 metres. A robot cannot.

</details>

**4. A precise measure arrives 0.3 seconds late. What do you do?**

- **A.** You throw it away
- **B.** You use it as if it were from now
- **C.** You correct the state of 0.3 seconds ago and redo the calculations up to now

<details>
<summary>Answer</summary>

**C.** Used at the wrong moment it brings the error to 0.61 metres. Used at the right one, to 0.02.

</details>

**5. The LiDAR points fall beside the car, always by the same number of pixels, near and far. What is wrong?**

- **A.** The rotation between the two sensors
- **B.** The distance between the two sensors
- **C.** The light

<details>
<summary>Answer</summary>

**A.** A position error shows up close and disappears far away. A rotation error stays the same at every distance.

</details>

## Go deeper

- [How a Kalman filter works, in pictures](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/)
- [Kalman and Bayesian filters in Python (free book)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
- [ROS 2 robot_localization](https://docs.ros.org/en/humble/p/robot_localization/)

---

[← 32. Many cameras, a single scene](../32-multi-camera/README.md) &nbsp;·&nbsp; [34. Visual odometry and SLAM: knowing where you are without GPS →](../34-visual-odometry-slam/README.md)
