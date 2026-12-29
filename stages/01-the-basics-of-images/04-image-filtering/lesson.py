"""Filters, edges and classical computer vision

Counting the pills on a belt and finding the broken one, without training anything. Blur, thresholds, morphology, connected components and edges: tools still used every day, even next to neural networks.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering
"""
import numpy as np
rng = np.random.default_rng(3)

yy, xx = np.mgrid[:240, :360]
PILLS = [(50, 60, 22), (55, 150, 22), (48, 250, 22), (125, 75, 22), (120, 200, 22),
         (130, 243, 22), (195, 55, 22), (190, 150, 22), (185, 300, 22), (70, 320, 22)]
clean = np.full((240, 360), 70.0)                            # the belt is dark
for cy, cx, r in PILLS:
    clean[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 190     # the pills are light
clean[172:240, 150:180] = 70                                 # one pill is broken

scene = np.clip(clean + rng.normal(0, 38, clean.shape), 0, 255)
print("pills on the belt:", len(PILLS), "| image", scene.shape)
print("a row inside a pill:", scene[50, 52:60].astype(int))

def filter2d(img, kernel):
    """Slide the kernel over the image; at each position multiply and add"""
    h, w = kernel.shape
    padded = np.pad(img, ((h // 2, h // 2), (w // 2, w // 2)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (h, w))
    return np.einsum("ijkl,kl->ij", windows, kernel)

def gaussian(sigma):
    r = int(3 * sigma)
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    return np.outer(g, g) / g.sum() ** 2

mean3 = np.full((3, 3), 1 / 9)
patch = np.array([[60, 80, 70], [90, 200, 60], [70, 80, 100.0]])
print("the 3 x 3 patch becomes", filter2d(patch, mean3)[1, 1])

belt = np.s_[80:100, 100:160]                                # a piece with no pills
for name, img in (("as it is", scene), ("mean 3 x 3", filter2d(scene, mean3)),
                  ("gaussian, sigma 2", filter2d(scene, gaussian(2)))):
    print(f"{name:<18} noise on the belt: {img[belt].std():5.1f}")
smooth = filter2d(scene, gaussian(2))

def otsu(img):
    """The threshold that best separates two groups of brightness"""
    share = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    dark = share.cumsum()                                    # how many pixels are below
    total = (share * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (total[-1] * dark - total) ** 2 / (dark * (1 - dark))
    return int(np.nanargmax(between))

print("threshold:", otsu(smooth))
mask = smooth > otsu(smooth)
raw = scene > otsu(scene)
truth = clean > 130
print(f"wrong pixels without blur: {(raw != truth).mean():.1%}",
      f"| with blur: {(mask != truth).mean():.1%}")

def components(mask):
    """Groups of touching pixels, each as an array of (row, column)"""
    todo, groups = mask.copy(), []
    for start in zip(*np.nonzero(mask)):
        if not todo[start]:
            continue
        todo[start] = False
        stack, pixels = [start], []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and todo[q]:
                    todo[q] = False
                    stack.append(q)
        groups.append(np.array(pixels))
    return groups

print("objects without blur:", len(components(raw)), "| with blur:", len(components(mask)))

def grow(mask, r=1):
    square = np.lib.stride_tricks.sliding_window_view(np.pad(mask, r), (2 * r + 1, 2 * r + 1))
    return square.any((2, 3))

def shrink(mask, r=1):
    return ~grow(~mask, r)

def opening(mask, r=1): return grow(shrink(mask, r), r)      # removes small specks
def closing(mask, r=1): return shrink(grow(mask, r), r)      # fills small holes

light = filter2d(scene, gaussian(0.7))                       # a blur that is too weak on purpose
rough = light > otsu(light)
rough[46:49, 56:59] = False                                  # a dark reflection on one pill
for name, m in (("weak blur", rough), ("+ opening", opening(rough, 2)),
                ("+ closing", closing(opening(rough, 2), 2))):
    holes = len(components(~m)) - 1                          # dark areas inside the pills
    print(f"{name:<10} objects {len(components(m)):>3} | holes {holes:>3}")
tidy = closing(opening(rough, 2), 2)

def describe(pixels):
    y, x = pixels.T
    centre = (x.mean().round(), y.mean().round())
    radius = np.hypot(x - centre[0], y - centre[1]).max()
    return centre, len(pixels), len(pixels) / (np.pi * radius ** 2)

typical = np.median([len(c) for c in components(tidy)])
for pixels in components(tidy):
    centre, area, round_ = describe(pixels)
    ratio = area / typical
    verdict = f"{ratio:.0f} touching?" if ratio > 1.1 else "broken?" if ratio < 0.9 else "ok"
    print(f"x {centre[0]:3.0f}, y {centre[1]:3.0f} | area {area:>4} | round {round_:.2f} {verdict}")

def depth(mask):
    """How many times you can shrink the mask before each pixel disappears"""
    out, m = np.zeros(mask.shape, int), mask
    while m.any():
        out += m
        m = shrink(m)
    return out

deep = depth(tidy)
hearts = components(deep > 0.6 * deep.max())
print("deepest point:", deep.max(), "| hearts:", len(hearts), "| pills:", len(PILLS))

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
step = np.array([[70, 70, 190, 190]] * 3, float)
print("on a clean border:", filter2d(step, sobel_x)[1])

def edges(img):
    gx, gy = filter2d(img, sobel_x), filter2d(img, sobel_x.T)
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))

strong, angle = edges(smooth)
print(f"strength: rim {strong[50, 38]:.0f}, inside {strong[50, 60]:.0f}, "
      f"belt {strong[90, 120]:.0f}")
print(f"direction: left rim {angle[50, 38]:.0f}, top rim {angle[28, 60]:.0f} degrees")
noisy = edges(scene)[0]
print(f"without blur: rim {noisy[50, 38]:.0f}, belt up to {noisy[belt].max():.0f}")

sun = clean + np.linspace(-20, 130, 360)[None]               # light coming from the right
sun = filter2d(np.clip(sun + rng.normal(0, 20, sun.shape), 0, 255), gaussian(2))
fixed = sun > otsu(sun)

def box_mean(img, r):
    """Mean over a large square, using cumulative sums: the cost does not depend on r"""
    p = np.pad(img, r, mode="edge")
    s = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / k ** 2

local = sun > box_mean(sun, 40) + 15
for name, m in (("one threshold", fixed), ("local threshold", local)):
    print(f"{name:<15} wrong pixels {(m != truth).mean():.1%}")
