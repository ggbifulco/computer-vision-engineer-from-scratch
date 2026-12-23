"""Filters, edges and classical vision

Solving a problem without neural networks, when you can.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering
"""
import numpy as np
rng = np.random.default_rng(0)

yy, xx = np.mgrid[:120, :160]
img = np.full((120, 160), 200.0)                                       # bright belt
parts = [(30, 30, 10), (30, 90, 14), (80, 50, 12), (85, 120, 18), (25, 140, 9)]
for cy, cx, r in parts: img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 90
img = np.clip(img + rng.normal(0, 40, img.shape), 0, 255)              # heavy sensor noise

def filter2d(img, k):
    h, w = k.shape; p = np.pad(img, ((h // 2,) * 2, (w // 2,) * 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, (h, w))
    return np.einsum("ijkl,kl->ij", win, k)

def gaussian(sigma):
    r = int(3 * sigma); g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2)); g /= g.sum()
    return np.outer(g, g)

def otsu(img):
    hist = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    w = hist.cumsum(); m = (hist * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w - m) ** 2 / (w * (1 - w))                 # variance between the two groups
    return int(np.nanargmax(between))

def components(mask, min_area=0):
    seen, out = np.zeros_like(mask), []
    for start in zip(*np.nonzero(mask)):
        if seen[start]: continue
        stack, px = [start], []; seen[start] = True
        while stack:
            y, x = stack.pop(); px.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not seen[q]:
                    seen[q] = True; stack.append(q)
        if len(px) >= min_area: out.append(np.array(px))
    return out

raw = components(img < otsu(img))
smooth = filter2d(img, gaussian(2.0))
blobs = components(smooth < otsu(smooth), min_area=50)
print(f"without blur: {len(raw)} objects; with blur and minimum area: {len(blobs)}; truth: {len(parts)}")
for b in sorted(blobs, key=len):
    print(f"  centre {b.mean(0).round()}, radius from area {np.sqrt(len(b) / np.pi):.1f}")

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
gx, gy = filter2d(smooth, sobel_x), filter2d(smooth, sobel_x.T)
edge = np.hypot(gx, gy)
print("edge strength on the rim / inside:", edge[80, 38].round(), "/", edge[80, 50].round())
