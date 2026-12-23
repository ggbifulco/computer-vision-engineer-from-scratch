"""What an image is to a machine

Pixels, channels, colour spaces and resizing: the mistakes nobody sees.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals
"""
import numpy as np

# Fine stripes, one pixel wide: their true average is mid grey
stripes = np.zeros((64, 64), np.float32); stripes[:, ::2] = 1.0

def subsample(img, k): return img[::k, ::k]                       # nearest neighbour
def area(img, k):                                                 # average every k x k block
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    return img[:h, :w].reshape(h // k, k, w // k, k, *img.shape[2:]).mean((1, 3))

print("true mean 0.50 | subsample:", subsample(stripes, 4).mean(), "| area:", area(stripes, 4).mean())

# Averaging black and white: gamma matters
to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1 / 2.4) - 0.055)
print("black+white averaged on stored values:", round(255 * 0.5), " in linear light:", int(255 * to_srgb((to_linear(0.0) + to_linear(1.0)) / 2)))

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])   # ImageNet statistics

def letterbox(img, size):
    """Resize keeping proportions, pad the rest. Returns what is needed to map boxes back."""
    h, w = img.shape[:2]; s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    ys = np.clip((np.arange(nh) / s).astype(int), 0, h - 1); xs = np.clip((np.arange(nw) / s).astype(int), 0, w - 1)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img[ys][:, xs]
    return out, (s, left, top)

def preprocess(bgr, size=224):
    rgb = bgr[..., ::-1]
    boxed, back = letterbox(rgb, size)
    x = (boxed.astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32), back      # (1, 3, H, W)

frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
x, (s, left, top) = preprocess(frame)
print(x.shape, x.dtype, "range", x.min().round(1), x.max().round(1))
px, py = 320, 240                                                  # a point in the original frame
qx, qy = px * s + left, py * s + top
print("point maps to", (qx, qy), "and back to", ((qx - left) / s, (qy - top) / s))
