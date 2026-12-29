"""How a machine sees an image

A photo is a table of numbers, and reading it slightly differently is enough for a model not to recognise it any more. Pixels, colours, resizing and coordinates, with the mistakes that give no warning.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals
"""
import numpy as np
from sklearn.datasets import load_sample_image      # two free photos; needs the pillow package

photo = load_sample_image("flower.jpg")
print("shape", photo.shape, "| type", photo.dtype, "| bytes", photo.nbytes)
print("a petal at x=220, y=250:", photo[250, 220])
print("a leaf at x=60, y=200:  ", photo[200, 60])

crop = photo[80:360, 165:450]                        # rows first, then columns
print("the flower alone:", crop.shape)

petal = photo[250, 220]
print("petal          ", petal)
print("petal + 60     ", petal + np.uint8(60), "<- red has gone back to zero")

def brighter(img, amount):
    return np.clip(img.astype(np.int16) + amount, 0, 255).astype(np.uint8)

print("done properly  ", brighter(petal, 60))
broken = photo + np.uint8(60)
print(f"pixels ruined in the photo: {(broken < photo).any(-1).mean():.0%}")

def to_grey(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])

for name, colour in (("red", [255, 0, 0]), ("green", [0, 255, 0]), ("blue", [0, 0, 255])):
    print(f"pure {name:<5} becomes grey {to_grey(np.array(colour)):.0f}")

def to_hsv(rgb):
    """Hue in degrees (0-360), saturation and value between 0 and 1"""
    x = rgb.astype(float) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    top, spread = x.max(-1), x.max(-1) - x.min(-1)
    d = np.where(spread == 0, 1, spread)
    hue = np.select([top == r, top == g], [(g - b) / d % 6, (b - r) / d + 2], (r - g) / d + 4) * 60
    return hue, spread / np.where(top == 0, 1, top), top

hue, sat, val = to_hsv(photo)
dark = (photo * 0.4).astype(np.uint8)
print("petal, normal and dark photo:", petal, dark[250, 220])
print(f"hue: {hue[250, 220]:.0f} and {to_hsv(dark)[0][250, 220]:.0f} degrees")

def flower_mask(img):
    h, s, v = to_hsv(img)
    return ((h < 45) | (h > 340)) & (s > 0.25) & (v > 0.2)

swapped = photo[..., ::-1]
for name, img in (("normal photo", photo), ("dark photo", dark), ("red and blue swapped", swapped)):
    print(f"{name:<21} flower = {flower_mask(img).mean():.1%} of the image")

stripes = np.zeros((64, 64)); stripes[:, ::2] = 255   # one white column, one black

def skip(img, k): return img[::k, ::k]

def average(img, k):
    h, w = img.shape[0] // k, img.shape[1] // k
    return img[:h * k, :w * k].reshape(h, k, w, k, *img.shape[2:]).mean((1, 3))

print("true average", stripes.mean())
print("one pixel in four:", skip(stripes, 4).mean(),
      "| average of the block:", average(stripes, 4).mean())

def to_light(stored):
    s = np.asarray(stored) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

def to_stored(light):
    return 255 * np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)

print("light of a pixel stored as 128:", to_light(128).round(3))
print("half white, half black:", (0 + 255) / 2,
      "on stored numbers,", to_stored(0.5).round(), "on light")

def resize(img, height, width):
    """Bilinear: each new pixel looks between the four old ones around it"""
    def axis(new, old):
        pos = np.clip((np.arange(new) + 0.5) * old / new - 0.5, 0, old - 1)
        low = np.floor(pos).astype(int)
        return low, np.minimum(low + 1, old - 1), pos - low
    y0, y1, wy = axis(height, img.shape[0])
    x0, x1, wx = axis(width, img.shape[1])
    wy, wx = wy[:, None, None], wx[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy

def letterbox(img, size):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114.0)            # neutral grey bands
    out[top:top + nh, left:left + nw] = resize(img, nh, nw)
    return out, (scale, left, top)

square, (scale, left, top) = letterbox(photo, 224)
print(f"scale {scale:.2f}, bands: {left} px on the sides, {top} px above")
box = np.array([170, 85, 446, 360])                  # x1, y1, x2, y2 around the flower
small = box * scale + [left, top, left, top]
print("box in the square:", small.round(1))
print("back to the photo:", (small - [left, top, left, top]) / scale)

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def preprocess(rgb, size=224):
    x = letterbox(rgb, size)[0] / 255
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)

def look(tensor):
    """The way back: what the network really receives, as an image"""
    x = tensor[0].transpose(1, 2, 0) * STD + MEAN
    return (x * 255).round().clip(0, 255).astype(np.uint8)

x = preprocess(photo)
print("shape", x.shape, x.dtype, "| from", x.min().round(2), "to", x.max().round(2))
seen = look(x)
print("petal seen by the network:", seen[int(250 * scale) + top, int(220 * scale) + left])
twice = (x[0, 0] - MEAN[0]) / STD[0]
print(f"normalised twice by mistake: red goes "
      f"from {x[0, 0].mean():.2f} to {twice.mean():.2f} on average")
