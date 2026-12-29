[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# How a machine sees an image

A photo is a table of numbers, and reading it slightly differently is enough for a model not to recognise it any more. Pixels, colours, resizing and coordinates, with the mistakes that give no warning.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/03-image-fundamentals/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals)

## Why you need it

You have a model that recognises flowers. On your computer it is nearly always right. Someone else puts it inside an app and, from day one, it gets one photo in three wrong. No error, no warning. The model is the same, and so are the photos.

The difference lies in the three lines that read the image.

![The same file, with red and blue swapped](figures/swap.en.svg)

*The file is identical, only the order in which the colours are read changes. Photo by vultilion, licence CC BY 2.0.*

On the left is what the model saw during training, on the right what it receives in the app. A person notices in an instant. The model does not: it receives numbers of the right shape and answers something.

For a machine there are no flowers, there are tables of numbers. In this lesson you learn to read them:

- what is inside a photo, pixel by pixel;
- how colours are written, and why the same photo can change colour;
- how to shrink an image without inventing details;
- how to prepare a photo for a neural network, and how to go back.

It is the basis of the whole path: any computer vision model, even the largest, starts here.

## How it works

### An image is a table

If you enlarge a photo enough, at some point you see little squares. They are **pixels**, and each has a single colour.

![Zooming in until the pixels are visible](figures/pixels.en.svg)

*Thirty-six pixels of a petal. Each is written with three numbers.*

The colour of a pixel is a recipe: how much red light, how much green and how much blue. Each ingredient goes from 0 (off) to 255 (full). The pixel in the corner is 203 of red, 138 of green and 82 of blue, that is an orange.

The photo is 427 pixels high and 640 wide. In NumPy it is an array with shape `(427, 640, 3)`: 427 rows, 640 columns, 3 numbers per pixel. In total:

$$427 \times 640 \times 3 = 819{,}840 \text{ numbers}$$

Why 255? Because each number takes one **byte**, that is 8 binary digits, and with 8 binary digits you can count 256 values: from 0 to 255. The type is called `uint8`, unsigned 8-bit integer. It takes little room, but it has a trap you will see in the code: after 255 it starts again from zero, like an odometer.

### Row first, then column

On maps you say first how far to go right, then how far up or down: $(x, y)$. In tables it is the opposite: first the row, then the column. An image is a table, so the pixel at $x = 220$, $y = 250$ is read like this:

`photo[250, 220]`

There is another surprise: row 0 is the one at the **top**. The more $y$ grows, the further down you go. Swapping $x$ and $y$ is the most common beginner's mistake. If the image is square you do not even get a warning.

### The channels

The three layers of numbers are called **channels**. You can look at them one at a time, like three black and white photos.

![The three channels, each drawn in grey](figures/channels.en.svg)

*Light means "a lot of this colour". The flower is full of red, and at its centre there is almost no blue.*

What order are they in? Almost always red, green, blue: **RGB**, from the initials. OpenCV, the most widely used library in computer vision, puts them the other way round: **BGR**. It is a choice made many years ago, kept so as not to break programs already written. If you read with OpenCV and then pass the image to a model trained with RGB, you get the blue flower from the beginning.

### Taking the colour away

To go from colour to grey you need a single number per pixel. The average of the three channels seems natural, but it does not respect our eyes, which are much more sensitive to green than to blue. A weighted average is used:

$$\text{grey} = 0.299\, R + 0.587\, G + 0.114\, B$$

Pure green becomes a light grey (150), pure blue a dark one (29). The petal becomes $0.299 \times 203 + 0.587 \times 138 + 0.114 \times 82 \approx 151$.

When you take the colour away you lose information: two objects of different colours can become the same grey. It is worth doing when colour does not matter, for example to read a text.

### Describing a colour as a person would

"203, 138, 82" does not say much. We would say: orange, fairly vivid, rather light. That is what the **HSV** colour space does, with three other numbers:

- **hue**: which colour it is, as an angle on a wheel. Red at 0°, green at 120°, blue at 240°;
- **saturation**: how vivid it is. Zero is a grey;
- **value**: how bright it is.

![The hue is an angle on a wheel: the flower takes up a small slice of it](figures/hue.en.svg)

*Keeping the pixels with the right hue is enough to cut out the flower, with no model at all.*

The advantage is that light mostly changes the third number. If the same photo is darker, red, green and blue all go down, but they stay in the same ratio, and the hue does not move. With a single rule, "hue between red and orange", you find the flower both in the normal photo and in the dark one.

Let's do the sum for the petal. The highest channel is red (203), the lowest is blue (82), and the difference is 121. When red wins the formula is:

$$H = 60° \times \frac{G - B}{\text{maximum} - \text{minimum}} = 60° \times \frac{138 - 82}{121} \approx 28°$$

If you darken the photo by multiplying everything by 0.4, the factor 0.4 appears both above and below the fraction and cancels out. That is why the angle stays the same.

### Shrinking without inventing

Networks work on small images, often 224 × 224. Phone photos are huge, so they have to be shrunk. The fastest way is to take one pixel in four and throw the others away. Look at what can happen.

![Shrinking the same image in two ways](figures/aliasing.en.svg)

*In the middle dozens of circles appear that do not exist in the original.*

This is called **aliasing**. Details finer than the distance between one pixel taken and the next do not disappear: they dress up as something else. It is the same effect that makes the wheels of a car look still, or turning backwards, in films.

The remedy is to look at all the pixels before throwing them away, for example by averaging each 4 × 4 block. On the right the fake circles are almost gone: where the pattern was too fine there is an even grey, which is the honest answer.

### The stored numbers are not the light

A pixel worth 128 should give half the light of one worth 255. It does not: it gives about 22% of it. Images are stored with a curve, **gamma** correction, which keeps more numbers for the dark areas, where our eyes tell more shades apart.

![Which grey gives as much light as the pattern in the middle?](figures/gamma.en.svg)

*Move away from the screen or half close your eyes: the pattern in the middle looks like the grey on the right.*

The exact curve is called sRGB. A good approximation is:

$$\text{light} \approx \left(\frac{\text{value}}{255}\right)^{2.2}$$

With 128: $(128 / 255)^{2.2} \approx 0.22$. For a physically correct average you should go to light, take the average and come back.

Is it always needed? No. Almost all libraries average the stored numbers directly, and models are trained on images prepared that way. It matters when you measure light or merge several photos. For the rest a rule holds that you will meet often: **doing it as in training is better than doing it "right"**.

### Making a photo square

The photo is 640 × 427, the network wants 224 × 224. If you squash it, the flower becomes an egg. The alternative is to reduce it keeping its proportions and fill the space left over with two grey bands. It is called **letterbox**, like the black bands of films on TV.

![Two ways of making a photo square](figures/letterbox.en.svg)

*In green the same rectangle, first in the photo and then in the square.*

The scale is the new side divided by the longest side:

$$s = \frac{224}{640} = 0.35$$

The height becomes $427 \times 0.35 \approx 149$, so $224 - 149 = 75$ pixels are left over, split between top and bottom. A point of the photo ends up here:

$$x' = s\,x + \text{left} \qquad y' = s\,y + \text{top}$$

The model will answer with coordinates in the square. To draw them on the photo you have to take the steps backwards: first take off the bands, then divide by the scale. It seems obvious, but rectangles that are off by a few dozen pixels nearly always come from here.

## Build it

### Step 1: opening a photo

We use a free photo that comes with scikit-learn. We print the shape and two pixels, then cut out the flower: all it takes is a range of rows and one of columns.

```python
import numpy as np
from sklearn.datasets import load_sample_image      # two free photos; needs the pillow package

photo = load_sample_image("flower.jpg")
print("shape", photo.shape, "| type", photo.dtype, "| bytes", photo.nbytes)
print("a petal at x=220, y=250:", photo[250, 220])
print("a leaf at x=60, y=200:  ", photo[200, 60])

crop = photo[80:360, 165:450]                        # rows first, then columns
print("the flower alone:", crop.shape)
```
```text
shape (427, 640, 3) | type uint8 | bytes 819840
a petal at x=220, y=250: [203 138  82]
a leaf at x=60, y=200:   [ 0 96 95]
the flower alone: (280, 285, 3)
```

The leaf has zero red, and green and blue almost equal: it is a dark teal.

### Step 2: the 255 trap

We want to make the photo 60 lighter. With `uint8` the sum can wrap around.

```python
petal = photo[250, 220]
print("petal          ", petal)
print("petal + 60     ", petal + np.uint8(60), "<- red has gone back to zero")

def brighter(img, amount):
    return np.clip(img.astype(np.int16) + amount, 0, 255).astype(np.uint8)

print("done properly  ", brighter(petal, 60))
broken = photo + np.uint8(60)
print(f"pixels ruined in the photo: {(broken < photo).any(-1).mean():.0%}")
```
```text
petal           [203 138  82]
petal + 60      [  7 198 142] <- red has gone back to zero
done properly   [255 198 142]
pixels ruined in the photo: 18%
```

Red should have become 263 and became 7: the orange petal has turned teal. It happened to 18% of the pixels, and Python said nothing.

The cure is always the same: move to a roomier type (`int16`), do the sum, hold the result between 0 and 255 with `clip` and go back to `uint8`.

### Step 3: grey, hue and a mask

`to_hsv` applies the formula seen above, with a different case depending on which channel wins. `% 6` brings negative angles back onto the wheel: −10° and 350° are the same colour.

`flower_mask` is a rule written by hand: hue between red and orange, colour vivid enough, not too dark. It returns true or false for each pixel, and a table like that is called a **mask**.

```python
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
```
```text
pure red   becomes grey 76
pure green becomes grey 150
pure blue  becomes grey 29
petal, normal and dark photo: [203 138  82] [81 55 32]
hue: 28 and 28 degrees
normal photo          flower = 24.0% of the image
dark photo            flower = 23.2% of the image
red and blue swapped  flower = 0.9% of the image
```

In the dark photo the three numbers of the petal collapse, from 203 to 81, but the hue stays at 28° and the mask finds almost the same area. With the channels swapped, on the other hand, the flower goes from 24% to less than 1%. In the real world that number would be a precious alarm: if the mask is suddenly empty, before blaming the flowers check who is reading the photos.

### Step 4: shrinking badly

The worst possible case: vertical stripes one pixel wide, one white and one black.

```python
stripes = np.zeros((64, 64)); stripes[:, ::2] = 255   # one white column, one black

def skip(img, k): return img[::k, ::k]

def average(img, k):
    h, w = img.shape[0] // k, img.shape[1] // k
    return img[:h * k, :w * k].reshape(h, k, w, k, *img.shape[2:]).mean((1, 3))

print("true average", stripes.mean())
print("one pixel in four:", skip(stripes, 4).mean(),
      "| average of the block:", average(stripes, 4).mean())
```
```text
true average 127.5
one pixel in four: 255.0 | average of the block: 127.5
```

`skip` landed on a white stripe every time, and concluded that the image is all white. `average` returns the true average. The `reshape` trick splits the photo into `k × k` blocks: then the average is taken over the two inner axes.

### Step 5: half white and half black

Now the light. `to_light` applies the sRGB curve, `to_stored` goes back.

```python
def to_light(stored):
    s = np.asarray(stored) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

def to_stored(light):
    return 255 * np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)

print("light of a pixel stored as 128:", to_light(128).round(3))
print("half white, half black:", (0 + 255) / 2,
      "on stored numbers,", to_stored(0.5).round(), "on light")
```
```text
light of a pixel stored as 128: 0.216
half white, half black: 127.5 on stored numbers, 188.0 on light
```

Half the light of a white is stored as 188, not 128. It is the grey on the right in the figure.

### Step 6: resize and letterbox, there and back

For any resize, even with a scale such as 0.35, the new pixel usually falls in between the old ones. **Bilinear interpolation** looks at the four nearest and averages them: the nearer ones count more.

`(np.arange(new) + 0.5) * old / new - 0.5` makes the **centres** of the pixels match. Pixel 0 is not a point in the corner: it is a little square 1 wide, with its centre at 0.5. Different libraries make different choices about this half pixel, and the results change a little.

```python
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
```
```text
scale 0.35, bands: 0 px on the sides, 37 px above
box in the square: [ 59.5  66.8 156.1 163. ]
back to the photo: [170.  85. 446. 360.]
```

The rectangle is back exactly in its place. Always keep the prepared image together with the three numbers `(scale, left, top)`: without them you can no longer go back.

A warning: here we shrink almost three times looking at only four pixels, so some aliasing remains. Serious libraries widen the area they average over, as you will see shortly.

### Step 7: what the network really receives

One last step is missing. Networks learn better with small numbers centred around zero, so for each channel you do:

$$x' = \frac{x / 255 - \mu}{\sigma}$$

$\mu$ is the mean of that channel and $\sigma$ the standard deviation, that is how far the values usually are from the mean. The six numbers in the code were computed on **ImageNet**, a collection of over a million photos on which a great many models were trained. If you use one of those models, you have to use those numbers.

Then the order of the axes changes. Image libraries put the channels last, PyTorch wants them first: `transpose(2, 0, 1)` goes from (height, width, channels) to (channels, height, width). `[None]` adds an axis for the number of images, because networks work on groups.

```python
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
```
```text
shape (1, 3, 224, 224) float32 | from -2.12 to 2.19
petal seen by the network: [204 126  71]
normalised twice by mistake: red goes from -0.84 to -5.77 on average
```

The `look` function is the most useful one in the lesson. It takes what goes into the network and turns it back into a photo. If the flower is blue, crooked or all grey, you see it at once. The petal has come back almost the same: the small differences come from the resize.

The last line shows a classic mistake: normalising twice, once in the dataset and once in the model. The average of red ends up at −5.77, in a range of numbers the network has never seen. Here too, no error on screen.

Run it: `python learn.py run 3`.

## In production

### With the libraries

In everyday work these steps are not written by hand. With **Pillow**, the most widely used image library in Python:

```python
from PIL import Image, ImageOps

img = Image.fromarray(photo)                 # for a file: Image.open("photo.jpg")
img = ImageOps.exif_transpose(img)           # turn it the way the phone was held
img = img.convert("RGB")                     # no transparency, no grey: always 3 channels
square = ImageOps.pad(img, (224, 224), Image.Resampling.BILINEAR, color=(114, 114, 114))
print(np.asarray(square).shape)
```

`exif_transpose` deserves an explanation. When you turn the phone, the photo is often stored the same way up as always, with a note in the file (**EXIF**) saying "rotate me by 90°". Photo viewers read the note, libraries usually do not. Result: the model receives people lying down.

Each library has its habits. Keep this table at hand.

| Library | Colour order | Axis order | To shrink properly |
|---|---|---|---|
| Pillow | RGB | height, width, channels | it does it by itself |
| OpenCV | **BGR** | height, width, channels | `INTER_AREA` |
| torchvision | RGB | **channels**, height, width | `antialias=True` |

With OpenCV the conversion is one line: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

### One function only, and a test to protect it

Write **one** preparation function and use it in training, in evaluation and in production. If the app is written in another language and you cannot reuse it, save about ten images together with the tensor they should produce. An automatic test checks that the app gets the same numbers, within a small tolerance.

It is an afternoon's work, and it would have avoided the blue flower.

### How much it weighs

A JPEG file is small because it is compressed, but in memory the photo comes back whole. One of 12 megapixels, that is 12 million pixels, takes 36 MB as `uint8` and 144 MB as `float32`. That is why you read, shrink at once and convert to `float32` only at the end.

## Where it breaks

- **Swapped colours.** The model gets worse but does not break. Always look at the image that comes out of `look`, not at the original file.
- **`x` and `y` reversed.** With square images nobody notices. Do your tests with a rectangular photo.
- **Sums in `uint8`.** The difference between two images wraps around too: 10 − 20 becomes 246. Convert before subtracting.
- **Squashed objects.** If in training the photos were in proportion and in production they are not, circles become ovals and the model no longer recognises them.
- **Rectangles left behind.** You resized the photo but not the annotations. Every transformation of the image must be applied to the coordinates too.
- **Normalising twice, or not at all.** Check the minimum and maximum of the tensor: with the ImageNet numbers they must lie between about −2.1 and 2.6.

## Key terms

| Term | What it means |
|---|---|
| Pixel | The smallest square of an image, with a single colour |
| Channel | A layer of numbers, for example how much red each pixel has |
| RGB, BGR | The two orders in which red, green and blue are found |
| `uint8` | A whole number from 0 to 255, taking one byte |
| HSV | A colour described by hue, saturation and brightness |
| Mask | A table of true and false saying which pixels to choose |
| Aliasing | Patterns that do not exist, created by shrinking badly |
| Gamma | The curve linking the stored number to the light |
| Bilinear interpolation | Computing a new pixel from the four nearest old ones |
| Letterbox | Adding bands to make a photo square without distorting it |
| Normalisation | Subtracting the mean and dividing by the standard deviation |
| EXIF | The notes stored in the file, including which way up the photo is |

## Exercise: Resize and map back, to the pixel

The model receives a square and answers with rectangles. You have to draw them on the original photo, in the right place.

- **`resize_bilinear`** resizes an image looking at the four nearest pixels. *Hint: it is the `resize` function of the lesson, but it must also accept images without channels.*
- **`letterbox_params`** computes the scale and the space on the left and at the top. *Hint: the scale depends on the longest side.*
- **`boxes_to_original`** brings the rectangles back to the photo. *Hint: first take off the bands, then divide by the scale, finally cut what sticks out of the borders.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 3
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A 1920 × 1080 photo goes into a square of 640 with bands. What is the scale, and how high is each band? Where does the point $(960, 540)$ end up? *Hint: it is the centre of the photo.*
2. **Another colour.** Write a mask that finds the leaves instead of the flower. *Hint: print the hue of a few leaves before choosing the limits.*
3. **Dangerous differences.** Compute `photo - brighter(photo, 5)` in `uint8` and then in `int16`. Which one looks right? *Hint: look at the most frequent value.*
4. **How much does the method matter?** Shrink the photo of the pagoda (`china.jpg`) 8 times with `skip` and with `average`, then compare them looking at the roof tiles. *Hint: enlarge the two results with `Image.NEAREST`.*

**Done when** you have a function that draws what really goes into the network, with the rectangles on top, and you have used it on 20 images of a public dataset, finding at least one anomaly.

## Check your understanding

**1. What does `photo[250, 220]` contain?**

- **A.** The pixel at column 250 and row 220
- **B.** The pixel at row 250 and column 220
- **C.** Channel number 250

<details>
<summary>Answer</summary>

**B.** An image is a table: first the row, that is y, then the column, that is x.

</details>

**2. The model does well in the Python tests but badly in the app, which reads images with OpenCV. What do you check first?**

- **A.** Whether the model is too small
- **B.** Whether more training epochs are needed
- **C.** Whether the channels arrive in BGR order instead of RGB

<details>
<summary>Answer</summary>

**C.** OpenCV reads the colours the other way round. No error: just an orange flower that turns blue.

</details>

**3. You add 60 to a `uint8` pixel worth 203. What do you get?**

- **A.** 7, because after 255 it starts again from zero
- **B.** 263
- **C.** 255, because it stops at the maximum

<details>
<summary>Answer</summary>

**A.** 203 + 60 makes 263, 8 past the maximum. The counter starts again from zero: 263 − 256 = 7.

</details>

**4. Why is taking one pixel in four not enough to shrink an image?**

- **A.** Because it ignores what is in between, and fine details turn into patterns that do not exist
- **B.** Because it is too slow
- **C.** Because it changes the order of the channels

<details>
<summary>Answer</summary>

**A.** It is called aliasing. In the example of black and white stripes, the result was all white.

</details>

**5. You added grey bands (letterbox) and the model returns a rectangle. How do you bring it back to the original photo?**

- **A.** You use it as it is
- **B.** Take off the bands, then divide by the scale
- **C.** Divide by the scale, then take off the bands

<details>
<summary>Answer</summary>

**B.** On the way in you scaled first, then added the bands. On the way back the steps are undone in reverse order.

</details>

## Go deeper

- [OpenCV: Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
- [Pillow: Concepts (modes, sizes, filters)](https://pillow.readthedocs.io/en/stable/handbook/concepts.html)
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222)

---

[← 2. Linear algebra: what a matrix does](../02-linear-algebra/README.md) &nbsp;·&nbsp; [4. Filters, edges and classical computer vision →](../04-image-filtering/README.md)
