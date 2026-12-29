[Computer Vision Engineer from scratch](../../../README.md) / [Pose, 3D and actions](../README.md)

# Understanding video: recognising actions over time

From a single photo you cannot tell whether a person is sitting down or standing up. You build networks that look at 16 frames together, discover when order matters and find actions inside a long video.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/30-video-understanding/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-understanding)

## Why you need it

A care home wants a warning when someone falls. You already have a system that finds people and follows them. The first attempt is simple: if the box is wider than it is tall, the person is on the ground. On the first day 40 alarms arrive. People lying on the sofa, someone tying their shoes, a person stretching.

The problem is that "person lying down" and "person **falling**" are two different things. The second is a movement: what matters is what was there before and how fast it changed.

![The central frame alone does not tell](figures/strips.en.svg)

*Above, a person sits down; below, they stand up. The frame in the outline is almost the same.*

Recognising what happens in a video is called **action recognition**. In this lesson you measure how much is lost by looking at a single frame, teach a network to look through time in two ways, compute movement without networks, and find the beginning and end of an action inside a long video.

The lesson on video in production, further on, will teach you to read and distribute camera streams. Here we deal with the meaning.

## How it works

### A video is a pile of photos

For a network a video is a tensor with one more dimension: channels, **frames**, rows, columns. The problem is quantity. One second in Full HD at 25 frames per second contains 156 million numbers. Nobody uses them all: the image is shrunk and a few frames are taken, often 16.

### Three ways of looking through time

**1. One frame at a time, then the average.** A normal image network is applied to each frame and the results are averaged. It is cheap and often enough: to tell "swimming" from "football" you need the water, not the movement. But the average of 1, 2, 3 is the same as that of 3, 2, 1. **The order is lost.**

**2. 3D convolutions.** The filter becomes a small cube: 3 pixels × 3 pixels × 3 frames. It looks at the same area in the previous frame, the current one and the next.

![A 3D filter also looks at the neighbouring frames](figures/kernel.en.svg)

*In orange the frames seen by the filter.*

How many more weights? A 2D filter has $3 \times 3 = 9$ numbers, a 3D one has $3 \times 3 \times 3 = 27$. Three times as many, and three times the computation.

**3. Attention over time.** The video is cut into small cubes and each cube can look at all the others, even distant ones. It is the road of the most recent models, and you will understand it well in the next module, on transformers.

### Movement, measured directly

**Optical flow** gives each point an arrow: how far it moved between two frames. It is based on an assumption: a point changes position but not brightness. If the shift $(p, q)$ is small, this holds:

$$g_x\, p + g_y\, q \approx a - b$$

- $g_x$ and $g_y$ say how much brightness changes going right and down: they are the gradients you know from the lesson on filters;
- $a - b$ is the difference between the first frame and the second at the same pixel;
- $p$ and $q$ are the unknowns: the shift to the right and downwards.

One pixel gives one equation with two unknowns: not enough. But if all the pixels in an area move together, there are hundreds of equations, solved with least squares. It is the method of **Lucas and Kanade**, from 1981, still in use.

## Build it

### Step 1: small videos of people

A person seen from far away is a head, a body and a hand: three bright spots. Five actions: sits down, stands up, stays down, stays up, waves. The first two are made on purpose to be the opposite of each other.

```python
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

ACTIONS = ["sits down", "stands up", "stays down", "stays up", "waves"]
T, SIZE = 16, 24                                                 # 16 frames of 24 x 24 pixels

def clips(n):
    """Small videos of a person seen from far away: a head, a body and a hand"""
    kind = torch.randint(0, 5, (n,))
    t = torch.linspace(0, 1, T)[None]
    start, long = torch.empty(n, 1).uniform_(0.1, 0.4), torch.empty(n, 1).uniform_(0.3, 0.5)
    down = ((t - start) / long).clamp(0, 1)                      # 0 = standing, 1 = sitting
    down = torch.stack([down, 1 - down, down * 0 + 1, down * 0, down * 0])[kind, torch.arange(n)]
    x = torch.empty(n, 1).uniform_(8, 16) + 0.3 * torch.randn(n, T)
    top = 3 + torch.empty(n, 1).uniform_(0, 3) + 8 * down
    swing = torch.where(kind[:, None] == 4, 1.0, 0.0) * torch.sin(t * 25 + 6 * torch.rand(n, 1))
    r = torch.arange(SIZE).float()
    dot = lambda cx, cy, s: torch.exp(-((r - cx[..., None, None]) ** 2
                                        + (r[:, None] - cy[..., None, None]) ** 2) / s)
    video = dot(x, top, 4) + dot(x, top + 6, 10) + dot(x + 4 + 2.5 * swing, top + 2, 2)
    return (video + 0.25 * torch.randn(n, T, SIZE, SIZE))[:, None], kind

X, y = clips(1200)
Xt, yt = clips(500)
print("videos:", tuple(X.shape), "= videos, channels, frames, rows, columns")
print("one second at 1080p, 25 frames:", f"{1920 * 1080 * 3 * 25 / 1e6:.0f} million numbers")
```
```text
videos: (1200, 1, 16, 24, 24) = videos, channels, frames, rows, columns
one second at 1080p, 25 frames: 156 million numbers
```

### Step 2: three networks, three ways of looking

The architecture is always the same. Only `time`, the thickness of the filter, and the number of frames change. `Net(1)` with a filter of thickness 1 looks at each frame on its own, then `mean` averages.

```python
def block(i, o, time):
    """time=1 looks at each frame on its own, time=3 also at the frame before and the one after"""
    return nn.Sequential(nn.Conv3d(i, o, (time, 3, 3), (1, 2, 2), (time // 2, 1, 1), bias=False),
                         nn.BatchNorm3d(o), nn.ReLU())

class Net(nn.Module):
    def __init__(self, time):
        super().__init__()
        self.see = nn.Sequential(block(1, 12, time), block(12, 24, time), block(24, 48, time))
        self.last = nn.Linear(48, len(ACTIONS))
    def forward(self, x):
        return self.last(self.see(x).mean((2, 3, 4)))            # average over time too

def train(net, x, epochs=8):
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(32):
            loss = F.cross_entropy(net(x[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def answers(net, x): return net(x).argmax(1)

middle = lambda x: x[:, :, T // 2:T // 2 + 1]                    # only the central frame
photo, bag, video = train(Net(1), middle(X)), train(Net(1), X), train(Net(3), X)
right = lambda a, k=None: (a == yt)[slice(None) if k is None else yt == k].float().mean()
for name, a in (("one frame", answers(photo, middle(Xt))),
                ("16 frames, no order", answers(bag, Xt)),
                ("16 frames, with 3D", answers(video, Xt))):
    print(f"{name:<20}{right(a):.0%} | sits down {right(a, 0):.0%},",
          f"stands up {right(a, 1):.0%}")
```
```text
one frame           50% | sits down 63%, stands up 20%
16 frames, no order 84% | sits down 86%, stands up 40%
16 frames, with 3D  100% | sits down 100%, stands up 100%
```

![How much is recognised by looking through time](figures/order.en.svg)

*The grey bars say 84%, a good result. The orange one tells the problem.*

With a single frame the network guesses half of them. With 16 frames without order it rises to 84%: it recognises who waves and who is still. But "stands up" is right in 40% of cases, because between sitting down and standing up it is guessing. **This is why you always look at accuracy class by class.** The 3D network recognises them all.

### Step 3: the backwards video test

A simple test, which you can do on any video model: play everything backwards. If the answer never changes, the model is not looking at movement.

```python
back = Xt.flip(2)                                                # the same videos, played backwards
for name, net in (("no order", bag), ("with 3D", video)):
    a, b = answers(net, Xt), answers(net, back)
    swapped = (b[(yt == 0) & (a == 0)] == 1).float().mean()
    print(f"{name:<9} same answer backwards {(a == b).float().mean():.0%}",
          f"| 'sits down' becomes 'stands up' {swapped:.0%}")
```
```text
no order  same answer backwards 100% | 'sits down' becomes 'stands up' 0%
with 3D   same answer backwards 58% | 'sits down' becomes 'stands up' 100%
```

The network without order gives 100% identical answers. The 3D one, faced with a person sitting down played backwards, always answers "stands up". It has understood.

### Step 4: looking through time without extra weights

3D costs three times the weights. There is an elegant trick, the **temporal shift**: before a normal 2D convolution some channels are borrowed from the previous frame and others from the next.

```python
count = lambda net: sum(p.numel() for p in net.parameters())
print("weights with 3 x 3 filters:", count(Net(1)), "| with 3 x 3 x 3:", count(Net(3)))

class Shift(nn.Module):
    """No extra weights: a few channels are borrowed from the previous and the next frame"""
    def forward(self, x):
        k, out = x.shape[1] // 4, x.clone()
        out[:, :k, 1:], out[:, :k, 0] = x[:, :k, :-1], 0         # from the past
        out[:, k:2 * k, :-1], out[:, k:2 * k, -1] = x[:, k:2 * k, 1:], 0     # from the future
        return out

shifted = Net(1)
shifted.see = nn.Sequential(block(1, 12, 1), Shift(), block(12, 24, 1), Shift(), block(24, 48, 1))
a = answers(train(shifted, X), Xt)
print(f"with the shift: {count(shifted)} weights, {right(a):.0%} right")
```
```text
weights with 3 x 3 filters: 13481 | with 3 x 3 x 3: 39617
with the shift: 13481 weights, 100% right
```

![A few channels borrowed from the neighbouring frames, for free](figures/shift.en.svg)

*Each row is a channel, each column a frame. The numbers say which frame the information comes from.*

Same result as the 3D network with a third of the weights: moving data in memory needs no multiplications. It is useful when the model must run on a small device.

### Step 5: computing movement without networks

`flow` solves the equations above for the whole image, with a single shift. The `lstsq` function is the least squares one from the lesson on linear algebra.

```python
def flow(a, b):
    """Lucas-Kanade: one movement (right, down) that best explains how a becomes b"""
    gy, gx = np.gradient((a + b) / 2)
    A = np.c_[gx.ravel(), gy.ravel()]
    return np.linalg.lstsq(A, (a - b).ravel(), rcond=None)[0]

r = np.arange(SIZE)
blob = lambda x, y: np.exp(-((r - x) ** 2 + (r[:, None] - y) ** 2) / 5)
print("moved by (0.5, -0.3), found", flow(blob(12, 12), blob(12.5, 11.7)).round(2))
print("moved by (6, 0),      found", flow(blob(9, 12), blob(15, 12)).round(2))
vertical = np.array([[flow(v[i], v[i + 1])[1] for i in range(T - 1)] for v in Xt[:, 0].numpy()])
for k in (0, 1, 3):
    print(f"{ACTIONS[k]:<10} average vertical movement {vertical[yt == k].mean():+.2f}")
```
```text
moved by (0.5, -0.3), found [ 0.56 -0.33]
moved by (6, 0),      found [ 0.58 -0.  ]
sits down  average vertical movement +0.10
stands up  average vertical movement -0.10
stays up   average vertical movement -0.00
```

![Adding up the vertical movement separates the two actions](figures/flow.en.svg)

*Whoever sits down goes down, whoever stands up goes up. No network, no training.*

Half a pixel is found well. Six pixels are not, because the "small shift" assumption no longer holds. The remedy is the **pyramid**: you start from the shrunken photo, where 6 pixels become less than one, then refine going up in size.

Watch the sign: in images rows are counted from the top, so +0.10 means downwards.

### Step 6: which frames to choose

Even before the model, what you show it matters. A fall lasts about 0.8 seconds. We simulate ten thousand falls at random moments and count how many of the 16 frames end up inside.

```python
fps, seconds, fall = 25, 60, 0.8                                 # a fall lasts 0.8 seconds
rng = np.random.default_rng(0)
when = rng.uniform(0, seconds - fall, 10000)
for frames, window in ((16, 60), (16, 10), (16, 2)):
    step = window / frames                                       # seconds between two frames
    inside = np.floor((when + fall) / step) - np.floor(when / step)
    print(f"{frames} frames over {window:>2} s: one every {step:.2f} s,",
          f"in a fall there are {inside.mean():.1f}, none in {(inside == 0).mean():.0%} of cases")
```
```text
16 frames over 60 s: one every 3.75 s, in a fall there are 0.2, none in 80% of cases
16 frames over 10 s: one every 0.62 s, in a fall there are 1.3, none in 0% of cases
16 frames over  2 s: one every 0.12 s, in a fall there are 6.4, none in 0% of cases
```

![A few frames over a long time can miss the event](figures/sampling.en.svg)

*Three ways of spreading the same 16 frames.*

Over a whole minute, 8 falls out of 10 appear in no frame. Over 10 seconds there is just one, and we have just seen that one is not enough to tell. Over 2 seconds there are 6. The window must be chosen according to the **duration of the action**, not to convenience.

### Step 7: finding the action in a long video

In reality nobody gives you clips already cut. We slide a window of 16 frames, moving it by 4 each time, and join neighbouring windows that give the same answer with confidence. For the mark we use the **IoU over time**: common part divided by total part, as for boxes but along a single line.

```python
torch.manual_seed(5)
def long_video():
    """Clips glued together: 3 quiet, one action, 3 quiet..."""
    parts, truth, at = [], [], 0
    for wanted in (3, 3, 0, 2, 2, 1, 3, 3, 4, 4, 3, 0, 2):
        x, k = clips(60); i = (k == wanted).nonzero()[0, 0]
        parts.append(x[i]); truth.append((at, at + T, wanted)); at += T
    return torch.cat(parts, 1), truth

movie, truth = long_video()
starts = range(0, movie.shape[1] - T + 1, 4)                     # a window every 4 frames
with torch.no_grad():
    p = video(torch.stack([movie[:, s:s + T] for s in starts])).softmax(1)

def segments(p, k, limit=0.6):
    """Consecutive windows sure of action k become a single event"""
    out = []
    for s, sure in zip(starts, p[:, k] > limit):
        if not sure: continue
        if out and s <= out[-1][1]: out[-1][1] = s + T
        else: out.append([s, s + T])
    return out

def iou(a, b):
    both = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / (a[1] - a[0] + b[1] - b[0] - both)

for k in (0, 1, 4):
    real = [q[:2] for q in truth if q[2] == k]
    if k == 4: real = [(real[0][0], real[-1][1])]
    for s in segments(p, k):
        print(f"{ACTIONS[k]:<10} frames {s[0]:>3}-{s[1]:<3} IoU {max(iou(s, q) for q in real):.2f}")
```
```text
sits down  frames  28-52  IoU 0.67
sits down  frames 172-196 IoU 0.67
stands up  frames  72-100 IoU 0.57
waves      frames 124-164 IoU 0.80
```

![The actions found in a long video, above the true ones](figures/timeline.en.svg)

*All found, with slightly wide edges: a window that contains half the action already says yes.*

All the events were found, without false alarms. The edges are off by a few frames. For a fall alert that is perfectly fine. For counting the seconds of an exercise it is not, and there you need models that directly estimate beginning and end.

Run it: `python learn.py run 30`.

## In production

### Where to start

| Situation | What to try first |
|---|---|
| The action is clear from a photo (swimming, cooking) | An image model on 4-8 frames, then the average |
| Movement matters, and you have a few hundred clips | Fine-tuning a ready-made video model |
| Body gestures, backgrounds always different | First the pose, then a small network on the points over time |
| Small device | Light models such as X3D or with temporal shift |
| Free questions ("what happens next?") | A vision-language model that accepts video |

The third row is often the smartest. If you reduce each person to 17 points, the network cannot learn the colour of the sofa. You need far less data and you do not have to keep images of people.

### Using a ready-made model

Modern models are first trained without labels, guessing the hidden parts of millions of videos, and then refined on a list of actions. This is V-JEPA 2 refined on Something-Something, a dataset designed precisely for actions in which order matters, such as "pushing from left to right":

```python
import numpy as np
import torch
from torchcodec.decoders import VideoDecoder
from transformers import AutoModelForVideoClassification, AutoVideoProcessor

name = "facebook/vjepa2-vitl-fpc16-256-ssv2"
model = AutoModelForVideoClassification.from_pretrained(name, device_map="auto")
processor = AutoVideoProcessor.from_pretrained(name)

video = VideoDecoder("clip.mp4")
which = np.linspace(0, len(video) - 1, model.config.frames_per_clip).astype(int)
frames = video.get_frames_at(indices=which).data                 # frames, channels, rows, columns
inputs = processor(frames, return_tensors="pt").to(model.device)
with torch.no_grad():
    best = model(**inputs).logits.argmax(-1).item()
print(model.config.id2label[best])
```

**Always use the same way of choosing frames in training and in production.** If the model learnt with one frame every 80 thousandths of a second and you give it one every half second, everything looks extremely fast to it.

### Little data? Watch the background

"Football" clips have grass, "swimming" ones have water. A network can reach 90% without looking at the people. Two checks:

- the **backwards video test**, as in step 3;
- the **single frame test**: if with one frame you get almost the same result, you are paying for a video network you do not need, or your dataset has a problem.

### From the single frame to the alarm

A model with very few mistakes per window can still be unbearable. With one window per second there are 86,400 decisions a day: if one in a thousand is wrong, that is 86 false alarms. This is why the final decision combines several signals:

- the action is certain for several windows in a row;
- **after** the fall the person stays on the ground for a few seconds;
- it is not an area where lying down is normal, such as a bed.

### A case, from start to finish

The care home. The case and the numbers are made up, the path is realistic.

1. **The measure that matters:** how many falls are discovered within 30 seconds, and how many false alarms per day per room. Above one, the staff stop looking.
2. **The data:** real falls are very few. You start from acted videos, plus hundreds of hours of normal life, which are the most important part.
3. **First model, on pixels:** excellent on the acted videos, terrible in the real rooms. It had learnt the gym mat.
4. **Second attempt, on the pose:** 17 points for 32 frames, a tiny network. It holds up in new rooms too.
5. **The rule about afterwards** ("stays on the ground for 5 seconds") takes false alarms from 6 to 0.4 per day per room.
6. **Privacy:** everything is processed in a device in the room. Only the alert goes out, with a stick figure. The project starts after the opinion of whoever is in charge of data protection and the consent of the people.

## Where it breaks

- **Clips from the same video in training and test.** Same person, same background, same light: the result is inflated. Split by video, and better still by person and by place.
- **Different frame rates.** 16 frames at 25 fps are 0.6 seconds, at 60 fps they are 0.27. Think in seconds, not in number of frames.
- **Mirroring actions with a direction.** "From left to right" in the mirror becomes the opposite. It is the same mistake as pose with right and left.
- **Decoding slower than the model.** Reading and decompressing videos can take longer than the network. First measure where the time goes.
- **Averaging the answers over the whole video.** A one-second event vanishes in the average of a minute. For rare events use the maximum, or windows.
- **The forgotten "nothing" class.** If the model knows only five actions, faced with a sixth it will choose one of the five. Training needs a lot of normal life.

## Key terms

| Term | What it means |
|---|---|
| Action recognition | Recognising what happens in a clip |
| Clip | A short piece of video, often 16 or 32 frames |
| 3D convolution | A filter that looks at rows, columns and frames |
| Temporal shift | Borrowing a few channels from the neighbouring frames |
| Optical flow | The shift of each point between two frames |
| Pyramid | Working on the small image first, then on the large one |
| Frame sampling | Choosing which frames to give the network |
| Temporal localisation | Finding the beginning and end of an action |
| Temporal IoU | Common part divided by total part, between two intervals |
| fps | Frames per second |

## Exercise: From windows to events

A model looks at a video through windows and for each says how sure it is that there is a fall. Turn those numbers into events with a beginning and an end, and find out how many are right.

- **`windows`** gives the first frame of each window. The last one must reach the end of the video, even if the step does not fit. *Hint: use `range` and add the last one if missing.*
- **`events`** joins the confident windows that touch or overlap, and discards events with fewer than `least` windows. *Hint: keep beginning, end and number of windows of the open event.*
- **`iou`** compares two intervals: common part divided by total part. *Hint: the common part cannot be negative.*
- **`score_events`** counts events found, false alarms and events missed. Each true event can be matched only once. *Hint: for each predicted event look for the best true event still free.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 30
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A true action goes from frame 40 to 60, the model says from 50 to 80. What is the temporal IoU? *Hint: common part 10, total part to work out.*
2. **Are two frames enough?** Train the 3D network giving it only the first and last frame. Does it tell sitting down from standing up? *Hint: use `x[:, :, [0, -1]]`.*
3. **Large movements.** Fix `flow` with a pyramid: shrink the two images 8 times, estimate, shift, refine. Does it find the 6 pixels? *Hint: `scipy.ndimage.zoom` and `shift`.*
4. **A more cautious alarm.** In step 7 require three windows in a row and 80% confidence. Which events do you lose? *Hint: count the windows inside each segment.*

**Done when** you have a program that finds an action of yours, for example drinking from a glass, in ten minutes of video filmed in two different rooms, and you have reported events found, events missed and false alarms per hour.

## Check your understanding

**1. A network averages the 16 frames and then decides. Which actions must it confuse?**

- **A.** Sitting down and standing up
- **B.** Standing and waving
- **C.** None

<details>
<summary>Answer</summary>

**A.** They are the same frames in reverse order, and the average does not change if you change the order.

</details>

**2. What changes between a 3 × 3 convolution and a 3 × 3 × 3 one?**

- **A.** The second uses three colours
- **B.** The second is three times faster
- **C.** The second also looks at the frame before and the one after

<details>
<summary>Answer</summary>

**C.** The third number is time. In exchange the weights are about three times as many.

</details>

**3. A fall lasts 0.8 seconds. You take 16 frames spread over a minute. What happens?**

- **A.** Fine, 16 frames are always enough
- **B.** Four times out of five no frame falls inside the fall
- **C.** The network becomes too slow

<details>
<summary>Answer</summary>

**B.** There is one frame every 3.75 seconds. No network can recognise what you did not show it.

</details>

**4. Optical flow finds a half-pixel shift well and a 6-pixel one badly. What is the remedy?**

- **A.** Increase the contrast
- **B.** Start from the shrunken photo, where the shift is small, and then refine
- **C.** Use a single frame

<details>
<summary>Answer</summary>

**B.** It is the pyramid method: at one eighth of the size, 6 pixels become less than one.

</details>

**5. You have 300 clips cut from 10 long videos. How do you split between training and test?**

- **A.** At random, clip by clip
- **B.** Half and half of each video
- **C.** Keeping whole videos only in the test

<details>
<summary>Answer</summary>

**C.** Clips from the same video have the same person and background: the network would learn those, not the action.

</details>

## Go deeper

- [V-JEPA 2 in transformers](https://huggingface.co/docs/transformers/model_doc/vjepa2)
- [TSM: Temporal Shift Module](https://arxiv.org/abs/1811.08383)
- [TorchCodec: decoding videos for PyTorch](https://github.com/pytorch/torchcodec)

---

[← 29. Depth and point clouds: seeing in three dimensions](../29-depth-3d/README.md) &nbsp;·&nbsp; [31. Attention: how words influence each other →](../../06-transformers-and-multimodal-models/31-attention/README.md)
