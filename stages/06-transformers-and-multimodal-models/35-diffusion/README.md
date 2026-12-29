[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# Diffusion models: creating images from noise

Image generators start from pure noise and clean it one step at a time. You build the complete mechanism on small data, guidance included, and see when synthetic data really helps.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-diffusion/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion)

## Why you need it

You have to train a system that recognises wild boars on the road at night, in the rain. You have eight photos like that. An image generator can create a thousand.

Will they help? Sometimes yes, sometimes they make things worse. To understand it you need to know how those images are born, what the model can do and what it makes up.

**Diffusion models** are behind almost all of today's generators, from Stable Diffusion onwards. The idea is simple and a bit strange. Dirtying a photo is easy: just add noise until nothing can be seen. So a network is taught the opposite path, **removing a little noise**. Then you give it pure noise, and it "cleans" a photo that never existed.

In this lesson you build the whole mechanism and watch it turn a cloud of random points into two precise half moons. With photos it is the same, only with many more numbers.

## How it works

### The easy direction

We take a photo and at each step add a little noise, that is random numbers taken from the bell curve. After 200 steps the photo has disappeared.

![The easy direction: noise covers the photo a little at a time](figures/forward.en.svg)

*At step 100 you still recognise the flower. At 199 only 8% of the photo is left. Photo by vultilion, CC BY 2.0.*

There is no need to do the steps one by one. There is a formula to jump straight to the one we want:

$$x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

$x_0$ is the clean photo, $\varepsilon$ (epsilon) is the noise, $x_t$ the dirty photo at step $t$. $\bar\alpha_t$ (alpha with a bar) is a number that starts from almost 1 and falls towards 0: it says **how much of the photo is left**. So $x_t$ is a mix: a bit of photo, a bit of noise, in doses that depend on the step.

### The exercise for the network

We give the network the dirty photo and the number of the step, and ask: *which noise did I add?*

![The exercise: say which noise was added](figures/training.en.svg)

*We chose the noise ourselves, so the right answer is free. This too is self-supervised learning.*

$$\text{loss} = \text{average of } (\varepsilon - \hat\varepsilon)^2$$

$\hat\varepsilon$ (epsilon with a hat) is the network's guess. It is a simple regression, like those of the first lessons.

Why does it work? To understand what is noise, the network must know **what real photos are like**. If there is a pink dot in a meadow, to say "it is noise" you must know that meadows are green.

### The hard direction

Now we start from pure noise and repeat:

1. the network guesses the noise;
2. we remove it, and get a guess of the clean photo, very vague at first;
3. we put back a little **less** noise than before;
4. we start again, with a slightly clearer photo.

Why not stop at point 2? Because from pure noise the photo could become anything, and the network answers with the average of all of them: a blur. At each round the possibilities narrow. The large shapes are decided first, then the details.

### Saying what you want

So far any photo comes out. To ask for "a wild boar", the network is also given the request. During training, now and then, it is hidden. So the network can do two things: clean **knowing** what is there and clean **without knowing**. The difference between the two is the direction "towards the boar", and it can be exaggerated:

$$\hat\varepsilon = \varepsilon_{\text{free}} + g \times (\varepsilon_{\text{request}} - \varepsilon_{\text{free}})$$

$g$ is called **guidance**. With 0 the request is ignored, with 1 followed, with higher values exaggerated.

## Build it

### Step 1: adding noise

`cumprod` multiplies the numbers of a list as it goes: if 99% survives each step, after two steps 98% is left. This is how you compute how much of the photo is left.

```python
import math
import torch
from sklearn.datasets import load_sample_image, make_moons
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

T = 200
noise_added = torch.linspace(1e-4, 0.05, T)                      # a little at each step, then more
kept = (1 - noise_added).cumprod(0)                              # how much of the photo survives

def dirty(x, t, noise):
    """Jump straight to step t, without going through the ones before"""
    a = kept[t].view(-1, *[1] * (x.dim() - 1))
    return a.sqrt() * x + (1 - a).sqrt() * noise

flower = torch.tensor(load_sample_image("flower.jpg")[20:400, 130:510] / 127.5 - 1).float()
photo = F.interpolate(flower.permute(2, 0, 1)[None], size=(96, 96), mode="area")
print(" step   photo   noise")
for t in (0, 25, 50, 100, 199):
    print(f"{t:>5}{kept[t].sqrt():>8.0%}{(1 - kept[t]).sqrt():>8.0%}")
```
```text
 step   photo   noise
    0    100%      1%
   25     96%     28%
   50     85%     53%
  100     53%     85%
  199      8%    100%
```

The two percentages do not add up to 100, because in the formula there are square roots. They are there to keep the overall size constant: it is the squares that add up to 1.

### Step 2: the data

With photos hours of GPU would be needed. We use points on a plane: each "photo" is made of just two numbers, and the "real" photos form two half moons. The task does not change: generating new points that could be in the data.

`gap` measures how far the generated points are from the real ones.

```python
points, which = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(points).float()
X = (X - X.mean(0)) / X.std(0)                                   # centred, with spread 1
which = torch.tensor(which)                                      # 0 = upper moon, 1 = lower moon
gap = lambda s: torch.cdist(s, X).amin(1).mean().item()        # distance from the nearest real one
print(f"distance from the data: random points {gap(torch.randn(500, 2)):.3f},",
      f"real points {torch.cdist(X[:500], X[500:]).amin(1).mean():.3f}")
```
```text
distance from the data: random points 0.278, real points 0.015
```

### Step 3: the network and training

The network receives three things: the dirty point, the moment (how much noise there is) and the request, that is which moon. The special value `ANY` means "I am not telling you": we use it in 15% of cases.

The moment is turned into sines and cosines, like the positions in the lesson on attention.

```python
ANY = 2                                                         # "I am not telling you which moon"

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.kind = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, when, kind):                            # when: from 0 to 1
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * when[:, None]
        return self.net(torch.cat([x, f.sin(), f.cos(), self.kind(kind)], 1))

def train(example, steps=4000):
    """example(x, noise) gives: the dirty point, the moment and the right answer"""
    torch.manual_seed(0)
    net = Denoiser()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (256,))
        x, when, answer = example(X[i], torch.randn(256, 2))
        kind = torch.where(torch.rand(256) < 0.15, ANY, which[i])        # sometimes hide the moon
        loss = ((net(x, when, kind) - answer) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

def guess_the_noise(x, noise):
    t = torch.randint(0, T, (len(x),))
    return dirty(x, t, noise), t / T, noise

net = train(guess_the_noise)
t = torch.full((500,), 60)
noise = torch.randn(500, 2)
with torch.no_grad(): found = net(dirty(X[:500], t, noise), t / T, which[:500])
print(f"error on the noise: {((found - noise) ** 2).mean():.2f} (always answering zero: 1.00)")
```
```text
error on the noise: 0.45 (always answering zero: 1.00)
```

The error is 0.45 and cannot reach zero: from a very dirty photo you cannot know for sure what the clean one was like. But it is enough.

### Step 4: from noise to data

Here is the four-point cycle from before. We do 40 steps instead of 200, skipping some: this variant is called **DDIM**.

```python
@torch.no_grad()
def generate(n, kind, steps=40, guidance=1.0):
    """From pure noise to data. Returns all the stages: the last one is the result"""
    x, path = torch.randn(n, 2), []
    moments = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(moments):
        when = (t / T).repeat(n)
        aimed = net(x, when, torch.full((n,), kind))
        free = net(x, when, torch.full((n,), ANY))
        noise = free + guidance * (aimed - free)
        clean = (x - (1 - kept[t]).sqrt() * noise) / kept[t].sqrt()     # my guess of the end point
        a = kept[moments[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * clean + (1 - a).sqrt() * noise                    # go back a little
        path.append(x)
    return path

torch.manual_seed(1)
path = generate(1000, 0)
for k in (0, 19, 29, 39):
    print(f"after {k + 1:>2} steps: distance from the data {gap(path[k]):.3f}")
```
```text
after  1 steps: distance from the data 0.268
after 20 steps: distance from the data 0.234
after 30 steps: distance from the data 0.166
after 40 steps: distance from the data 0.019
```

![From noise to data in 40 steps](figures/backward.en.svg)

*For the first 20 steps nothing seems to happen. The shape is decided towards the end.*

The generated points are 0.019 from the data, almost as close as two real points to each other (0.015). And they are new: none of them was in training.

### Step 5: guidance

```python
def report(points, kind):
    right = (which[torch.cdist(points, X).argmin(1)] == kind).float().mean()
    spread = points.std(0).mean()
    return f"distance {gap(points):.3f} | right moon {right:.0%} | spread {spread:.2f}"

torch.manual_seed(1)
for guidance in (0.0, 1.0, 4.0):
    print(f"guidance {guidance}: {report(generate(1000, 0, guidance=guidance)[-1], 0)}")
print(f"real points:  {report(X[which == 0], 0)}")
```
```text
guidance 0.0: distance 0.075 | right moon 51% | spread 0.99
guidance 1.0: distance 0.020 | right moon 99% | spread 0.69
guidance 4.0: distance 0.012 | right moon 100% | spread 0.47
real points:  distance 0.000 | right moon 100% | spread 0.72
```

![How strongly to follow the request](figures/guidance.en.svg)

*With guidance 4 half of the moon has disappeared.*

Look at the last column, the variety (`spread`). The real points have 0.72. With guidance 1 you get to 0.69. With 4 all the points are in the right moon and very close to the data, but variety collapses to 0.47: the model always generates the most typical cases.

The same happens in images. With high guidance colours become too bright and all the boars look alike. If you need training data, it is a serious problem.

### Step 6: straight paths

Recent models, from Stable Diffusion 3 to FLUX, use a simpler variant: **flow matching**. You go from noise to photo **in a straight line**, and the network learns the direction to follow.

$$x_w = (1 - w) \times \text{noise} + w \times \text{photo} \qquad \text{direction} = \text{photo} - \text{noise}$$

$w$ goes from 0 to 1. Generating means starting from the noise and taking a few steps in the direction indicated.

```python
def guess_the_way(x, noise):
    """Flow matching: walk straight from noise to data, and learn the direction"""
    when = torch.rand(len(x))
    w = when[:, None]
    return (1 - w) * noise + w * x, when, x - noise

flow = train(guess_the_way)

@torch.no_grad()
def walk(n, kind, steps):
    x = torch.randn(n, 2)
    for k in range(steps):
        x = x + flow(x, torch.full((n,), k / steps), torch.full((n,), kind)) / steps
    return x

torch.manual_seed(1)
print("steps   diffusion   flow matching")
for steps in (3, 6, 12, 40):
    a, b = gap(generate(1000, 0, steps)[-1]), gap(walk(1000, 0, steps))
    print(f"{steps:>5}{a:>12.3f}{b:>16.3f}")
```
```text
steps   diffusion   flow matching
    3       0.174           0.042
    6       0.038           0.021
   12       0.019           0.017
   40       0.020           0.017
```

![Straight paths need fewer steps](figures/speed.en.svg)

*Lower is better. With 3 steps the difference is fourfold.*

Each step is a call to the network, so fewer steps mean less time and less money.

Run it: `python learn.py run 35`.

## In production

### What a real generator is made of

![How a system that draws from a sentence is made](figures/latent.en.svg)

*The denoiser is the network of step 3, only much larger.*

There are three differences from our model.

- **It works small.** A 1024 × 1024 photo has three million numbers. An **autoencoder** compresses it into a much smaller grid, the **latent** space, and diffusion happens there. At the end a decoder rebuilds the photo.
- **The request is a sentence**, turned into vectors by a text encoder. This is where CLIP comes in.
- **The denoiser** is a U-Net in older models, a transformer in new ones.

```python
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo",
                                                 torch_dtype=torch.float16).to("cuda")
photo = pipe("a wild boar on a wet road at night, dashcam", num_inference_steps=2,
             guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(0)).images[0]
```

This model is "distilled", that is trained to imitate in 1-4 steps what another does in 50. Always read the licence: many models cannot be used in a commercial product without an agreement.

### Having control

A sentence is not enough to say where to put things.

- **ControlNet** adds a visual guide: outlines, depth, a person's pose or a segmentation map.
- **Inpainting** regenerates only one area. Take a real photo of a road and make the boar appear in the rectangle you choose.
- **LoRA**, with a few dozen photos, teaches the model an object or a style it does not know.

### Synthetic data for training

It is the most interesting use for those who do computer vision. With inpainting and ControlNet **you already know the annotation**: the box is the one in which you asked it to draw.

| Works | Does not work |
|---|---|
| Rare cases that are easy to describe: snow, night, fog | Defects with a precise look the model has never seen |
| Variety of backgrounds around real objects | Measurements, proportions, writing |
| Adding a share of synthetic data to the real one | Replacing the real one completely |

The procedure I recommend:

1. set aside a test set of **real photos only**;
2. train with the real photos and note the result;
3. add synthetic data in growing amounts, for example 25, 50 and 100% of the real ones;
4. look at a few hundred generated images and throw away the wrong ones: merged objects, annotations that do not match;
5. keep the synthetic data only if the result on real photos improves, over several seeds.

Always make a comparison with the alternative too: sometimes a hundred more real photos are worth as much as five thousand generated ones, and cost less.

### How a generator is given a mark

There is no right answer to compare an invented image with, so **groups** of images are compared. We used two numbers, distance and variety. With photos the most common one is **FID**: you compute the vectors of thousands of real and generated photos, and measure how much the two clouds differ in centre and shape. The lower, the better.

Take it with care: it changes with the number of images, and does not notice a hand with six fingers. Always add two simple checks. The first is having some people choose the real photo out of two, without saying which it is. The second is the result of your final task: if the detector improves, the images were good.

### Rules and responsibility

In Europe the AI Act provides transparency obligations for generated or manipulated content, for example labelling it. Do not generate real people without consent. And keep track of which images of the dataset are synthetic: a year from now someone will ask you where they come from.

## Where it breaks

- **Training only on generated images.** The network learns the artefacts of the generator, which are not in real photos.
- **Data that is not normalised.** The noise has size 1. If your data goes from 0 to 255, the noise never covers it and the mechanism breaks.
- **Guidance too high.** Sharp images, all the same. To create training data start from low values.
- **Copied examples.** With a fine-tuning on a few photos the model can reproduce them identically. Look for the training photos most similar to the generated ones, with the vectors of the previous lesson.
- **Few steps out of haste.** With 3 steps our diffusion is almost ten times worse than with 12. To go lower you need a model made for it.
- **Judging ten chosen images by eye.** Always look at a random sample, not at the most beautiful ones.

## Key terms

| Term | What it means |
|---|---|
| Diffusion model | A model that generates by removing noise one step at a time |
| Gaussian noise | Random numbers taken from the bell curve |
| Denoiser | The network that guesses the noise |
| DDPM and DDIM | The original procedure and a variant that uses fewer steps |
| Guidance | How much the direction of the request is exaggerated |
| Flow matching | Learning the direction that leads in a straight line from noise to data |
| Latent space | The compressed version of the photo in which diffusion happens |
| Inpainting | Regenerating only a part of a photo |
| ControlNet | An added network that imposes outlines, poses or depth |
| Synthetic data | Data created by a program and not collected from the world |

## Exercise: Flow matching: from noise to data in a straight line

It is the mechanism of the most recent image generators, the one of step 6 of the lesson. Here you write it so that it works with data of any shape: points, photos, videos.

- **`training_pair`** prepares a training example: a point on the path between the noise `x0` and the data `x1`, and the direction to learn. *Hint: `t` has one value per example. With `reshape` add dimensions of size 1, so it multiplies with data of any shape.*
- **`guided`** takes the network and returns a new function, which applies guidance. When guidance is 1 it must call the network just once: the second call would be wasted time. *Hint: define a function inside the function.*
- **`sample`** generates, starting from noise. With `"euler"` you take a step in the direction indicated. With `"midpoint"` you first look at the direction halfway, and use that one: it costs twice as much but is more accurate. *Hint: `dt = 1 / steps`; follow the two formulas written in the function.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 35
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A pixel is 0.6, the noise is −1 and $\bar\alpha_t = 0.64$. What is the dirty pixel? *Hint: the root of 0.64 is 0.8, that of 0.36 is 0.6.*
2. **The way back.** With the same numbers, start from the dirty pixel and the noise and get 0.6 back. It is the `clean` line of step 4. *Hint: first remove the noise part, then divide.*
3. **The right guidance.** Try values from 1 to 6 and draw distance and variety. Where does the collapse begin? *Hint: use `report` in a loop.*
4. **Data out of scale.** Multiply `X` by 20 before training. What does it generate? *Hint: compare the size of the data with that of the noise.*

**Done when** you have generated 300 images of a rare class of your dataset, added them to training and shown, on a test set of real photos only, whether they help and how much compared with adding real photos.

## Check your understanding

**1. What does the network of a diffusion model learn to do?**

- **A.** To draw the photo in one go
- **B.** To say which noise was added to a photo
- **C.** To copy the training photos

<details>
<summary>Answer</summary>

**B.** It is an easy exercise to prepare, because we add the noise ourselves and so we know the answer.

</details>

**2. Why do we generate in many steps and not in one?**

- **A.** To save memory
- **B.** Because GPUs require it
- **C.** From pure noise the network sees only an average of all possible photos; details are decided a little at a time

<details>
<summary>Answer</summary>

**C.** Each step gives a slightly cleaner photo, and with it the network can make a better guess.

</details>

**3. You raise guidance a lot. What happens?**

- **A.** The images follow the request more, but become less varied and unnatural
- **B.** Generation becomes faster
- **C.** Nothing changes

<details>
<summary>Answer</summary>

**A.** In step 5 the variety falls from 0.69 to 0.47, while in the real data it is 0.72.

</details>

**4. Why does Stable Diffusion work on a compressed version of the photo?**

- **A.** Because it cannot read colours
- **B.** Because the network is called dozens of times, and on fewer numbers it costs much less
- **C.** To hide the original photo

<details>
<summary>Answer</summary>

**B.** A decoder then brings the result back to normal resolution, just once.

</details>

**5. You add 5,000 generated defects to the training of your detector. How do you check whether they help?**

- **A.** By looking at whether they seem realistic
- **B.** By measuring on other generated images
- **C.** By comparing the two detectors on real photos never used

<details>
<summary>Answer</summary>

**C.** Only the result on real photos counts. An image can look perfect and teach an artefact of the generator.

</details>

## Go deeper

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Hugging Face: Diffusers](https://huggingface.co/docs/diffusers)

---

[← 34. Learning from photos without labels](../34-self-supervised-vision/README.md) &nbsp;·&nbsp; [36. Vision-language models: asking questions about a photo →](../36-vision-language-models/README.md)
