[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# Diffusion: generating by removing noise

A complete generative model in two dimensions, then the leap to images.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 85 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/22-diffusion/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion)

## Why you need it

Behind image generators lies an almost trivial idea: destroying is easy, so learn to reverse the destruction. For vision engineers diffusion is also useful to create synthetic data, clean images, fill missing areas and estimate depth.

## How it works

**Forward**: Gaussian noise is added little by little until only noise is left. A formula jumps straight to step *t*: `x_t = √ā_t · x_0 + √(1−ā_t) · ε`.

**Training**: take an example, a random step, add noise and ask the network to guess `ε`. The loss is a plain squared error. No adversaries, no instability.

**Backward**: start from pure noise and remove a bit at a time. DDIM skips steps: from a thousand to a few dozen.

Reaching images takes three additions: working in a compressed **latent space**, **conditioning** on text, and **guidance** (*classifier-free guidance*), which amplifies the difference between predictions with and without the prompt. Recent models often use **flow matching**, which learns straighter paths from noise to data and needs fewer steps.

## Build it

In two dimensions everything is visible and training takes a minute. The data is two half-moons, one per class, and we generate with guidance.

```python
import math, torch
from torch import nn
from sklearn.datasets import make_moons
torch.manual_seed(0)

X, y = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(X, dtype=torch.float32); X = (X - X.mean(0)) / X.std(0); y = torch.tensor(y)

T = 200
beta = torch.linspace(1e-4, 0.05, T); abar = (1 - beta).cumprod(0)       # how much signal survives at step t
print(f"signal left at the last step: {abar[-1].sqrt():.3f}")

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.cls = nn.Embedding(3, 32)                                   # class 2 means "no condition"
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t, c):
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * (t[:, None] / T)
        return self.net(torch.cat([x, f.sin(), f.cos(), self.cls(c)], 1))

model = Denoiser(); opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
for step in range(4000):
    i = torch.randint(0, len(X), (256,)); t = torch.randint(0, T, (256,)); eps = torch.randn(256, 2)
    a = abar[t][:, None]
    xt = a.sqrt() * X[i] + (1 - a).sqrt() * eps                          # jump to step t in one go
    c = torch.where(torch.rand(256) < 0.15, 2, y[i])                     # sometimes hide the class
    loss = ((model(xt, t, c) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

@torch.inference_mode()
def generate(n, cls, steps=40, guidance=1.0):                            # DDIM sampling
    x = torch.randn(n, 2); ts = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(ts):
        tt = t.repeat(n); cond = model(x, tt, torch.full((n,), cls)); free = model(x, tt, torch.full((n,), 2))
        eps = free + guidance * (cond - free)
        x0 = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()           # current guess of the clean point
        a = abar[ts[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return x

noise = torch.cdist(torch.randn(500, 2), X).min(1).values.mean()
print(f"distance from the data: pure noise {noise:.3f}, real points {torch.cdist(X[:500], X[500:]).min(1).values.mean():.3f}")
for g in (1.0, 4.0):
    s = torch.cat([generate(500, 0, guidance=g), generate(500, 1, guidance=g)]); want = torch.arange(1000) // 500
    dist, near = torch.cdist(s, X).min(1)
    print(f"guidance {g}: distance {dist.mean():.3f}, right class {(y[near] == want).float().mean():.1%}, spread {s[:500].std(0).mean():.2f}")
```

Run it: `python learn.py run 22`. On a laptop CPU it prints (times will differ):

```text
signal left at the last step: 0.078
distance from the data: pure noise 0.266, real points 0.015
guidance 1.0: distance 0.019, right class 99.2%, spread 0.72
guidance 4.0: distance 0.012, right class 100.0%, spread 0.42
```

## In production

With `diffusers` you generate in five lines and adapt style with LoRA on a few dozen images. ControlNet adds geometric constraints such as edges, poses and depth, which is what makes synthetic data useful: you already know the annotation. To evaluate, FID compares distributions but needs thousands of images: pair it with human judgement. Check the model licence, rights over training images and duties to label generated content.

## Where it breaks

- **Training a detector on synthetic images only.** It learns the generator's artefacts. Mix, and evaluate on real data.
- **Wrong data scale.** The process assumes variance near one: always normalise.
- **Memorisation.** On small datasets the model may reproduce training examples: look up nearest neighbours before publishing.

## Exercise: Flow matching in three functions

Many recent image generators replace the noise schedule with a straight line from noise to data. Implement the training pair, the sampler and guidance, and check them on a case where the perfect answer is known.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 22
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

With a pre-trained model generate 300 images of a rare class in your dataset and use them in training. **Done when** you show, on a real-only test, whether and how much they help compared with 300 extra real images.

## Check your understanding

**1. What does the network predict in the classic DDPM formulation?**

- **A.** The noise added to the image
- **B.** The image class
- **C.** The next pixel

<details>
<summary>Answer</summary>

**A.** Knowing the noise you can estimate the clean image and take a step back.

</details>

**2. Raising the guidance scale a lot…**

- **A.** increases variety
- **B.** has no effect
- **C.** follows the text more but reduces variety and naturalness

<details>
<summary>Answer</summary>

**C.** It pushes towards what makes the prompt distinctive, up to saturated colours and lookalike images.

</details>

## Go deeper

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Hugging Face: Diffusers](https://huggingface.co/docs/diffusers)

---

[← 21. Learning from images without labels](../21-self-supervised-vision/README.md) &nbsp;·&nbsp; [23. Vision-language models in practice →](../23-vision-language-models/README.md)
