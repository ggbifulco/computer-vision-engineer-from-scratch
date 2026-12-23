<p align="center">
  <a href="https://futureintelligence.space/academy/paths/computer-vision-engineer"><img src="assets/banner.svg" alt="Computer Vision Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/computer-vision-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/computer-vision-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-f0b440?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licence"><img src="https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY%204.0-f0b440?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.it.md">Italiano</a> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/computer-vision-engineer">Read it on the site</a> &nbsp;|&nbsp; <a href="#curriculum">Curriculum</a>
</p>

Geometry, convolutional networks, detection, segmentation, multimodal models. And the part usually missing: well-made datasets, constrained devices, video that never stops.

- **Build first, then use the tool.** Each technique starts as short, readable Python. Then you see how it is done in production.
- **Every exercise has tests.** You write the functions, the tests tell you whether they hold. All 27 come with a solution.
- **No GPU, no API key.** Every lesson and exercise runs on a laptop.
- **Failures included.** Each lesson says where the technique breaks in real life.

<img src="assets/result.en.svg" alt="Output of a lesson of this course" width="100%">

<sub>Real output of lesson 22, trained on a laptop CPU. Two classes of 2D points, the same principle as image generators.</sub>

## Get started

To try it without installing anything, [open lesson 1 in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb). On your computer, with Python 3.11 or later:

```bash
git clone https://github.com/ggbifulco/computer-vision-engineer-from-scratch.git
cd computer-vision-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## How a lesson works

```text
stages/01-seeing-like-a-machine/01-numpy-vectors/
├── README.md         why it matters, how it works, where it breaks, quiz
├── lesson.py         the code of the lesson, ready to run
├── lesson.ipynb      the same lesson as a notebook
├── exercise.py       your turn: signatures and instructions
├── test_exercise.py  tells you whether it works
└── solution.py       for afterwards
```

| Command | What it does |
|---|---|
| `python learn.py` | Shows your progress |
| `python learn.py next` | Tells you what to do next |
| `python learn.py run 5` | Runs the code of lesson 5 |
| `python learn.py check 5` | Tests your exercise 5 and ticks it off when it passes |
| `pytest --solution` | Tests all the solutions |

## Curriculum

<img src="assets/roadmap.en.svg" alt="The six stages of the course" width="100%">

About 33 hours of lessons and 100 of projects. What you need to know first: basic Python.

### 1. Seeing like a machine

Images, filters and geometry: how much you can do without training anything.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 1 | [Thinking in vectors with NumPy](stages/01-seeing-like-a-machine/01-numpy-vectors/README.md) | Shapes, broadcasting and vectorised operations: the grammar everything else is written in. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) |
| 2 | [What an image is to a machine](stages/01-seeing-like-a-machine/02-image-fundamentals/README.md) | Pixels, channels, colour spaces and resizing: the mistakes nobody sees. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) |
| 3 | [Filters, edges and classical vision](stages/01-seeing-like-a-machine/03-image-filtering/README.md) | Solving a problem without neural networks, when you can. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) |
| 4 | [Camera geometry](stages/01-seeing-like-a-machine/04-camera-geometry/README.md) | From world to pixel and back: projection, calibration, homographies. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) |

**Project: [Document scanner](stages/01-seeing-like-a-machine/README.md).** From a crooked photo of a sheet to a straight, readable page, using classical vision alone.

### 2. Neural networks from scratch

The learning engine, before applying it to images.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 5 | [Gradients and autodiff from scratch](stages/02-neural-networks-from-scratch/05-gradients-autodiff/README.md) | An automatic differentiation engine in 50 lines: the same principle as PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) |
| 6 | [A complete neural network in NumPy](stages/02-neural-networks-from-scratch/06-neural-network/README.md) | Forward pass, backprop and training on non-linear data, without a framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) |
| 7 | [The PyTorch training loop, line by line](stages/02-neural-networks-from-scratch/07-pytorch-training-loop/README.md) | Dataset, loop, validation and checkpoints: the skeleton you will reuse in every project. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) |
| 8 | [When the network will not learn](stages/02-neural-networks-from-scratch/08-training-debugging/README.md) | A diagnostic protocol: from a single batch to the curves, one suspect at a time. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) |

**Project: [Personal training kit](stages/02-neural-networks-from-scratch/README.md).** A PyTorch skeleton with pre-flight checks, checkpoint resume and run logging. You will use it in every later stage.

### 3. Recognising

Convolutional networks and good results from few examples.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 9 | [Convolutions and receptive field](stages/03-recognising/09-convolutions/README.md) | Sharing weights across space, and working out how much each neuron sees. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) |
| 10 | [ResNet: how to go deep](stages/03-recognising/10-resnet/README.md) | Residual blocks, batch norm and the skeleton of a modern CNN. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) |
| 11 | [Data augmentation that reflects reality](stages/03-recognising/11-image-augmentation/README.md) | Geometric and photometric transforms, with labels that follow them. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) |
| 12 | [Transfer learning with little data](stages/03-recognising/12-transfer-learning/README.md) | Reusing learnt features: freezing, unfreezing, choosing learning rates. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) |

**Project: [A classifier of your world](stages/03-recognising/README.md).** Photos you took, at least five hard-to-tell categories, and a test in conditions never seen before.

### 4. Locating and following

Boxes, masks and identities over time, with well-annotated data.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 13 | [Building an image dataset](stages/04-locating-and-following/13-vision-data/README.md) | Guidelines, annotator agreement, active learning and coverage. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) |
| 14 | [Object detection: what and where](stages/04-locating-and-following/14-object-detection/README.md) | IoU, target assignment, NMS and a detector that really learns. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) |
| 15 | [mAP without mystery](stages/04-locating-and-following/15-detection-metrics/README.md) | How detectors are scored, and why two equal mAPs can mean different things. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) |
| 16 | [Segmentation with U-Net](stages/04-locating-and-following/16-segmentation/README.md) | A label for every pixel: encoder, decoder, skip connections and Dice. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) |
| 17 | [Tracking: the same car, frame after frame](stages/04-locating-and-following/17-tracking/README.md) | Predict, match, update: a multi-object tracker from scratch. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/17-tracking/lesson.ipynb) |

**Project: [Counter on real video](stages/04-locating-and-following/README.md).** Detects, tracks and counts objects crossing a line, in a place absent from the training data.

### 5. Modern vision

Transformers, spaces shared with text, generative and multimodal models.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 18 | [Attention, one tensor at a time](stages/05-modern-vision/18-attention/README.md) | Query, key, value, causal mask and multiple heads: the heart of every transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) |
| 19 | [Vision Transformer](stages/05-modern-vision/19-vision-transformer/README.md) | An image as a sequence of patches: what you gain and what you pay. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) |
| 20 | [CLIP and open-vocabulary vision](stages/05-modern-vision/20-clip-open-vocabulary/README.md) | Images and text in one space: classifying without examples. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) |
| 21 | [Learning from images without labels](stages/05-modern-vision/21-self-supervised-vision/README.md) | Contrast, distillation and reconstruction: SimCLR, DINO, MAE. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/21-self-supervised-vision/lesson.ipynb) |
| 22 | [Diffusion: generating by removing noise](stages/05-modern-vision/22-diffusion/README.md) | A complete generative model in two dimensions, then the leap to images. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/22-diffusion/lesson.ipynb) |
| 23 | [Vision-language models in practice](stages/05-modern-vision/23-vision-language-models/README.md) | How an LLM learns to see, when to use it and when not. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) |

**Project: [From the big model to the small one](stages/05-modern-vision/README.md).** Use open models to pre-annotate a new problem, correct by hand and train a fast model.

### 6. In the field

Light models, real devices, continuous video streams.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 24 | [Quantization: the same weights in fewer bits](stages/06-in-the-field/24-quantization/README.md) | Scales, zero points and calibration for smaller, faster models. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) |
| 25 | [From GPU to device: ONNX and edge](stages/06-in-the-field/25-onnx-edge/README.md) | Exporting, checking equivalence and measuring the latency that matters. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) |
| 26 | [Real-time video pipelines](stages/06-in-the-field/26-video-pipelines/README.md) | Queues, dropped frames and temporal rules: from stream to event. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) |
| 27 | [Drift: noticing the world has changed](stages/06-in-the-field/27-drift-monitoring/README.md) | Watching inputs, outputs and performance before users notice. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) |

**Project: [Final project: an always-on eye](stages/06-in-the-field/README.md).** A vision system on a cheap device that runs unattended for a week and alerts only when needed.

## The other paths

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: From the first tensor to agents in production
- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Models that hold up outside the notebook

Some lessons are shared between paths: if you have already done one, skip it.

## Contributing

Found a mistake or an unclear sentence? [Open an issue](https://github.com/ggbifulco/computer-vision-engineer-from-scratch/issues/new/choose) or read [CONTRIBUTING](CONTRIBUTING.md). If the course is useful to you, a star helps other people find it.

## Author and credits

Written by **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

The build-first approach is inspired by [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare (MIT). The lessons, code and exercises here were written anew.

## Licence

Code: [MIT](LICENSE). Texts and images: [CC BY 4.0](LICENSE-CONTENT.md).
