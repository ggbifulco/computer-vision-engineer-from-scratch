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

Geometry, convolutional networks, object detection, segmentation, pose, 3D, video, multimodal models. And what courses usually leave out: how to build a good dataset, how to work on devices with few resources and how to keep a system running with MLOps practices.

- **Build first, then use the tool.** Each technique starts as short, readable Python. Then you see how it is done in production.
- **Every exercise has tests.** You write the functions, the tests tell you whether they hold. All 48 come with a solution.
- **No GPU, no API key.** Every lesson and exercise runs on a laptop.
- **Failures included.** Each lesson says where the technique breaks in real life.

<img src="assets/result.en.svg" alt="Output of a lesson of this course" width="100%">

<sub>Real output of lesson 35, trained on a laptop CPU. Two classes of 2D points, the same principle as image generators.</sub>

## Get started

To try it without installing anything, [open lesson 1 in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb). On your computer, with Python 3.11 or later:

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
stages/01-the-basics-of-images/01-numpy-vectors/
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

<img src="assets/roadmap.en.svg" alt="The 8 stages of the course" width="100%">

About 115 hours of lessons and 134 of projects. What you need to know first: basic Python.

### 1. The basics of images

Images, filters and geometry: how much you can do without training any model.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 1 | [Vectors, matrices and NumPy](stages/01-the-basics-of-images/01-numpy-vectors/README.md) | How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb) |
| 2 | [Linear algebra: what a matrix does](stages/01-the-basics-of-images/02-linear-algebra/README.md) | A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/02-linear-algebra/lesson.ipynb) |
| 3 | [How a machine sees an image](stages/01-the-basics-of-images/03-image-fundamentals/README.md) | A photo is a table of numbers, and reading it slightly differently is enough for a model not to recognise it any more. Pixels, colours, resizing and coordinates, with the mistakes that give no warning. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/03-image-fundamentals/lesson.ipynb) |
| 4 | [Filters, edges and classical computer vision](stages/01-the-basics-of-images/04-image-filtering/README.md) | Counting the pills on a belt and finding the broken one, without training anything. Blur, thresholds, morphology, connected components and edges: tools still used every day, even next to neural networks. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/04-image-filtering/lesson.ipynb) |
| 5 | [Camera geometry: from pixels to metres](stages/01-the-basics-of-images/05-camera-geometry/README.md) | A camera above a road sees a car move by 51 pixels. How many kilometres per hour was it doing? You learn how the world ends up in an image, and how to go back with four measured points. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/05-camera-geometry/lesson.ipynb) |

**Project: [Document scanner](stages/01-the-basics-of-images/README.md).** From a crooked photo of a sheet to a straight, readable page, using only classical computer vision.

### 2. Neural networks from scratch

How a network learns, before applying it to images. With all the maths you need, explained from scratch.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 6 | [Functions, exponentials and logarithms](stages/02-neural-networks-from-scratch/06-functions-exp-log/README.md) | What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-functions-exp-log/lesson.ipynb) |
| 7 | [Derivatives, gradients and the chain rule](stages/02-neural-networks-from-scratch/07-derivatives-chain-rule/README.md) | How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-derivatives-chain-rule/lesson.ipynb) |
| 8 | [Probability: reasoning under uncertainty](stages/02-neural-networks-from-scratch/08-probability-for-ml/README.md) | Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-probability-for-ml/lesson.ipynb) |
| 9 | [Statistics: telling a real result from luck](stages/02-neural-networks-from-scratch/09-statistics-for-ml/README.md) | Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky? | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/09-statistics-for-ml/lesson.ipynb) |
| 10 | [Entropy and cross-entropy: measuring surprise](stages/02-neural-networks-from-scratch/10-entropy-cross-entropy/README.md) | How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/10-entropy-cross-entropy/lesson.ipynb) |
| 11 | [Backpropagation and autograd from scratch](stages/02-neural-networks-from-scratch/11-gradients-autodiff/README.md) | Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-gradients-autodiff/lesson.ipynb) |
| 12 | [Optimisation: from gradient descent to Adam](stages/02-neural-networks-from-scratch/12-optimization/README.md) | You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/12-optimization/lesson.ipynb) |
| 13 | [Your first complete neural network](stages/02-neural-networks-from-scratch/13-neural-network/README.md) | Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/13-neural-network/lesson.ipynb) |
| 14 | [The training loop in PyTorch](stages/02-neural-networks-from-scratch/14-pytorch-training-loop/README.md) | Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/14-pytorch-training-loop/lesson.ipynb) |
| 15 | [The network does not learn: how to find the problem](stages/02-neural-networks-from-scratch/15-training-debugging/README.md) | Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/15-training-debugging/lesson.ipynb) |

**Project: [Your training template](stages/02-neural-networks-from-scratch/README.md).** A PyTorch template with checks before training, resuming from a checkpoint and experiment logs. You will use it in all the following modules.

### 3. Classifying images

Convolutional networks, good results with few examples and an exam that does not deceive.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 16 | [Convolutional networks: recognising a thing wherever it is](stages/03-classifying-images/16-convolutions/README.md) | An ordinary network learns a digit in one corner and no longer recognises it when it moves by two pixels. You build convolution from scratch, which solves the problem with fewer numbers to learn. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/16-convolutions/lesson.ipynb) |
| 17 | [ResNet: how to train very deep networks](stages/03-classifying-images/17-resnet/README.md) | You add layers to a network and instead of improving it gets worse, even on the photos it studied. You find out why, and the line of code that solved the problem: x + f(x). | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/17-resnet/lesson.ipynb) |
| 18 | [Data augmentation: teaching what does not matter](stages/03-classifying-images/18-image-augmentation/README.md) | You have photos taken at noon and in production they arrive in the evening, tilted and cut off. Change the photos you have to prepare the model, without changing the right answer by mistake. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/18-image-augmentation/lesson.ipynb) |
| 19 | [Transfer learning: starting from a network that already knows how to look](stages/03-classifying-images/19-transfer-learning/README.md) | You have ten photos for each part to recognise and a network from scratch is wrong one time in four. You reuse a network trained on other images and reach 98%, without collecting anything. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/19-transfer-learning/lesson.ipynb) |
| 20 | [Splitting data and avoiding leakage](stages/03-classifying-images/20-data-splits-leakage/README.md) | A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/20-data-splits-leakage/lesson.ipynb) |
| 21 | [Precision, recall and the other metrics](stages/03-classifying-images/21-classification-metrics/README.md) | A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/21-classification-metrics/lesson.ipynb) |

**Project: [A classifier with your own photos](stages/03-classifying-images/README.md).** You take the photos, choose at least five categories that are hard to tell apart and test the model in conditions it has never seen.

### 4. Detection, segmentation and tracking

Finding objects, cutting out their outlines and following them over time, starting from well-annotated data. And discovering the defects nobody annotated.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 22 | [Data for computer vision: collecting, labelling, checking](stages/04-detection-segmentation-and-tracking/22-vision-data/README.md) | Two people look at the same scratch and give different answers. You learn to write clear rules, find wrong labels, choose which photos to label and prepare a test you can trust. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/22-vision-data/lesson.ipynb) |
| 23 | [Object detection: finding objects and saying where they are](stages/04-detection-segmentation-and-tracking/23-object-detection/README.md) | Knowing there is a car in the photo is not enough: how many, and where? You build a detector from scratch that divides the photo into cells, proposes boxes and removes the duplicates. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/23-object-detection/lesson.ipynb) |
| 24 | [Measuring a detector: AP, mAP and what they hide](stages/04-detection-segmentation-and-tracking/24-detection-metrics/README.md) | A detector can be wrong in five different ways. You compute AP with pen and paper, discover why the same model can be worth 0.93 or 0.34 and learn to choose with the numbers the customer needs. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/24-detection-metrics/lesson.ipynb) |
| 25 | [Segmentation: an answer for every pixel](stages/04-detection-segmentation-and-tracking/25-segmentation/README.md) | A box around a crack does not say how long it is. You build a U-Net that follows it pixel by pixel, measure it with Dice and turn the mask into lengths, areas and counts. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/25-segmentation/lesson.ipynb) |
| 26 | [Tracking: following objects in a video](stages/04-detection-segmentation-and-tracking/26-tracking/README.md) | A detector sees each frame as if it were the first. You build a tracker that predicts where each person will be, recognises them after an occlusion and really counts who goes by. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-tracking/lesson.ipynb) |
| 27 | [Finding defects with few defective photos](stages/04-detection-segmentation-and-tracking/27-visual-anomaly/README.md) | In a factory you have thousands of good pieces and almost no defects to show the network. You build a quality check that learns only from the good pieces and points to where to look. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/27-visual-anomaly/lesson.ipynb) |

**Project: [Counting objects in a real video](stages/04-detection-segmentation-and-tracking/README.md).** The system detects, tracks and counts the objects that cross a line, in a place that does not appear in the training data.

### 5. Pose, 3D and actions

Going beyond the box: how a person moves, how far away an object is, what is happening.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 28 | [Pose estimation: from joints to angles](stages/05-pose-3d-and-actions/28-pose-estimation/README.md) | A box says where a person is, not what they are doing. You build a network that finds seven joints, measure the knee angle, count squats and work out how a box is turned. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/28-pose-estimation/lesson.ipynb) |
| 29 | [Depth and point clouds: seeing in three dimensions](stages/05-pose-3d-and-actions/29-depth-3d/README.md) | A photo does not say how far away an object is. You work out distance from two photos, turn pixels into points in space and measure in litres the boxes of a warehouse. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/29-depth-3d/lesson.ipynb) |
| 30 | [Understanding video: recognising actions over time](stages/05-pose-3d-and-actions/30-video-understanding/README.md) | From a single photo you cannot tell whether a person is sitting down or standing up. You build networks that look at 16 frames together, discover when order matters and find actions inside a long video. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/30-video-understanding/lesson.ipynb) |

**Project: [A trainer that counts and corrects](stages/05-pose-3d-and-actions/README.md).** From a webcam you recognise two exercises, count the repetitions and point out the most common mistake of each, while the person trains.

### 6. Transformers and multimodal models

Vision Transformer, CLIP, self-supervised learning, diffusion, vision-language models and document reading.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 31 | [Attention: how words influence each other](stages/06-transformers-and-multimodal-models/31-attention/README.md) | The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/31-attention/lesson.ipynb) |
| 32 | [Vision Transformer: reading a photo like a sentence](stages/06-transformers-and-multimodal-models/32-vision-transformer/README.md) | You cut a photo into small squares, line them up and give them to the transformer used for text. You build it, discover that without positions it does not know where the pieces are and understand when a CNN is still the better choice. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/32-vision-transformer/lesson.ipynb) |
| 33 | [CLIP: recognising what you can describe](stages/06-transformers-and-multimodal-models/33-clip-open-vocabulary/README.md) | A classifier knows only the classes of its training. You build a model that compares photos and sentences, recognises a combination it never saw and can also say "none of these". | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/33-clip-open-vocabulary/lesson.ipynb) |
| 34 | [Learning from photos without labels](stages/06-transformers-and-multimodal-models/34-self-supervised-vision/README.md) | Photos are plentiful, labels are not. You train a network without ever telling it what it is looking at, and with 5 labels per class you reach 94%. Then you see the ideas behind DINO and MAE. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/34-self-supervised-vision/lesson.ipynb) |
| 35 | [Diffusion models: creating images from noise](stages/06-transformers-and-multimodal-models/35-diffusion/README.md) | Image generators start from pure noise and clean it one step at a time. You build the complete mechanism on small data, guidance included, and see when synthetic data really helps. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-diffusion/lesson.ipynb) |
| 36 | [Vision-language models: asking questions about a photo](stages/06-transformers-and-multimodal-models/36-vision-language-models/README.md) | You build a small model that looks at a photo and answers a question. Then you catch it answering without looking, and learn when to use a VLM and when not to. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/36-vision-language-models/lesson.ipynb) |
| 37 | [OCR: reading text and documents](stages/06-transformers-and-multimodal-models/37-ocr-documents/README.md) | A company types in a thousand invoices a month by hand. You build a network that reads amounts and dates, put the words of the page back in order and use arithmetic to discover mistakes. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/37-ocr-documents/lesson.ipynb) |

**Project: [From a large model to a small one](stages/06-transformers-and-multimodal-models/README.md).** Use open models to pre-annotate the data of a new problem, correct them by hand and train a fast model.

### 7. Computer vision in production

Light models, edge devices, real-time video and models that answer as a service.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 38 | [Quantization: smaller models](stages/07-computer-vision-in-production/38-quantization/README.md) | A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it. | 95&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/38-quantization/lesson.ipynb) |
| 39 | [From laptop to device: ONNX, TensorRT and int8](stages/07-computer-vision-in-production/39-onnx-edge/README.md) | The model works on your computer, but it has to run in a camera. You export it, find out why a different resize ruins everything, shrink it to a quarter and find what really slows it down. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/39-onnx-edge/lesson.ipynb) |
| 40 | [Live video: from cameras to alerts](stages/07-computer-vision-in-production/40-video-pipelines/README.md) | A real video system must survive months of cameras switching off and networks dropping, and send a single useful alert. You build the pieces a demo lacks: queues, times, zones, rules, reconnection. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/40-video-pipelines/lesson.ipynb) |
| 41 | [Model serving: making a model available to an app](stages/07-computer-vision-in-production/41-model-serving/README.md) | A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/41-model-serving/lesson.ipynb) |

**Project: [The same model in two places](stages/07-computer-vision-in-production/README.md).** Take a model of yours to a server, behind an API, and to a device or a laptop without a GPU, connected to a camera. Then compare.

### 8. MLOps: making the system last

Data and models with a version, automatic checks, cloud, monitoring and the possibility of going back.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 42 | [Training pipelines: from a notebook to a reliable process](stages/08-mlops-making-the-system-last/42-ml-pipelines/README.md) | A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/42-ml-pipelines/lesson.ipynb) |
| 43 | [Experiments: tracking them and comparing them well](stages/08-mlops-making-the-system-last/43-experiment-tracking/README.md) | After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/43-experiment-tracking/lesson.ipynb) |
| 44 | [Docker and CI/CD: releasing without breaking things](stages/08-mlops-making-the-system-last/44-docker-cicd/README.md) | An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/44-docker-cicd/lesson.ipynb) |
| 45 | [CI/CD for machine learning: releasing without fear](stages/08-mlops-making-the-system-last/45-ci-cd-ml/README.md) | A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/45-ci-cd-ml/lesson.ipynb) |
| 46 | [Cloud basics: permissions, networks, secrets and costs](stages/08-mlops-making-the-system-last/46-cloud-basics/README.md) | Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/46-cloud-basics/lesson.ipynb) |
| 47 | [Drift: noticing that the world has changed](stages/08-mlops-making-the-system-last/47-drift-monitoring/README.md) | A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/47-drift-monitoring/lesson.ipynb) |
| 48 | [MLOps: keeping a model alive for years](stages/08-mlops-making-the-system-last/48-mlops/README.md) | Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/48-mlops/lesson.ipynb) |

**Project: [Final project: a smart camera that is always on](stages/08-mlops-making-the-system-last/README.md).** A computer vision system on a cheap device, which works on its own for a week and alerts you only when needed.

## The other paths

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: From the first vector to an AI product online
- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Models that hold up outside the notebook

Some lessons are shared between paths: if you have already done one, skip it.

## Contributing

Found a mistake or an unclear sentence? [Open an issue](https://github.com/ggbifulco/computer-vision-engineer-from-scratch/issues/new/choose) or read [CONTRIBUTING](CONTRIBUTING.md). If the course is useful to you, a star helps other people find it.

## Author and credits

Written by **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

The build-first approach is inspired by [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare (MIT). The lessons, code and exercises here were written anew.

## Licence

Code: [MIT](LICENSE). Texts and images: [CC BY 4.0](LICENSE-CONTENT.md).
