[Computer Vision Engineer from scratch](../../README.md)

# Stage 1: The basics of images

*Level: Foundations.* Images, filters and geometry: how much you can do without training any model. Then Git and tests, which you will need in every project.

English · [Italiano](README.it.md)

## Lessons

- **1. [Vectors, matrices and NumPy](01-numpy-vectors/README.md)** (120 min): How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second.
- **2. [Linear algebra: what a matrix does](02-linear-algebra/README.md)** (150 min): A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo.
- **3. [How a machine sees an image](03-image-fundamentals/README.md)** (140 min): A photo is a table of numbers, and reading it slightly differently is enough for a model not to recognise it any more. Pixels, colours, resizing and coordinates, with the mistakes that give no warning.
- **4. [Filters, edges and classical computer vision](04-image-filtering/README.md)** (150 min): Counting the pills on a belt and finding the broken one, without training anything. Blur, thresholds, morphology, connected components and edges: tools still used every day, even next to neural networks.
- **5. [Camera geometry: from pixels to metres](05-camera-geometry/README.md)** (160 min): A camera above a road sees a car move by 51 pixels. How many kilometres per hour was it doing? You learn how the world ends up in an image, and how to go back with four measured points.
- **6. [Git, environments and tests: working without fear of breaking everything](06-git-testing/README.md)** (150 min): The tools every project takes for granted. You find out how Git recognises files, solve a conflict, write your first tests and find in 6 checks, out of 60 commits, the one that broke everything.

## Project: Document scanner

From a crooked photo of a sheet to a straight, readable page, using only classical computer vision.

About 10 hours. **Done when:**

- [ ] Works on 18 of 20 photos with varied light and backgrounds
- [ ] If it cannot find the sheet it says so, instead of making one up
- [ ] Under 200 ms per photo on your laptop
