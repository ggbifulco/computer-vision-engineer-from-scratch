[Computer Vision Engineer from scratch](../../README.md)

# Stage 3: Classifying images

*Level: Foundations.* Convolutional networks, good results with few examples and an exam that does not deceive.

English · [Italiano](README.it.md)

## Lessons

- **17. [Convolutional networks: recognising a thing wherever it is](17-convolutions/README.md)** (150 min): An ordinary network learns a digit in one corner and no longer recognises it when it moves by two pixels. You build convolution from scratch, which solves the problem with fewer numbers to learn.
- **18. [ResNet: how to train very deep networks](18-resnet/README.md)** (150 min): You add layers to a network and instead of improving it gets worse, even on the photos it studied. You find out why, and the line of code that solved the problem: x + f(x).
- **19. [Data augmentation: teaching what does not matter](19-image-augmentation/README.md)** (130 min): You have photos taken at noon and in production they arrive in the evening, tilted and cut off. Change the photos you have to prepare the model, without changing the right answer by mistake.
- **20. [Transfer learning: starting from a network that already knows how to look](20-transfer-learning/README.md)** (130 min): You have ten photos for each part to recognise and a network from scratch is wrong one time in four. You reuse a network trained on other images and reach 98%, without collecting anything.
- **21. [Splitting data and avoiding leakage](21-data-splits-leakage/README.md)** (140 min): A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there.
- **22. [Precision, recall and the other metrics](22-classification-metrics/README.md)** (140 min): A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides.

## Project: A classifier with your own photos

You take the photos, choose at least five categories that are hard to tell apart and test the model in conditions it has never seen.

About 14 hours. **Done when:**

- [ ] The test set was collected on another day and in another place
- [ ] You checked that the model does not rely on the background
- [ ] The web demo warns when the model is not sure
