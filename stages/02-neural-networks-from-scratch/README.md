[Computer Vision Engineer from scratch](../../README.md)

# Stage 2: Neural networks from scratch

*Level: Foundations.* How a network learns, before applying it to images. With all the maths you need, explained from scratch.

English · [Italiano](README.it.md)

## Lessons

- **7. [Functions, exponentials and logarithms](07-functions-exp-log/README.md)** (120 min): What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities.
- **8. [Derivatives, gradients and the chain rule](08-derivatives-chain-rule/README.md)** (150 min): How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn.
- **9. [Probability: reasoning under uncertainty](09-probability-for-ml/README.md)** (140 min): Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word.
- **10. [Statistics: telling a real result from luck](10-statistics-for-ml/README.md)** (140 min): Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky?
- **11. [Entropy and cross-entropy: measuring surprise](11-entropy-cross-entropy/README.md)** (130 min): How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from.
- **12. [Backpropagation and autograd from scratch](12-gradients-autodiff/README.md)** (170 min): Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network.
- **13. [Optimisation: from gradient descent to Adam](13-optimization/README.md)** (150 min): You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models.
- **14. [Your first complete neural network](14-neural-network/README.md)** (180 min): Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals.
- **15. [The training loop in PyTorch](15-pytorch-training-loop/README.md)** (140 min): Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training.
- **16. [The network does not learn: how to find the problem](16-training-debugging/README.md)** (135 min): Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks.

## Project: Your training template

A PyTorch template with checks before training, resuming from a checkpoint and experiment logs. You will use it in all the following modules.

About 8 hours. **Done when:**

- [ ] The initial checks find three bugs planted on purpose
- [ ] An interrupted training resumes on the same curve
- [ ] The documentation is good enough for someone else to use it
