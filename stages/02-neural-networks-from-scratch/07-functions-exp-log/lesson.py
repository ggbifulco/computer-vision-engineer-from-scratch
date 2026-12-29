"""Functions, exponentials and logarithms

What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities.
https://futureintelligence.space/academy/paths/computer-vision-engineer/functions-exp-log
"""
def taxi(km):
    return 3 + 1.5 * km               # 3 euros to start, 1.50 for each km

def discount(price):
    return 0.8 * price                # 20% off

for km in (0, 2, 10):
    print(km, "km:", taxi(km), "euros, with discount", round(discount(taxi(km)), 2))
print("other order:", taxi(discount(10)))

thickness = 0.1                       # a sheet of paper, in millimetres
for folds in (1, 5, 10, 20, 42):
    print(f"{folds:2d} folds: {thickness * 2 ** folds / 1000:,.4f} m")

for times in (1, 12, 365, 1_000_000):
    print(f"interest added {times:>9,} times a year: 1 euro becomes {(1 + 1 / times) ** times:.5f}")

import math

print("log2(8) =", math.log2(8))
print("log10(1000) =", math.log10(1000))
print("ln(3 * 5)   =", round(math.log(3 * 5), 4))
print("ln 3 + ln 5 =", round(math.log(3) + math.log(5), 4))
print("folds to reach the Moon:", math.ceil(math.log2(384_400_000 / 0.0001)))

probabilities = [0.01] * 200          # 200 words, each with probability 1%

product = 1.0
for p in probabilities:
    product *= p
log_sum = sum(math.log(p) for p in probabilities)
print("product:", product)
print("sum of logs:", round(log_sum, 2), "  that is 10 to the power", round(log_sum / math.log(10)))

import numpy as np

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("relu   ", relu(x))
print("sigmoid", sigmoid(x).round(3))
print("tanh   ", np.tanh(x).round(3))

def softmax(scores, temperature=1.0):
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max()                   # same result, but exp() can no longer overflow
    e = np.exp(z)
    return e / e.sum()

scores = [2.0, 1.0, -1.0]             # cat, dog, fish
for t in (0.5, 1.0, 3.0):
    print(f"temperature {t}:", softmax(scores, t).round(3))
print("huge scores:", softmax([1002.0, 1001.0, 999.0]).round(3))
