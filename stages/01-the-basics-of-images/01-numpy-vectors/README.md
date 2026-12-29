[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# Vectors, matrices and NumPy

How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors)

## Why you need it

Imagine you want to build a system that recommends films. You have ratings from many people and you want to answer a simple question: **who has tastes like mine?** If you find someone who thinks like you, you can look at the films they enjoyed and you have not seen yet.

For you the answer is easy: you compare the ratings by eye. A computer, though, has no idea what a "taste" is. It can only do arithmetic, so first you have to represent each person with numbers, then you need a calculation that says how alike two people are.

The same problem appears everywhere in artificial intelligence. To recognise a face, you compare two photos. To answer a question, a chatbot looks for documents about the same topic. In every case you do two things: you turn the object into a list of numbers, and you work on those numbers.

![A handwritten digit and the table of numbers that represents it](figures/image-to-numbers.en.svg)

*An image as you see it and as the computer sees it: each little square is a number, from 0 (black) to 16 (white).*

In this lesson you will learn the mathematical tools you need, starting from zero: vectors, distances, the dot product and matrices. For each one you will see the idea first, then the formula, then an example with small numbers you can redo by hand. At the end you will use **NumPy**, the Python library for numerical work, to write a program that tells which group a point belongs to, even if it has never seen that point.

All you need is a little Python: lists, `for` loops and functions. If formulas scare you, remember that they are only a shorter way of writing a calculation. We will read them together, one symbol at a time.

## How it works

### Vectors: ordered lists of numbers

Giulia rated four films from 1 to 5: an action film, a romance, a science fiction film and a comedy. Her ratings, in that order, are 5, 1, 4 and 2. We can write them like this:

$$
\mathbf{g} = [5,\ 1,\ 4,\ 2]
$$

This is a **vector**: a list of numbers where the order matters. The first number is always the rating of the action film, the second that of the romance, and so on. Swap two numbers and you describe a different person. By convention vectors are written with a bold lowercase letter, and a small number at the bottom picks out a single element: $g_1 = 5$ is the first element, $g_2 = 1$ the second.

How many numbers a vector holds is its **dimension**. Giulia's vector has dimension 4. In books you will see $\mathbf{g} \in \mathbb{R}^4$, read "g belongs to R four", which means exactly that: g is a list of 4 real numbers.

A vector with two numbers can also be drawn. Just read them as directions: $[3, 4]$ means "3 steps right and 4 up". The result is an arrow.

![The vector 3, 4 drawn as an arrow of length 5](figures/vector.en.svg)

*The vector [3, 4]: its two numbers are the sides of a right triangle, the arrow is the hypotenuse.*

With 4 numbers you can no longer draw it, let alone with the 768 numbers many models use to represent a sentence. The calculations stay exactly the same, though. When an idea feels abstract, picture it with arrows in two dimensions: it will hold for all the others too.

### How long a vector is

To find the length of the arrow $[3, 4]$ you only need Pythagoras: $\sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5$. With more numbers the rule does not change: square them all, add them up, take the square root. The result is called the **norm** and is written with double bars:

$$
\lVert \mathbf{v} \rVert = \sqrt{v_1^2 + v_2^2 + \dots + v_d^2} = \sqrt{\sum_{i=1}^{d} v_i^2}
$$

The symbol $\sum$ is the Greek letter sigma and means "sum". Below and above it you read where to start and where to stop: take $v_1^2$, then $v_2^2$, go on up to $v_d^2$ and add everything. If you can program you already know it: it is a `for` loop that adds one value at a time to a total.

### How far apart two vectors are

Back to the films. Marco and Sara gave their ratings too:

| | Action | Romance | Sci-fi | Comedy |
|---|--:|--:|--:|--:|
| Giulia | 5 | 1 | 4 | 2 |
| Marco | 4 | 2 | 5 | 3 |
| Sara | 1 | 5 | 2 | 5 |

At a glance, Giulia is like Marco and not like Sara. To get that from a calculation, take the differences between the ratings and measure how long the resulting vector is. This is the **Euclidean distance**:

$$
d(\mathbf{a}, \mathbf{b}) = \lVert \mathbf{a} - \mathbf{b} \rVert = \sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}
$$

Let's work it out by hand for Giulia and Marco. The differences are $5-4=1$, $1-2=-1$, $4-5=-1$ and $2-3=-1$. Every square is 1, the sum is 4 and the square root is **2**. Between Giulia and Sara the differences are 4, −4, 2 and −3: the squares are 16, 16, 4 and 9, the sum is 45 and the square root is about **6.71**. The distance between Giulia and Sara is more than three times larger, just as we expected.

Why square the differences? For two reasons. Without squares, a difference of +4 and one of −4 would cancel out, and two people with opposite tastes would look identical. Squaring also makes large differences weigh more: a disagreement of 4 points counts 16 times as much as a disagreement of 1.

### The dot product

The second tool is the **dot product**: multiply the numbers in the same position and add up the results.

$$
\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + a_2 b_2 + \dots + a_d b_d = \sum_{i=1}^{d} a_i b_i
$$

You already use it every time you go shopping. If you buy 2 loaves of bread, 1 bottle of milk and 3 apples, costing 1, 4 and 2 euros each, the total is $2 \cdot 1 + 1 \cdot 4 + 3 \cdot 2 = 12$ euros. You have just computed the dot product of the vector of quantities and the vector of prices.

The result is a single number, and its sign says something about the direction of the two arrows. If they point roughly the same way it is positive. If they are perpendicular it is zero. If they point in opposite directions it is negative.

![Three pairs of arrows with positive, zero and negative dot product](figures/dot-product.en.svg)

*The sign of the dot product depends on the angle between the two vectors.*

The link with the angle $\theta$ is exact, and this formula states it:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta
$$

The **cosine**, written $\cos\theta$, is a number that depends only on the angle: it is 1 if the arrows have the same direction (0 degrees), 0 if they are perpendicular (90 degrees) and −1 if they are opposite (180 degrees). To compute it, divide the dot product by the two norms:

$$
\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

When it is used to compare two vectors, this number is called **cosine similarity**. Dividing by the two norms removes the effect of length and leaves only direction. For Giulia and Marco the dot product is $20 + 2 + 20 + 6 = 48$, the norms are about 6.78 and 7.35, so the cosine is about 0.96. For Giulia and Sara it is 0.56. The verdict is the same as with distance. Cosine similarity will come back often in this course, because it is the most common way to compare the meaning of two texts.

### Matrices: many rows together

Stack the vectors of Giulia, Marco and Sara and you get a grid of numbers: a **matrix**. It is written with a capital letter.

$$
V = \begin{bmatrix} 5 & 1 & 4 & 2 \\ 4 & 2 & 5 & 3 \\ 1 & 5 & 2 & 5 \end{bmatrix}
$$

This matrix has 3 rows and 4 columns, so its **shape** is `(3, 4)`: rows first, then columns. Machine learning almost always follows the same convention: each row is an example (a person, a photo, a house) and each column is a characteristic of that example, called a **feature**.

In NumPy vectors and matrices are both **arrays**, that is, grids of numbers with one, two or more directions. Each direction is called an **axis**. In a matrix, axis 0 runs along the rows and axis 1 along the columns. When you ask for a sum or an average, you have to say along which axis:

![The ratings matrix with averages computed along both axes](figures/axes.en.svg)

*With `axis=1` you get one average per person, with `axis=0` one per film.*

It is easy to mix them up at first. One rule helps: **the axis you name is the one that disappears**. The starting shape is `(3, 4)`. Write `axis=1` and you remove the 4, leaving 3 numbers, one per person. Write `axis=0` and you remove the 3, leaving 4, one per film.

### Multiplying two matrices

Back to the shopping. Now there are two carts and two shops, and we want the cost of each cart in each shop. That takes four dot products: first cart with the prices of the first shop, first cart with those of the second, and so on. **Matrix multiplication** computes them all together:

$$
\underbrace{\begin{bmatrix} 2 & 1 & 3 \\ 0 & 4 & 1 \end{bmatrix}}_{\text{carts } (2,\,3)}
\underbrace{\begin{bmatrix} 1 & 2 \\ 4 & 3 \\ 2 & 1 \end{bmatrix}}_{\text{prices } (3,\,2)}
= \underbrace{\begin{bmatrix} 12 & 10 \\ 18 & 13 \end{bmatrix}}_{\text{costs } (2,\,2)}
$$

![A row of the first matrix and a column of the second produce one cell of the result](figures/matmul.en.svg)

*Each cell of the result is the dot product of a row of the first matrix and a column of the second: 2·2 + 1·3 + 3·1 = 10.*

In general, the element in row $i$ and column $j$ of the result is:

$$
C_{ij} = \sum_{k} A_{ik} \, B_{kj}
$$

This is where the rule about sizes comes from. For a dot product, the row and the column must have the same length, so the number of columns of the first matrix must equal the number of rows of the second:

$$
(n,\ d) \times (d,\ k) \rightarrow (n,\ k)
$$

The two inner numbers must match and disappear, the outer ones give the shape of the result. It is the check you will do most often when reading the code of a neural network.

In Python the two kinds of multiplication have different symbols. `A @ B` is the matrix product we have just seen. `A * B` instead multiplies each number by the one in the same position, without adding anything. They are different operations, and swapping them is one of the most common mistakes.

### Broadcasting: when sizes do not match

Some people give high ratings to everything and some are always strict. To compare tastes fairly, subtract from each rating the average of the person who gave it. After that, a positive number means "I liked it more than usual", a negative one "less than usual".

The ratings have shape `(3, 4)`. There are 3 averages, one per person. How do you subtract 3 numbers from a table that holds 12? You write the averages as a column, with shape `(3, 1)`, and NumPy repeats that column for all 4 films by itself:

![The column of averages is repeated four times and subtracted from the ratings](figures/broadcasting.en.svg)

*Broadcasting: the `(3, 1)` column behaves as if it were a `(3, 4)` table.*

This is called **broadcasting**. To know whether two shapes are compatible, write one below the other aligned to the right and compare the numbers in pairs. A pair is fine if the two numbers are equal or if one of them is 1. If one shape is shorter, the empty places on the left count as 1.

| First shape | Second shape | Result |
|---|---|---|
| `(3, 4)` | `(3, 1)` | `(3, 4)`: the column is repeated |
| `(3, 4)` | `(4,)` | `(3, 4)`: the row is repeated |
| `(3, 4)` | `(3,)` | error: from the right, 4 is compared with 3 |

The last case is the one you will really meet. `ratings.mean(axis=1)` returns the averages with shape `(3,)`, and the subtraction fails. With `ratings.mean(axis=1, keepdims=True)` the removed axis stays in place with size 1, the shape becomes `(3, 1)` and the calculation works.

## Build it

Now let's turn the formulas into code. We start from plain Python, so you can see there is no magic inside, then we move to NumPy and measure the gain. Run the steps in order, because each one uses what was defined before.

### Step 1: dot product, norm and distance in plain Python

Three functions, one line each. `zip` walks through two lists together and returns the pairs of numbers in the same position. The norm comes from the dot product of a vector with itself, because $\mathbf{v} \cdot \mathbf{v} = v_1^2 + v_2^2 + \dots$, and the distance is the norm of the differences.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return math.sqrt(dot(v, v))

def distance(a, b):
    return norm([x - y for x, y in zip(a, b)])

# ratings: action, romance, sci-fi, comedy
giulia, marco, sara = [5, 1, 4, 2], [4, 2, 5, 3], [1, 5, 2, 5]
print("giulia-marco", round(distance(giulia, marco), 2))
print("giulia-sara ", round(distance(giulia, sara), 2))
```
```text
giulia-marco 2.0
giulia-sara  6.71
```

These are the same numbers we found by hand.

### Step 2: the same operations with NumPy

With NumPy the functions are no longer needed, because you write the operations directly on arrays. `ratings` is the matrix of ratings. `ratings[0]` is the first row, Giulia. The dot product uses `@`, the norm `np.linalg.norm`. The last part subtracts each person's own average, using broadcasting.

```python
import numpy as np

ratings = np.array([giulia, marco, sara], dtype=float)
print("shape", ratings.shape)
print("average per person", ratings.mean(axis=1))
print("average per film  ", ratings.mean(axis=0).round(2))

g, m, s = ratings
cosine = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("dot", g @ m, "  distance", np.linalg.norm(g - m))
print("cosine giulia-marco", cosine(g, m).round(2), "  giulia-sara", cosine(g, s).round(2))

centred = ratings - ratings.mean(axis=1, keepdims=True)   # (3, 4) - (3, 1)
print(centred)
```
```text
shape (3, 4)
average per person [3.   3.5  3.25]
average per film   [3.33 2.67 3.67 3.33]
dot 48.0   distance 2.0
cosine giulia-marco 0.96   giulia-sara 0.56
[[ 2.   -2.    1.   -1.  ]
 [ 0.5  -1.5   1.5  -0.5 ]
 [-2.25  1.75 -1.25  1.75]]
```

Look at the signs in the last table. Giulia and Marco have positive and negative values for the same films, Sara has them exactly the other way round. Once the average is removed, the difference in taste jumps out.

### Step 3: every distance with two loops

With three people the problem is trivial. A real service has thousands, and finding the most similar one takes a huge number of distances. We create two groups of random points, 500 and 400, each described by 16 numbers, and compute the distance between every pair in the most direct way: one loop inside another.

```python
from time import perf_counter

rng = np.random.default_rng(0)
A = rng.normal(size=(500, 16))   # 500 points, 16 numbers each
B = rng.normal(size=(400, 16))   # 400 points, 16 numbers each

def dist_loop(A, B):
    out = np.empty((len(A), len(B)))
    for i in range(len(A)):
        for j in range(len(B)):
            out[i, j] = np.sqrt(((A[i] - B[j]) ** 2).sum())
    return out

start = perf_counter()
slow = dist_loop(A, B)
print("distances", slow.shape, f"  loop {perf_counter() - start:.3f} s")
```
```text
distances (500, 400)   loop 0.597 s
```

The result is a matrix with 200,000 distances: row $i$, column $j$ holds the one between point $i$ of `A` and point $j$ of `B`. It takes about half a second. That sounds small, but with ten times more points in both groups there are a hundred times more pairs, and it becomes about a minute.

### Step 4: every distance without loops

Let's do the same calculation with broadcasting. We want to compare every row of `A` with every row of `B`, but `(500, 16)` and `(400, 16)` are not compatible. The solution is to add an axis of size 1, which in NumPy you do by writing `None` between the square brackets:

- `A[:, None, :]` has shape `(500, 1, 16)`;
- `B[None, :, :]` has shape `(1, 400, 16)`;
- their difference has shape `(500, 400, 16)`: 16 differences for each pair of points.

Then you square and add along the last axis (`axis=-1` means exactly "the last one"). The axis of 16 disappears and one distance per pair remains.

```python
def dist_vec(A, B):
    diff = A[:, None, :] - B[None, :, :]       # (500, 400, 16)
    return np.sqrt((diff ** 2).sum(axis=-1))   # (500, 400)

start = perf_counter()
fast = dist_vec(A, B)
print(f"vectorised {perf_counter() - start:.3f} s")
assert np.allclose(slow, fast)                 # same numbers, up to rounding
```
```text
vectorised 0.018 s
```

The results are identical, but the time is about 30 times lower. Writing a calculation this way, on whole arrays instead of one number at a time, is called **vectorising**.

![Time taken by the two versions as the number of points grows](figures/timing.en.svg)

*Times measured on a laptop. The more points there are, the more it pays to avoid loops.*

### Step 5: telling which group a point belongs to

Now we use distances to build a real classifier. We have 400 points whose group we already know: 200 belong to group 0 and 200 to group 1. When a new point arrives, we look for the closest one among those we know and answer with its group. This method is called **nearest neighbour**.

For each new point, `argmin(axis=1)` returns the position of the smallest distance in its row. `labels[closest]` then reads the group of the points it found, all at once.

```python
def predict(new, known, labels):
    closest = dist_vec(new, known).argmin(axis=1)
    return labels[closest]

known = np.concatenate([rng.normal(-1, 1, (200, 2)), rng.normal(1, 1, (200, 2))])
labels = np.repeat([0, 1], 200)
new = np.concatenate([rng.normal(-1, 1, (50, 2)), rng.normal(1, 1, (50, 2))])
truth = np.repeat([0, 1], 50)

guess = predict(new, known, labels)
print("correct:", (guess == truth).sum(), "out of", len(new))
```
```text
correct: 86 out of 100
```

The program is right 86 times out of 100. Guessing at random would have got about 50. The chart shows why it does not reach 100: the two groups partly overlap and, in the area between them, the closest point may belong to the wrong group.

![The two groups of points and the classifier's errors](figures/nearest.en.svg)

*White circles mark the 14 errors: almost all of them sit where the two groups mix.*

### Step 6: the link with neural networks

The last step shows where all this leads. A neural network is made of **layers**, and the most common one performs a single calculation:

$$
Y = XW + \mathbf{b}
$$

$X$ holds the data, one row per example. $W$ is a matrix of numbers called **weights**, which the network changes as it learns. $\mathbf{b}$ is a vector added to every row, through broadcasting. There is nothing here you have not already seen.

```python
X = ratings                      # (3, 4): 3 people, 4 ratings each
W = rng.normal(size=(4, 2))      # (4, 2): from 4 numbers to 2
b = np.array([0.5, -0.5])        # (2,): added to every row
Y = X @ W + b
print("from", X.shape, "to", Y.shape)
```
```text
from (3, 4) to (3, 2)
```

The layer took 3 people described by 4 numbers and returned a new description of each with 2 numbers. The weights here are random, so those numbers do not mean anything yet. In the next lessons you will find out how a network finds the right weights by itself.

Run it: `python learn.py run 1`.

## In production

### Why NumPy is so fast

A Python list can hold objects of any type, scattered around memory. At each step of the loop Python has to find the object, check its type and choose the right operation. A NumPy array instead holds numbers of a single type, one next to the other. The loop is still there, but it is written in C, it has nothing to check and the processor can handle several numbers in one go.

### The price to pay: memory

`dist_vec` is fast, but it stores every difference. How much memory does that take? Multiply the sizes together, then multiply by 8, because each decimal number takes 8 bytes:

$$
500 \times 400 \times 16 \times 8 = 25{,}600{,}000 \text{ bytes} \approx 26 \text{ MB}
$$

With 100,000 points per group the same sum gives 1,280 GB, and no ordinary computer has that much memory. Luckily you can avoid the differences, using the square of a difference you learned at school, $(a-b)^2 = a^2 - 2ab + b^2$. It holds for vectors too:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\mathbf{a} \cdot \mathbf{b}
$$

On the right there are only two norms and a dot product, and all the dot products come from a single matrix multiplication, `A @ B.T`. The `.T` is the **transpose**, the matrix with rows and columns swapped: it makes the two inner numbers match, `(n, d) @ (d, m)`. The three-dimensional array is never created. If the matrix of distances is itself too large, you split the data into blocks and compute one at a time.

### Where you will meet these operations again

- **Search by meaning.** Vector databases find the texts most similar to a question by comparing vectors, often with cosine similarity.
- **PyTorch.** Its *tensors* are arrays with the same rules for shapes, axes and broadcasting. They can also be processed by a GPU, a processor that runs thousands of calculations in parallel.
- **Language models.** An LLM, the kind of model behind chatbots, spends most of its time multiplying matrices.

## Where it breaks

**The result is wrong but there is no error.** If the shapes happen to be compatible, NumPy goes ahead. Subtract a `(3, 1)` column from a `(3,)` array and you do not get 3 numbers but a `(3, 3)` table. When a result looks odd, print the shapes first.

**You used `*` instead of `@`.** With two square matrices both work and return a matrix of the same size, but the numbers are different. Always ask yourself whether you want to multiply cell by cell or compute dot products.

**You change one array and another changes too.** If you write `first = ratings[0]` you are not making a copy: `first` looks at the same numbers as `ratings`, and changing one changes the other. When you need a real copy, write `ratings[0].copy()`.

**The colours of a photo add up to nonsense.** Pixels are usually stored as `uint8`, a number type that goes from 0 to 255 and then starts again from zero, like an odometer. That is why `200 + 100` gives 44. Convert the array with `.astype(float)` before doing arithmetic.

**One feature weighs far more than the others.** If you describe a person by age in years and income in euros, a difference of 1,000 euros crushes a difference of 40 years, and the distance ends up looking only at income. Before computing distances, bring every column to the same scale: subtract its mean and divide by its **standard deviation**, which measures how far values usually are from the mean. In NumPy that is `(X - X.mean(axis=0)) / X.std(axis=0)`.

## Key terms

| Term | What it means |
|---|---|
| Vector | An ordered list of numbers that describes something |
| Dimension | How many numbers a vector holds |
| Norm | The length of a vector |
| Euclidean distance | The norm of the difference of two vectors: the smaller it is, the more alike they are |
| Dot product | The sum of the products of the elements in the same position |
| Cosine similarity | The dot product divided by the two norms: it compares direction only |
| Matrix | A grid of numbers with rows and columns |
| Array | The type NumPy uses for vectors, matrices and grids with more axes |
| Shape | The sizes of an array, for example `(3, 4)` |
| Axis | One of the directions of an array: 0 for rows, 1 for columns |
| Feature | A measurable characteristic of an example, usually a column |
| Broadcasting | The rule by which NumPy repeats axes of size 1 to make two shapes match |
| Vectorising | Writing a calculation on whole arrays instead of with a loop |
| Transpose | The matrix with rows and columns swapped |

## Exercise: Finding the closest points with little memory

In the lesson, `dist_vec` stores every difference between the points: with 5,000 points on each side, described by 128 numbers each, that would take about 25 GB of memory. Rewrite the calculation with the formula `|a-b|² = |a|² + |b|² - 2a·b`, which does not need to store them. Then find the points closest to each point, without sorting all the distances.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 1
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

The exercises go from the simplest to the most demanding. Try on your own first and read the hint only if you get stuck.

1. **Pen and paper.** Compute the norm of $[2, 3, 6]$ and the dot product of $[1, 0, 2]$ and $[3, 5, -1]$. Then check with NumPy. *Hint: both results are whole numbers.*
2. **Guess the shape.** `X` has shape `(10, 3)`. Before running the code, write down the shape of `X.T`, `X @ X.T`, `X.T @ X`, `X.mean(axis=0)` and `X - X.mean(axis=0)`. *Hint: for the products, compare the two inner numbers.*
3. **Recommend a film.** Add three more people to the table, making up their ratings, and two new films. Write a function `recommend(person)` that finds whoever has the most similar tastes and returns the film they liked best. *Hint: a person's distance from themselves is 0, so leave them out.*
4. **More neighbours, fewer errors.** Change `predict` so that it looks at the 5 closest points and answers with the most frequent group. Do errors go down? Try 1, 15 and 51 too. *Hint: `argsort(axis=1)[:, :5]` returns the positions of the 5 smallest distances.*

**Done when** you can say the shape of every result before running the code and you have a small table of the classifier's errors with 1, 5, 15 and 51 neighbours.

## Check your understanding

**1. What does the distance between two people's rating vectors measure?**

- **A.** How many films they have seen in total
- **B.** How different their tastes are
- **C.** Which of the two gives higher ratings

<details>
<summary>Answer</summary>

**B.** Distance starts from the differences between the ratings, film by film. The more alike the ratings, the closer it gets to zero.

</details>

**2. The dot product of two vectors is 0. What does that mean?**

- **A.** The vectors are equal
- **B.** The vectors point in opposite directions
- **C.** The vectors are perpendicular

<details>
<summary>Answer</summary>

**C.** The sign of the dot product depends on the angle: positive below 90 degrees, negative above, zero at exactly 90.

</details>

**3. A table has shape (100, 3): 100 students and 3 subjects. How do you get the average of each student?**

- **A.** grades.mean(axis=1)
- **B.** grades.mean(axis=0)
- **C.** grades.mean()

<details>
<summary>Answer</summary>

**A.** The axis you name is the one that disappears. Remove the subjects (axis 1) and 100 numbers remain, one per student.

</details>

**4. Which matrix product is possible?**

- **A.** (3, 4) @ (3, 4)
- **B.** (4, 2) @ (3, 4)
- **C.** (3, 4) @ (4, 2)

<details>
<summary>Answer</summary>

**C.** The two inner numbers must match: 4 and 4. The outer ones give the shape of the result, (3, 2).

</details>

**5. You want to subtract each person's own average and write ratings - ratings.mean(axis=1). When does this wrong code raise no error?**

- **A.** When the ratings are integers
- **B.** Never, it always raises an error
- **C.** When there are as many people as films

<details>
<summary>Answer</summary>

**C.** With 4 people and 4 films the sizes match by accident, and NumPy subtracts the averages from the columns instead of the rows. keepdims=True prevents it.

</details>

## Go deeper

- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)
- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)

---

[2. Linear algebra: what a matrix does →](../02-linear-algebra/README.md)
