[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# Linear algebra: what a matrix does

A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/02-linear-algebra/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/linear-algebra)

## Why you need it

In the previous lesson you multiplied matrices: rows by columns, one dot product at a time. You can do the calculation, but a question may have stayed with you: **what is that grid of numbers actually for?**

The short answer is that a matrix is a machine that transforms vectors. You give it a vector, it gives you another one back. And it does so in a very orderly way: it can stretch, turn, slant or flatten space, but it cannot bend it. Once you learn to "see" what a matrix does, many things that looked like formulas become pictures.

It pays to learn this because in artificial intelligence matrices are everywhere:

- every layer of a neural network holds a matrix, and training means finding its numbers;
- a language model holds hundreds of them, with billions of numbers in total;
- the techniques that make models lighter, or adapt them to your data on a small budget, rely on the fact that many matrices hold less information than they could.

In this lesson you will start from drawings in two dimensions and end up compressing a photograph. Once the matrix of pixels is written as the product of two much smaller matrices, the photo is still recognisable with 8% of the numbers. It is the same idea behind LoRA, the most widely used method for adapting an LLM, which you will meet later in the course.

You need what you saw in the first lesson: vectors, norm, dot product and matrix product. You will never have to invert a matrix by hand: the computer does that. What you need is to understand what is going on.

## How it works

### A matrix takes a vector and returns another

Take a 2×2 matrix and multiply it by a vector with two numbers:

$$
\begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 3 \\ 4 \end{bmatrix} = \begin{bmatrix} 2 \cdot 3 + 0 \cdot 4 \\ 0 \cdot 3 + 1 \cdot 4 \end{bmatrix} = \begin{bmatrix} 6 \\ 4 \end{bmatrix}
$$

The vector $[3, 4]$ became $[6, 4]$: the horizontal part doubled, the vertical one stayed the same. Do that to every point of a drawing and the drawing becomes twice as wide. So those four numbers describe a precise action: "make everything twice as wide".

In this lesson we write vectors as columns, as books do, with the matrix on the left: $A\mathbf{v}$. In the last lesson the data sat in rows and the matrix of weights was on the right, $XW$. It is the same operation written in two ways: the only difference is whether vectors are laid out as rows or as columns.

### The secret is in the columns

How can you tell what a matrix does without trying it on a thousand points? You only need to see where two vectors end up: $[1, 0]$, one step right, and $[0, 1]$, one step up. They are called **basis vectors**, because all the others are built from them: $[3, 4]$ is 3 times the first plus 4 times the second.

Multiply a matrix by $[1, 0]$ and you get its first column. Multiply it by $[0, 1]$ and you get the second:

$$
\begin{bmatrix} a & c \\ b & d \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} a \\ b \end{bmatrix}
\qquad
\begin{bmatrix} a & c \\ b & d \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} c \\ d \end{bmatrix}
$$

So **the columns of a matrix are the points where the basis vectors land**. Everything else follows. If $[3, 4]$ was "3 times the first plus 4 times the second", after the transformation it will be 3 times the first column plus 4 times the second:

$$
A\mathbf{v} = v_1 \cdot (\text{first column}) + v_2 \cdot (\text{second column})
$$

A sum like this, where each vector is multiplied by a number and then everything is added, is called a **linear combination**. The vector says how much to take of each column. Remember this reading, because it is the most useful one there is: it also works with matrices of 768 columns, where drawings no longer help.

![The unit square before and after three transformations](figures/transform.en.svg)

*The blue arrow shows where [1, 0] lands, the orange one where [0, 1] lands. They are the two columns of the matrix.*

Look at the four drawings. In the stretch, the blue arrow doubles. In the rotation, both turn by 30 degrees and keep length 1. In the projection, the orange arrow shrinks to a point: the whole plane is flattened onto a line.

The rotation matrix is written with sine and cosine. A point at distance 1 from the origin, at an angle $\theta$ from the horizontal axis, has coordinates $[\cos\theta, \sin\theta]$: the cosine is the horizontal part, the sine the vertical one. If we rotate the basis by $\theta$, the first vector lands there and the second a quarter turn further on:

$$
R = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
$$

### Two transformations in a row

If you apply a matrix $A$ first and then a matrix $B$, you can get the final result with a single matrix, their product:

$$
B(A\mathbf{v}) = (BA)\mathbf{v}
$$

This is what the matrix product is really for: **it packs two transformations into one**. You read it from right to left, because the matrix closest to the vector acts first.

Order matters. Stretch first and then rotate, and you get a tilted rectangle. Rotate first and then stretch horizontally, and the square is distorted: its angles are no longer right angles.

![The two compositions give different shapes](figures/order.en.svg)

*Same transformations, different order, different results: BA and AB are not the same matrix.*

With ordinary numbers $3 \cdot 5 = 5 \cdot 3$. With matrices, in general, that is not true. It is one of the few rules of arithmetic that do not hold here.

There is an important consequence for neural networks. Line up a hundred matrices and their product is still a single matrix: a hundred transformations of this kind are worth just one. To get something more powerful, you have to put an operation of a different kind between one matrix and the next. That is exactly what neural networks do, and you will see how in the next lesson.

### Going back: identity, inverse and determinant

The matrix that does nothing is called the **identity** and is written $I$. It has 1s on the diagonal and 0s elsewhere, so each basis vector stays where it is:

$$
I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \qquad I\mathbf{v} = \mathbf{v}
$$

The **inverse** of $A$, written $A^{-1}$, is the matrix that undoes what $A$ did: applied one after the other they bring everything back to the start, $A^{-1}A = I$. The inverse of "double" is "halve", the inverse of "turn 30 degrees left" is "turn 30 degrees right".

Not every transformation can be undone, though. If you project an object on a wall you get a shadow, and you cannot rebuild the object from the shadow: many different objects cast the same one. Matrices that flatten space behave like this, and have no inverse.

To know in advance there is the **determinant**, a number that says how much areas change:

$$
\det \begin{bmatrix} a & c \\ b & d \end{bmatrix} = ad - bc
$$

- If it is 2, areas double. That is the stretch: $2 \cdot 1 - 0 \cdot 0 = 2$.
- If it is 1, areas stay the same. That is the case for rotations.
- If it is 0, the square became a line or a point. There is no inverse.
- If it is negative, the figure was also flipped, as in a mirror.

### Solving a system of equations

Here is a practical use of the inverse. On Monday at the café you had 2 coffees and 1 croissant and spent 4 euros. On Tuesday, 1 coffee and 3 croissants, 5.50 euros. How much is a coffee? And a croissant? Call the two prices $x$ and $y$:

$$
\begin{cases} 2x + y = 4 \\ x + 3y = 5.5 \end{cases}
\qquad\text{that is}\qquad
\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 4 \\ 5.5 \end{bmatrix}
$$

It is an equation of the form $A\mathbf{x} = \mathbf{b}$. You know the transformation $A$ and the arrival point $\mathbf{b}$, and you want the starting point $\mathbf{x}$: you have to walk the transformation backwards, $\mathbf{x} = A^{-1}\mathbf{b}$.

Each equation on its own is a line: all the pairs of prices compatible with that day's receipt. The solution is the point where the lines cross.

![The two receipt lines cross at a single point](figures/system.en.svg)

*A coffee costs 1.30 euros and a croissant 1.40: it is the only pair that fits both days.*

Now imagine that on Tuesday you had exactly double what you had on Monday: 4 coffees, 2 croissants, 8 euros. The second receipt adds nothing, because it says the same thing as the first. The two lines coincide, there are infinitely many solutions and the determinant is $2 \cdot 2 - 4 \cdot 1 = 0$. You will meet this problem again in real data, when two columns of a table hold the same information, such as a temperature in both Celsius and Fahrenheit.

### Rank: how much information is really there

The **rank** of a matrix says how many rows really bring new information. Go through the rows one at a time and count only those that cannot be obtained by combining the previous ones: that count is the rank. Whenever a row is a copy, a multiple or a sum of other rows, the rank does not go up. The same holds for columns, and the result is always the same number.

- The matrix of the two different receipts has rank 2: two real pieces of information.
- The one with the doubled receipt has rank 1: two rows, but only one piece of information.

Geometrically, the rank is the number of directions that survive the transformation. If in two dimensions the rank is 1, the whole plane has ended up on a line.

The nice part is that a low-rank matrix can be written compactly. If all rows are multiples of the same row, you only need to store that row and one number per multiple. A 1000×1000 matrix has a million numbers, but if its rank is 1, then 2,000 are enough.

### Projection: how much of a vector goes in one direction

You have already seen the shadow of an object on a wall. With vectors you can compute the shadow of $\mathbf{v}$ on any direction. Call the direction $\mathbf{d}$, a vector of length 1. The **projection** of $\mathbf{v}$ on $\mathbf{d}$ is:

$$
\text{projection} = (\mathbf{v} \cdot \mathbf{d})\,\mathbf{d}
$$

The dot product $\mathbf{v} \cdot \mathbf{d}$ says how many steps to take along $\mathbf{d}$. Then you multiply $\mathbf{d}$ by that number of steps. With $\mathbf{v} = [4, 2]$ and $\mathbf{d} = [0.6, 0.8]$ the steps are $4 \cdot 0.6 + 2 \cdot 0.8 = 4$ and the projection is $[2.4, 3.2]$.

![A vector split into its projection and the rest](figures/projection.en.svg)

*What is missing to reach v is perpendicular to the chosen direction.*

The piece left over, $\mathbf{v}$ minus the projection, is always perpendicular to $\mathbf{d}$. This means that the projection is the point on the line **closest** to $\mathbf{v}$: if you have to describe a vector using a single direction, you cannot do better. Keep that sentence in mind, because we will soon use it to compress a photo.

### Eigenvectors: directions that do not change

When you apply a matrix, almost every vector changes both length and direction. Some of them, however, stay on the same line: they only get longer or shorter. They are called **eigenvectors**, and the number they are multiplied by is the **eigenvalue**, written with the Greek letter $\lambda$ ("lambda"):

$$
A\mathbf{v} = \lambda \mathbf{v}
$$

Let's check with the matrix $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. The vector $[1, 1]$ becomes $[3, 3]$: same direction, three times as long, so its eigenvalue is 3. The vector $[-1, 1]$ becomes $[-1, 1]$: it did not change, so its eigenvalue is 1. But $[1, 0]$ becomes $[2, 1]$, which points elsewhere: it is not an eigenvector.

![Eigenvectors stay on the same line](figures/eigen.en.svg)

*The same matrix applied to four vectors: two only change length, the other two change direction as well.*

What are they for? They tell you what happens when a transformation **is repeated many times**. Here is an example. A region has 900,000 inhabitants: 300,000 in the city and 600,000 in the countryside. Every year 10% of city people move to the countryside, and 20% of country people move to the city. How will it end?

$$
\begin{bmatrix} \text{city} \\ \text{countryside} \end{bmatrix}_{\text{next year}} = \begin{bmatrix} 0.9 & 0.2 \\ 0.1 & 0.8 \end{bmatrix} \begin{bmatrix} \text{city} \\ \text{countryside} \end{bmatrix}
$$

Every year you multiply by the same matrix again. This matrix has eigenvalues 1 and 0.7. Whatever lies in the direction with eigenvalue 0.7 shrinks by 30% each year, and after a while it is gone. Whatever lies in the direction with eigenvalue 1 never changes. In the end only the eigenvector with eigenvalue 1 remains: 600,000 people in the city and 300,000 in the countryside.

![The two populations settle](figures/steady.en.svg)

*Repeat the same transformation and the system settles on the eigenvector with eigenvalue 1.*

The same reasoning explains a classic problem of very deep neural networks. If a signal crosses a hundred layers and each multiplies it by 0.7, what is left at the end is $0.7^{100}$, practically nothing. If each multiplies it by 1.3, it explodes. We will come back to this when we talk about training.

### SVD: taking any matrix apart

Eigenvectors work well for square matrices, but data tables usually are not square. The tool that works for all of them is the **SVD**, *singular value decomposition*. It says that any matrix can be written as a sum of very simple pieces, ordered from the most important to the least important:

$$
M = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^\top + \sigma_2 \mathbf{u}_2 \mathbf{v}_2^\top + \sigma_3 \mathbf{u}_3 \mathbf{v}_3^\top + \dots
$$

Let's read it slowly. $\mathbf{u}_1$ is a column of numbers, one for each row of $M$. $\mathbf{v}_1^\top$ is a row of numbers, one for each column of $M$ (the $\top$ is the transpose symbol: the vector is laid out as a row). Multiply a column by a row and you get a whole table, where each cell is the product of two numbers. A table like that has rank 1, the simplest there is. Finally $\sigma_1$ ("sigma") is a positive number, the **singular value**, which says how much that piece weighs.

Films are the clearest example. Six people rated six films, three science fiction and three romances. In theory the table holds 36 independent numbers. In practice, if you know a person's tastes and a film's genre you can almost always guess the rating: you need one number per person ("how much they prefer science fiction to romance") and one per film ("how much it is science fiction").

![The ratings table as the product of a column and a row](figures/svd.en.svg)

*The first piece of the SVD: one number per person and one per film explain almost the whole table (ratings are compared with the average rating).*

Nobody told the SVD that genres exist. It found them by itself, looking for the best way to sum up the table with one column and one row. Recommender systems grew out of this idea.

### Keeping only the important pieces

The pieces of the SVD come in order of importance. Keep the first $k$, throw away the rest and you get a matrix of rank $k$. A theorem guarantees that no other matrix of rank $k$ is closer to the original. This is called a **low-rank approximation**:

$$
M \approx U_k\, S_k\, V_k^\top
$$

$U_k$ holds the first $k$ columns $\mathbf{u}$, $V_k$ the first $k$ columns $\mathbf{v}$ and $S_k$ the first $k$ singular values. For a matrix with $n$ rows and $m$ columns you no longer need $n \cdot m$ numbers, but $k \cdot (n + m + 1)$. If $k$ is small, the saving is huge.

A black and white photo is a matrix, so it can be compressed the same way:

![The same photo rebuilt with 5, 20 and 60 pieces](figures/photo.en.svg)

*Below each photo: how many pieces were kept and how many numbers that takes compared with the original. Photo by danielbuechele, CC BY 2.0 licence, converted to black and white.*

With 5 pieces you can barely guess there is a building. With 20 you recognise the pagoda, using 8% of the numbers. With 60 you have to look closely to notice the difference.

## Build it

Let's redo everything in NumPy, in the same order: transformations of the plane first, then systems, projections, eigenvectors and finally the SVD.

### Step 1: transforming a square

A square is described by its four corners. We apply to each corner the matrix that stretches and the one that rotates by 30 degrees. `np.radians` converts degrees to radians, the unit NumPy uses for angles.

```python
import numpy as np

square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])   # one corner per row

stretch = np.array([[2, 0],
                    [0, 1]])
angle = np.radians(30)
rotate = np.array([[np.cos(angle), -np.sin(angle)],
                   [np.sin(angle),  np.cos(angle)]])

print("stretched corners\n", np.array([stretch @ corner for corner in square]))
print("rotated corners\n", np.array([rotate @ corner for corner in square]).round(2))
```
```text
stretched corners
 [[0 0]
 [2 0]
 [2 1]
 [0 1]]
rotated corners
 [[ 0.    0.  ]
 [ 0.87  0.5 ]
 [ 0.37  1.37]
 [-0.5   0.87]]
```

Check the second row of the "stretched" table: the corner $[1, 0]$ landed on $[2, 0]$, which is exactly the first column of the matrix. In the rotation it landed on $[0.87, 0.5]$, that is $[\cos 30^\circ, \sin 30^\circ]$.

### Step 2: combining two transformations

With `@` we pack the two transformations into one matrix, in the two possible orders. Then we compute the determinants.

```python
first_stretch = rotate @ stretch      # read from right to left: stretch, then rotate
first_rotate = stretch @ rotate       # rotate, then stretch
print("stretch, then rotate\n", first_stretch.round(2))
print("rotate, then stretch\n", first_rotate.round(2))
print("same matrix?", np.allclose(first_stretch, first_rotate))
for name, M in {"stretch": stretch, "rotate": rotate, "both": first_stretch}.items():
    print(f"determinant of {name}: {np.linalg.det(M):.2f}")
```
```text
stretch, then rotate
 [[ 1.73 -0.5 ]
 [ 1.    0.87]]
rotate, then stretch
 [[ 1.73 -1.  ]
 [ 0.5   0.87]]
same matrix? False
determinant of stretch: 2.00
determinant of rotate: 1.00
determinant of both: 2.00
```

The two matrices are different, as in the drawing. Determinants, instead, multiply: the stretch doubles areas, the rotation leaves them alone, together they double them ($2 \cdot 1 = 2$).

### Step 3: solving the café system

`np.linalg.solve(A, b)` finds $\mathbf{x}$ such that $A\mathbf{x} = \mathbf{b}$. Then we try with the two receipts that say the same thing. The `try`/`except` block catches the error and prints it instead of stopping the program.

```python
A = np.array([[2, 1],                 # Monday: 2 coffees, 1 croissant
              [1, 3]])                # Tuesday: 1 coffee, 3 croissants
b = np.array([4.0, 5.5])              # what you paid

prices = np.linalg.solve(A, b)
print("coffee", prices[0].round(2), " croissant", prices[1].round(2), " check", A @ prices)

same_info = np.array([[2, 1],
                      [4, 2]])        # the second day is just the first one, doubled
print("rank", np.linalg.matrix_rank(A), "and", np.linalg.matrix_rank(same_info))
try:
    np.linalg.solve(same_info, np.array([4.0, 8.0]))
except np.linalg.LinAlgError as error:
    print("error:", error)
```
```text
coffee 1.3  croissant 1.4  check [4.  5.5]
rank 2 and 1
error: Singular matrix
```

In the first case the prices are 1.30 and 1.40 euros, and the check `A @ prices` gives back exactly the totals on the receipts. In the second the rank is 1 and NumPy refuses to answer: *singular matrix* means "a matrix that cannot be inverted".

### Step 4: projecting a vector

One line for the projection, one for the rest. Dividing $[3, 4]$ by 5, its length, gives a direction of length 1.

```python
v = np.array([4.0, 2.0])
d = np.array([3.0, 4.0]) / 5          # a direction: a vector of length 1

along = (v @ d) * d
rest = v - along
print("along", along, " rest", rest, " perpendicular?", np.isclose(rest @ d, 0))
```
```text
along [2.4 3.2]  rest [ 1.6 -1.2]  perpendicular? True
```

We use `np.isclose` instead of `== 0` because decimal numbers on a computer carry tiny rounding errors: a result like 0.0000000000000002 should count as zero.

### Step 5: letting thirty years go by

We apply the migration matrix one year at a time. Then we ask NumPy for eigenvalues and eigenvectors with `np.linalg.eig`, which returns the eigenvectors as columns. The one we want goes with the largest eigenvalue. Dividing it by its sum gives the shares of the population.

```python
#            from city, from countryside
move = np.array([[0.9, 0.2],          # to the city
                 [0.1, 0.8]])         # to the countryside
people = np.array([300.0, 600.0])     # thousands: city, countryside
for year in range(1, 31):
    people = move @ people
    if year in (1, 5, 10, 30): print("year", year, people.round(1))

values, vectors = np.linalg.eig(move)
steady = vectors[:, values.argmax()]
print("eigenvalues", values.round(2), " steady shares", (steady / steady.sum()).round(3))
```
```text
year 1 [390. 510.]
year 5 [549.6 350.4]
year 10 [591.5 308.5]
year 30 [600. 300.]
eigenvalues [1.  0.7]  steady shares [0.667 0.333]
```

After thirty simulated years, two thirds of the people live in the city. The eigenvector gives the same answer without simulating anything.

### Step 6: discovering tastes with the SVD

`np.linalg.svd` returns three objects: `U` with the vectors $\mathbf{u}$ in its columns, `S` with the singular values and `Vt` with the vectors $\mathbf{v}$ already laid out as rows. First we subtract the average rating, so positive numbers mean "liked more than average". At the end we rebuild the table using the first piece alone.

```python
films = ["Alien", "Dune", "Matrix", "Amelie", "Titanic", "La La Land"]
ratings = np.array([[5, 4, 5, 1, 1, 1],
                    [4, 5, 4, 1, 2, 1],
                    [5, 5, 4, 2, 1, 1],
                    [1, 1, 2, 5, 4, 5],
                    [2, 1, 1, 4, 5, 5],
                    [1, 2, 1, 5, 5, 4]], dtype=float)

centred = ratings - ratings.mean()
U, S, Vt = np.linalg.svd(centred, full_matrices=False)
print("singular values", S.round(2))
print("first direction over the films:")
for film, weight in zip(films, Vt[0]): print(f"  {film:11s}{weight:6.2f}")

one = S[0] * np.outer(U[:, 0], Vt[0]) + ratings.mean()   # rebuilt from a single direction
print("rebuilt first row", one[0].round(1), " real", ratings[0])
```
```text
singular values [10.03  1.89  1.49  1.1   0.51  0.04]
first direction over the films:
  Alien       -0.41
  Dune        -0.40
  Matrix      -0.37
  Amelie       0.41
  Titanic      0.41
  La La Land   0.45
rebuilt first row [4.8 4.8 4.6 1.1 1.1 0.9]  real [5. 4. 5. 1. 1. 1.]
```

The first singular value is 10, the second less than 2: one direction matters far more than the others. Look at the film weights. The three science fiction films are all negative, the three romances all positive. Which group is positive does not matter, because you can flip the sign of $\mathbf{u}$ and $\mathbf{v}$ together without changing their product. What matters is that the two groups are apart.

With that single piece, the first person's ratings are rebuilt with an error of at most 0.8.

### Step 7: compressing a photo

The last step uses a photo that ships with scikit-learn, a Python library for machine learning. `convert("L")` turns it into black and white. Then we rebuild the image with 5, 20 and 60 pieces. Writing `U[:, :k] * S[:k]` multiplies each column by its singular value, through broadcasting.

```python
from PIL import Image
from sklearn.datasets import load_sample_image

photo = np.asarray(Image.fromarray(load_sample_image("china.jpg")).convert("L"), dtype=float)
U, S, Vt = np.linalg.svd(photo, full_matrices=False)
print("photo", photo.shape, " numbers", photo.size)
for k in (5, 20, 60):
    small = (U[:, :k] * S[:k]) @ Vt[:k]
    error = np.linalg.norm(photo - small) / np.linalg.norm(photo)
    kept = k * (photo.shape[0] + photo.shape[1] + 1)
    print(f"rank {k:3d}: error {error:.1%}, numbers {kept} ({kept / photo.size:.0%})")
```
```text
photo (427, 640)  numbers 273280
rank   5: error 18.7%, numbers 5340 (2%)
rank  20: error 13.9%, numbers 21360 (8%)
rank  60: error 9.7%, numbers 64080 (23%)
```

The error is the norm of the difference between the two images, divided by the norm of the original. With 20 pieces you lose 14%, but you save 92% of the numbers.

Run it: `python learn.py run 2`.

## In production

### LoRA: adapting a huge model on a small budget

Suppose you want to adapt an LLM to your company's documents. One of its weight matrices, $W$, might have 4,096 rows and 4,096 columns: almost 17 million numbers, and the model holds hundreds of them. Changing them all takes a lot of memory.

LoRA starts from an observation: the *correction* to apply to $W$ usually has low rank. So $W$ is left as it is and only the correction is learned, written as the product of two thin matrices:

$$
W_{\text{new}} = W + BA, \qquad B: (4096,\ 8), \quad A: (8,\ 4096)
$$

The numbers to learn go from 16,777,216 to 65,536, which is 0.4%. You will build LoRA with your own hands in the lesson on fine-tuning.

### PCA

**PCA** (*principal component analysis*) is the SVD applied to a data table after subtracting the average of each column. It finds the directions along which the data varies most. People use it to reduce 300 columns to 20 before training a model, or to 2 so the data can be drawn.

### Never compute the inverse

The formula says $\mathbf{x} = A^{-1}\mathbf{b}$, but in code you almost never write `np.linalg.inv(A) @ b`. `np.linalg.solve(A, b)` reaches the same result faster and more accurately. If there are more equations than unknowns, as happens with real data, an exact solution usually does not exist: `np.linalg.lstsq` finds the one that is least wrong.

### Ill-conditioned matrices

Between "can be inverted" and "cannot be inverted" there is a grey area. If two columns are *almost* equal, the determinant is almost zero and the problem becomes unstable: change the input a tiny bit and the solution changes enormously. To spot it, look at the **condition number**, the ratio between the largest singular value and the smallest. You compute it with `np.linalg.cond(A)`: values near 1 are excellent, above a billion you should worry.

## Where it breaks

**You apply transformations in the wrong order.** With column vectors, `B @ A @ v` applies `A` first. If the result looks odd, try a simple vector such as $[1, 0]$ and follow what happens step by step.

**You mix up rows and columns.** `np.linalg.eig` puts eigenvectors in the columns, `np.linalg.svd` returns `Vt` with its vectors in the rows. If you write `vectors[0]` to get the first eigenvector, you get numbers that have nothing to do with it: you need `vectors[:, 0]`.

**You expect the same sign on every computer.** If $\mathbf{v}$ is an eigenvector, so is $-\mathbf{v}$. Two versions of the same library may return opposite signs, and neither is wrong. In tests, compare absolute values or the rebuilt product.

**You use the SVD without subtracting the mean.** The first direction ends up describing "all numbers are around 3" instead of the differences between the data. If differences are what you care about, subtract the mean first.

**You check whether the determinant is zero with `==`.** With decimal numbers it is almost never exactly zero. And a small determinant is not enough to say there is a problem: divide every number in the matrix by 10 and the determinant drops, but the matrix is just as easy to invert. Use the condition number or `np.linalg.matrix_rank`.

## Key terms

| Term | What it means |
|---|---|
| Linear transformation | What a matrix does to vectors: it stretches, turns, slants or flattens them, without bending lines |
| Basis | The vectors from which all others are built, such as [1, 0] and [0, 1] |
| Linear combination | A sum of vectors, each multiplied by a number |
| Identity | The matrix that leaves everything as it is |
| Inverse | The matrix that undoes another one |
| Determinant | How much areas change; if it is 0 the transformation cannot be undone |
| Rank | How many rows (or columns) carry new information |
| Projection | The "shadow" of a vector on a direction: the closest point you can reach |
| Eigenvector | A vector that stays on the same line after the transformation |
| Eigenvalue | The number an eigenvector is multiplied by |
| SVD | A matrix split into rank-1 pieces, from the most to the least important |
| Singular value | The weight of each piece of the SVD |
| Low rank | A matrix that can be written as the product of two thin matrices |
| PCA | The SVD of data after subtracting the mean: it finds the directions of greatest variation |

## Exercise: Finding the main direction by multiplying

In the lesson you used `np.linalg.svd` to split a matrix into directions, from the most to the least important. Here you find the most important one by yourself, with a surprising idea: take a random vector and keep multiplying it by the matrix and by its transpose. At each round the strongest direction grows more than the others, and after a while it is the only one left. It is called **power iteration**.

Once you have the first, you remove it from the matrix and start again to find the second, and so on. At the end you write a function that chooses how many directions to keep from the energy you want to preserve, that is the sum of the squares of the singular values. Remember to bring the vector back to length 1 at each round, otherwise the numbers become huge.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 2
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Read the columns.** Without calculating, say what these matrices do: $\begin{bmatrix} 3 & 0 \\ 0 & 3 \end{bmatrix}$, $\begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}$, $\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$. Then check with the square of step 1. *Hint: draw on paper where [1, 0] and [0, 1] land.*
2. **Find the prices.** At the market 3 kg of apples and 2 kg of pears cost 12 euros; 1 kg of apples and 4 kg of pears cost 14 euros. How much per kilo? *Hint: write the matrix of kilos and the vector of totals.*
3. **Three zones.** Add a third zone to the migration simulation and make up the percentages. Where does the population settle? *Hint: each column must add up to 1, or people disappear.*
4. **Compress your own photo.** Load an image with `Image.open("photo.jpg")` and rebuild it with different values of $k$. Make a table of the error and of how many numbers you stored. *Hint: if the photo is large, first shrink it to about 600 pixels wide, or the SVD will take a long time.*

**Done when** you can say, by looking at the columns of a 2×2 matrix, what it will do to a square, and you have found the smallest $k$ at which your photo is still recognisable.

## Check your understanding

**1. What does the first column of a 2×2 matrix hold?**

- **A.** The point where the vector [1, 0] lands after the transformation
- **B.** The length of the transformed vector
- **C.** The angle of rotation

<details>
<summary>Answer</summary>

**A.** Multiplying by [1, 0] means taking the first column once and the second zero times: the first column is what remains.

</details>

**2. A matrix has determinant 0. What happens to space?**

- **A.** It stays as it was
- **B.** It turns without changing area
- **C.** It is flattened, and there is no way back

<details>
<summary>Answer</summary>

**C.** The determinant says how much areas change. If it is 0, the square became a line or a point: different points land in the same place and the information is lost.

</details>

**3. You have two products for the same problem: BA and AB. Are they equal?**

- **A.** Yes, always
- **B.** In general no: the order of the transformations matters
- **C.** Yes, if the matrices are square

<details>
<summary>Answer</summary>

**B.** Stretching and then turning is not the same as turning and then stretching. In the product BA, A is applied first, then B.

</details>

**4. What is special about an eigenvector of a matrix?**

- **A.** It always has length zero
- **B.** After the transformation it stays on the same line: only its length changes
- **C.** It is always perpendicular to every other vector

<details>
<summary>Answer</summary>

**B.** The eigenvalue says how much it grows or shrinks. With eigenvalue 1 the vector stays identical.

</details>

**5. How many numbers do you need to store a 1000×1000 matrix of rank 8, written as the product of two thin matrices?**

- **A.** 1,000,000
- **B.** 8,000
- **C.** 16,000

<details>
<summary>Answer</summary>

**C.** You need one 1000×8 matrix and one 8×1000 matrix: 8,000 numbers each, instead of a million.

</details>

## Go deeper

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [Mathematics for Machine Learning (free book)](https://mml-book.github.io/)
- [Immersive Linear Algebra (interactive book)](https://immersivemath.com/ila/index.html)

---

[← 1. Vectors, matrices and NumPy](../01-numpy-vectors/README.md) &nbsp;·&nbsp; [3. How a machine sees an image →](../03-image-fundamentals/README.md)
