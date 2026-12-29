"""Linear algebra: what a matrix does

A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo.
https://futureintelligence.space/academy/paths/computer-vision-engineer/linear-algebra
"""
import numpy as np

square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])   # one corner per row

stretch = np.array([[2, 0],
                    [0, 1]])
angle = np.radians(30)
rotate = np.array([[np.cos(angle), -np.sin(angle)],
                   [np.sin(angle),  np.cos(angle)]])

print("stretched corners\n", np.array([stretch @ corner for corner in square]))
print("rotated corners\n", np.array([rotate @ corner for corner in square]).round(2))

first_stretch = rotate @ stretch      # read from right to left: stretch, then rotate
first_rotate = stretch @ rotate       # rotate, then stretch
print("stretch, then rotate\n", first_stretch.round(2))
print("rotate, then stretch\n", first_rotate.round(2))
print("same matrix?", np.allclose(first_stretch, first_rotate))
for name, M in {"stretch": stretch, "rotate": rotate, "both": first_stretch}.items():
    print(f"determinant of {name}: {np.linalg.det(M):.2f}")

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

v = np.array([4.0, 2.0])
d = np.array([3.0, 4.0]) / 5          # a direction: a vector of length 1

along = (v @ d) * d
rest = v - along
print("along", along, " rest", rest, " perpendicular?", np.isclose(rest @ d, 0))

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
