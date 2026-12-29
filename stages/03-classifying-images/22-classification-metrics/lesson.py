"""Precision, recall and the other metrics

A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides.
https://futureintelligence.space/academy/paths/computer-vision-engineer/classification-metrics
"""
import numpy as np

broken = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0])    # the truth, for twelve parts
flagged = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0])   # what the camera says

TP = ((flagged == 1) & (broken == 1)).sum()                # caught
FP = ((flagged == 1) & (broken == 0)).sum()                # false alarm
FN = ((flagged == 0) & (broken == 1)).sum()                # missed
TN = ((flagged == 0) & (broken == 0)).sum()                # rightly ignored
print(f"TP {TP}  FP {FP}  FN {FN}  TN {TN}")
precision, recall = TP / (TP + FP), TP / (TP + FN)
print(f"accuracy {(TP + TN) / 12:.2f}  precision {precision:.2f}  recall {recall:.2f}  "
      f"F1 {2 * precision * recall / (precision + recall):.2f}")

rng = np.random.default_rng(0)

def factory(n, share):                                     # parts, and the camera's score
    y = (rng.random(n) < share).astype(int)
    return y, rng.normal(size=n) + 2 * y                   # broken parts score higher on average

def at(y, s, threshold):
    f = s >= threshold
    return (f & (y == 1)).sum() / max(f.sum(), 1), (f & (y == 1)).sum() / y.sum()

y, s = factory(100_000, 0.02)
print(f"'never broken' has an accuracy of {1 - y.mean():.1%}")
print("threshold  precision  recall  flagged")
for t in (0, 1, 2, 3):
    p, r = at(y, s, t)
    print(f"{t:9d}  {p:9.2f}  {r:6.2f}  {(s >= t).mean():7.1%}")

def roc_auc(y, s):
    rank = np.empty(len(s))
    rank[s.argsort()] = np.arange(1, len(s) + 1)           # 1 for the lowest score
    pos = y.sum()
    neg = len(y) - pos
    return (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)

a, b = rng.choice(s[y == 1], 100_000), rng.choice(s[y == 0], 100_000)
print(f"broken part above good part: {(a > b).mean():.3f} of the pairs")
print(f"ROC AUC with the ranks:      {roc_auc(y, s):.3f}")

def average_precision(y, s):
    y = y[s.argsort()[::-1]]                               # from the most suspicious down
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                        # precision each time we find one

print("broken   ROC AUC   average precision   precision at threshold 1")
for share in (0.5, 0.1, 0.01, 0.001):
    y2, s2 = factory(200_000, share)
    print(f"{share:6.1%}  {roc_auc(y2, s2):8.3f}  {average_precision(y2, s2):18.3f}"
          f"  {at(y2, s2, 1)[0]:25.3f}")

order = s.argsort()[::-1]
for k in (100, 500, 1000, 5000):                           # parts an inspector can look at in a day
    found = y[order[:k]].sum()
    print(f"check {k:4d} parts: {found:4d} are broken ({found / k:.0%}), "
          f"{found / y.sum():.0%} of all the broken ones")

small = rng.random(len(y)) < 0.1                           # one part in ten has a new supplier
s3 = s - 1.5 * (small & (y == 1))                          # the camera hardly sees its defects
for name, rows in {"all": slice(None), "old supplier": ~small, "new supplier": small}.items():
    p, r = at(y[rows], s3[rows], 1)
    print(f"{name:12s} parts {len(y[rows]):6d}  recall {r:.2f}")

truth = np.repeat([0, 1, 2], [900, 80, 20])                # good, scratched, cracked
guess = truth.copy()
guess[truth == 1] = rng.choice([0, 1], 80, p=[0.3, 0.7])
guess[truth == 2] = rng.choice([0, 1, 2], 20, p=[0.5, 0.25, 0.25])
table = np.zeros((3, 3), int)
np.add.at(table, (truth, guess), 1)                        # rows: the truth, columns: the answer
print(table)
recalls = np.diag(table) / table.sum(1)
print("recall of each class", recalls.round(2))
print(f"accuracy {np.diag(table).sum() / 1000:.3f}, macro recall {recalls.mean():.3f}")
