"""Drift: noticing the world has changed

Watching inputs, outputs and performance before users notice.
https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    p = np.bincount(np.digitize(ref, edges), minlength=bins) / len(ref)
    q = np.bincount(np.digitize(new, edges), minlength=bins) / len(new)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return ((q - p) * np.log(q / p)).sum()

def domain_auc(ref, new):
    """Can a model tell old from new? 0.5 = no. Catches changes in how features combine."""
    X = np.vstack([ref, new]); y = np.r_[np.zeros(len(ref)), np.ones(len(new))]
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, cv=3, method="predict_proba")
    return roc_auc_score(y, p[:, 1])

def correlated(n, rho):
    a = rng.normal(size=n)
    return np.c_[a, rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=n)]

ref = correlated(3000, 0.9)
scenarios = {"same world": correlated(3000, 0.9),
             "one feature moved": correlated(3000, 0.9) + [0.8, 0],
             "relation broken": correlated(3000, -0.9)}
for name, new in scenarios.items():
    vals = [psi(ref[:, j], new[:, j]) for j in range(2)]
    print(f"{name:18s} PSI {vals[0]:.2f} {vals[1]:.2f}   domain classifier AUC {domain_auc(ref, new):.2f}")
