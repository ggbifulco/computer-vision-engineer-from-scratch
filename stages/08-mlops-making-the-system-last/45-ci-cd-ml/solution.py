"""The gate that blocks worse models: reference solution"""
import math

import numpy as np


def accuracy_drop(live_ok, new_ok, z=1.64):
    """Pessimistic drop in accuracy: mean(live - new) + z * standard error of the paired differences.

    live_ok, new_ok: arrays of 0/1 on the same rows. Standard deviation with n - 1; one row: standard error 0.
    """
    d = np.asarray(live_ok, float) - np.asarray(new_ok, float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return float(d.mean() + z * se)


def gate(live_ok, new_ok, segments, latency_ms, must_pass,
         max_drop=0.01, max_segment_drop=0.05, min_segment=30, max_p95=100):
    """Return the list of reasons to block (empty = release), in this order:

    - "overall"            accuracy_drop on all rows > max_drop
    - "segment:<name>"     for each segment, in sorted order, with at least min_segment rows: plain mean drop
                           (live - new) > max_segment_drop
    - "latency"            95th percentile of latency_ms > max_p95
    - "must_pass:<name>"   for each case in the dict name -> bool that is False, in sorted order
    """
    live_ok, new_ok, segments = np.asarray(live_ok, float), np.asarray(new_ok, float), np.asarray(segments)
    reasons = ["overall"] if accuracy_drop(live_ok, new_ok) > max_drop else []
    for name in sorted(set(segments.tolist())):
        rows = segments == name
        if rows.sum() >= min_segment and (live_ok[rows] - new_ok[rows]).mean() > max_segment_drop:
            reasons.append(f"segment:{name}")
    if np.percentile(latency_ms, 95) > max_p95:
        reasons.append("latency")
    return reasons + [f"must_pass:{name}" for name in sorted(must_pass) if not must_pass[name]]
