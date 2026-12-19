"""All decisions use p >= t. Tied probabilities must enter as a group."""

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

FLAG, MISS = 3000, 45000
EVEN = FLAG / MISS


def costs(y, p, t):
    return FLAG * (p >= t) + MISS * ((p < t) & (y == 1))


def optimal(y, p):
    """Evaluate each distinct decision set; prefer threshold closest to break-even."""
    order = np.argsort(p)[::-1]
    prob = p[order]
    true = y[order].cumsum()
    k = np.flatnonzero(np.r_[prob[1:] != prob[:-1], True])
    cuts = np.r_[prob[k], EVEN, 1.0]
    losses = np.r_[
        FLAG * (k + 1) + MISS * (true[-1] - true[k]),
        costs(y, p, EVEN).sum(),
        costs(y, p, 1.0).sum(),
    ]
    ties = cuts[losses == losses.min()]
    return float(ties[np.argmin(abs(ties - EVEN))])


def measure(y, p, t):
    pred = p >= t
    tp = int(y[pred].sum())
    fp = int(pred.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    prec, rec, _ = precision_recall_curve(y, p)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "pr_auc": auc(rec, prec),
        "brier": np.mean((p - y) ** 2),
        "logloss": -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)),
        "threshold": t,
        "cost": costs(y, p, t).mean(),
        "cost_7": costs(y, p, 0.07).mean(),
        "cost_even": costs(y, p, EVEN).mean(),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fn + fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flags": tp + fp,
    }


def fast_auc(y, p):
    # Mann–Whitney with half credit for ties.
    order = np.argsort(p)
    z = y[order]
    n = z.sum()
    s = p[order]
    if np.any(s[1:] == s[:-1]):
        return roc_auc_score(y, p)
    return (z @ np.arange(len(y)) - n * (n - 1) / 2) / (n * (len(y) - n))


def screen_metrics(targets, probs):
    f = np.array([fast_auc(y, p) for y, p in zip(targets, probs)])
    y, p = np.concatenate(targets), np.concatenate(probs)
    threshold = optimal(y, p)
    return [
        f.mean(),
        f.std(),
        costs(y, p, threshold).mean(),
        threshold,
        costs(y, p, 0.07).mean(),
        costs(y, p, EVEN).mean(),
        *f,
    ]
