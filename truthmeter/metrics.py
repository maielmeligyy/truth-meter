"""Matched inference conditional on the observed test topics."""
from collections import Counter

import numpy as np


def probability_metrics(y, p, bins=5):
    """Equal-width reliability bins for P(true); include p=1 in the last bin."""
    from sklearn.metrics import log_loss, roc_auc_score

    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    if bins < 1 or y.shape != p.shape or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected aligned probabilities in [0, 1] and positive bins")
    index = np.minimum((p * bins).astype(int), bins - 1)
    reliability = []
    ece = 0.
    for i in range(bins):
        mask = index == i
        if mask.any():
            pred, freq = float(p[mask].mean()), float(y[mask].mean())
            ece += mask.mean() * abs(pred - freq)
            reliability.append(dict(bin=i, n=int(mask.sum()), mean_p=pred, true_rate=freq))
    return dict(accuracy=float(np.mean((p > .5) == y)), brier=float(np.mean((p-y)**2)),
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                auroc=float(roc_auc_score(y, p)), ece=float(ece), reliability=reliability)


def pair_draws(items, repeats, seed):
    """Sample subject pairs with replacement separately within each topic."""
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(item.topic, {}).setdefault(item.pair_id, []).append(i)
    rng = np.random.default_rng(seed)
    draws = []
    for pairs in groups.values():
        rows = list(pairs.values())
        if any(sorted(items[i].label for i in pair) != [0, 1] for pair in rows):
            raise ValueError("Each subject must have one true and one false statement")
        ids = rng.integers(len(rows), size=(repeats, len(rows)))
        draws.append(np.asarray(rows)[ids])
    return np.concatenate(draws, axis=1).reshape(repeats, -1)


def interval(values, draws):
    return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def evaluate(y, margins, calibrated, draws):
    from scipy.special import expit

    raw = expit(margins)
    correct = (margins > 0) == y
    return dict(unseen_topics_acc=float(correct.mean()), ci95=interval(correct, draws),
                raw=probability_metrics(y, raw), calibrated=probability_metrics(y, calibrated),
                brier_change_ci95=interval((calibrated-y)**2 - (raw-y)**2, draws))


def paired_comparison(items, a, b, draws):
    """Exact two-sided randomization test swapping methods within whole pairs."""
    delta = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    totals = Counter()
    for item, d in zip(items, delta, strict=True):
        totals[item.topic, item.pair_id] += int(d)
    counts = Counter({0: 1})
    for d in totals.values():
        updated = Counter()
        for score, count in counts.items():
            updated[score + d] += count
            updated[score - d] += count
        counts = updated
    observed = abs(int(delta.sum()))
    p = sum(n for s, n in counts.items() if abs(s) >= observed) / sum(counts.values())
    return dict(accuracy_delta=float(delta.mean()), ci95=interval(delta, draws),
                first_only=int((delta > 0).sum()), second_only=int((delta < 0).sum()),
                pair_randomization_p=p)
