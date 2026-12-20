import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthmeter.dataset import GROUPS, HELD_OUT, build_dataset, split


def test_dataset_is_balanced_and_deterministic():
    a, b = build_dataset(0), build_dataset(0)
    assert [i.text for i in a] == [i.text for i in b]
    assert abs(np.mean([i.label for i in a]) - 0.5) < 1e-9


def test_false_statements_differ_from_true_ones():
    items = build_dataset(0)
    true_texts = {i.text for i in items if i.label == 1}
    assert not any(i.text in true_texts for i in items if i.label == 0)


def test_heldout_topics_never_in_training_pool():
    pool, unseen = split(build_dataset(0))
    assert {i.topic for i in pool}.isdisjoint(HELD_OUT)
    assert {i.topic for i in unseen} == HELD_OUT
    assert HELD_OUT <= set(GROUPS)
    assert len({i.text for i in pool} & {i.text for i in unseen}) == 0


def test_probe_finds_a_planted_signal_and_shuffled_labels_are_chance():
    from truthmeter.probes import cv_accuracy, fit_probe

    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 200)
    X = rng.normal(size=(400, 32)); X[:, 3] += 4.0 * y        # one informative direction (best possible accuracy ~98%)
    assert cv_accuracy(X, y) > 0.9
    assert abs(cv_accuracy(X, rng.permutation(y)) - 0.5) < 0.12
    clf = fit_probe(X, y)
    Xt = rng.normal(size=(200, 32)); yt = np.tile([0, 1], 100); Xt[:, 3] += 4.0 * yt
    assert (clf.predict(Xt) == yt).mean() > 0.9
