import json
from collections import defaultdict
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from truthmeter.dataset import Item, build_dataset, split
from truthmeter.metrics import pair_draws, paired_comparison, probability_metrics


def test_subjects_are_unique_balanced_pairs():
    for seed in range(12):
        items = build_dataset(seed)
        assert len({i.text for i in items}) == len(items) == 254
        groups = defaultdict(list)
        for item in items:
            groups[item.pair_id].append(item.label)
            assert item.text != "A koala is a mammal."
        assert all(sorted(v) == [0, 1] for v in groups.values())


def test_pair_resampling_preserves_topics_and_both_labels():
    _, test = split(build_dataset())
    draws = pair_draws(test, 100, 9)
    np.testing.assert_array_equal(draws, pair_draws(test, 100, 9))
    for row in draws:
        assert sum(test[i].topic == "years" for i in row) == 16
        for i, j in row.reshape(-1, 2):
            assert test[i].pair_id == test[j].pair_id
            assert test[i].label != test[j].label
    with pytest.raises(ValueError):
        pair_draws(test[:-1], 10, 0)


def test_exact_test_counts_pairs_and_handles_ties():
    items = [Item("", y, "t", str(k)) for k in range(3) for y in (0, 1)]
    draws = pair_draws(items, 100, 1)
    a, b = np.ones(6), np.zeros(6)
    better = paired_comparison(items, a, b, draws)
    assert better["pair_randomization_p"] == .25
    assert better["ci95"] == [1, 1]
    assert better["first_only"] == 6
    assert paired_comparison(items, b, a, draws)["accuracy_delta"] == -1
    tied = paired_comparison(items, a, a, draws)
    assert tied["ci95"] == [0, 0] and tied["pair_randomization_p"] == 1


def test_randomization_matches_exhaustive_sign_flips():
    items = [Item("", y, "t", str(k)) for k in range(3) for y in (0, 1)]
    draws = pair_draws(items, 100, 1)
    signs = np.array(list(product([-1, 1], repeat=3)))
    for pattern in product([-1, 0, 1], repeat=6):
        delta = np.array(pattern)
        scores = signs @ delta.reshape(3, 2).sum(axis=1)
        expected = np.mean(abs(scores) >= abs(delta.sum()))
        result = paired_comparison(items, delta > 0, delta < 0, draws)
        assert result["pair_randomization_p"] == expected


def test_reliability_boundaries_and_calibration():
    from truthmeter.probes import calibrate

    y = np.array([0, 0, 1, 1])
    result = probability_metrics(y, [0, .25, .75, 1], bins=2)
    assert result["ece"] == .125
    assert result["brier"] == .03125
    assert result["auroc"] == 1
    assert [b["n"] for b in result["reliability"]] == [2, 2]
    low, high = calibrate([-2, -1, 1, 2], y, [-1, 1])
    assert 0 < low < .5 < high < 1


def test_nested_oof_does_not_use_excluded_labels():
    from truthmeter.probes import topic_cv

    topics = np.repeat(["a", "b", "c", "d"], 10)
    y = np.tile([0, 1], 20)
    h = np.random.default_rng(4).normal(size=(40, 3, 4))
    h[:, 1, 0] = 10*y
    cv, margins, layers = topic_cv(h, y, topics)
    assert cv.argmax() == 1
    y[:10] = 1 - y[:10]
    _, changed, new_layers = topic_cv(h, y, topics)
    assert layers["a"] == new_layers["a"]
    np.testing.assert_allclose(margins[:10], changed[:10])


def test_end_to_end_on_synthetic_features():
    from experiments.run_truth import analyse

    pool, test = split(build_dataset())
    y = np.array([i.label for i in pool + test])
    h = np.zeros((len(y), 2, 3))
    h[:, 1, 0] = y
    n = len(pool)
    result = analyse(pool, test, h[:n], h[n:], (1-2*y[:n], 1-2*y[n:]), repeats=100)
    assert result["selected_layer"] == 1
    assert result["probe_minus_self_report"]["accuracy_delta"] == 1
    assert result["self_report"]["calibrated"]["accuracy"] == 1
    assert len(result["predictions"]) == 64
    assert all("unseen_topics" not in row for row in result["layer_curve"])
    json.dumps(result, allow_nan=False)


class Tokenizer:
    def encode(self, word, **kwargs):
        return [int(word == "True")]

    def apply_chat_template(self, msgs, **kwargs):
        return msgs[0]["content"]

    def __call__(self, texts, **kwargs):
        import torch

        assert len(texts) == 2
        return {"attention_mask": torch.tensor([[1, 1, 0], [0, 1, 1]])}


class FakeModel:
    @property
    def base_model(self):
        return self

    def __call__(self, **kwargs):
        import torch

        h = torch.arange(6).reshape(2, 3, 1)
        return SimpleNamespace(hidden_states=(h, h+10), logits=torch.cat([h*0, h], -1))


def test_padding_and_single_token_guard():
    from truthmeter.extract import hidden_states
    from truthmeter.probes import self_report

    model, tok, texts = FakeModel(), Tokenizer(), ["a", "b"]
    assert hidden_states(model, tok, texts)[:, 0, 0].tolist() == [1, 5]
    assert hidden_states(model, tok, texts, encoder=True)[:, 0, 0].tolist() == [0, 4]
    assert self_report(model, tok, texts).tolist() == [1, 5]
    tok.encode = lambda *args, **kwargs: [0, 1]
    with pytest.raises(ValueError, match="single-token"):
        self_report(model, tok, texts)
