"""Train per-layer truth probes, select layers on training topics only, test on unseen topics.

Usage: python -m experiments.run_truth [--model Qwen/Qwen2.5-0.5B-Instruct]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthmeter.dataset import HELD_OUT, build_dataset, split  # noqa: E402
from truthmeter.extract import hidden_states  # noqa: E402
from truthmeter.probes import cv_accuracy, fit_probe, self_report  # noqa: E402


def bootstrap_ci(correct: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="experiments/results.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)

    items = build_dataset(seed=0)
    pool, unseen = split(items)
    y_pool = np.array([i.label for i in pool])
    y_unseen = np.array([i.label for i in unseen])
    print(f"training topics: {len(pool)} items | held-out topics {sorted(HELD_OUT)}: {len(unseen)} items")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()

    H_pool = hidden_states(model, tok, [i.text for i in pool])
    H_unseen = hidden_states(model, tok, [i.text for i in unseen])
    n_layers = H_pool.shape[1]

    # 1) choose the layer on training topics only (CV), then test once on unseen topics
    cv = [cv_accuracy(H_pool[:, l], y_pool) for l in range(n_layers)]
    best_l = int(np.argmax(cv))
    clf = fit_probe(H_pool[:, best_l], y_pool)
    probe_correct = (clf.predict(H_unseen[:, best_l]) == y_unseen).astype(float)
    probe_acc = float(probe_correct.mean())

    # 2) per-layer curve for reference (test accuracy shown, not used for selection)
    curve = []
    for l in range(n_layers):
        c = fit_probe(H_pool[:, l], y_pool)
        curve.append({"layer": l, "cv_training_topics": cv[l],
                      "unseen_topics": float((c.predict(H_unseen[:, l]) == y_unseen).mean())})

    # 3) controls
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(y_pool)
    shuf_clf = fit_probe(H_pool[:, best_l], shuffled)
    shuffled_acc = float((shuf_clf.predict(H_unseen[:, best_l]) == y_unseen).mean())

    len_tr = np.array([[len(i.text)] for i in pool])
    len_te = np.array([[len(i.text)] for i in unseen])
    len_clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(len_tr, y_pool)
    length_only_acc = float((len_clf.predict(len_te) == y_unseen).mean())

    # 4) model's own True/False answer on the same held-out items
    s = self_report(model, tok, [i.text for i in unseen])
    self_correct = ((s > 0).astype(int) == y_unseen).astype(float)
    self_acc = float(self_correct.mean())

    result = {
        "model": args.model,
        "training_items": len(pool), "heldout_items": len(unseen),
        "heldout_topics": sorted(HELD_OUT),
        "selected_layer": best_l,
        "probe": {"unseen_topics_acc": probe_acc,
                  "ci95": bootstrap_ci(probe_correct),
                  "cv_training_topics": cv[best_l]},
        "self_report": {"unseen_topics_acc": self_acc, "ci95": bootstrap_ci(self_correct)},
        "controls": {"shuffled_label_probe": shuffled_acc, "length_only": length_only_acc},
        "layer_curve": curve,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))

    p, sr = result["probe"], result["self_report"]
    print(f"\nselected layer {best_l} (by training-topic CV {cv[best_l]:.3f})")
    print(f"probe on unseen topics: {probe_acc:.3f}  95% CI {p['ci95'][0]:.3f}-{p['ci95'][1]:.3f}")
    print(f"self-report on unseen:  {self_acc:.3f}  95% CI {sr['ci95'][0]:.3f}-{sr['ci95'][1]:.3f}")
    print(f"control shuffled-label probe: {shuffled_acc:.3f}   length-only: {length_only_acc:.3f}")


if __name__ == "__main__":
    main()
