"""Train per-layer truth probes, test on unseen topics, compare with self-report.

Usage: python -m experiments.run_truth [--model Qwen/Qwen2.5-0.5B-Instruct]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthmeter.dataset import build_dataset, split  # noqa: E402
from truthmeter.extract import hidden_states  # noqa: E402
from truthmeter.probes import cv_accuracy, fit_probe, self_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="experiments/results.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)

    items = build_dataset(seed=0)
    pool, unseen = split(items)
    texts_pool = [i.text for i in pool]
    y_pool = np.array([i.label for i in pool])
    texts_unseen = [i.text for i in unseen]
    y_unseen = np.array([i.label for i in unseen])
    print(f"in-distribution: {len(pool)} items, unseen topics: {len(unseen)} items")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    H_pool = hidden_states(model, tok, texts_pool)
    H_unseen = hidden_states(model, tok, texts_unseen)
    n_layers = H_pool.shape[1]

    layers = []
    for l in range(n_layers):
        cv = cv_accuracy(H_pool[:, l], y_pool)
        clf = fit_probe(H_pool[:, l], y_pool)
        unseen_acc = float((clf.predict(H_unseen[:, l]) == y_unseen).mean())
        layers.append({"layer": l, "cv_in_distribution": cv, "unseen_topic_acc": unseen_acc})

    # self-report baseline, threshold at 0 (the model's own True/False preference)
    s = self_report(model, tok, texts_unseen)
    self_acc = float(((s > 0).astype(int) == y_unseen).mean())
    s_pool = self_report(model, tok, texts_pool)
    self_acc_pool = float(((s_pool > 0).astype(int) == y_pool).mean())

    best = max(layers, key=lambda r: r["unseen_topic_acc"])
    result = {
        "model": args.model,
        "n_pool": len(pool), "n_unseen": len(unseen),
        "layers": layers,
        "best_layer": best,
        "self_report": {"unseen_topic_acc": self_acc, "in_distribution_acc": self_acc_pool},
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"\nself-report: unseen {self_acc:.3f}  in-dist {self_acc_pool:.3f}")
    print(f"best probe layer {best['layer']}: unseen {best['unseen_topic_acc']:.3f}  "
          f"cv {best['cv_in_distribution']:.3f}")
    for r in layers:
        print(f"layer {r['layer']:>2}  cv {r['cv_in_distribution']:.3f}  unseen {r['unseen_topic_acc']:.3f}")


if __name__ == "__main__":
    main()
