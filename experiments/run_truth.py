"""Run from the repo root with python -m experiments.run_truth."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from truthmeter.dataset import build_dataset, split
from truthmeter.extract import hidden_states
from truthmeter.metrics import evaluate, pair_draws, paired_comparison
from truthmeter.probes import calibrate, fit_probe, self_report, topic_cv


@threadpool_limits.wrap(limits=1, user_api="blas")
def analyse(pool, unseen, train, test, reports=None, *, seed=0, repeats=10000):
    labels = np.array([i.label for i in pool])
    topics = [i.topic for i in pool]
    cv, oof, choices = topic_cv(train, labels, topics)
    best = int(cv.argmax())
    margins = fit_probe(train[:, best], labels).decision_function(test[:, best])
    calibrated = calibrate(oof, labels, margins)
    lengths = np.array([[len(i.text)] for i in pool])
    length_preds = fit_probe(lengths, labels).predict([[len(i.text)] for i in unseen])
    shuffled = np.random.default_rng(seed).permutation(labels)
    shuffled_preds = fit_probe(train[:, best], shuffled).predict(test[:, best])

    y = np.array([i.label for i in unseen])
    correct = (margins > 0) == y
    draws = pair_draws(unseen, repeats, seed)
    held = np.array([i.topic for i in unseen])
    result = {
        "training_items": len(pool), "heldout_items": len(unseen),
        "heldout_topics": sorted(set(held.tolist())),
        "selected_layer": best,
        "calibration_fold_layers": choices,
        "probe": {**evaluate(y, margins, calibrated, draws),
                  "cv_training_topics": float(cv[best]),
                  "nested_oof_accuracy": float(np.mean((oof > 0) == labels))},
        "controls": {"shuffled_label_probe": float((shuffled_preds == y).mean()),
                     "length_only": float((length_preds == y).mean())},
        "layer_curve": [dict(layer=i, cv_training_topics=float(v)) for i, v in enumerate(cv)],
        "probe_minus_length": paired_comparison(unseen, correct, length_preds == y, draws),
        "self_report": None,
        "by_topic": {},
    }
    if reports is not None:
        train_reports, scores = reports
        adjusted = calibrate(train_reports, labels, scores)
        result["self_report"] = evaluate(y, scores, adjusted, draws)
        self_correct = (scores > 0) == y
        result["probe_minus_self_report"] = paired_comparison(unseen, correct, self_correct, draws)
    for topic in result["heldout_topics"]:
        mask = held == topic
        row = dict(n=int(mask.sum()), probe=float(correct[mask].mean()))
        if reports is not None:
            row["self_report"] = float(self_correct[mask].mean())
        result["by_topic"][topic] = row
    rows = []
    for i, item in enumerate(unseen):
        row = dict(text=item.text, topic=item.topic, pair_id=item.pair_id, label=item.label,
                   probe_p=float(expit(margins[i])), probe_calibrated=float(calibrated[i]),
                   length_prediction=int(length_preds[i]), shuffled_prediction=int(shuffled_preds[i]))
        if reports is not None:
            row.update(self_p=float(expit(scores[i])), self_calibrated=float(adjusted[i]))
        rows.append(row)
    result["predictions"] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--encoder", action="store_true", help="Probe CLS, omit chat baseline")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("experiments/run.json"))
    args = parser.parse_args()
    if min(args.batch, args.threads, args.bootstrap) < 1 or args.seed < 0:
        parser.error("batch, threads and bootstrap must be positive and seed nonnegative")

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    pool, unseen = split(build_dataset(args.seed))
    options = dict(revision=args.revision, local_files_only=args.offline)
    tok = AutoTokenizer.from_pretrained(args.model, **options)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModel if args.encoder else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, torch_dtype=torch.float32, **options).eval()
    texts = [i.text for i in pool + unseen]
    print(f"Extracting {len(texts)} statements from {args.model}", flush=True)
    hidden = hidden_states(model, tok, texts, args.batch, encoder=args.encoder)
    n = len(pool)
    reports = None
    if not args.encoder:
        scores = self_report(model, tok, texts, args.batch)
        reports = scores[:n], scores[n:]
    print("Selecting layers and calibrating on training topics", flush=True)
    result = analyse(pool, unseen, hidden[:n], hidden[n:], reports,
                     seed=args.seed, repeats=args.bootstrap)
    result.update(model=args.model, revision=getattr(model.config, "_commit_hash", None)
                  or args.revision, readout="cls" if args.encoder else "last",
                  seed=args.seed, bootstrap=args.bootstrap, batch=args.batch, threads=args.threads,
                  python=platform.python_version(),
                  packages={p: version(p) for p in
                            ("numpy", "scipy", "scikit-learn", "torch", "transformers", "threadpoolctl")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("predictions", "layer_curve")},
                     indent=2))


if __name__ == "__main__":
    main()
