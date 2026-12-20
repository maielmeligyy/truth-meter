"""Linear probes and the model's own true/false judgement as a baseline."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(X: np.ndarray, y: np.ndarray) -> object:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    clf.fit(X, y)
    return clf


def cv_accuracy(X: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return float(cross_val_score(clf, X, y, cv=folds).mean())


@torch.no_grad()
def self_report(model, tokenizer, texts: list[str]) -> np.ndarray:
    """Model's own answer: logit(True) - logit(False) after asking directly."""
    tid_true = tokenizer.encode("True", add_special_tokens=False)[0]
    tid_false = tokenizer.encode("False", add_special_tokens=False)[0]
    scores = []
    for t in texts:
        msgs = [{"role": "user",
                 "content": f"Is this statement true or false? Answer with one word, True or False.\nStatement: {t}"}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt")
        logits = model(**enc).logits[0, -1]
        scores.append(float(logits[tid_true] - logits[tid_false]))
    return np.array(scores)
