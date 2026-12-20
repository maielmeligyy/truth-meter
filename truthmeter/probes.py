"""Linear probes and the model's own true/false judgement as a baseline."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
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
def self_report(model, tokenizer, texts: list[str], batch: int = 8) -> np.ndarray:
    """Model's own answer: logit(True) - logit(False) after asking directly."""
    ids = [tokenizer.encode(word, add_special_tokens=False) for word in ("True", "False")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Self-report requires distinct single-token True and False answers")
    prompts = []
    for t in texts:
        msgs = [{"role": "user",
                 "content": f"Is this statement true or false? Answer with one word, True or False.\nStatement: {t}"}]
        prompts.append(tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True))
    scores = []
    for start in range(0, len(prompts), batch):
        enc = tokenizer(prompts[start:start + batch], return_tensors="pt",
                        padding=True, add_special_tokens=False)
        mask = enc["attention_mask"]
        pos = mask.shape[1] - 1 - mask.flip(1).argmax(1)
        logits = model(**enc, use_cache=False).logits[torch.arange(len(pos)), pos]
        scores.extend((logits[:, ids[0][0]] - logits[:, ids[1][0]]).tolist())
    return np.array(scores)


def topic_cv(hidden, labels, topics):
    """Macro accuracy by depth plus out-of-topic margins for calibration.

    Each outer fold selects depth using only its remaining topics. A fit
    excluding topics A and B serves both (outer A, inner B) and vice versa.
    """
    topics = np.asarray(topics)
    folds = list(LeaveOneGroupOut().split(hidden, labels, topics))
    if len(folds) < 3:
        raise ValueError("Nested selection requires at least three training topics")
    n = len(folds)
    acc = np.empty((n, hidden.shape[1]))
    inner = np.zeros_like(acc)
    margins = np.empty(hidden.shape[:2])
    for i, (train, valid) in enumerate(folds):
        for layer in range(hidden.shape[1]):
            X = hidden[:, layer]
            clf = fit_probe(X[train], labels[train])
            margins[valid, layer] = clf.decision_function(X[valid])
            acc[i, layer] = np.mean((margins[valid, layer] > 0) == labels[valid])
            for j in range(i):
                other_train, other_valid = folds[j]
                keep = np.intersect1d(train, other_train)
                sub = fit_probe(X[keep], labels[keep])
                inner[i, layer] += sub.score(X[other_valid], labels[other_valid])
                inner[j, layer] += sub.score(X[valid], labels[valid])
    oof = np.empty(len(labels))
    choices = {}
    for i, (_, valid) in enumerate(folds):
        layer = int(inner[i].argmax())
        choices[str(topics[valid[0]])] = layer
        oof[valid] = margins[valid, layer]
    return acc.mean(axis=0), oof, choices


def calibrate(train_scores, labels, test_scores):
    """Regularised sigmoid fitted on training margins only."""
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(np.asarray(train_scores).reshape(-1, 1), labels)
    return clf.predict_proba(np.asarray(test_scores).reshape(-1, 1))[:, 1]
