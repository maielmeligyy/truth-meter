"""Collect last-token hidden states for every layer of a causal LM."""
from __future__ import annotations

import numpy as np
import torch

PROMPT = "Statement: {s}"


@torch.no_grad()
def hidden_states(model, tokenizer, texts: list[str], batch: int = 16) -> np.ndarray:
    """Return array of shape (n_items, n_layers, hidden_dim)."""
    out = []
    for i in range(0, len(texts), batch):
        chunk = [PROMPT.format(s=t) for t in texts[i:i + batch]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True)
        res = model(**enc, output_hidden_states=True)
        # left padding puts the final real token at position -1 for every row
        layers = torch.stack(res.hidden_states, dim=1)[:, :, -1, :]
        out.append(layers.float().cpu().numpy())
    return np.concatenate(out, axis=0)
