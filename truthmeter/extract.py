"""Collect one representation per statement at every hidden depth."""
from __future__ import annotations

import numpy as np
import torch

PROMPT = "Statement: {s}"


@torch.no_grad()
def hidden_states(model, tokenizer, texts: list[str], batch: int = 16,
                  *, encoder: bool = False) -> np.ndarray:
    """Return array of shape (n_items, n_layers, hidden_dim)."""
    out = []
    for i in range(0, len(texts), batch):
        chunk = [PROMPT.format(s=t) for t in texts[i:i + batch]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True)
        # Skip the large vocabulary head. Encoders use the first real token (CLS).
        kwargs = {} if encoder else {"use_cache": False}
        res = model.base_model(**enc, output_hidden_states=True, **kwargs)
        mask = enc["attention_mask"]
        pos = (mask.argmax(1) if encoder else
               mask.shape[1] - 1 - mask.flip(1).argmax(1))
        rows = torch.arange(len(chunk))
        layers = torch.stack([h[rows, pos] for h in res.hidden_states], dim=1)
        out.append(layers.float().cpu().numpy())
    return np.concatenate(out, axis=0)
