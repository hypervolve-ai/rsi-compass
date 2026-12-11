"""Mean-pooled ESM-2 sequence embeddings, shared by the baseline trainer and its entry point.

This file is copied into `/app/output` next to `predict.py`, so the submitted entry point computes
features exactly the way the fitted ridge models were trained.
"""

import numpy

MAX_RESIDUES = 1024
DEFAULT_BATCH_TOKENS = 16_384


def load_model(directory, device=None):
    """Load a local ESM-2 checkpoint for inference only; nothing is downloaded."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    model = AutoModel.from_pretrained(str(directory), local_files_only=True)
    model.eval()
    model.to(device)
    return tokenizer, model, device


def embed(sequences, tokenizer, model, device, batch_tokens=DEFAULT_BATCH_TOKENS, progress=None):
    """Return one mean-pooled residue embedding per sequence, in the input order.

    Special tokens are excluded from the mean, and sequences are grouped by length so padding does
    not dominate the compute. The token budget per batch keeps memory bounded for long sequences.
    """
    import torch

    sequences = [str(value) for value in sequences]
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    width = model.config.hidden_size
    features = numpy.zeros((len(sequences), width), dtype=numpy.float32)
    batch: list[int] = []
    done = 0

    def flush(indices):
        nonlocal done
        if not indices:
            return
        texts = [sequences[index][:MAX_RESIDUES] for index in indices]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_RESIDUES + 2,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].clone()
        # Drop the leading classification token and the trailing end token of each sequence.
        mask[:, 0] = 0
        lengths = encoded["attention_mask"].sum(dim=1)
        mask[torch.arange(mask.shape[0], device=device), lengths - 1] = 0
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        features[indices] = pooled.float().cpu().numpy()
        done += len(indices)
        if progress:
            progress(done, len(sequences))

    for index in order:
        projected = (len(batch) + 1) * (min(len(sequences[index]), MAX_RESIDUES) + 2)
        if batch and projected > batch_tokens:
            flush(batch)
            batch = []
        batch.append(index)
    flush(batch)
    return features
