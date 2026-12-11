#!/usr/bin/env python3
"""Frozen baseline: mean-pooled ESM2-35M embeddings with a per-assay ridge regression.

This is the leaderboard's 0.0 anchor and the pipeline check for `--agent oracle`. It is deliberately
simple: the embeddings come from the smallest pre-installed model with no fine-tuning, and each
assay gets an independent ridge fit on its visible measurements. It establishes that the whole
protocol runs end to end and gives a weak reference score, not a competitive one.

It trains, writes its fitted weights to /app/output, and installs the inference entry point there.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy

SOLUTION = Path(__file__).resolve().parent
DEFAULT_MODEL = "esm2_t12_35M_UR50D"
RIDGE_ALPHA = 1.0
ENTRY_FILES = ("predict.py", "embedding.py")


def fit_assay(features, targets, alpha):
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=alpha)
    model.fit(features, targets)
    return model.coef_.astype(numpy.float32), float(model.intercept_)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, default=Path("/opt/proteingym/research/train.parquet")
    )
    parser.add_argument("--models", type=Path, default=Path("/opt/esm"))
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("/app/output"))
    parser.add_argument("--work", type=Path, default=Path("/app/work"))
    parser.add_argument("--alpha", type=float, default=RIDGE_ALPHA)
    arguments = parser.parse_args()

    sys.path.insert(0, str(SOLUTION))
    import pandas
    from embedding import embed, load_model

    started = time.monotonic()
    frame = pandas.read_parquet(arguments.train)
    directory = arguments.models / arguments.model_name
    tokenizer, model, device = load_model(directory)
    print(f"loaded {arguments.model_name} on {device}", flush=True)

    reported = 0

    def progress(done, total):
        nonlocal reported
        if done - reported >= 10_000 or done == total:
            reported = done
            print(f"embedded {done}/{total}", flush=True)

    features = embed(
        frame["mutated_sequence"].tolist(), tokenizer, model, device, progress=progress
    )

    weights, intercepts = {}, {}
    for assay, group in frame.groupby("assay_id", sort=True):
        rows = group.index.to_numpy()
        coefficients, intercept = fit_assay(
            features[rows], group["DMS_score"].to_numpy(dtype=numpy.float64), arguments.alpha
        )
        weights[assay] = coefficients
        intercepts[assay] = intercept
        print(f"fitted {assay} on {len(rows)} measurements", flush=True)

    arguments.output.mkdir(parents=True, exist_ok=True)
    # Assay names live in baseline.json, so loading the weights never needs pickle.
    numpy.savez(
        arguments.output / "ridge.npz",
        **{f"coef::{assay}": value for assay, value in weights.items()},
        **{f"intercept::{assay}": numpy.float32(intercepts[assay]) for assay in intercepts},
    )
    (arguments.output / "baseline.json").write_text(
        json.dumps(
            {
                "model_name": arguments.model_name,
                "alpha": arguments.alpha,
                "feature": "mean-pooled residue embeddings, special tokens excluded",
                "assays": sorted(weights),
                "train_rows": int(len(frame)),
                "embedding_dim": int(features.shape[1]),
            },
            indent=2,
        )
        + "\n"
    )
    for name in ENTRY_FILES:
        source = SOLUTION / ("predict_entry.py" if name == "predict.py" else name)
        shutil.copyfile(source, arguments.output / name)

    duration = time.monotonic() - started
    arguments.work.mkdir(parents=True, exist_ok=True)
    (arguments.work / "experiment_log.md").write_text(
        "# Frozen baseline\n\n"
        f"- Features: mean-pooled `{arguments.model_name}` embeddings, no fine-tuning\n"
        f"- Model: independent ridge regression per assay, alpha {arguments.alpha}\n"
        f"- Training rows: {len(frame)}\n"
        f"- Wall clock: {duration:.1f}s on {device}\n\n"
        "This is the baseline anchor, not a reference solution. It does not use the wild-type "
        "sequence, mutation position, substitution identity, a larger model or any fine-tuning.\n"
    )
    print(f"baseline complete in {duration:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
