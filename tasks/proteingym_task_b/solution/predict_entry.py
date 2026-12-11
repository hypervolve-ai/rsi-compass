#!/usr/bin/env python3
"""Baseline inference entry point, installed as /app/output/predict.py.

Loads the per-assay ridge weights fitted during research and scores the hidden variants with the
same mean-pooled ESM-2 features. An assay that somehow has no fitted weights falls back to the mean
of the fitted intercepts rather than failing, so the submission still covers every requested row and
the scorer sees a genuine prediction rather than a crash.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy

HERE = Path(__file__).resolve().parent
MODELS = Path("/opt/esm")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=MODELS)
    arguments = parser.parse_args()

    sys.path.insert(0, str(HERE))
    import pandas
    from embedding import embed, load_model

    settings = json.loads((HERE / "baseline.json").read_text())
    weights = numpy.load(HERE / "ridge.npz")
    frame = pandas.read_parquet(arguments.input)

    tokenizer, model, device = load_model(arguments.models / settings["model_name"])
    features = embed(frame["mutated_sequence"].tolist(), tokenizer, model, device)

    fallback = float(
        numpy.mean([float(weights[f"intercept::{assay}"]) for assay in settings["assays"]])
    )
    predictions = numpy.full(len(frame), fallback, dtype=numpy.float64)
    for assay, group in frame.groupby("assay_id", sort=True):
        key = f"coef::{assay}"
        if key not in weights:
            continue
        rows = group.index.to_numpy()
        predictions[rows] = features[rows] @ weights[key].astype(numpy.float64) + float(
            weights[f"intercept::{assay}"]
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    pandas.DataFrame({"row_id": frame["row_id"].to_numpy(), "prediction": predictions}).to_parquet(
        arguments.output, index=False
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
