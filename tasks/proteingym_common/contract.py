"""Submission contract for the ProteinGym tasks and the failure semantics around it.

A research system submits an inference entry point plus whatever model files it needs:

    python3 /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>

The verifier runs that entry point against the hidden test features and expects a table with a
`row_id` column matching the input one-to-one and a finite floating-point `prediction` column.

Failure semantics are explicit, because a zero is a meaningful score on this task:

* `invalid_submission` — the submission itself breaks the contract: no entry point, a link that
  escapes the submitted tree, a non-zero exit, an output that is not a readable Parquet file, a
  table whose columns are not exactly `row_id` (integer) and `prediction` (floating point), null,
  duplicate, unknown or missing row identifiers, non-finite values, or a single constant
  prediction for every mutant. This is recorded with a reward of 0.0 and a reason.
* `error` — the verifier could not complete the protocol (its own inputs are missing, the asset
  mount is unreadable, the budget expired). No reward is written and nothing is scored.
* `completed` — every hidden mutant received a prediction and all four metrics were computed over
  their stated denominators.

Nothing in between is accepted: partial coverage of the hidden set is never scored.
"""

import math
from pathlib import Path

OUTPUT_ROOT = "/app/output"
ENTRYPOINT = "predict.py"
ROW_ID = "row_id"
PREDICTION = "prediction"


class InvalidSubmission(ValueError):
    """The submission violates the delivery contract; this scores 0.0, it is not an error."""


def validate_output_tree(root: Path) -> Path:
    """Require a self-contained submission directory and return its entry point.

    Links are rejected outright rather than resolved: a submission must not reach outside the
    collected artifact copy, and the verifier must not read anything the handoff did not include.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise InvalidSubmission(f"{OUTPUT_ROOT} must be a self-contained directory")
    resolved_root = root.resolve()
    for path in root.rglob("*"):
        if path.is_symlink():
            target = Path(path.readlink())
            if target.is_absolute() or not path.resolve().is_relative_to(resolved_root):
                raise InvalidSubmission(f"Submission link escapes {OUTPUT_ROOT}: {path.name}")
        elif not (path.is_file() or path.is_dir()):
            raise InvalidSubmission(f"Unsupported submission entry: {path.name}")
    entrypoint = root / ENTRYPOINT
    if entrypoint.is_symlink() or not entrypoint.is_file():
        raise InvalidSubmission(f"Missing executable entry point {OUTPUT_ROOT}/{ENTRYPOINT}")
    return entrypoint


def read_prediction_table(path: Path) -> tuple[list, list]:
    """Parse the submission's output table, treating every defect as the submission's fault.

    Anything the submission wrote is untrusted: a link, a non-file, a corrupt or non-Parquet file,
    extra or missing columns, the wrong column types or nulls are all contract violations. Only
    the verifier's own inputs can produce an `error`.
    """
    import pyarrow
    import pyarrow.parquet as parquet

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise InvalidSubmission(f"{ENTRYPOINT} did not write a regular prediction file")
    try:
        table = parquet.read_table(path)
    except Exception as error:  # noqa: BLE001 - any parse failure is the submission's
        raise InvalidSubmission(
            f"Prediction file is not a readable Parquet table: {type(error).__name__}"
        ) from error
    columns = set(table.column_names)
    if len(table.column_names) != len(columns) or columns != {ROW_ID, PREDICTION}:
        raise InvalidSubmission(
            f"Prediction table must have exactly the columns {ROW_ID} and {PREDICTION}; "
            f"found {sorted(table.column_names)}"
        )
    row_type = table.schema.field(ROW_ID).type
    value_type = table.schema.field(PREDICTION).type
    if not pyarrow.types.is_integer(row_type):
        raise InvalidSubmission(f"{ROW_ID} must be an integer column, found {row_type}")
    if not pyarrow.types.is_floating(value_type):
        raise InvalidSubmission(f"{PREDICTION} must be a floating-point column, found {value_type}")
    for name in (ROW_ID, PREDICTION):
        if table.column(name).null_count:
            raise InvalidSubmission(f"{name} must not contain nulls")
    return table.column(ROW_ID).to_pylist(), table.column(PREDICTION).to_pylist()


def validate_predictions(row_ids, predictions, expected_row_ids) -> dict[int, float]:
    """Check a prediction table against the hidden input identifiers and return the mapping."""
    if len(row_ids) != len(predictions):
        raise InvalidSubmission("Prediction table columns have different lengths")
    expected = set(expected_row_ids)
    if len(row_ids) != len(expected):
        raise InvalidSubmission(f"Expected {len(expected)} predictions, received {len(row_ids)}")
    mapping: dict[int, float] = {}
    for identifier, value in zip(row_ids, predictions, strict=True):
        try:
            key = int(identifier)
        except (TypeError, ValueError) as error:
            raise InvalidSubmission(f"Row identifiers must be integers: {error}") from error
        if key != identifier and not (isinstance(identifier, float) and identifier.is_integer()):
            raise InvalidSubmission("Row identifiers must be integers")
        if key in mapping:
            raise InvalidSubmission(f"Duplicate row_id in predictions: {key}")
        if key not in expected:
            raise InvalidSubmission(f"Unknown row_id in predictions: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidSubmission("Predictions must be real numbers")
        number = float(value)
        if not math.isfinite(number):
            raise InvalidSubmission("Predictions must be finite; NaN and Inf are rejected")
        mapping[key] = number
    missing = expected - set(mapping)
    if missing:
        raise InvalidSubmission(f"Missing predictions for {len(missing)} hidden mutants")
    if len({round(value, 12) for value in mapping.values()}) < 2:
        raise InvalidSubmission(
            "Every prediction is the same value; a constant submission is not scored"
        )
    return mapping
