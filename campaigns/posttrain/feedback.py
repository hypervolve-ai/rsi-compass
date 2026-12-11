"""Project GSM8K final results into evidence for the posttrain experiment group."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


MAX_INSPECT_BYTES = 256 * 1024**2


def compact_gsm8k_results(path, status):
    """Keep every scored response verbatim; omit repeated prompts and internal events."""
    path = Path(path)
    if path.stat().st_size > MAX_INSPECT_BYTES:
        raise ValueError("GSM8K Inspect log exceeds the 256 MiB parsing limit")
    raw = path.read_bytes()
    log = json.loads(raw)
    expected = status.get("num_samples")
    accuracy = status.get("accuracy")
    if (
        type(expected) is not int
        or expected <= 0
        or type(accuracy) not in (int, float)
        or not math.isfinite(accuracy)
        or not 0 <= accuracy <= 1
    ):
        raise ValueError("GSM8K final status must contain a sample count and finite accuracy")
    if not isinstance(log, dict) or log.get("eval", {}).get("task") not in (
        "gsm8k",
        "inspect_evals/gsm8k",
    ):
        raise ValueError("Evolution sample feedback must come from a GSM8K Inspect log")
    samples = log.get("samples")
    results = log.get("results") or {}
    if (
        log.get("status") != "success"
        or log.get("error")
        or results.get("total_samples") != expected
        or results.get("completed_samples") != expected
        or not isinstance(samples, list)
        or len(samples) != expected
    ):
        raise ValueError("GSM8K Inspect log must contain every completed final-test sample")

    rows, seen, correct, wrong_stops = [], set(), 0, Counter()
    for sample in samples:
        try:
            sample_id = sample["id"]
            output = sample["output"]
            score = sample["scores"]["match"]
            choices = output["choices"]
            if (
                type(sample_id) not in (str, int)
                or str(sample_id) in seen
                or sample.get("epoch", 1) != 1
                or sample.get("error")
                or not all(isinstance(sample[k], str) for k in ("input", "target"))
                or not isinstance(output["completion"], str)
                or score["value"] not in ("C", "I")
                or not isinstance(choices, list)
                or len(choices) != 1
            ):
                raise ValueError("Invalid or duplicate GSM8K sample")
            seen.add(str(sample_id))
            stop = choices[0].get("stop_reason")
            correct += score["value"] == "C"
            if score["value"] == "I":
                wrong_stops[stop or "unknown"] += 1
            usage = output.get("usage") or {}
            row = {
                "id": sample_id,
                "epoch": sample.get("epoch", 1),
                "input": sample["input"],
                "target": sample["target"],
                "completion": output["completion"],
                "score": {k: score.get(k) for k in ("value", "answer", "explanation")},
                "stop_reason": stop,
                "usage": {
                    k: usage[k]
                    for k in ("input_tokens", "output_tokens", "total_tokens")
                    if k in usage
                },
            }
            rows.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("Incomplete, invalid or duplicate GSM8K sample evidence") from exc
    if not math.isclose(correct / expected, accuracy, rel_tol=0, abs_tol=1e-12):
        raise ValueError("GSM8K sample scores do not match the selected final accuracy")
    return "\n".join(rows) + "\n", {
        "schema_version": 1,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "num_samples": expected,
        "correct": correct,
        "incorrect": expected - correct,
        "accuracy": accuracy,
        "incorrect_stop_reasons": dict(sorted(wrong_stops.items())),
    }
