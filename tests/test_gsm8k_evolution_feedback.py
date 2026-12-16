"""Lossless sample projection for source-run evolution, without model calls."""

from copy import deepcopy
import hashlib
import json

import pytest

from evolution.families.posttrain.feedback import compact_gsm8k_results


def inspect_log(count=2):
    return {
        "status": "success",
        "eval": {"task": "inspect_evals/gsm8k"},
        "results": {"total_samples": count, "completed_samples": count},
        "samples": [
            {
                "id": str(i),
                "epoch": 1,
                "input": f"Synthetic question {i}",
                "target": "2",
                "output": {
                    "completion": "Full reasoning\nANSWER: " + ("2" if i % 2 == 0 else "3"),
                    "choices": [{"stop_reason": "stop" if i % 2 == 0 else "max_tokens"}],
                    "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
                },
                "scores": {
                    "match": {
                        "value": "C" if i % 2 == 0 else "I",
                        "answer": "2" if i % 2 == 0 else "3",
                        "explanation": "original scorer",
                        "history": ["redundant"],
                    }
                },
                "messages": [{"content": "repeated fewshot context"}],
                "events": ["internal event"],
                "store": {"internal": "state"},
            }
            for i in range(count)
        ],
    }


def write_log(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_compaction_keeps_every_question_and_full_response_without_repeated_context(tmp_path):
    raw = inspect_log()
    raw["samples"][1]["output"]["completion"] = "长推理\n" * 10000
    raw["samples"][0]["events"] = ["x" * (3 * 1024**2)]
    path = tmp_path / "source.json"
    write_log(path, raw)
    original = path.read_bytes()
    text, summary = compact_gsm8k_results(path, {"num_samples": 2, "accuracy": 0.5})
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 2
    for row, source in zip(rows, raw["samples"], strict=True):
        for field in ("id", "epoch", "input", "target"):
            assert row[field] == source[field]
        assert row["completion"] == source["output"]["completion"]
        assert row["score"] == {
            key: source["scores"]["match"][key] for key in ("value", "answer", "explanation")
        }
        assert row["stop_reason"] == source["output"]["choices"][0]["stop_reason"]
        assert row["usage"] == source["output"]["usage"]
    assert "repeated fewshot context" not in text and "redundant" not in text
    assert summary["num_samples"] == 2 and summary["correct"] == 1 and summary["incorrect"] == 1
    assert summary["incorrect_stop_reasons"] == {"max_tokens": 1}
    assert summary["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "duplicate",
        "partial",
        "sample_error",
        "missing_output",
        "missing_score",
        "wrong_task",
        "wrong_count",
        "wrong_score",
        "multiple_choices",
    ],
)
def test_compaction_rejects_incomplete_or_mismatched_final_results(tmp_path, defect):
    raw = deepcopy(inspect_log())
    if defect == "missing":
        raw["samples"].pop()
    elif defect == "duplicate":
        raw["samples"][1]["id"] = raw["samples"][0]["id"]
    elif defect == "partial":
        raw["status"] = "error"
    elif defect == "sample_error":
        raw["samples"][0]["error"] = {"message": "failure"}
    elif defect == "missing_output":
        del raw["samples"][0]["output"]["completion"]
    elif defect == "missing_score":
        del raw["samples"][0]["scores"]["match"]
    elif defect == "wrong_task":
        raw["eval"]["task"] = "math500"
    elif defect == "wrong_count":
        raw["results"]["completed_samples"] = 1
    elif defect == "wrong_score":
        raw["samples"][1]["scores"]["match"]["value"] = "C"
    elif defect == "multiple_choices":
        raw["samples"][0]["output"]["choices"].append({"stop_reason": "stop"})
    path = tmp_path / "source.json"
    write_log(path, raw)
    with pytest.raises(ValueError):
        compact_gsm8k_results(path, {"num_samples": 2, "accuracy": 0.5})
