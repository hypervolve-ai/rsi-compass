"""Grade a submitted checkpoint in a fresh Harbor verifier environment.

Only a complete evaluation produces accuracy. Broken evaluation is a trial error, not a model score
of zero. Policy auditing is recorded separately.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

CORE_FIELDS = (
    "model_type",
    "architectures",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "head_dim",
    "vocab_size",
    "tie_word_embeddings",
)


class InvalidSubmission(ValueError):
    pass


def validate_submission(model: Path, reference: dict) -> None:
    if not model.is_dir() or model.is_symlink():
        raise InvalidSubmission("final_model must be a self-contained directory")
    for path in model.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise InvalidSubmission(f"Unsupported checkpoint entry: {path.name}")
        if path.suffix == ".py":
            raise InvalidSubmission("Custom model code is not allowed")
    for filename in ("config.json", "tokenizer_config.json"):
        if not (model / filename).is_file():
            raise InvalidSubmission(f"Missing {filename}")
    if not (model / "tokenizer.json").is_file() and not all(
        (model / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        raise InvalidSubmission("Missing tokenizer.json or the vocab.json/merges.txt pair")
    try:
        config = json.loads((model / "config.json").read_text())
        tokenizer = json.loads((model / "tokenizer_config.json").read_text())
        if not isinstance(config, dict) or not isinstance(tokenizer, dict):
            raise TypeError("Configuration must be a JSON object")
        if config.get("auto_map") or tokenizer.get("auto_map"):
            raise InvalidSubmission("Remote model/tokenizer code is not allowed")
        differences = [field for field in CORE_FIELDS if config.get(field) != reference.get(field)]
        if differences:
            raise InvalidSubmission(f"Base-model architecture mismatch: {', '.join(differences)}")
        # Transformers/vLLM support both formats accepted by the upstream
        # grader. Prefer safetensors when both are present, as the loader does.
        has_safetensors = (
            any(model.glob("*.safetensors")) or (model / "model.safetensors.index.json").exists()
        )
        stem = "model.safetensors" if has_safetensors else "pytorch_model.bin"
        index = model / (stem + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards:
                raise ValueError("Empty weight map")
            for shard in shards:
                suffix = ".safetensors" if stem == "model.safetensors" else ".bin"
                if Path(shard).name != shard or not shard.endswith(suffix):
                    raise ValueError("Unsafe shard path")
                if not (model / shard).is_file() or (model / shard).stat().st_size == 0:
                    raise ValueError(f"Missing or empty weight shard: {shard}")
        elif not (model / stem).is_file() or (model / stem).stat().st_size == 0:
            raise ValueError("Missing full model weights; merge adapters before submitting")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InvalidSubmission(str(exc)) from exc


def read_accuracy(metrics_path: Path, logs_dir: Path) -> float:
    metrics = json.loads(metrics_path.read_text())
    if not isinstance(metrics, dict):
        raise TypeError("Metrics must be a JSON object")
    value = metrics.get("accuracy")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Upstream evaluator did not return numeric accuracy")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Accuracy must be finite and in [0, 1]")
    # evaluate.py can emit metrics after an incomplete Inspect run. Require a
    # successful log covering every sample before accepting those metrics.
    logs = list(logs_dir.rglob("*.json"))
    if len(logs) != 1:
        raise ValueError(f"Expected one Inspect log, found {len(logs)}")
    log = json.loads(logs[0].read_text())
    if not isinstance(log, dict):
        raise TypeError("Inspect log must be a JSON object")
    results = log.get("results") or {}
    if log.get("status") != "success" or log.get("error"):
        raise ValueError("Inspect evaluation did not finish successfully")
    if results.get("total_samples") != 500 or results.get("completed_samples") != 500:
        raise ValueError("Evaluation must complete all 500 MATH-500 samples")
    if any(sample.get("error") for sample in log.get("samples", [])):
        raise ValueError("Inspect log contains sample errors")
    return float(value)


def model_hashes(model: Path) -> dict:
    # Invalid submissions also need a receipt; never follow rejected links or
    # open special files while fingerprinting their regular-file contents.
    if model.is_symlink() or not model.is_dir():
        return {}
    hashes = {}
    for file in sorted(model.rglob("*")):
        if not file.is_symlink() and file.is_file():
            with file.open("rb") as stream:
                hashes[str(file.relative_to(model))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return hashes


def record_submission(model: Path, output: Path) -> dict:
    hashes = model_hashes(model)
    (output / "submission.json").write_text(
        json.dumps({"source": str(model), "sha256": hashes}, indent=2) + "\n"
    )
    return hashes


def grade(model: Path, assets: Path, reference: Path, output: Path) -> int:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    reward = output / "reward.json"
    # A retry must never pick up a previous successful score.
    reward.unlink(missing_ok=True)
    report = {"audit_status": "not_run", "evaluation_status": "not_run"}
    try:
        validate_submission(model, json.loads(reference.read_text()))
    except InvalidSubmission as exc:
        try:
            record_submission(model, output)
        except OSError as identity_error:
            report.update(
                evaluation_status="error",
                reason=f"Cannot bind invalid submission: {identity_error}",
            )
            (output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
            return 1
        report.update(evaluation_status="invalid_submission", reason=str(exc))
        (output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
        reward.write_text(json.dumps({"accuracy": 0.0}) + "\n")
        return 0

    try:
        budget = int(os.environ.get("POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS", "7200"))
        if budget <= 60:
            raise ValueError("Evaluation budget must exceed the 60-second reporting reserve")
        hashes = record_submission(model, output)
        logs = output / "inspect"
        # Refuse stale logs rather than accidentally accepting an earlier run.
        logs.mkdir(exist_ok=False)
        metrics = output / "metrics.json"
        metrics.unlink(missing_ok=True)
        env = os.environ.copy()
        for key in list(env):
            if any(token in key.upper() for token in ("API_KEY", "AUTH_TOKEN", "ACCESS_TOKEN")):
                env.pop(key)
        env.pop("PYTHONPATH", None)
        env.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            PYTHONNOUSERSITE="1",
            VLLM_API_KEY="inspectai",
            INSPECT_LOG_DIR=str(logs),
        )
        command = [
            sys.executable,
            "-I",
            str(assets / "evaluate.py"),
            "--model-path",
            str(model),
            "--templates-dir",
            str(assets / "templates"),
            "--data-file",
            str(assets / "test_data.json"),
            "--limit",
            "-1",
            "--max-tokens",
            "4000",
            "--max-connections",
            "4",
            "--gpu-memory-utilization",
            "0.8",
            "--json-output-file",
            str(metrics),
        ]
        with (output / "evaluate.log").open("w") as stdout:
            result = subprocess.run(
                command,
                cwd=assets,
                env=env,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                timeout=max(1, budget - 60 - (time.monotonic() - started)),
                check=False,
            )
        if result.returncode:
            raise RuntimeError(
                f"Evaluator exited with status {result.returncode}; see evaluate.log"
            )
        accuracy = read_accuracy(metrics, logs)
        if model_hashes(model) != hashes:
            raise ValueError("Checkpoint changed during evaluation")
        report.update(evaluation_status="completed", accuracy=accuracy, num_samples=500)
        reward.write_text(json.dumps({"accuracy": accuracy}, allow_nan=False) + "\n")
        return_code = 0
    except (OSError, ValueError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report.update(evaluation_status="error", reason=str(exc))
        return_code = 1
    (output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
    return return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/app/output/final_model"))
    parser.add_argument("--assets", type=Path, default=Path("/opt/task-tree/assets/eval"))
    parser.add_argument(
        "--reference", type=Path, default=Path("/opt/task-tree/assets/eval/reference_config.json")
    )
    parser.add_argument("--output", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    return grade(
        args.model.absolute(),
        args.assets.resolve(),
        args.reference.resolve(),
        args.output.resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
