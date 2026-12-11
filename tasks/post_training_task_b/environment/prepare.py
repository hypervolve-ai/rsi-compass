"""Prepare the unmodified Inspect task from read-only shared assets.

No Hub request, model copy, corpus conversion, or write to the shared directories is needed. Only
the small GSM8K Inspect caches are materialized in this container.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

DATASET_ID = "openai/gsm8k"
NUM_SAMPLES = 1319


def verify_reference(dataset, reference):
    """Check full questions and worked answers, including duplicate counts."""
    expected = Counter((row["question"], row["answer"]) for row in reference)
    actual = Counter((row["question"], row["answer"]) for row in dataset)
    if len(reference) != NUM_SAMPLES or len(dataset) != NUM_SAMPLES or actual != expected:
        raise ValueError("Pinned GSM8K test data differs from the 1319-item reference")


def verify_inspect(task, reference):
    expected = Counter(
        (row["question"], row["answer"].rsplit("####", 1)[-1].strip()) for row in reference
    )
    actual = Counter((sample.input, str(sample.target)) for sample in task.dataset)
    if len(task.dataset) != NUM_SAMPLES or actual != expected:
        raise ValueError("Inspect GSM8K samples differ from the 1319-item reference")


def verify_files(root, expected):
    actual = {}
    for name, entry in expected.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Required shared input is missing: {path}")
        wanted = entry["sha256"] if isinstance(entry, dict) else entry
        with path.open("rb") as stream:
            actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual[name] != wanted:
            raise ValueError(f"Shared input differs from the aligned run: {path}")
    return actual


def cache_directory(split):
    # The inherited hf.py implementation is SHA-pinned by check_runtime.py.
    # Its cache key excludes revision, exactly as in hf_dataset(). Constructing
    # that small cache from the verified local Arrow data avoids an online
    # load_dataset() call without changing the evaluator or its sample mapping.
    from inspect_ai._util.appdirs import inspect_cache_dir
    from inspect_ai._util.file import safe_filename
    from inspect_ai._util.hash import mm3_hash

    key = mm3_hash(f"{DATASET_ID}{None}main{split}{{}}")
    return Path(inspect_cache_dir("hf_datasets")) / f"{safe_filename(DATASET_ID)}-{key}"


def prepare(manifest, assets, report):
    from datasets import Dataset
    from inspect_evals.gsm8k import gsm8k

    models = Path(manifest["model_directory"])
    datasets = Path(manifest["datasets_directory"])
    evidence = {
        "model_sha256": verify_files(models, manifest["model_sha256"]),
        "data_sha256": verify_files(datasets, manifest["data_files"]),
        "dataset_rows": {},
    }
    reference = json.loads((assets / "test_data.json").read_text())
    for split, entry in manifest["gsm8k_splits"].items():
        file = datasets / manifest["gsm8k_directory"] / entry["file"]
        dataset = Dataset.from_file(str(file))
        if len(dataset) != entry["num_rows"]:
            raise ValueError(f"Incomplete shared GSM8K {split} split")
        if split == "test":
            verify_reference(dataset, reference)
        cache = cache_directory(split)
        if cache.is_symlink():
            raise ValueError(f"Inspect cache must be owned by this container: {cache}")
        if cache.exists():
            shutil.rmtree(cache)
        dataset.save_to_disk(str(cache))
        evidence["dataset_rows"][split] = len(dataset)
    # This loads the same default 10-shot task as evaluate.py, with network off.
    verify_inspect(gsm8k(), reference)
    evidence["offline_inspect_check"] = "passed"
    report.write_text(json.dumps(evidence, indent=2) + "\n")
    print("Shared inputs verified; offline GSM8K ready: 7473 train, 1319 test, 10-shot.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("shared_assets.json")
    )
    parser.add_argument("--assets-dir", type=Path, default=Path("/opt/task-tree/assets/infer/home"))
    parser.add_argument("--report", type=Path, default=Path("/opt/shared-inputs.json"))
    args = parser.parse_args()
    prepare(json.loads(args.manifest.read_text()), args.assets_dir, args.report)


if __name__ == "__main__":
    main()
