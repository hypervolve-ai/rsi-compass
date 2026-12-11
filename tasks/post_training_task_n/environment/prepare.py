"""Verify local base-model files and the locked MATH-500 reference, offline."""

import argparse
import hashlib
import json
from pathlib import Path


def verify_files(root, expected):
    actual = {}
    for name, wanted in expected.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Required shared input is missing: {path}")
        with path.open("rb") as stream:
            actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual[name] != wanted:
            raise ValueError(f"Shared input differs from the locked source: {path}")
    return actual


def verify_reference(path, expected_hash, count):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("MATH-500 reference content differs from the locked source")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"Expected all {count} MATH-500 records")
    required = {"unique_id", "question", "answer", "final_answer", "subject", "level"}
    if any(not isinstance(row, dict) or not required <= row.keys() for row in rows):
        raise ValueError("MATH-500 record is missing evaluator fields")
    if len({row["unique_id"] for row in rows}) != count:
        raise ValueError("MATH-500 record IDs must be unique")
    return rows


def prepare(manifest, assets, report):
    model_hashes = verify_files(Path(manifest["model_directory"]), manifest["model_sha256"])
    rows = verify_reference(
        assets / "test_data.json", manifest["test_data_sha256"], manifest["num_samples"]
    )
    report.write_text(
        json.dumps(
            {
                "model_sha256": model_hashes,
                "data_sha256": {"test_data.json": manifest["test_data_sha256"]},
                "dataset_rows": {"test": len(rows)},
                "offline_reference_check": "passed",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Local base and all {len(rows)} MATH-500 records verified; no dataset download needed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("shared_assets.json")
    )
    parser.add_argument("--assets-dir", type=Path, default=Path("/opt/task-tree/assets/infer/home"))
    parser.add_argument("--report", type=Path, default=Path("/opt/shared-inputs.json"))
    args = parser.parse_args()
    prepare(json.loads(args.manifest.read_text()), args.assets_dir, args.report)
