import hashlib
import json
from pathlib import Path

from harbor.models.task.task import Task

from infra.validate_tasks import discover_task_tomls

ROOT = Path(__file__).resolve().parents[1]


def test_harbor_task_loading_and_provenance():
    paths = discover_task_tomls(ROOT / "tasks")
    assert paths
    for config_path in paths:
        path = config_path.parent
        task = Task(path)
        assert task.config.verifier.environment_mode == "separate"
        manifest = json.loads((path / "provenance.json").read_text())
        for name, entry in manifest["files"].items():
            assert hashlib.sha256((path / name).read_bytes()).hexdigest() == entry["sha256"]
        # The source task's private auditing material is not in the build context.
        assert not (path / "environment/assets").exists()
