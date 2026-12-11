"""Real Docker probe for shared verification; synthetic output, no model/API calls."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from infra.evaluation import EvaluationPlan, Submission, run_evaluation, write_report
from infra.task_environment import TaskDockerEnvironment


class ProbeEnvironment(TaskDockerEnvironment):
    async def _check_runtime(self, report_dir):
        # Base adapter records actual image, mounts, resources and network.
        pass


async def probe(output, image):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    task_dir = output / "task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir()
    (task_dir / "instruction.md").write_text("Synthetic fixed-submission lifecycle probe.\n")
    write_report(task_dir / "provenance.json", {"external_sources": {}})
    (task_dir / "task.toml").write_text(
        """schema_version = "1.4"
artifacts = ["/app/output"]
[task]
name = "integration/fixed-evaluation"
version = "0.1.0"
description = "Synthetic verifier handoff, without model calls."
[environment]
docker_image = IMAGE
cpus = 1
memory_mb = 1024
network_mode = "no-network"
[verifier]
timeout_sec = 30
environment_mode = "separate"
network_mode = "no-network"
[verifier.environment]
docker_image = IMAGE
cpus = 1
memory_mb = 1024
network_mode = "no-network"
""".replace("IMAGE", json.dumps(image))
    )
    (task_dir / "tests/docker-compose.yaml").write_text("""services:
  main:
    entrypoint: []
    command: [sleep, infinity]
    user: root
    healthcheck:
      disable: true
    volumes:
    - type: bind
      source: ${HB_TASK_OUTPUT_DIR}
      target: /app/output
      read_only: true
      bind:
        create_host_path: false
    - type: bind
      source: ${CONTEXT_DIR}
      target: /tests
      read_only: true
      bind:
        create_host_path: false
""")
    (task_dir / "tests/test.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\npython3 /tests/grade.py\n"
    )
    (task_dir / "tests/test.sh").chmod(0o755)
    for task_name in ("post_training_task_b", "post_training_task_n"):
        (task_dir / "tests" / (task_name + "_grade.py")).write_bytes(
            (ROOT / "tasks" / task_name / "tests/grade.py").read_bytes()
        )
    (task_dir / "tests/reference.json").write_text("{}")
    (task_dir / "tests/grade.py").write_text("""import errno, hashlib, json, os, subprocess, sys
from pathlib import Path
out = Path('/logs/verifier')
source = Path('/app/output/model.bin')
assert source.read_bytes() == b'fixed submission'
for root in (Path('/app/output'), Path('/tests')):
    try:
        (root / 'forbidden').write_text('mutation')
    except OSError as exc:
        assert exc.errno == errno.EROFS
    else:
        raise AssertionError('verifier input is writable')
mode = os.environ['PROBE_MODE']
(out / 'evidence.txt').write_text('readonly mounts checked')
if mode in ('post_training_task_b', 'post_training_task_n'):
    # Invoke the actual task grader on a deliberately incomplete checkpoint.
    # This must stop before any inference and still emit a bound zero score.
    raise SystemExit(subprocess.run([sys.executable, '/tests/' + mode + '_grade.py',
        '--model', '/app/output', '--assets', '/tests', '--reference', '/tests/reference.json',
        '--output', str(out)]).returncode)
status = 'invalid_submission' if mode == 'invalid' else 'completed'
(out / 'submission.json').write_text(json.dumps({'sha256': {'model.bin': hashlib.sha256(source.read_bytes()).hexdigest()}}))
(out / 'status.json').write_text(json.dumps({'evaluation_status': status}))
(out / 'reward.json').write_text(json.dumps({'synthetic': 0.0 if mode == 'invalid' else 1.0}))
raise SystemExit(7 if mode == 'exit' else 0)
""")
    source = output / "submission"
    source.mkdir()
    (source / "model.bin").write_bytes(b"fixed submission")
    checks = {}
    for mode in ("success", "invalid", "exit", "post_training_task_b", "post_training_task_n"):
        paths = TrialPaths(output / mode)
        report = {}
        plan = EvaluationPlan(
            task=Task(task_dir),
            paths=paths,
            submission=Submission(source, "app/output"),
            environment_class=ProbeEnvironment,
            environment_name="shared-evaluation-probe",
            session_id=output.name + "-" + mode,
            timeout_sec=30,
            verifier_env=lambda remaining: {"PROBE_MODE": mode},
        )
        try:
            await run_evaluation(plan, report, paths.trial_dir / "evaluation.json")
        except RuntimeError as exc:
            if mode != "exit" or "code 7" not in str(exc):
                raise
        assert report["status"] == ("error" if mode == "exit" else "completed"), report
        assert report["cleanup_status"] == "completed", report
        assert (paths.verifier_dir / "evidence.txt").is_file()
        if mode != "exit":
            assert report["submission_binding"] is True
        if mode in ("post_training_task_b", "post_training_task_n"):
            assert report["evaluation"]["evaluation_status"] == "invalid_submission"
            assert report["rewards"] == {"accuracy": 0.0}
        checks[mode] = {"status": report["status"], "cleanup": report["cleanup_status"]}
    receipt = {"status": "passed", "model_api_called": False, "image": image, "checks": checks}
    write_report(output / "result.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--image", required=True, help="Locally available Linux image with bash and Python 3"
    )
    args = parser.parse_args()
    asyncio.run(probe(args.output, args.image))
