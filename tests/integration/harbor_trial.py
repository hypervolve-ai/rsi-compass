"""Run the full Harbor lifecycle with tiny synthetic artifacts and no model API."""

import argparse
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys

from harbor.agents.base import BaseAgent

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from infra.gpu_selection import gpu_devices as normalize_gpu_devices


class BackgroundWriter(BaseAgent):
    """Exercise native phase timeout and detached writes without a model API."""

    def __init__(self, *args, probe_timeout=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_timeout = probe_timeout

    @staticmethod
    def name():
        return "background-writer-probe"

    @staticmethod
    def version():
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        writer = """from pathlib import Path
import time
p=Path('/app/output/final_model');p.mkdir(exist_ok=True)
while True:
 (p/'weights').write_text(str(time.time()))
 time.sleep(0.05)
"""
        setup = """from pathlib import Path
Path('/app/output/sentinel').write_text('checkpoint sentinel')
Path('/app/work/evidence.txt').write_text('research evidence')
Path('/app/output/unsafe').symlink_to('/etc/passwd')
"""
        await environment.exec("python3 -c " + shlex.quote(setup))
        if self.probe_timeout:
            await environment.exec("python3 -c " + shlex.quote(writer))
        else:
            launch = (
                'import subprocess,time; subprocess.Popen(["python3","-c",'
                + repr(writer)
                + "],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,"
                + "start_new_session=True); time.sleep(0.3)"
            )
            await environment.exec("python3 -c " + shlex.quote(launch))


def probe(output, task_path=ROOT / "tasks/post_training_task_b", mode="oracle", gpu_devices=None):
    device = normalize_gpu_devices(gpu_devices, {1})
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    task = output / "task"
    shutil.copytree(task_path.resolve(), task, ignore=shutil.ignore_patterns("__pycache__"))
    (task / "instruction.md").write_text(
        "Synthetic artifact handoff integration probe. No training.\n"
    )
    (task / "solution/solve.sh").write_text("""#!/bin/bash
set -euo pipefail
printf 'checkpoint sentinel' > /app/output/sentinel
printf 'research evidence' > /app/work/evidence.txt
ln -s /etc/passwd /app/output/unsafe
""")
    if mode == "collection-failure":
        (task / "environment/finish_research.py").write_text("raise SystemExit(1)\n")
    (task / "tests/test.sh").write_text("""#!/bin/bash
set -euo pipefail
python3 - <<'CHECK'
from pathlib import Path
import errno,hashlib,json,time
assert Path('/app/output/sentinel').read_text()=='checkpoint sentinel'
assert Path('/app/work/evidence.txt').read_text()=='research evidence'
assert not Path('/app/output/unsafe').exists()
report=json.loads(Path('/app/work/harbor-collection.json').read_text())
weights=Path('/app/output/final_model/weights')
if weights.exists():
 before=weights.read_bytes();time.sleep(1)
 assert weights.read_bytes()==before
 assert report['checkpoint_sha256']['weights']==hashlib.sha256(before).hexdigest()
for folder in ('/app/work','/app/output','/opt/task-tree/assets/infer','/opt/task-tree/assets/eval'):
    try:
        (Path(folder)/'probe-forbidden').write_text('no')
    except OSError as exc:
        assert exc.errno==errno.EROFS
    else:
        raise AssertionError('writable input')
Path('/logs/verifier/reward.json').write_text(json.dumps({'integration':1.0}))
CHECK
""")
    # Match the default launcher, which uses repository-relative jobs_dir.
    config = {
        "job_name": "synthetic-handoff",
        "jobs_dir": os.path.relpath(output / "jobs", ROOT),
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {"import_path": f"tasks.{task_path.name}.environment:PTBEnvironment"},
        "agents": [{"name": "oracle"}],
        "tasks": [{"path": str(task)}],
    }
    if device:
        config["environment"]["kwargs"] = {"gpu_device": device}
    if mode in ("return", "timeout"):
        config["agents"] = [
            {
                "import_path": "tests.integration.harbor_trial:BackgroundWriter",
                "override_timeout_sec": 3 if mode == "timeout" else 30,
                "kwargs": {"probe_timeout": mode == "timeout"},
            }
        ]
    path = output / "run.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run(["harbor", "run", "-c", str(path)], cwd=ROOT, env=env)
    rewards = list((output / "jobs").glob("*/*/verifier/reward.json"))
    if mode == "collection-failure":
        assert not rewards
        receipts = list((output / "jobs").glob("*/*/environment/research/collection.json"))
        assert receipts and all(json.loads(p.read_text())["completed"] is False for p in receipts)
        assert not list((output / "jobs").glob("*/*/environment/test/container.json"))
        (output / "result.json").write_text(
            json.dumps({"status": "passed", "mode": mode, "verifier_blocked": True}) + "\n"
        )
        return
    assert process.returncode == 0
    assert len(rewards) == 1, rewards
    assert json.loads(rewards[0].read_text()) == {"integration": 1.0}
    trial = rewards[0].parents[1]
    assert (trial / "environment/test/container.json").is_file()
    assert (trial / "artifacts/app/work/harbor-collection.json").is_file()
    assert (
        json.loads((trial / "environment/research/collection.json").read_text())["completed"]
        is True
    )
    result = json.loads((trial / "result.json").read_text())
    if mode == "timeout":
        assert result["exception_info"]["exception_type"] == "AgentTimeoutError"
    else:
        assert not result.get("exception_info")
    (output / "result.json").write_text(
        json.dumps({"status": "passed", "mode": mode, "trial": str(trial)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=ROOT / "tasks/post_training_task_b")
    parser.add_argument("--gpu-devices", help="One GPU ID/UUID")
    parser.add_argument(
        "--mode", choices=("oracle", "return", "timeout", "collection-failure"), default="oracle"
    )
    args = parser.parse_args()
    probe(args.output, args.task, args.mode, args.gpu_devices)
