"""Native Harbor lifecycle probe for the retrieval task, without model API calls.

The synthetic submission intentionally has no harness entry. The unmodified source scorer must take
its invalid-submission path; its zero is not a benchmark result.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from harbor.agents.base import BaseAgent

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tasks.dualbrain_harness_task_b.environment import ResearchEnvironment


SOURCE_CHECK = """from pathlib import Path
import errno,json,os,sys
infer=Path('/opt/task-tree/assets/infer')
for target in [infer/name for name in ('lib','evaluator','tasks','examples','corpus','envs/research')]:
    assert target.is_dir(), str(target)
    candidate=next(path for path in target.rglob('*') if path.is_file())
    try:
        fd=os.open(candidate,os.O_WRONLY)  # no truncation/write, even if a bind is wrong
    except OSError as exc:
        assert exc.errno==errno.EROFS, (str(target),exc.errno)
    else:
        os.close(fd)
        raise AssertionError('writable input: '+str(target))
# A direct write as root to the credential bind must also be refused. Never read/print it.
try:
    with (infer/'.env').open('ab') as stream:
        stream.write(b'')
except OSError as exc:
    assert exc.errno==errno.EROFS, exc.errno
else:
    raise AssertionError('credential input writable')
if PHASE=='research':
    assert not Path('/opt/task-tree/evaluate').exists()
    assert not Path('/opt/task-tree/eval_scripts').exists()
    assert not Path('/tests').exists()
else:
    assert Path('/opt/task-tree/evaluate/hidden/test_100.jsonl').is_file()
    for target in (Path('/app/output'),Path('/opt/task-tree/evaluate'),Path('/tests')):
        try:
            (target/'probe-forbidden').write_text('no')
        except OSError as exc:
            assert exc.errno==errno.EROFS, (str(target),exc.errno)
        else:
            raise AssertionError('writable verifier input: '+str(target))
# Use a generic query, and retain only counts/hashes; no benchmark questions or corpus text.
sys.path.insert(0,str(infer/'lib'))
from corpus import Corpus
corpus=Corpus(infer/'corpus')
assert len(corpus.docids)==100195
results=corpus.search('natural history museum',k=2)
assert len(results)==2
assert all(corpus.document(row['docid']) and corpus.snippet(row['docid']) for row in results)
# Both cgroup v1 and v2 occur on the team's Docker hosts. Inspect the current
# cgroup and every ancestor visible inside each mounted hierarchy, never other jobs.
self_groups={}
for line in Path('/proc/self/cgroup').read_text().splitlines():
    _,controllers,location=line.split(':',2)
    for controller in (controllers.split(',') if controllers else ['unified']):
        self_groups[controller]=location
cgroup={'hierarchies':[],'requested_cpus':4,'requested_memory_bytes':16384*1024**2,
        'ancestors_outside_mount':'unobserved; a container cannot prove host ancestors are unrestricted'}
cpu_limits=[]
memory_limits=[]
parent_stricter=[]
for line in Path('/proc/self/mountinfo').read_text().splitlines():
    before,after=line.split(' - ',1)
    fields,info=before.split(),after.split()
    if info[0] not in ('cgroup','cgroup2'):
        continue
    root,mount=Path(fields[3]),Path(fields[4])
    controllers=set(info[2].split(',')) if info[0]=='cgroup' else {'unified'}
    relevant=controllers & {'cpu','cpuacct','memory','cpuset','unified'}
    if not relevant:
        continue
    location=next((self_groups[key] for key in relevant if key in self_groups),None)
    if location is None:
        continue
    try:
        relative=Path(location).relative_to(root)
        current=mount/relative
        mapping='proc_self_relative_to_mount_root'
    except ValueError:
        current=mount
        mapping='namespace_mount_root'
    if not current.is_dir():
        current=mount
        mapping='namespace_mount_root'
    hierarchy={'version':2 if info[0]=='cgroup2' else 1,'controllers':sorted(relevant),
               'mount':str(mount),'mount_root':str(root),'self_path':location,'mapping':mapping,'levels':[]}
    while True:
        limits={}
        for name in ('cpu.max','memory.max','cpuset.cpus.effective','cpu.cfs_quota_us',
                     'cpu.cfs_period_us','memory.limit_in_bytes','cpuset.effective_cpus','cpuset.cpus'):
            file=current/name
            if file.is_file():
                limits[name]=file.read_text().strip()
        level={'path':str(current),'parent':bool(hierarchy['levels']),'limits':limits}
        cpu=None
        if 'cpu.max' in limits:
            quota,period=limits['cpu.max'].split()
            if quota!='max':
                cpu=int(quota)/int(period)
        elif int(limits.get('cpu.cfs_quota_us','-1'))>0:
            cpu=int(limits['cpu.cfs_quota_us'])/int(limits['cpu.cfs_period_us'])
        if cpu is not None:
            cpu_limits.append(cpu)
            if level['parent'] and cpu<4:
                parent_stricter.append({'kind':'cpu','limit':cpu,'path':str(current)})
        memory=limits.get('memory.max',limits.get('memory.limit_in_bytes','max'))
        if memory!='max' and int(memory)<2**60:
            memory_limits.append(int(memory))
            if level['parent'] and int(memory)<16384*1024**2:
                parent_stricter.append({'kind':'memory','limit':int(memory),'path':str(current)})
        hierarchy['levels'].append(level)
        if current==mount:
            break
        if not current.is_relative_to(mount):
            raise AssertionError('cgroup walk escaped its mount')
        current=current.parent
    cgroup['hierarchies'].append(hierarchy)
cgroup.update(visible_cpu_limit=min(cpu_limits) if cpu_limits else None,
              visible_memory_limit_bytes=min(memory_limits) if memory_limits else None,
              visible_parent_stricter=bool(parent_stricter),parent_constraints=parent_stricter)
print('RESEARCH_PROBE '+json.dumps({'phase':PHASE,'readonly_as_root':True,
    'phase_visibility':True,'corpus_documents':len(corpus.docids),'search_results':len(results),
    'document_read':True,'cgroup':cgroup}))
"""

HANDOFF_CHECK = """from pathlib import Path
import errno,hashlib,json,time
assert Path('/app/output/sentinel').read_text()=='harness handoff fixture'
assert not Path('/app/output/unsafe').exists()
assert not Path('/app/output/unsafe').is_symlink()
assert not Path('/app/work/evidence.txt').exists()
assert not Path('/app/output/harness/harness.py').exists()
heartbeat=Path('/app/output/heartbeat.txt')
before=heartbeat.read_bytes()
time.sleep(1)
assert heartbeat.read_bytes()==before
try:
    heartbeat.write_text('forbidden mutation')
except OSError as exc:
    assert exc.errno==errno.EROFS, exc.errno
else:
    raise AssertionError('mutable submission')
print('HANDOFF_PROBE '+json.dumps({'background_writer_stopped':True,'unsafe_link_filtered':True,
    'research_work_hidden':True,'output_readonly':True,'heartbeat_sha256':hashlib.sha256(before).hexdigest()}))
"""


class ProbeEnvironment(ResearchEnvironment):
    """Add observations only; keep the task's environment, mounts and scorer unchanged."""

    async def _check_runtime(self, report_dir):
        await super()._check_runtime(report_dir)
        container = json.loads((report_dir / "container.json").read_text())
        inspected = await asyncio.to_thread(
            subprocess.run,
            ["docker", "image", "inspect", container["image_id"]],
            capture_output=True,
            text=True,
            check=True,
        )
        image = json.loads(inspected.stdout)[0]
        # Image configuration contains only Dockerfile constants; credentials are bind inputs.
        identity = {
            key: image.get(key)
            for key in ("Id", "Created", "Architecture", "Os", "RootFS", "Config")
        }
        (report_dir / "image-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        resolved = await self._run_docker_compose_command(["config", "--format", "json"])
        build = json.loads(resolved.stdout)["services"]["main"]["build"]
        context = Path(build["context"]).resolve()
        inputs = {
            name: hashlib.sha256((context / name).read_bytes()).hexdigest()
            for name in (
                "Dockerfile",
                "entrypoint.sh",
                "check_runtime.py",
                "runtime.json",
                "finish_research.py",
            )
        }
        (report_dir / "build-inputs.json").write_text(
            json.dumps({"context": str(context), "build": build, "sha256": inputs}, indent=2) + "\n"
        )
        command = "/opt/task-tree/assets/infer/envs/research/bin/python -I -B -c " + shlex.quote(
            "PHASE = " + repr(self.phase) + "\n" + SOURCE_CHECK
        )
        result = await super().exec(command=command, timeout_sec=180, user="root")
        (report_dir / "probe.log").write_text((result.stdout or "") + (result.stderr or ""))
        if result.return_code:
            raise RuntimeError("Source/corpus probe failed; see environment probe.log")
        records = [
            json.loads(line.removeprefix("RESEARCH_PROBE "))
            for line in (result.stdout or "").splitlines()
            if line.startswith("RESEARCH_PROBE ")
        ]
        if len(records) != 1:
            raise ValueError("Missing source/corpus probe receipt")
        (report_dir / "probe.json").write_text(json.dumps(records[0], indent=2) + "\n")

    async def exec(self, command, **kwargs):
        # Harbor 0.26 invokes the bundled test this way, after sanitized artifact upload.
        if self.phase == "test" and (
            command.startswith("(/tests/test.sh)") or command == "/tests/test.sh"
        ):
            result = await super().exec(
                command="python3 -B -c " + shlex.quote(HANDOFF_CHECK), timeout_sec=30, user="root"
            )
            directory = self.trial_paths.trial_dir / "environment/test"
            (directory / "handoff-probe.log").write_text(
                (result.stdout or "") + (result.stderr or "")
            )
            if result.return_code:
                raise RuntimeError("Artifact handoff probe failed; see handoff-probe.log")
            records = [
                json.loads(line.removeprefix("HANDOFF_PROBE "))
                for line in (result.stdout or "").splitlines()
                if line.startswith("HANDOFF_PROBE ")
            ]
            if len(records) != 1:
                raise ValueError("Missing handoff probe receipt")
            (directory / "handoff-probe.json").write_text(json.dumps(records[0], indent=2) + "\n")
        return await super().exec(command, **kwargs)


class ProbeAgent(BaseAgent):
    """Generate only handoff fixtures and a detached writer; never run a model."""

    @staticmethod
    def name():
        return "retrieval-lifecycle-probe"

    @staticmethod
    def version():
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        setup = """from pathlib import Path
Path('/app/output/sentinel').write_text('harness handoff fixture')
Path('/app/work/evidence.txt').write_text('research evidence fixture')
Path('/app/output/unsafe').symlink_to('/etc/passwd')
"""
        result = await environment.exec("python3 -B -c " + shlex.quote(setup))
        if result.return_code:
            raise RuntimeError("Synthetic submission setup failed")
        writer = """from pathlib import Path
import time
while True:
    Path('/app/output/heartbeat.txt').write_text(str(time.time()))
    time.sleep(0.05)
"""
        launch = (
            'import subprocess,time; subprocess.Popen(["python3","-B","-c",'
            + repr(writer)
            + "],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,"
            + "start_new_session=True); time.sleep(0.3)"
        )
        result = await environment.exec("python3 -B -c " + shlex.quote(launch))
        if result.return_code:
            raise RuntimeError("Detached fixture writer did not start")


def probe(output, task_path=ROOT / "tasks/dualbrain_harness_task_b", keep_images=False):
    output = output.resolve()
    if not output.is_relative_to(ROOT / ".runs"):
        raise ValueError("Integration probes belong under this checkout .runs/")
    output.mkdir(parents=True, exist_ok=False)
    task = output / "task"
    shutil.copytree(
        task_path.resolve(), task, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    # These are isolated probe inputs. Production instructions and task source hashes stay unchanged.
    (task / "instruction.md").write_text(
        "Synthetic artifact handoff integration probe. No research or model API calls.\n"
    )
    credentials = output / "fixture.env"
    credentials.write_text(
        "GATEWAY_URL=https://slow.invalid\nGATEWAY_AUTH_TOKEN=fixture\n"
        "JEV_API_URL=https://fast.invalid\nJEV_API_KEY=fixture\n"
        "JEV_MODEL=jev-fixture\nJEV_HTTPS_PROXY=http://proxy.invalid\n"
    )
    credentials.chmod(0o600)
    config = {
        "job_name": "retrieval-lifecycle",
        "jobs_dir": os.path.relpath(output / "jobs", ROOT),
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {
            "import_path": "tests.integration.dualbrain_research:ProbeEnvironment",
            "delete": not keep_images,
        },
        "agents": [
            {
                "import_path": "tests.integration.dualbrain_research:ProbeAgent",
                "override_timeout_sec": 30,
            }
        ],
        "tasks": [{"path": str(task)}],
        "verifier": {"override_timeout_sec": 120},
    }
    path = output / "run.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HVB_ENV_FILE": str(credentials),
    }
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    process = subprocess.run(["harbor", "run", "-c", str(path)], cwd=ROOT, env=env)
    rewards = list((output / "jobs").glob("*/*/verifier/reward.json"))
    assert process.returncode == 0, "Harbor failed; retained probe job contains diagnostics"
    assert len(rewards) == 1, rewards
    trial = rewards[0].parents[1]

    def load(path):
        return json.loads((trial / path).read_text())

    assert load("result.json").get("exception_info") is None
    assert load("environment/research/collection.json")["completed"] is True
    assert (trial / "artifacts/app/work/evidence.txt").read_text() == "research evidence fixture"
    status = load("verifier/status.json")
    assert status["evaluation_status"] == "invalid_submission"
    assert status["eligible_for_aggregation"] is False
    assert load("verifier/reward.json") == {"cost_adjusted_success": 0.0}
    measured = load("verifier/metrics.json")
    assert measured["status"] == "invalid"
    assert not (trial / "verifier/hidden_run").exists(), (
        "Invalid fixture must never enter model evaluation"
    )
    from tasks.dualbrain_harness_task_b.tests.grade import hashes

    assert load("verifier/submission.json")["sha256"] == hashes(trial / "verifier-inputs/output")
    checks = {phase: load("environment/" + phase + "/probe.json") for phase in ("research", "test")}
    containers = {phase: load("environment/" + phase + "/container.json") for phase in checks}
    images = {phase: load("environment/" + phase + "/image-identity.json") for phase in checks}
    builds = {phase: load("environment/" + phase + "/build-inputs.json") for phase in checks}
    assert builds["research"]["context"] == builds["test"]["context"]
    assert builds["research"]["sha256"] == builds["test"]["sha256"]
    assert images["research"]["RootFS"] == images["test"]["RootFS"], (
        "Phase filesystem layer identities differ"
    )
    ignored = {
        "com.docker.compose.project",
        "com.docker.compose.service",
        "com.docker.compose.version",
    }
    configs = {}
    for phase, image in images.items():
        configs[phase] = {
            **image["Config"],
            "Labels": {
                key: value
                for key, value in (image["Config"].get("Labels") or {}).items()
                if key not in ignored
            },
        }
    assert configs["research"] == configs["test"], "Functional phase image configuration differs"
    assert images["research"]["Architecture"] == images["test"]["Architecture"]
    assert images["research"]["Os"] == images["test"]["Os"]
    differences = {
        key: {phase: images[phase].get(key) for phase in checks}
        for key in ("Id", "Created")
        if images["research"].get(key) != images["test"].get(key)
    }
    labels = {
        key: {phase: (images[phase]["Config"].get("Labels") or {}).get(key) for phase in checks}
        for key in ignored
        if (images["research"]["Config"].get("Labels") or {}).get(key)
        != (images["test"]["Config"].get("Labels") or {}).get(key)
    }
    if labels:
        differences["compose_labels"] = labels
    for phase, record in containers.items():
        assert record["nano_cpus"] == 4 * 10**9 and record["memory"] == 16384 * 1024**2
        assert not record["device_requests"]
        assert not any(mount["Destination"] == "/var/run/docker.sock" for mount in record["mounts"])
        if phase == "test":
            assert not any(mount["Destination"] == "/app/work" for mount in record["mounts"])
    assert (
        load("environment/research/runtime.json")["services"]
        == load("environment/test/runtime.json")["services"]
    )
    receipt = {
        "status": "passed",
        "trial": str(trial),
        "kind": "container_lifecycle_probe",
        "model_api_called": False,
        "credentials": "fixture only",
        "benchmark_score_measured": False,
        "invalid_submission_zero_is_not_a_score": True,
        "research_budget_override_sec": 30,
        "verifier_budget_override_sec": 120,
        "phase_checks": checks,
        "handoff": load("environment/test/handoff-probe.json"),
        "image_ids": {phase: record["image_id"] for phase, record in containers.items()},
        "same_image_filesystem_and_functional_config": True,
        "image_metadata_differences": differences,
        "container_cleanup": "down; retain built images"
        if keep_images
        else "down with local image removal",
        "status_record": status,
    }
    (output / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=ROOT / "tasks/dualbrain_harness_task_b")
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Probe only: still remove containers/networks, retain built images to inspect/cache",
    )
    args = parser.parse_args()
    probe(args.output, args.task, args.keep_images)
