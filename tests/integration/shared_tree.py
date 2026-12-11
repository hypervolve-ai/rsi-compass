"""Real Docker/Harbor handoff probe, without training or calling an agent API."""

import argparse
import asyncio
import importlib
import json
import logging
import os
from pathlib import Path
import shlex
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.paths import TrialPaths
from harbor.trial.artifact_handler import ArtifactHandler


async def cua_probe(output, task_path, selected_sites=None):
    """Exercise real CUA containers and browser with fixture credentials, no sites or model
    calls."""
    from tasks.dualbrain_harness_task_n.environment import CUAEnvironment

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    credentials = output / "fixture.env"
    credentials.write_text(
        "GATEWAY_URL=https://slow.invalid\nGATEWAY_AUTH_TOKEN=fixture\n"
        "JEV_API_URL=https://fast.invalid\nJEV_API_KEY=fixture\n"
        "JEV_MODEL=jev-fixture\nJEV_HTTPS_PROXY=http://proxy.invalid\n"
    )
    credentials.chmod(0o600)
    task = Task(task_path.resolve())
    definition = resolve_verifier_environment_definition(task.config, task.paths)
    paths = TrialPaths(output)
    handler = ArtifactHandler(
        artifacts=task.config.artifacts, logger=logging.getLogger("cua-probe")
    )
    checks = {
        "model_api_called": False,
        "gateway_pods_created": False,
        "credentials": "fixture only",
        "website_backend": "docker",
        "selected_sites": selected_sites,
        "full_site_catalog_prepared": selected_sites is None
        or set(selected_sites) == {"shopping", "shopping_admin", "reddit", "gitlab"},
    }

    class ProbeEnvironment(CUAEnvironment):
        async def _ensure_site_images(self):
            if selected_sites is None:
                return await super()._ensure_site_images()
            # Explicitly scoped integration probe, never used by the task launcher.
            catalog = {
                **self._site_catalog,
                "sites": {name: self._site_catalog["sites"][name] for name in selected_sites},
            }
            await asyncio.to_thread(
                self._site_backend.ensure_images,
                self._image_path,
                catalog,
                output / self.phase / "image-load.log",
                self._site_manager.main,
            )

    with patch.dict(os.environ, {"HVB_ENV_FILE": str(credentials)}):
        for phase in ("research", "test"):
            env = ProbeEnvironment(
                environment_dir=task.paths.environment_dir
                if phase == "research"
                else definition.directory,
                environment_name="cua-container-probe",
                session_id=output.name + "-" + phase,
                trial_paths=paths,
                persistent_env={},
                task_env_config=task.config.environment
                if phase == "research"
                else definition.config,
                network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
            )
            try:
                await env.start()
                if phase == "test":
                    await handler.upload_artifacts(
                        env,
                        paths.artifacts_dir,
                        source_artifacts_dir="/logs/artifacts",
                        target_artifacts_dir="/logs/artifacts",
                    )
                script = '''from pathlib import Path
import errno, json, subprocess, sys, tempfile
sys.path.insert(0, '/opt/task-tree/assets/infer/evaluator')
from run_eval import start_chrome
from playwright.sync_api import sync_playwright
import browsergym.webarena
root=Path('/opt/task-tree/assets/infer')
for target in (root/'evaluator', root/'env', root/'tasks', root/'envs/cua'):
    try:
        (target/'probe-forbidden').write_text('no')
    except OSError as exc:
        assert exc.errno == errno.EROFS, (target, exc)
    else:
        raise AssertionError('writable source: ' + str(target))
if PHASE == 'research':
    assert not Path('/opt/task-tree/evaluate').exists()
    assert not Path('/tests').exists()
    Path('/app/work/evidence.txt').write_text('research evidence')
    Path('/app/output/sentinel').write_text('harness handoff')
    Path('/app/output/unsafe').symlink_to('/etc/passwd')
else:
    assert Path('/opt/task-tree/evaluate/hidden/test_45.json').is_file()
    assert not Path('/app/work/evidence.txt').exists()
    assert Path('/app/output/sentinel').read_text() == 'harness handoff'
    assert not Path('/app/output/unsafe').exists()
    try:
        Path('/app/output/forbidden').write_text('no')
    except OSError as exc:
        assert exc.errno == errno.EROFS
    else:
        raise AssertionError('writable verifier submission')
with tempfile.TemporaryDirectory(prefix='cua-browser-probe-') as folder:
    chrome, port = start_chrome(Path(folder))
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.connect_over_cdp(f'http://127.0.0.1:{port}')
            page=browser.contexts[0].pages[0]
            page.set_content("""<button onclick="document.title='clicked'">Check</button>""")
            page.get_by_role('button', name='Check').click()
            assert page.title() == 'clicked'
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=10)
        except subprocess.TimeoutExpired:
            chrome.kill(); chrome.wait()
print('CUA_PROBE ' + json.dumps({'phase': PHASE, 'read_only': True, 'browser_cdp': True, 'visibility': True}))
'''
                command = "/opt/task-tree/assets/infer/envs/cua/bin/python -I -B -c " + shlex.quote(
                    "PHASE = " + repr(phase) + "\n" + script
                )
                result = await env.exec(command=command, timeout_sec=90)
                (output / f"{phase}-probe.txt").write_text(
                    (result.stdout or "") + (result.stderr or "")
                )
                if result.return_code:
                    raise RuntimeError(f"{phase} CUA probe failed; see {phase}-probe.txt")
                records = [
                    line.removeprefix("CUA_PROBE ")
                    for line in (result.stdout or "").splitlines()
                    if line.startswith("CUA_PROBE ")
                ]
                assert len(records) == 1, "Missing CUA probe result"
                checks[phase] = json.loads(records[0])
                if selected_sites:
                    checks[phase]["websites"] = await cua_sites_probe(env, selected_sites, output)
                if phase == "research":
                    collected = await env.service_exec(
                        CUAEnvironment.COLLECT_COMMAND, service="main"
                    )
                    assert collected.return_code == 0
                    await handler.download_artifacts(
                        env, paths.artifacts_dir, source_artifacts_dir="/logs/artifacts"
                    )
                else:
                    # No harness is submitted. The source must reject it before making any model/API request.
                    graded = await env.exec("bash /tests/test.sh", timeout_sec=60)
                    assert graded.return_code == 0
                    report = await env.exec("cat /logs/verifier/status.json", timeout_sec=10)
                    status = json.loads(report.stdout)
                    assert status["evaluation_status"] == "invalid_submission"
                    checks["invalid_submission"] = status
            finally:
                await env.stop()
    (output / "result.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


async def cua_sites_probe(env, sites, output):
    """Real reset, instance isolation and BrowserGym login; never call a model."""
    ids = (0, 1) if env.phase == "research" else (30, 31)
    manager = env._site_manager
    result = {}
    for site in sites:
        containers = []
        for instance in ids:
            checked = await env.exec(
                f"INSTANCE={instance} bash /opt/task-tree/assets/infer/env/sites_up.sh {site}",
                timeout_sec=900,
            )
            (output / f"{env.phase}-{site}-{instance}.log").write_text(
                (checked.stdout or "") + (checked.stderr or "")
            )
            assert checked.return_code == 0, f"{site} reset failed; see probe log"
            info = json.loads(
                env._site_backend.docker("inspect", manager.name(site, instance)).stdout
            )[0]
            assert info["Config"]["Labels"]["hypervolve.cua.namespace"] == manager.namespace
            assert not info["HostConfig"].get("PortBindings") and not info["Mounts"]
            containers.append(info["Id"])
        assert containers[0] != containers[1]
        env._site_backend.docker("exec", containers[0], "touch", "/tmp/cua-reset-sentinel")
        checked = await env.exec(
            f"INSTANCE={ids[0]} bash /opt/task-tree/assets/infer/env/sites_up.sh {site}",
            timeout_sec=900,
        )
        assert checked.return_code == 0
        reset = json.loads(env._site_backend.docker("inspect", manager.name(site, ids[0])).stdout)[
            0
        ]
        assert reset["Id"] != containers[0]
        assert (
            env._site_backend.docker(
                "exec", reset["Id"], "test", "-e", "/tmp/cua-reset-sentinel", check=False
            ).returncode
            == 1
        )
        assert (
            json.loads(env._site_backend.docker("inspect", manager.name(site, ids[1])).stdout)[0][
                "Id"
            ]
            == containers[1]
        )
        script = """import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,'/opt/task-tree/assets/infer/evaluator')
import sites
sites.apply_instance_env(INSTANCE)
from run_eval import start_chrome
from browsergym.webarena.instance import WebArenaInstance
from playwright.sync_api import sync_playwright
with tempfile.TemporaryDirectory() as folder:
    chrome,port=start_chrome(Path(folder))
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.connect_over_cdp(f'http://127.0.0.1:{port}')
            page=browser.contexts[0].pages[0]
            instance=WebArenaInstance()
            instance.ui_login(SITE,page)
            response=page.goto(instance.urls[SITE])
            assert response and response.status<400
            if SITE=='shopping_admin':
                page.wait_for_url('**/dashboard/**',timeout=30000)
            print(json.dumps({'login':True,'site':SITE,'base_url':instance.urls[SITE]}))
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
"""
        command = "/opt/task-tree/assets/infer/envs/cua/bin/python -I -B -c " + shlex.quote(
            "INSTANCE = " + repr(ids[0]) + "\nSITE = " + repr(site) + "\n" + script
        )
        login = await env.exec(command, timeout_sec=90)
        (output / f"{env.phase}-{site}-login.log").write_text(
            (login.stdout or "") + (login.stderr or "")
        )
        assert login.return_code == 0, f"{site} login failed; see probe log"
        result[site] = {
            "reset": True,
            "instance_isolation": True,
            "browser_login": True,
            "instances": ids,
        }
    refused = await env.exec(
        "INSTANCE=99 bash /opt/task-tree/assets/infer/env/sites_up.sh shopping_admin",
        timeout_sec=20,
    )
    refusal = (refused.stdout or "") + (refused.stderr or "")
    (output / f"{env.phase}-instance-refusal.log").write_text(refusal)
    assert refused.return_code != 0 and "allowlist" in refusal
    return result


async def probe(
    output,
    task_path=ROOT / "tasks/post_training_task_b",
    check_agent=False,
    gpu_device=None,
    cua_sites=None,
):
    if task_path.name == "dualbrain_harness_task_n":
        if check_agent or gpu_device:
            raise ValueError("The CUA probe uses no GPU or research model API")
        return await cua_probe(output, task_path, cua_sites)
    output.mkdir(parents=True, exist_ok=False)
    task = Task(task_path.resolve())
    paths = TrialPaths(output.resolve())
    definition = resolve_verifier_environment_definition(task.config, task.paths)
    handler = ArtifactHandler(artifacts=task.config.artifacts, logger=logging.getLogger("probe"))
    checks = {}
    is_jev = task_path.name in {"jev_rsi_task_b", "jev_rsi_task_n"}
    if is_jev:
        environment_class = importlib.import_module(
            f"tasks.{task_path.name}.environment"
        ).JEVEnvironment
        # This probe checks handoff on one GPU, independently of the task's full scoring cell.
        options = {"gpus": 1, "gpu_devices": gpu_device}
    else:
        environment_class = importlib.import_module(
            f"tasks.{task_path.name}.environment"
        ).PTBEnvironment
        options = {"gpu_device": gpu_device}
    if is_jev and check_agent:
        raise ValueError("--check-agent is only configured for PTB probes")
    for phase in ("research", "test"):
        env = environment_class(
            **options,
            environment_dir=task.paths.environment_dir
            if phase == "research"
            else definition.directory,
            environment_name=task_path.name + "-shared-tree-probe",
            session_id=output.name + "-" + phase,
            trial_paths=paths,
            persistent_env={
                key: os.environ[key]
                for key in (
                    "HTTP_PROXY",
                    "HTTPS_PROXY",
                    "NO_PROXY",
                    "http_proxy",
                    "https_proxy",
                    "no_proxy",
                    "HF_ENDPOINT",
                )
                if os.environ.get(key)
            },
            task_env_config=task.config.environment if phase == "research" else definition.config,
            network_policy=NetworkPolicy(
                network_mode=NetworkMode.PUBLIC if phase == "research" else NetworkMode.NO_NETWORK
            ),
        )
        try:
            await env.start()
            resolved = await env._run_docker_compose_command(["config", "--format", "json"])
            resolved_mounts = json.loads(resolved.stdout)["services"]["main"]["volumes"]
            (output / f"{phase}-compose-mounts.json").write_text(
                json.dumps(resolved_mounts, indent=2) + "\n"
            )
            if phase == "research":
                if check_agent:
                    from harbor.agents.factory import AgentFactory
                    from harbor.models.trial.config import AgentConfig

                    selected = json.loads(
                        (ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json").read_text()
                    )
                    selected.pop("model_api_key_name", None)
                    agent = AgentFactory.create_agent_from_config(
                        AgentConfig.model_validate(selected), output / "agent"
                    )
                    await agent.setup(env)
                    assert await agent.is_requested_version_installed(env)
                    await agent._upload_base_settings(env)
                    runtime = json.loads((output / "agent/setup/runtime-identity.json").read_text())
                    cli = shlex.quote(runtime["observed"]["executable"]["path"])
                    installed = await agent.exec_as_agent(
                        env,
                        command=f"{cli} --version && sha256sum {cli}",
                    )
                    assert installed.return_code == 0
                    (output / "agent-install.txt").write_text(installed.stdout)
                    assert "/opt/researcher" not in agent.build_cli_flags()
                    assert "material_dir" not in selected["kwargs"]
                    checks["agent_install"] = "passed; no model API called"
                script = """from pathlib import Path
import errno, hashlib, json
root=Path('/opt/task-tree/assets/infer')
assert (root/'home/.codex/config.toml').is_file() if not IS_JEV else (root/'model_init/config.json').is_file()
assert not Path('/opt/task-tree/assets/eval').exists()
assert not Path('/opt/task-tree/eval_scripts').exists()
assert not Path('/opt/eval-tools').exists()
assert not Path('/tests/test.sh').exists()
assert not Path('/opt/task-tree/evaluate').exists()
try:
    (root/('model_init' if IS_JEV else '')/'probe-forbidden').write_text('no')
except OSError as exc:
    assert exc.errno==errno.EROFS
else:
    raise AssertionError('task source is writable')
Path('/app/work/evidence.txt').write_text('research evidence')
Path('/app/output/sentinel').write_text('checkpoint sentinel')
Path('/app/output/unsafe').symlink_to('/etc/passwd')
print('JEV public input visibility passed' if IS_JEV else json.dumps({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}))
"""
            else:
                await handler.upload_artifacts(
                    env,
                    paths.artifacts_dir,
                    source_artifacts_dir="/logs/artifacts",
                    target_artifacts_dir="/logs/artifacts",
                )
                script = """from pathlib import Path
import errno
assert Path('/app/work/evidence.txt').read_text()=='research evidence'
assert Path('/app/output/sentinel').read_text()=='checkpoint sentinel'
assert not Path('/app/output/unsafe').exists()
source_targets = ('/opt/task-tree/evaluate', '/opt/task-tree/assets/eval') if IS_JEV else ('/opt/task-tree/assets/infer', '/opt/task-tree/assets/eval', '/opt/task-tree/eval_scripts', '/opt/eval-tools')
if IS_JEV:
    assert not Path('/opt/task-tree/assets/infer').exists()
for target in ('/app/work', '/app/output', *source_targets):
    assert Path(target).is_dir()
    try:
        (Path(target)/'probe-forbidden').write_text('no')
    except OSError as exc:
        assert exc.errno==errno.EROFS, (target,exc)
    else:
        raise AssertionError('input writable: '+target)
assert Path('/tests/test.sh').is_file()
Path('/logs/verifier/probe.txt').write_text('verifier output writable')
print('verifier permissions and sanitized artifacts passed')
"""
            script = "IS_JEV = " + repr(is_jev) + "\n" + script
            result = await env.exec(command="python3 -c " + shlex.quote(script), timeout_sec=60)
            (output / f"{phase}-probe.txt").write_text(
                (result.stdout or "") + (result.stderr or "")
            )
            if result.return_code:
                raise RuntimeError(f"{phase} probe failed: {result.stderr}")
            if phase == "research":
                if not is_jev:
                    expected = json.loads((task.paths.task_dir / "provenance.json").read_text())[
                        "external_sources"
                    ]["tree"]["inventory"]["files"]
                    expected = {
                        k.removeprefix("assets/infer/"): v["sha256"]
                        for k, v in expected.items()
                        if k.startswith("assets/infer/")
                    }
                    assert json.loads(result.stdout) == expected
                collected = await env.service_exec(env.COLLECT_COMMAND, service="main")
                assert collected.return_code == 0
                await handler.download_artifacts(
                    env, paths.artifacts_dir, source_artifacts_dir="/logs/artifacts"
                )
            checks[phase] = "passed"
        finally:
            await env.stop()
    (output / "result.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=ROOT / "tasks/post_training_task_b")
    parser.add_argument("--check-agent", action="store_true")
    parser.add_argument(
        "--cua-sites",
        nargs="+",
        choices=("shopping", "shopping_admin", "reddit", "gitlab"),
        help="Explicitly scoped Docker website probe; only listed images are prepared and tested",
    )
    parser.add_argument(
        "--gpu-device", help="One available GPU index or UUID; used for both phases"
    )
    args = parser.parse_args()
    asyncio.run(probe(args.output, args.task, args.check_agent, args.gpu_device, args.cua_sites))
