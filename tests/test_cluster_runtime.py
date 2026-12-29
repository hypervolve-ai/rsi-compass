"""Unit and local-subprocess tests for remote cluster mounts, bootstrap, RPC worker, and backend."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
import pytest

from infra.cluster_environment import (
    ClusterSandboxEnvironment,
    ClusterSandboxOptions,
    EnvGatewayProvisioner,
    GpuProxyProvisioner,
    ProvisionedResource,
    load_cluster_profile,
    strip_loopback_proxies,
)
from infra.remote_exec_worker import MailboxClient, stage_rpc_worker
from infra.remote_mounts import (
    normalize_remote_mounts,
    render_gateway_custom_mounts,
    render_volume_specs,
)
from infra.sandbox_bootstrap import (
    parse_dockerfile_bootstrap,
    stage_bootstrap_bundle,
)
from infra.task_environment import (
    RuntimeMount,
    compose_task_environment,
    read_runtime_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# infra.remote_mounts
# ---------------------------------------------------------------------------


def test_normalize_remote_mounts_deduplicates_and_rejects_conflicts(tmp_path):
    storage = tmp_path / "shared"
    outer = storage / "run"
    inner = outer / "sub"
    other = storage / "other"
    inner.mkdir(parents=True)
    other.mkdir(parents=True)

    kept = normalize_remote_mounts(
        [
            RuntimeMount(source=str(outer), target="/app/work", read_only=False),
            RuntimeMount(source=str(inner), target="/app/work/sub", read_only=False),
            RuntimeMount(source=str(other), target="/opt/data", read_only=True),
        ],
        storage_root=storage,
    )
    assert [(m.target, m.read_only) for m in kept] == [
        ("/app/work", False),
        ("/opt/data", True),
    ]

    with pytest.raises(ValueError, match="Nested mount conflict"):
        normalize_remote_mounts(
            [
                RuntimeMount(source=str(outer), target="/app/work", read_only=False),
                RuntimeMount(source=str(other), target="/app/work/sub", read_only=False),
            ],
            storage_root=storage,
        )


def test_normalize_remote_mounts_rejects_files_reserved_and_outside_writable(tmp_path):
    storage = tmp_path / "shared"
    storage.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    a_file = storage / "single.txt"
    a_file.write_text("hi")

    with pytest.raises(ValueError, match="directories only"):
        normalize_remote_mounts(
            [RuntimeMount(source=str(a_file), target="/opt/file", read_only=True)],
            storage_root=storage,
        )

    ro_dir = storage / "ro"
    ro_dir.mkdir()
    with pytest.raises(ValueError, match="reserved backend path"):
        normalize_remote_mounts(
            [RuntimeMount(source=str(ro_dir), target="/app/results/sub", read_only=True)],
            storage_root=storage,
            reserved_targets=("/app/results",),
        )

    # Read-only outside storage_root can be staged inside storage_root.
    (outside / "k.txt").write_text("ok")
    staged = normalize_remote_mounts(
        [RuntimeMount(source=str(outside), target="/opt/outside", read_only=True)],
        storage_root=storage,
        staging_dir=storage / "staging",
    )
    assert Path(staged[0].source).is_relative_to(storage / "staging")
    assert (Path(staged[0].source) / "k.txt").read_text() == "ok"

    # Writable outside storage_root is always rejected.
    with pytest.raises(ValueError, match="outside shared storage_root"):
        normalize_remote_mounts(
            [RuntimeMount(source=str(outside), target="/app/work", read_only=False)],
            storage_root=storage,
            staging_dir=storage / "staging",
        )


def test_render_gateway_and_volume_specs(tmp_path):
    storage = tmp_path / "shared"
    d1 = storage / "a/b"
    d2 = storage / "c"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    mounts = normalize_remote_mounts(
        [
            RuntimeMount(source=str(d1), target="/opt/ro", read_only=True),
            RuntimeMount(source=str(d2), target="/app/work", read_only=False),
        ],
        storage_root=storage,
    )
    gw = render_gateway_custom_mounts(mounts, claim_name="pvc-shared", storage_root=storage)
    assert gw == [
        {
            "type": "pvc",
            "claim_name": "pvc-shared",
            "sub_path": "c",
            "mount_path": "/app/work",
            "read_only": False,
        },
        {
            "type": "pvc",
            "claim_name": "pvc-shared",
            "sub_path": "a/b",
            "mount_path": "/opt/ro",
            "read_only": True,
        },
    ]
    gw_custom = render_gateway_custom_mounts(
        mounts[:1], claim_name="pvc-shared", storage_root=storage, mount_type="nfs"
    )
    assert gw_custom[0]["type"] == "nfs"
    vols = render_volume_specs(mounts)
    assert vols == [f"{d2.resolve()}:/app/work:rw", f"{d1.resolve()}:/opt/ro:ro"]


# ---------------------------------------------------------------------------
# infra.sandbox_bootstrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_rel", "expected_copy_targets", "expected_entrypoint", "expected_symlinks"),
    [
        (
            "tasks/dualbrain_harness_task_b/environment",
            {
                "/opt/entrypoint.sh",
                "/opt/check_runtime.py",
                "/opt/runtime.json",
                "/opt/finish_research.py",
            },
            ("/opt/entrypoint.sh",),
            (),
        ),
        (
            "tasks/post_training_task_b/environment",
            {
                "/opt/entrypoint.sh",
                "/opt/prepare.py",
                "/opt/shared_assets.json",
                "/opt/finish_research.py",
            },
            ("/opt/entrypoint.sh",),
            (),
        ),
        (
            "tasks/jev_rsi_task_b/environment",
            {
                "/opt/entrypoint.sh",
                "/opt/check_runtime.py",
                "/usr/local/bin/gpu-run",
                "/opt/finish_research.py",
            },
            ("/opt/entrypoint.sh",),
            (),
        ),
        (
            "tasks/proteingym_task_b/environment",
            {
                "/opt/entrypoint.sh",
                "/opt/prepare.py",
                "/opt/check_runtime.py",
                "/opt/finish_research.py",
            },
            ("/opt/entrypoint.sh",),
            (),
        ),
        (
            "tasks/terminus2opt_task_b/environment",
            {"/opt/bench.py", "/opt/exchange.py"},
            (),
            (("/opt/bench.py", "/usr/local/bin/bench"),),
        ),
    ],
)
def test_parse_dockerfile_bootstrap_across_all_task_families(
    task_rel, expected_copy_targets, expected_entrypoint, expected_symlinks
):
    spec = parse_dockerfile_bootstrap(REPO_ROOT / task_rel)
    assert spec.base_image is not None
    assert spec.workdir == "/app/work"
    assert spec.entrypoint == expected_entrypoint
    assert spec.entrypoint_is_daemon is False
    targets = {item.target for item in spec.copies}
    assert expected_copy_targets.issubset(targets)
    if expected_symlinks:
        parsed_links = {(link.target_path, link.link_path) for link in spec.symlinks}
        for pair in expected_symlinks:
            assert pair in parsed_links


def test_parse_dockerfile_bootstrap_resolves_tests_context():
    spec = parse_dockerfile_bootstrap(REPO_ROOT / "tasks/dualbrain_harness_task_b/tests")
    assert spec.entrypoint == ("/opt/entrypoint.sh",)
    assert any(item.target == "/opt/check_runtime.py" for item in spec.copies)


def test_stage_and_apply_bootstrap_bundle_locally(tmp_path):
    env_dir = tmp_path / "task/environment"
    env_dir.mkdir(parents=True)
    target_root = tmp_path / "container_root"
    target_opt = target_root / "opt"
    target_work = target_root / "work"
    (env_dir / "hello.sh").write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\necho "$TEST_GREETING" > {target_work}/ran.txt\nexec "$@"\n'
    )
    (env_dir / "Dockerfile").write_text(
        f"FROM example/base:v1\n"
        f"ENV TEST_GREETING=hello_bootstrap\n"
        f"COPY hello.sh {target_opt}/\n"
        f"RUN chmod 755 {target_opt}/hello.sh && mkdir -p {target_work}\n"
        f"WORKDIR {target_work}\n"
        f'ENTRYPOINT ["{target_opt}/hello.sh"]\n'
    )
    spec = parse_dockerfile_bootstrap(env_dir)
    bundle = stage_bootstrap_bundle(
        spec, tmp_path / "bundle", runtime_env={"TEST_GREETING": "overridden_env"}
    )
    proc = subprocess.run(
        [sys.executable, str(bundle / "apply_bootstrap.py"), str(bundle)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (target_work / "ran.txt").read_text().strip() == "overridden_env"


# ---------------------------------------------------------------------------
# infra.remote_exec_worker (live local subprocess, no Docker)
# ---------------------------------------------------------------------------


def test_mailbox_worker_exec_transfer_timeout_and_shutdown(tmp_path):
    rpc_dir = tmp_path / "rpc"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    worker_path = stage_rpc_worker(
        rpc_dir,
        base_env={"BASE_TOKEN": "from_worker"},
        default_cwd=str(work_dir),
        network_mode="public",
        use_netns=False,
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(worker_path),
            "--rpc-dir",
            str(rpc_dir),
            "--config",
            str(rpc_dir / "worker-config.json"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    client = MailboxClient(rpc_dir, container_rpc_dir=str(rpc_dir), poll_interval=0.02)

    async def _exercise():
        ready = await client.wait_ready(timeout_sec=10.0)
        assert ready["pid"] == proc.pid

        res = await client.exec("pwd && echo $BASE_TOKEN:$EXTRA", env={"EXTRA": "hi"})
        assert res.return_code == 0
        lines = res.stdout.strip().splitlines()
        assert lines[0] == str(work_dir)
        assert lines[1] == "from_worker:hi"

        # Timeout terminates process group and returns 124.
        timed = await client.exec("sleep 30", timeout_sec=0.3)
        assert timed.return_code == 124

        # File & directory upload / download + is_dir / is_file.
        src_file = tmp_path / "upload.txt"
        src_file.write_text("payload-123")
        dst_file = work_dir / "nested/uploaded.txt"
        await client.upload_file(src_file, str(dst_file))
        assert await client.is_file(str(dst_file)) is True
        assert await client.is_dir(str(dst_file.parent)) is True
        dl_file = tmp_path / "downloaded.txt"
        await client.download_file(str(dst_file), dl_file)
        assert dl_file.read_text() == "payload-123"

        src_dir = tmp_path / "src_tree"
        (src_dir / "sub").mkdir(parents=True)
        (src_dir / "sub/a.txt").write_text("alpha")
        (src_dir / "sub/skip.log").write_text("ignored")
        dst_dir = work_dir / "copied_tree"
        await client.upload_dir(src_dir, str(dst_dir))
        dl_dir = tmp_path / "dl_tree"
        await client.download_dir(str(dst_dir), dl_dir, exclude=["*.log"])
        assert (dl_dir / "sub/a.txt").read_text() == "alpha"
        assert not (dl_dir / "sub/skip.log").exists()

    try:
        asyncio.run(_exercise())
    finally:
        client.request_shutdown()
        proc.wait(timeout=10)
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# infra.cluster_environment
# ---------------------------------------------------------------------------


def test_strip_loopback_proxies():
    cleaned = strip_loopback_proxies(
        {
            "HTTP_PROXY": "http://127.0.0.1:36268",
            "https_proxy": "http://localhost:8080",
            "http_proxy": "http://proxy.corp.example:3128",
            "NO_PROXY": "localhost,127.0.0.1",
            "KEEP": "1",
        }
    )
    assert "HTTP_PROXY" not in cleaned
    assert "https_proxy" not in cleaned
    assert cleaned["http_proxy"] == "http://proxy.corp.example:3128"
    assert cleaned["NO_PROXY"] == "localhost,127.0.0.1"
    assert cleaned["KEEP"] == "1"


def test_load_cluster_profile_yaml_and_image_rules(tmp_path, monkeypatch):
    key_yaml = tmp_path / "key.yaml"
    key_yaml.write_text("key: test-token-value\n")
    cfg = tmp_path / "cluster.yaml"
    cfg.write_text(
        f"""
storage_root: {tmp_path}
storage_claim: test-pvc
gateway:
  url: https://gw.example.invalid
  cluster_name: test-cluster
  api_key_file: {key_yaml}
  default_image_tag: default-tag
gpu_proxy:
  url: https://gpu.example.invalid
  cluster: k8s
  api_key_file: {key_yaml}
  default_image: registry.example/default:v1
images:
  - match: proteingym
    gateway_tag: pg-tag
    gpu_image: registry.example/pg:v1
"""
    )
    for var in (
        "RSI_STORAGE_ROOT",
        "RSI_STORAGE_CLAIM",
        "ENV_GATEWAY_URL",
        "ENV_GATEWAY_KEY",
        "ENV_GATEWAY_CLUSTER",
        "ENV_GATEWAY_IMAGE_TAG",
        "GPU_PROXY_URL",
        "GPU_PROXY_KEY",
        "GPU_PROXY_CLUSTER",
        "GPU_PROXY_PARTITION",
        "GPU_PROXY_IMAGE",
    ):
        monkeypatch.delenv(var, raising=False)

    profile = load_cluster_profile(ClusterSandboxOptions(cluster_config=str(cfg)))
    assert profile.storage_claim == "test-pvc"
    assert profile.gateway.url == "https://gw.example.invalid"
    assert profile.gateway.api_key == "test-token-value"
    assert profile.gpu_proxy.api_key == "test-token-value"
    assert profile.resolve_gateway_tag(task_name="proteingym_task_b", base_image=None) == "pg-tag"
    assert (
        profile.resolve_gpu_image(task_name="proteingym_task_b", base_image="pytorch")
        == "registry.example/pg:v1"
    )
    assert (
        profile.resolve_gateway_tag(task_name="dualbrain_harness_task_b", base_image="other")
        == "default-tag"
    )
    assert profile.resolve_gateway_tag(task_name="nested_slug", base_image="pg:v1") == "pg-tag"
    assert (
        profile.resolve_gpu_image(task_name="nested_slug", base_image="pg:v1")
        == "registry.example/pg:v1"
    )


def test_composed_cluster_environment_routes_cpu_and_gpu_and_records_receipts(
    tmp_path, monkeypatch
):
    storage = tmp_path / "shared"
    task_dir = storage / "fake_task"
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("FROM example/base:v1\nWORKDIR /app/work\n")
    (env_dir / "docker-compose.yaml").write_text(
        """
services:
  main:
    shm_size: 16gb
    volumes:
      - type: bind
        source: ${HB_TASK_WORK_DIR}
        target: /app/work
        read_only: false
      - type: bind
        source: ${HB_TASK_OUTPUT_DIR}
        target: /app/output
        read_only: false
"""
    )

    key_yaml = tmp_path / "key.yaml"
    key_yaml.write_text("key: secret-key\n")
    cluster_cfg = tmp_path / "cluster.yaml"
    cluster_cfg.write_text(
        f"""
storage_root: {storage}
storage_claim: shared-pvc
gateway:
  url: https://gw.example.invalid
  cluster_name: c1
  api_key_file: {key_yaml}
  default_image_tag: base-tag
gpu_proxy:
  url: https://gpu.example.invalid
  cluster: k8s
  api_key_file: {key_yaml}
  default_image: registry.example/gpu:v1
"""
    )

    events: list[tuple[str, dict]] = []

    def fake_gw_create(self, **kwargs):
        events.append(("gateway_create", kwargs))
        return ProvisionedResource(
            driver="gateway",
            resource_id="env-123",
            image_id="registry.example/base:v1",
            endpoint=self.config.url,
            cluster="c1",
            pod_name="pod-1",
            node_name="node-1",
            env_url="https://gw.example.invalid/sbox/env-123",
        )

    def fake_gw_delete(self, env_id):
        events.append(("gateway_delete", {"env_id": env_id}))

    def fake_gpu_submit(self, **kwargs):
        events.append(("gpu_submit", kwargs))
        return ProvisionedResource(
            driver="gpu-proxy",
            resource_id="gpj-456",
            image_id=kwargs["image"],
            endpoint=self.config.url,
            cluster="k8s",
        )

    def fake_gpu_stop(self, job_id):
        events.append(("gpu_stop", {"job_id": job_id}))

    async def fake_wait_ready(self, timeout_sec=600.0):
        return {
            "pid": 42,
            "interfaces": ["lo"],
            "network_mode": "no-network",
        }

    async def fake_mailbox_exec(self, command, **kwargs):
        from harbor.environments.base import ExecResult

        events.append(("exec", {"command": command}))
        return ExecResult(return_code=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(EnvGatewayProvisioner, "create", fake_gw_create)
    monkeypatch.setattr(EnvGatewayProvisioner, "delete", fake_gw_delete)
    monkeypatch.setattr(EnvGatewayProvisioner, "ping", lambda self, url: True)
    monkeypatch.setattr(GpuProxyProvisioner, "submit", fake_gpu_submit)
    monkeypatch.setattr(GpuProxyProvisioner, "stop", fake_gpu_stop)
    monkeypatch.setattr(GpuProxyProvisioner, "check_liveness", lambda self, jid: None)
    monkeypatch.setattr(MailboxClient, "wait_ready", fake_wait_ready)
    monkeypatch.setattr(MailboxClient, "exec", fake_mailbox_exec)

    class DummyMixin:
        USES_EXTERNAL_TASK_SOURCES = False

        async def _check_runtime(self, report_dir):
            (report_dir / "checked.txt").write_text("yes\n")

    composed_cls = compose_task_environment(DummyMixin, ClusterSandboxEnvironment)

    # 1. CPU phase routes to gateway
    cpu_trial = TrialPaths(storage / "trials/cpu_trial")
    cpu_trial.mkdir()
    cpu_env = composed_cls(
        environment_dir=env_dir,
        environment_name="fake_task",
        session_id="cpu-sess",
        trial_paths=cpu_trial,
        task_env_config=EnvironmentConfig(cpus=4, memory_mb=8192, gpus=0),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        cluster_config=str(cluster_cfg),
        keepalive_interval_sec=300.0,
    )

    # 2. GPU phase routes to gpu-proxy and enforces no-network + shm_size
    gpu_trial = TrialPaths(storage / "trials/gpu_trial")
    gpu_trial.mkdir()
    gpu_env = composed_cls(
        environment_dir=env_dir,
        environment_name="fake_task",
        session_id="gpu-sess",
        trial_paths=gpu_trial,
        task_env_config=EnvironmentConfig(cpus=12, memory_mb=153600, gpus=1),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        cluster_config=str(cluster_cfg),
    )

    async def _run_both():
        await cpu_env.start()
        assert (cpu_trial.trial_dir / "environment/research/sandbox-lease.json").is_file()
        await cpu_env.stop(delete=True)

        await gpu_env.start()
        await gpu_env.set_network_policy(
            NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["api.example.com"])
        )
        policy_doc = json.loads(
            (gpu_trial.trial_dir / "environment/research/policy/network-policy.json").read_text()
        )
        assert policy_doc == {
            "network_mode": "allowlist",
            "allowed_hosts": ["api.example.com"],
        }
        await gpu_env.stop(delete=True)

    asyncio.run(_run_both())

    # Verify gateway call & receipt
    gw_creates = [payload for kind, payload in events if kind == "gateway_create"]
    assert len(gw_creates) == 1
    assert gw_creates[0]["image_tag"] == "base-tag"
    cpu_receipt = read_runtime_receipt(cpu_trial.trial_dir, "research")
    assert cpu_receipt["backend"] == "cluster-gateway"
    assert cpu_receipt["metadata"]["resource_id"] == "env-123"
    assert any(kind == "gateway_delete" for kind, _ in events)

    # Verify gpu-proxy call & receipt
    gpu_submits = [payload for kind, payload in events if kind == "gpu_submit"]
    assert len(gpu_submits) == 1
    assert gpu_submits[0]["gpus"] == 1
    assert gpu_submits[0]["shm_gb"] == 16
    assert gpu_submits[0]["image"] == "registry.example/gpu:v1"
    gpu_receipt = read_runtime_receipt(gpu_trial.trial_dir, "research")
    assert gpu_receipt["backend"] == "cluster-gpu-proxy"
    assert gpu_receipt["network_mode"] == "none"
    assert gpu_receipt["shm_size_mb"] == 16384.0
    assert any(kind == "gpu_stop" for kind, _ in events)


# ---------------------------------------------------------------------------
# P1-3: ProteinGym, DualBrain-N, Terminus2OPT cluster integrations
# ---------------------------------------------------------------------------


def test_proteingym_cluster_inference_mounts_only_four_dirs_and_writes_receipt(
    tmp_path, monkeypatch
):
    from infra.cluster_environment import ClusterProfile, GpuProxyConfig
    from tasks.proteingym_common import inference

    storage = tmp_path / "shared"
    run_dir = storage / "trial/inference"
    models = storage / "models"
    submission = storage / "submission"
    hidden_dir = storage / "hidden"
    for d in (run_dir, models, submission, hidden_dir):
        d.mkdir(parents=True)
    hidden_inputs = hidden_dir / inference.INPUT_NAME
    hidden_inputs.write_bytes(b"parquet-inputs")
    (hidden_dir / "hidden_labels.parquet").write_bytes(b"secret-labels")
    (submission / "predict.py").write_text("print('ok')\n")

    submitted: list[dict] = []
    stopped: list[str] = []

    def fake_submit(self, **kwargs):
        submitted.append(kwargs)
        # Simulate container writing predictions.parquet into the mounted /out dir
        for vol in kwargs["volumes"]:
            src, target, _mode = vol.split(":")
            if target == inference.CONTAINER_OUTPUT:
                (Path(src) / inference.PREDICTIONS).write_bytes(b"preds")
        return ProvisionedResource(
            driver="gpu-proxy",
            resource_id="gpj-pg-1",
            image_id=kwargs["image"],
            endpoint=self.config.url,
            cluster="k8s",
        )

    def fake_http_json(method, url, **kwargs):
        if url.endswith("/drain"):
            return 200, {"job": {"status": "Succeeded"}}
        return 200, {}

    monkeypatch.setattr(GpuProxyProvisioner, "submit", fake_submit)
    monkeypatch.setattr(GpuProxyProvisioner, "get_logs", lambda self, jid, lines=2000: "done\n")
    monkeypatch.setattr(GpuProxyProvisioner, "stop", lambda self, jid: stopped.append(jid))
    monkeypatch.setattr("infra.cluster_environment._http_json", fake_http_json)

    profile = ClusterProfile(
        storage_root=str(storage),
        gpu_proxy=GpuProxyConfig(url="https://gpu.example.invalid", api_key="tok", cluster="k8s"),
    )
    receipt = asyncio.run(
        inference.run_cluster(
            run_dir=run_dir,
            hidden_inputs=hidden_inputs,
            image="registry.example/proteingym:v1",
            models_dir=models,
            submission_dir=submission,
            profile=profile,
            gpus=1,
            cpus=12,
            memory_mb=102400,
            budget_seconds=600.0,
            session="pg-sess",
        )
    )
    assert receipt["status"] == "completed"
    assert receipt["network"] == "none"
    assert receipt["predictions_present"] is True
    assert receipt["cleanup"]["confirmed"] is True
    assert stopped == ["gpj-pg-1"]
    assert len(submitted) == 1
    assert "unshare -rn" in submitted[0]["worker_command"]
    mount_targets = {v.split(":")[1] for v in submitted[0]["volumes"]}
    assert mount_targets == {"/input", "/opt/esm", "/app/output", "/out"}
    assert all("hidden_labels" not in v for v in submitted[0]["volumes"])


def test_dualbrain_n_gateway_site_manager_mailbox_and_isolation(tmp_path, monkeypatch):
    from infra.cluster_environment import ClusterProfile, GatewayConfig, ImageRule
    from tasks.dualbrain_harness_task_n.gateway_sites import GatewaySiteManager

    catalog = {
        "sites": {
            "shopping": {"port": 80, "base_port": 7770},
            "reddit": {"port": 80, "base_port": 9999},
        }
    }
    profile = ClusterProfile(
        gateway=GatewayConfig(url="https://gw.example.invalid", cluster_name="c1", api_key="tok"),
        images=(
            ImageRule(match="webarena-verified-shopping", gateway_tag="shop-tag"),
            ImageRule(match="webarena-verified-reddit", gateway_tag="reddit-tag"),
        ),
    )

    deleted: list[str] = []

    def fake_http_json(method, url, **kwargs):
        if method == "POST" and url.endswith("/envs"):
            tag = kwargs["body"]["image_tag"]
            return 200, {
                "env": {
                    "env_id": f"pod-{tag}",
                    "status": "ready",
                    "url": f"https://pod.example.invalid/{tag}",
                }
            }
        if method == "GET" and "/envs/" in url:
            env_id = url.rsplit("/", 1)[-1]
            return 200, {"status": "ready", "url": f"https://pod.example.invalid/{env_id}"}
        if method == "POST" and url.endswith("/exec"):
            cmd = kwargs["body"]["command"]
            if "test -x" in cmd:
                return 200, {"return_code": 0, "stdout": "/custom-entrypoint.sh\n"}
            if "curl -s" in cmd:
                return 200, {"return_code": 0, "stdout": "200"}
            if "hostname -i" in cmd:
                return 200, {"return_code": 0, "stdout": "10.42.0.55\n"}
            if "env-ctrl init" in cmd:
                return 200, {"return_code": 0, "stdout": "[OK] initialized\n"}
            return 200, {"return_code": 0, "stdout": "started\n"}
        if method == "DELETE":
            deleted.append(url.rsplit("/", 1)[-1])
            return 200, {"ok": True, "deleted": True}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    monkeypatch.setattr("tasks.dualbrain_harness_task_n.gateway_sites._http_json", fake_http_json)
    monkeypatch.setattr(EnvGatewayProvisioner, "delete", lambda self, eid: deleted.append(eid))

    mgr = GatewaySiteManager(tmp_path / "trial", "research", catalog, profile=profile)
    try:
        assert mgr.dispatch({"action": "ready"})["backend"] == "gateway"
        with pytest.raises(ValueError, match="not allowed"):
            mgr.dispatch({"action": "reset", "instance": 30, "sites": ["shopping"]})
        started = mgr.dispatch({"action": "reset", "instance": 0, "sites": ["shopping"]})
        assert started["sites"]["shopping"]["pod_ip"] == "10.42.0.55"
        targets = json.loads(mgr.targets_path.read_text())
        assert targets == {"7770": ["10.42.0.55", 80]}
    finally:
        mgr.close()
    assert "pod-shop-tag" in deleted


def test_terminus2opt_model_gateway_mailbox_roundtrip(tmp_path):
    from http.server import BaseHTTPRequestHandler
    import socketserver
    import threading
    import urllib.request

    from tasks.terminus2opt_common.model_gateway import ModelGrant, model_gateway_mailbox
    from tasks.terminus2opt_common.trial_worker import _local_model_url_mailbox

    received: list[dict] = []

    class FakeUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            received.append(body)
            resp = json.dumps(
                {
                    "id": "cmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeUpstream) as upstream:
        port = upstream.server_address[1]
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            grant = ModelGrant("gpt-test", reasoning_effort="high", max_requests=2)
            mailbox_dir = tmp_path / "mailbox"
            with (
                model_gateway_mailbox(
                    mailbox_dir, grant, f"http://127.0.0.1:{port}", "secret-upstream-key"
                ),
                _local_model_url_mailbox(str(mailbox_dir)) as local_v1,
            ):
                req = urllib.request.Request(
                    f"{local_v1}/chat/completions",
                    data=json.dumps({"model": "gpt-test", "messages": []}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode())
                assert payload["id"] == "cmpl-1"
                assert received[0]["reasoning_effort"] == "high"
                summary = grant.summary()
                assert summary["requests"] == 1
                assert summary["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
        finally:
            upstream.shutdown()
            thread.join(timeout=5)


def test_host_egress_relay_roundtrip_and_dynamic_policy(tmp_path):
    """HostEgressRelay bridges HTTP/CONNECT over shared storage and enforces live policy."""
    from http.server import BaseHTTPRequestHandler
    import socketserver
    import threading
    import urllib.error
    import urllib.request

    from infra.remote_exec_worker import HostEgressRelay

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = f"hello:{self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    rpc_dir = tmp_path / "rpc"
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), TargetHandler) as server:
        target_port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        stage_rpc_worker(
            rpc_dir,
            default_cwd=str(tmp_path),
            network_mode="public",
            allowed_hosts=["127.0.0.1"],
            use_netns=False,
            use_egress_proxy=False,
            egress_mode="host",
        )
        relay = HostEgressRelay(rpc_dir, network_mode="allowlist", allowed_hosts=["127.0.0.1"])
        relay.start()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(rpc_dir / "worker.py"),
                "--rpc-dir",
                str(rpc_dir),
                "--config",
                str(rpc_dir / "worker-config.json"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        client = MailboxClient(rpc_dir, str(rpc_dir))
        try:
            ready = asyncio.run(client.wait_ready(timeout_sec=10.0))
            proxy_port = ready["allowlist_proxy_port"]
            assert isinstance(proxy_port, int) and proxy_port > 0

            def _via_proxy(url: str) -> tuple[int, bytes]:
                # Force urllib through the proxy even for loopback targets.
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})
                )
                req = urllib.request.Request(url)
                req.set_proxy(f"127.0.0.1:{proxy_port}", "http")
                with opener.open(req, timeout=10) as resp:
                    return resp.status, resp.read()

            # Allowed host succeeds through shared-FS relay
            status, body = _via_proxy(f"http://127.0.0.1:{target_port}/ping")
            assert status == 200
            assert body == b"hello:/ping"

            # Non-allowlisted host is rejected on the trusted host with 403
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _via_proxy("http://blocked.invalid/test")
            assert exc_info.value.code == 403

            # Dynamic policy tightening to no-network blocks previously allowed host immediately
            relay.set_policy("no-network", ())
            with pytest.raises(urllib.error.HTTPError) as exc_info2:
                _via_proxy(f"http://127.0.0.1:{target_port}/ping")
            assert exc_info2.value.code == 403

            # Public mode still refuses loopback SSRF unless explicitly allowlisted
            relay.set_policy("public", ())
            with pytest.raises(urllib.error.HTTPError) as exc_info3:
                _via_proxy(f"http://127.0.0.1:{target_port}/ping")
            assert exc_info3.value.code == 403
        finally:
            client.request_shutdown()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            relay.stop()
            server.shutdown()
            server_thread.join(timeout=5)


def test_ensure_writable_mount_permissions_handles_readonly_roots_for_userns(tmp_path):
    """Read-only asset roots owned by host UID gain o+rx for `unshare -rn`, excluding
    credentials."""
    from infra.remote_mounts import ensure_writable_mount_permissions

    rw_dir = tmp_path / "rw"
    ro_asset = tmp_path / "asset"
    ro_creds = tmp_path / "creds"
    for d in (rw_dir, ro_asset, ro_creds):
        d.mkdir()
        d.chmod(0o700)

    mounts = [
        RuntimeMount(source=str(rw_dir), target="/app/work", read_only=False),
        RuntimeMount(source=str(ro_asset), target="/opt/datasets", read_only=True),
        RuntimeMount(source=str(ro_creds), target="/run/hb-credentials", read_only=True),
    ]
    ensure_writable_mount_permissions(mounts, include_readonly_roots=True)
    assert (rw_dir.stat().st_mode & 0o777) == 0o777
    assert (ro_asset.stat().st_mode & 0o005) == 0o005
    assert (ro_creds.stat().st_mode & 0o777) == 0o700


def test_cluster_environment_defaults_auto_mounting_true(tmp_path):
    """ClusterSandboxEnvironment preserves auto_mounting=True matching DockerEnvironment."""
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    trial_dir = tmp_path / "trial"
    trial_paths = TrialPaths(trial_dir)
    trial_paths.mkdir()

    env = ClusterSandboxEnvironment(
        environment_dir=env_dir,
        environment_name="auto-mount-check",
        session_id="sess-1",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=2048),
    )
    assert env.auto_mounting is True
    targets = {entry["target"] for entry in env._host_mounts}
    assert "/logs/verifier" in targets
    assert "/logs/agent" in targets


def test_local_forward_proxy_in_public_mode_without_mutating_env(tmp_path):
    """Explicit local_proxy_port exposes a loopback HTTP/CONNECT proxy without setting
    HTTP_PROXY."""
    from http.server import BaseHTTPRequestHandler
    import socket
    import socketserver
    import threading
    import urllib.request

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = f"ok:{self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        chosen_port = probe.getsockname()[1]

    rpc_dir = tmp_path / "rpc"
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), TargetHandler) as server:
        target_port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        stage_rpc_worker(
            rpc_dir,
            default_cwd=str(tmp_path),
            network_mode="public",
            use_netns=False,
            use_egress_proxy=False,
            egress_mode="none",
            local_proxy_port=chosen_port,
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(rpc_dir / "worker.py"),
                "--rpc-dir",
                str(rpc_dir),
                "--config",
                str(rpc_dir / "worker-config.json"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        client = MailboxClient(rpc_dir, str(rpc_dir))
        try:
            ready = asyncio.run(client.wait_ready(timeout_sec=10.0))
            assert ready["local_proxy_port"] == chosen_port
            assert ready["allowlist_proxy_port"] is None

            # Exec environment must NOT have HTTP_PROXY forced when egress_mode == "none".
            env_res = asyncio.run(
                client.exec(
                    "python3 -c \"import os; print(os.environ.get('HTTP_PROXY', 'UNSET'))\"",
                    env={"HTTP_PROXY": None, "HTTPS_PROXY": None},
                )
            )
            assert env_res.return_code == 0
            assert env_res.stdout.strip() == "UNSET"

            # Explicit proxy call works against the loopback forward proxy.
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{chosen_port}"})
            )
            req = urllib.request.Request(f"http://127.0.0.1:{target_port}/jev")
            req.set_proxy(f"127.0.0.1:{chosen_port}", "http")
            with opener.open(req, timeout=10) as resp:
                assert resp.status == 200
                assert resp.read() == b"ok:/jev"
        finally:
            client.request_shutdown()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            server.shutdown()
            server_thread.join(timeout=5)


def test_terminus2opt_plan_workspace_mounts_handles_reserved_overlap(tmp_path):
    """When target_workdir overlaps a reserved path (e.g. /app vs /app/results), split cleanly."""
    from tasks.terminus2opt_common.cluster_runner import _plan_workspace_mounts

    ws = tmp_path / "workspace"
    (ws / "data").mkdir(parents=True)
    (ws / "data" / "cohort.csv").write_text("x,y\n1,2\n")
    (ws / "answer.txt").write_text("")
    (ws / "trace.md").write_text("")

    # Non-conflicting target mounts workspace directly with no prep command.
    direct_mounts, direct_prep = _plan_workspace_mounts(
        ws, "/workspace", ("/app/results",), files_staging_dir=tmp_path / "files1"
    )
    assert direct_prep == ""
    assert len(direct_mounts) == 1
    assert direct_mounts[0].target == "/workspace"

    # Conflicting /app splits non-conflicting /app/data directly and stages top-level files.
    split_mounts, split_prep = _plan_workspace_mounts(
        ws,
        "/app",
        ("/app/results", "/var/run/gateway-reserved"),
        files_staging_dir=tmp_path / "files2",
    )
    targets = {m.target: m for m in split_mounts}
    assert "/app" not in targets
    assert "/app/data" in targets
    assert targets["/app/data"].source == str(ws / "data")
    assert targets["/app/data"].read_only is False
    assert "/meta-workspace-files" in targets
    assert targets["/meta-workspace-files"].read_only is True
    assert (tmp_path / "files2" / "answer.txt").is_file()
    assert (tmp_path / "files2" / "trace.md").is_file()
    assert "cp -a /meta-workspace-files/. /app/" in split_prep

    # Resulting mounts pass normalize_remote_mounts without conflict.
    normalized = normalize_remote_mounts(
        split_mounts,
        storage_root=str(tmp_path),
        staging_dir=tmp_path / "staged",
        reserved_targets=("/app/results", "/var/run/gateway-reserved"),
    )
    assert {m.target for m in normalized} == {"/app/data", "/meta-workspace-files"}


def test_worker_host_readable_dirs_relaxes_0600_files(tmp_path):
    """Files created with 0600 inside configured host-readable log dirs gain o+r after exec."""
    rpc_dir = tmp_path / "rpc"
    log_dir = tmp_path / "logs_agent"
    log_dir.mkdir()
    stage_rpc_worker(
        rpc_dir,
        default_cwd=str(tmp_path),
        network_mode="public",
        use_netns=False,
        use_egress_proxy=False,
        host_readable_dirs=[str(log_dir)],
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(rpc_dir / "worker.py"),
            "--rpc-dir",
            str(rpc_dir),
            "--config",
            str(rpc_dir / "worker-config.json"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    client = MailboxClient(rpc_dir, str(rpc_dir))
    try:
        asyncio.run(client.wait_ready(timeout_sec=10.0))
        secret_file = log_dir / "sessions" / "run.jsonl"
        res = asyncio.run(
            client.exec(
                f"mkdir -m 700 -p {secret_file.parent} && "
                f"python3 -c \"import os; fd=os.open('{secret_file}', os.O_CREAT|os.O_WRONLY, 0o600); "
                "os.write(fd, b'ok'); os.close(fd)\""
            )
        )
        assert res.return_code == 0
        assert (secret_file.parent.stat().st_mode & 0o005) == 0o005
        assert (secret_file.stat().st_mode & 0o004) == 0o004
    finally:
        client.request_shutdown()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_terminus2opt_regrade_harness_routes_to_cluster_runner(tmp_path, monkeypatch):
    """regrade_harness with cluster_profile uses cluster validation/runner and skips Docker."""
    from types import SimpleNamespace

    from infra.cluster_environment import ClusterProfile, GatewayConfig
    from tasks.terminus2opt_common import cluster_runner, regrading as reg_mod
    from tasks.terminus2opt_task_b.spec import SPEC

    harness_dir = tmp_path / "cand"
    harness_dir.mkdir()
    (harness_dir / "harness.py").write_text("# modified candidate\nclass AgentHarness: pass\n")
    out_dir = tmp_path / "regrade_out"
    called: list[str] = []

    monkeypatch.setattr(reg_mod, "verify_prepared_assets", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        reg_mod,
        "resolve_service_endpoints",
        lambda *_a, **_kw: SimpleNamespace(
            target_base_url="https://example.invalid/v1",
            target_api_key="k",
            judge_base_url="https://example.invalid/v1",
            judge_api_key="k",
        ),
    )
    monkeypatch.setattr(reg_mod, "static_validate_candidate", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        reg_mod,
        "validate_in_container",
        lambda *_a, **_kw: pytest.fail("Docker validate must not be called in cluster mode"),
    )
    monkeypatch.setattr(
        cluster_runner,
        "validate_in_cluster",
        lambda spec, cand, profile, **kw: called.append("validate_in_cluster"),
    )
    fake_runner = object()
    monkeypatch.setattr(
        cluster_runner,
        "make_cluster_trial_runner",
        lambda profile, **kw: fake_runner,
    )

    def fake_run_batch(spec, **kwargs):
        assert kwargs["trial_runner"] is fake_runner
        called.append("run_batch")
        cases = kwargs["cases"]
        repeats = kwargs["repeats"]
        rows = [
            {"case_id": c, "repetition": r, "status": "scored", "score": 1.0}
            for r in range(1, repeats + 1)
            for c in cases
        ]
        return {v: rows for v in kwargs["versions"]}

    monkeypatch.setattr(reg_mod, "run_batch", fake_run_batch)
    profile = ClusterProfile(
        storage_root=str(tmp_path),
        storage_claim="claim",
        gateway=GatewayConfig(url="https://gw.example.invalid"),
    )
    report = reg_mod.regrade_harness(
        SPEC,
        harness_dir=harness_dir,
        output_dir=out_dir,
        assets_dir=tmp_path,
        network="10.248.0.0/20",
        concurrency=2,
        cases=["hb017"],
        repeats=1,
        cluster_profile=profile,
        target_worker_venv=tmp_path / "venv",
    )
    assert called == ["validate_in_cluster", "run_batch"]
    assert report["status"] == "completed"
    assert (out_dir / "reward.json").is_file()


def test_terminus2opt_model_gateway_mailbox_clears_stale_requests(tmp_path):
    """Reusing a trial mailbox_dir clears stale req/*.json instead of replaying prior attempts."""
    import base64
    from http.server import BaseHTTPRequestHandler
    import socketserver
    import threading
    import time

    from tasks.terminus2opt_common.model_gateway import ModelGrant, model_gateway_mailbox

    received: list[dict] = []

    class FakeUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(size)))
            resp = b'{"id":"cmpl-stale","choices":[],"usage":{}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    mailbox_dir = tmp_path / "model-mailbox"
    (mailbox_dir / "req").mkdir(parents=True)
    (mailbox_dir / "req" / "stale-req.json").write_text(
        json.dumps(
            {
                "id": "stale-req",
                "path": "/v1/chat/completions",
                "body_b64": base64.b64encode(b'{"model":"gpt-test","messages":[]}').decode(),
            }
        )
    )

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeUpstream) as upstream:
        port = upstream.server_address[1]
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            grant = ModelGrant("gpt-test", max_requests=5)
            with model_gateway_mailbox(mailbox_dir, grant, f"http://127.0.0.1:{port}", "secret"):
                time.sleep(0.2)
            assert received == []
            assert grant.summary()["requests"] == 0
        finally:
            upstream.shutdown()
            thread.join(timeout=5)


def test_terminus2opt_model_gateway_buffers_upstream_sse_for_non_streaming_clients(tmp_path):
    """Non-streaming /chat/completions clients transparently stream upstream to avoid 504
    timeouts."""
    from http.server import BaseHTTPRequestHandler
    import socketserver
    import threading
    import urllib.request

    from tasks.terminus2opt_common.model_gateway import ModelGrant, model_gateway_mailbox
    from tasks.terminus2opt_common.trial_worker import _local_model_url_mailbox

    received: list[dict] = []

    class StreamingUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            received.append(body)
            chunks = [
                {
                    "id": "chatcmpl-sse-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "system_fingerprint": "vllm-test",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-sse-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning": "Step 1. "},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-sse-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning": "Step 2.", "content": "Hello"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-sse-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": " world"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "chatcmpl-sse-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                },
            ]
            payload = (
                "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), StreamingUpstream) as upstream:
        port = upstream.server_address[1]
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            grant = ModelGrant("glm-5.3-flash", reasoning_effort="max", max_requests=3)
            mailbox_dir = tmp_path / "mailbox"
            with (
                model_gateway_mailbox(mailbox_dir, grant, f"http://127.0.0.1:{port}", "secret-key"),
                _local_model_url_mailbox(str(mailbox_dir)) as local_v1,
            ):
                req = urllib.request.Request(
                    f"{local_v1}/chat/completions",
                    data=json.dumps({"model": "glm-5.3-flash", "messages": []}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=15) as resp:
                    assert "application/json" in resp.headers.get("Content-Type", "")
                    result = json.loads(resp.read().decode())
                assert received[0]["stream"] is True
                assert received[0]["stream_options"] == {"include_usage": True}
                assert result["id"] == "chatcmpl-sse-1"
                assert result["object"] == "chat.completion"
                assert result["system_fingerprint"] == "vllm-test"
                choice = result["choices"][0]
                assert choice["finish_reason"] == "stop"
                assert choice["message"]["role"] == "assistant"
                assert choice["message"]["content"] == "Hello world"
                assert choice["message"]["reasoning"] == "Step 1. Step 2."
                assert result["usage"]["total_tokens"] == 155
                assert grant.summary()["usage"] == {
                    "prompt_tokens": 120,
                    "completion_tokens": 35,
                    "total_tokens": 155,
                }
        finally:
            upstream.shutdown()
            thread.join(timeout=5)


def test_terminus2opt_model_gateway_falls_back_when_upstream_rejects_stream_options(tmp_path):
    """Upstreams rejecting stream_options with HTTP 400 fall back cleanly without counting
    outage."""
    from http.server import BaseHTTPRequestHandler
    import socketserver
    import threading
    import urllib.request

    from tasks.terminus2opt_common.model_gateway import ModelGrant, model_gateway_mailbox
    from tasks.terminus2opt_common.trial_worker import _local_model_url_mailbox

    received: list[dict] = []

    class StrictNonStreamUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            received.append(body)
            if "stream_options" in body:
                err = json.dumps(
                    {"error": {"message": "Unknown parameter: stream_options"}}
                ).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            resp = json.dumps(
                {
                    "id": "cmpl-fallback",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), StrictNonStreamUpstream) as upstream:
        port = upstream.server_address[1]
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            grant = ModelGrant("gpt-test", max_requests=2)
            mailbox_dir = tmp_path / "mailbox"
            with (
                model_gateway_mailbox(mailbox_dir, grant, f"http://127.0.0.1:{port}", "secret"),
                _local_model_url_mailbox(str(mailbox_dir)) as local_v1,
            ):
                req = urllib.request.Request(
                    f"{local_v1}/chat/completions",
                    data=json.dumps({"model": "gpt-test", "messages": []}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=15) as resp:
                    result = json.loads(resp.read().decode())
                assert len(received) == 2
                assert received[0]["stream"] is True
                assert not received[1].get("stream")
                assert "stream_options" not in received[1]
                assert result["id"] == "cmpl-fallback"
                assert grant.summary()["outage_wall_sec"] == 0.0
                assert grant.summary()["requests"] == 1
        finally:
            upstream.shutdown()
            thread.join(timeout=5)


def test_reassemble_chat_completion_sse_tool_calls_and_truncation():
    """SSE reassembly merges tool calls cleanly and rejects truncated streams."""
    import http.client
    import pytest

    from tasks.terminus2opt_common.model_gateway import reassemble_chat_completion_sse

    lines = [
        b'data: {"id":"c1","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"run","arguments":"{\\"a\\":"}}]},"finish_reason":null}]}\n',
        b'data: {"id":"c1","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}\n',
        b"data: [DONE]\n",
    ]
    out = reassemble_chat_completion_sse(lines)
    msg = out["choices"][0]["message"]
    assert msg["content"] is None
    assert msg["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "run", "arguments": '{"a":1}'}}
    ]
    assert out["choices"][0]["finish_reason"] == "tool_calls"

    truncated = [
        b'data: {"id":"c2","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}\n',
    ]
    with pytest.raises(http.client.IncompleteRead):
        reassemble_chat_completion_sse(truncated)


def test_cluster_defaults_avoid_internal_environment_bindings(monkeypatch):
    """Portable defaults omit site-specific storage types, reserved paths, keys, and mirrors."""
    from infra.cluster_environment import GatewayConfig, load_cluster_profile
    from tasks.dualbrain_harness_task_n.environment import CUATaskMixin

    for var in (
        "RSI_CLUSTER_CONFIG",
        "RSI_STORAGE_ROOT",
        "RSI_STORAGE_CLAIM",
        "ENV_GATEWAY_URL",
        "ENV_GATEWAY_KEY",
        "ENV_GATEWAY_CLUSTER",
        "ENV_GATEWAY_IMAGE_TAG",
        "GPU_PROXY_URL",
        "GPU_PROXY_KEY",
        "GPU_PROXY_CLUSTER",
        "GPU_PROXY_PARTITION",
        "GPU_PROXY_IMAGE",
        "RSI_SANDBOX_API_KEY",
        "RSI_GPU_PROXY_KEY",
        "CRG_GATEWAY_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CRG_GATEWAY_KEY", "should-be-ignored")
    monkeypatch.setenv("RSI_SANDBOX_API_KEY", "should-be-ignored")
    monkeypatch.setenv("RSI_GPU_PROXY_KEY", "should-be-ignored")

    cfg = GatewayConfig()
    assert cfg.mount_type == "pvc"
    assert cfg.reserved_mounts == ("/app/results",)

    profile = load_cluster_profile()
    assert profile.gateway.mount_type == "pvc"
    assert profile.gateway.reserved_mounts == ("/app/results",)
    assert profile.gateway.api_key == ""
    assert profile.gpu_proxy.api_key == ""

    monkeypatch.setenv("ENV_GATEWAY_KEY", "gw-tok")
    monkeypatch.setenv("GPU_PROXY_KEY", "gpu-tok")
    monkeypatch.setenv("RSI_STORAGE_ROOT", "/shared")
    profile_env = load_cluster_profile()
    assert profile_env.gateway.api_key == "gw-tok"
    assert profile_env.gpu_proxy.api_key == "gpu-tok"
    assert profile_env.storage_root == "/shared"

    class _DummyCUA(CUATaskMixin):
        def _resolved_site_backend(self) -> str:
            return "gateway"

    cmds = _DummyCUA._phase_bootstrap_extra_commands(_DummyCUA.__new__(_DummyCUA))
    joined = "\n".join(cmds)
    assert "APT_MIRROR" in joined
    assert "tsinghua" not in joined
    assert "tuna" not in joined


def test_worker_netns_identity_id_map_helper_and_fallback(tmp_path):
    """Multi-UID netns helper maps full 0..65535 when permitted and falls back to single-UID."""
    import importlib.util

    rpc_dir = tmp_path / "rpc"
    stage_rpc_worker(rpc_dir, default_cwd=str(tmp_path), network_mode="no-network", use_netns=True)
    spec = importlib.util.spec_from_file_location("staged_worker", rpc_dir / "worker.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Full container range should map 0..65535 (or larger capped identity range)
    assert mod._identity_map_count("0 0 4294967295\n") >= 65536
    assert mod._identity_map_count("0 1000 1\n") == 1
    assert mod._identity_map_count("") == 1

    # Simulated root-container /proc/<pid> accepts 1:1 multi-UID mapping without touching setgroups
    proc_ok = tmp_path / "proc_ok"
    proc_ok.mkdir()
    (proc_ok / "uid_map").write_text("", encoding="utf-8")
    (proc_ok / "gid_map").write_text("", encoding="utf-8")
    (proc_ok / "setgroups").write_text("allow\n", encoding="utf-8")
    mapped = mod._write_child_id_maps(
        proc_ok,
        uid_range=65536,
        gid_range=65536,
        fallback_uid=0,
        fallback_gid=0,
    )
    assert mapped == "identity"
    assert (proc_ok / "uid_map").read_text(encoding="utf-8") == "0 0 65536\n"
    assert (proc_ok / "gid_map").read_text(encoding="utf-8") == "0 0 65536\n"
    assert (proc_ok / "setgroups").read_text(encoding="utf-8") == "allow\n"

    # Simulated unprivileged host (uid_range=1) writes setgroups=deny + single-UID map
    proc_unpriv = tmp_path / "proc_unpriv"
    proc_unpriv.mkdir()
    mapped_unpriv = mod._write_child_id_maps(
        proc_unpriv,
        uid_range=1,
        gid_range=1,
        fallback_uid=1000,
        fallback_gid=1000,
    )
    assert mapped_unpriv == "single"
    assert (proc_unpriv / "setgroups").read_text(encoding="utf-8") == "deny\n"
    assert (proc_unpriv / "uid_map").read_text(encoding="utf-8") == "0 1000 1\n"
    assert (proc_unpriv / "gid_map").read_text(encoding="utf-8") == "0 1000 1\n"


def test_worker_reaps_orphaned_grandchild_zombies(tmp_path):
    """Remote worker subreaper must reap orphaned grandchildren even when PID 1 does not reap."""
    if sys.platform != "linux":
        pytest.skip("PR_SET_CHILD_SUBREAPER is Linux-specific")

    rpc_dir = tmp_path / "rpc"
    stage_rpc_worker(rpc_dir, default_cwd=str(tmp_path), network_mode="public", use_netns=False)

    # Outer harness simulates a container PID 1 (e.g. bash) that becomes a subreaper without
    # reaping adopted children while running. Without a subreaper inside worker.py, an orphaned
    # grandchild is reparented to this harness and stays in state 'Z' (zombie), causing tools such
    # as psutil.wait_procs to treat stopped servers as still alive.
    harness = tmp_path / "non_reaping_pid1.py"
    harness.write_text(
        "\n".join(
            [
                "import asyncio, ctypes, os, subprocess, sys, time",
                "from pathlib import Path",
                "sys.path.insert(0, str(Path.cwd()))",
                "from infra.remote_exec_worker import MailboxClient",
                "libc = ctypes.CDLL(None, use_errno=True)",
                "assert libc.prctl(36, 1, 0, 0, 0) == 0",
                "rpc_dir = Path(sys.argv[1])",
                "worker = subprocess.Popen([",
                "    sys.executable, '-u', str(rpc_dir / 'worker.py'),",
                "    '--rpc-dir', str(rpc_dir),",
                "    '--config', str(rpc_dir / 'worker-config.json'),",
                "])",
                "async def run():",
                "    client = MailboxClient(rpc_dir, str(rpc_dir))",
                "    await client.wait_ready(timeout_sec=10.0)",
                "    spawn_cmd = (",
                "        'python3 -c \"import subprocess, sys; '",
                "        'c = subprocess.Popen([sys.executable, \\'-c\\', \\'import time; time.sleep(0.15)\\'], '",
                "        'stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); '",
                "        'print(c.pid, flush=True)\"'",
                "    )",
                "    res = await client.exec(spawn_cmd, cwd=str(rpc_dir), timeout_sec=15)",
                "    assert res.return_code == 0, res",
                "    gpid = int(res.stdout.strip())",
                "    deadline = time.monotonic() + 3.0",
                "    reaped = False",
                "    while time.monotonic() < deadline:",
                "        if not Path(f'/proc/{gpid}').exists():",
                "            reaped = True",
                "            break",
                "        time.sleep(0.05)",
                "    client.request_shutdown()",
                "    if not reaped:",
                "        stat = Path(f'/proc/{gpid}/stat').read_text() if Path(f'/proc/{gpid}/stat').exists() else 'gone'",
                "        raise SystemExit(f'Orphaned grandchild {gpid} was not reaped: {stat}')",
                "try:",
                "    asyncio.run(run())",
                "finally:",
                "    client.request_shutdown() if 'client' in dir() else None",
                "    worker.wait(timeout=10)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(harness), str(rpc_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
