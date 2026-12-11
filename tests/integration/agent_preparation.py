"""Exercise Claude/Codex npm preparation in owned CPU containers, without any model API calls."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.claude_agent import PreparedClaude
from infra.codex_agent import PreparedCodex
from infra.agent_runtime import CLI_ARTIFACTS


async def run_command(*args, timeout=600):
    process = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    return SimpleNamespace(
        return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode()
    )


class Container:
    default_user = "65534:65534"

    def __init__(self, image, network, package_index=None):
        self.image = image
        self.network = network
        self.package_index = package_index
        self.name = "hvb-agent-probe-" + uuid4().hex[:12]
        self.started = False

    async def __aenter__(self):
        result = await run_command(
            "docker",
            "run",
            "-d",
            "--name",
            self.name,
            "--network",
            self.network,
            "--entrypoint",
            "/bin/bash",
            self.image,
            "-c",
            "sleep infinity",
        )
        if result.return_code:
            raise RuntimeError(result.stderr)
        self.started = True
        try:
            result = await self.exec(
                command="mkdir -p /tmp/hvb-agent-home/.local/bin && chown -R 65534:65534 /tmp/hvb-agent-home",
                user="root",
            )
            if result.return_code:
                raise RuntimeError(result.stderr)
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *args):
        if self.started:
            result = await run_command("docker", "rm", "-f", self.name)
            if result.return_code:
                raise RuntimeError(result.stderr)

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        args = [
            "docker",
            "exec",
            "--user",
            str(user or "65534:65534"),
            "--env",
            "HOME=/tmp/hvb-agent-home",
        ]
        if self.package_index:
            args += ["--env", "PIP_INDEX_URL=" + self.package_index]
        if self.network != "none":
            for key in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "no_proxy",
            ):
                if os.environ.get(key):
                    args += ["--env", key + "=" + os.environ[key]]
        for key, value in (env or {}).items():
            args += ["--env", f"{key}={value}"]
        if cwd:
            args += ["--workdir", cwd]
        return await run_command(
            *args, self.name, "/bin/bash", "-c", command, timeout=timeout_sec or 600
        )

    async def upload_file(self, source_path, target_path):
        result = await run_command("docker", "cp", str(source_path), self.name + ":" + target_path)
        if result.return_code:
            raise RuntimeError(result.stderr)

    async def upload_dir(self, source_path, target_path):
        result = await run_command(
            "docker", "cp", str(source_path), self.name + ":" + str(target_path)
        )
        if result.return_code:
            raise RuntimeError(result.stderr)

    async def download_file(self, source_path, target_path):
        result = await run_command("docker", "cp", self.name + ":" + source_path, str(target_path))
        if result.return_code:
            raise RuntimeError(result.stderr)


async def probe(output, image, selected):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipts = []
    cache = output / "cache"
    classes = {"claude-code": PreparedClaude, "codex": PreparedCodex}
    for harness in selected:
        cls = classes[harness]
        lock = CLI_ARTIFACTS[harness]
        command = cls.cli_command
        fixture = output / (command + "-fixture")
        fixture.write_text("#!/bin/sh\nprintf '%s\n' '0.0.0'\n")
        fixture.chmod(0o755)
        for index in range(2):
            network = "bridge" if index == 0 else "none"
            async with Container(image, network) as env:
                await env.upload_file(fixture, "/tmp/hvb-agent-home/.local/bin/" + command)
                result = await env.exec(
                    command="chmod 755 /tmp/hvb-agent-home/.local/bin/" + command, user="root"
                )
                assert result.return_code == 0
                for reuse in (False, True):
                    label = harness + f"-container-{index}" + ("-reuse" if reuse else "")
                    obj = cls(logs_dir=output / label, runtime={"cache_dir": str(cache)})
                    await obj.setup(env)
                    record = json.loads((obj.logs_dir / "setup/runtime-identity.json").read_text())
                    assert record["status"] == "completed"
                    assert record["observed"]["uid"] == 65534
                    assert record["observed"]["executable"]["version"] == lock["version"]
                    assert record["observed"]["executable"]["sha256"] == lock["sha256"]
                    assert record["observed"]["executable"]["tree_sha256"] == lock["tree_sha256"]
                    assert record["reused_environment"] is reuse
                    assert record["cache_hit"] is (bool(index) and not reuse)
                    assert record["requested"]["source"] == "npm"
                    receipts.append(
                        {
                            "harness": harness,
                            "label": label,
                            "network": network,
                            "cache_hit": record["cache_hit"],
                            "reused_environment": reuse,
                        }
                    )
                    print(label + ": npm preparation and identity passed", flush=True)
    (output / "summary.json").write_text(
        json.dumps(
            {"status": "passed", "checks": receipts, "model_requests": 0, "gpu": False}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", required=True, help="Existing local Linux x86_64/glibc image with Python 3.12+"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--agents", nargs="+", choices=("claude-code", "codex"), default=["claude-code", "codex"]
    )
    args = parser.parse_args()
    asyncio.run(probe(args.output, args.image, args.agents))
