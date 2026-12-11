"""Shared offline container runner for native Claude/Codex experience discovery probes."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from agent_preparation import Container, run_command
from infra.agent_runtime import CLI_ARTIFACTS, cached_package, npm_artifact, tree_digest

MEMORY_SENTINEL = "HVB_EXPERIENCE_MEMORY_SENTINEL"
SKILL_SENTINEL = "HVB_EXPERIENCE_SKILL_SENTINEL"


class ExperienceContainer(Container):
    default_user = "65534:65534"

    async def upload_dir(self, source, target):
        result = await run_command("docker", "cp", str(source), self.name + ":" + str(target))
        if result.return_code:
            raise RuntimeError(result.stderr)


def build_experience_package(output: Path, entry: str) -> dict[str, str]:
    package = output / (entry + "-package")
    package.mkdir()
    (package / entry).write_text(f"{MEMORY_SENTINEL}: verify every submission.\n")
    skill = package / "skills/hvb-submission-probe"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        f"---\nname: hvb-submission-probe\ndescription: {SKILL_SENTINEL} validates a submission.\n---\nCheck the result.\n"
    )
    return {"path": str(package), "tree_sha256": tree_digest(package)}


async def run_experience_probe(
    *,
    harness: str,
    server_script: str,
    server_filename: str,
    build_agent,
    cleanup_command: str,
    version_key: str,
    backend_key: str,
    image: str,
    archive: Path,
    output: Path,
    reset_requests_before_run: bool = False,
    cli_log_path: str | None = None,
    parse_last_request_only: bool = False,
) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    server = output / "server.py"
    server.write_text(server_script)
    records = []
    cache = output / "cache"
    artifact = npm_artifact(harness, CLI_ARTIFACTS[harness]["version"])
    identity = {"source": "npm", "harness": harness, **artifact}

    async def prepare(destination):
        shutil.copyfile(archive, destination)

    await cached_package(cache, identity, prepare)
    async with ExperienceContainer(image, "none") as environment:
        await environment.upload_file(server, f"/tmp/{server_filename}")
        ready = await environment.exec(
            command="mkdir -p /logs/agent /installed-agent && chown -R 65534:65534 /logs/agent",
            user="root",
        )
        if ready.return_code:
            raise RuntimeError(ready.stderr)
        started = await environment.exec(
            command=f"nohup python3 /tmp/{server_filename} >/tmp/probe-server.log 2>&1 </dev/null &",
            user="root",
        )
        if started.return_code:
            raise RuntimeError(started.stderr)
        for entry in ("CLAUDE.md", "AGENTS.md", None):
            label = entry or "without-experience"
            spec = build_experience_package(output, entry) if entry else None
            agent = build_agent(output / label, cache, spec)
            await agent.setup(environment)
            if reset_requests_before_run:
                await environment.exec(command=": > /tmp/probe-requests.jsonl", user="root")
            destination = output / (label + "-requests.jsonl")
            try:
                async with asyncio.timeout(60):
                    await agent.run("Reply done. Do not run tools.", environment, SimpleNamespace())
            finally:
                if cli_log_path:
                    await environment.download_file(cli_log_path, output / (label + "-cli.txt"))
                await environment.download_file("/tmp/probe-requests.jsonl", destination)
            raw = destination.read_text()
            if parse_last_request_only:
                text = json.dumps(json.loads(raw.splitlines()[-1]))
            else:
                assert raw.strip(), "The native CLI made no local model request"
                text = raw
            memory = MEMORY_SENTINEL in text
            skills = SKILL_SENTINEL in text
            assert memory == bool(entry), (label, "instructions", memory)
            assert skills == bool(entry), (label, "skills", skills)
            cleanup = await environment.exec(command=cleanup_command)
            assert cleanup.return_code == 0, cleanup.stderr
            records.append({"entry": entry, "instructions_seen": memory, "skills_seen": skills})
            print(label + ": native instruction/skill discovery and cleanup passed", flush=True)
        (output / "report.json").write_text(
            json.dumps(
                {
                    version_key: artifact["version"],
                    "network": "none",
                    "gpu": False,
                    backend_key: "local deterministic fixture; no model API",
                    "cases": records,
                },
                indent=2,
            )
            + "\n"
        )


def probe_cli(probe_fn, description: str | None) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True)
    parser.add_argument("--package", type=Path, required=True, help="Pinned npm platform archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(probe_fn(args.image, args.package, args.output))
