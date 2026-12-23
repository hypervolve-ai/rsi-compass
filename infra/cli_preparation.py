"""Shared npm distribution preparation on Harbor's native agent lifecycle."""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
from uuid import uuid4

from infra.agent_runtime import (
    cached_package,
    npm_artifact,
    verify_package,
    write_identity,
)


# The container has no repository imports. Keep its probe self-contained and frozen
# with the imported module, instead of reopening source files during a running trial.
REMOTE_HASH_HELPERS = """import hashlib,json,os,platform,shutil,subprocess
from pathlib import Path
def file_hash(path):
    # Stream in 1 MiB chunks for compatibility with Python 3.10 container runtimes.
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1<<20), b""):
            digest.update(chunk)
    return digest.hexdigest()
def package_digest(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Agent package must be a regular directory")
    combined=hashlib.sha256()
    for path in sorted(root.rglob("*"),key=lambda item:item.relative_to(root).as_posix()):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Agent package contains a link or special file")
        if path.is_file():
            combined.update(path.relative_to(root).as_posix().encode()+b"\\0"+file_hash(path).encode()+b"\\0"+str(bool(path.stat().st_mode & 0o111)).encode()+b"\\n")
    return combined.hexdigest()
"""


class PreparedCLIMixin:
    """Keep complete platform payloads; execute only a pinned, verified CLI."""

    cli_harness: str
    cli_command: str

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._version = self.options.version
        self._runtime_report = {"schema_version": 2, "harness": self.cli_harness}

    def _artifact(self):
        artifact = npm_artifact(self.cli_harness, self.options.version)
        for name in ("sha256", "archive_sha256", "tree_sha256"):
            artifact[name] = getattr(self.options.runtime, name)
        return artifact

    def _save_runtime(self):
        self._runtime_report["recorded_at"] = datetime.now(timezone.utc).isoformat()
        write_identity(self.logs_dir / "setup/runtime-identity.json", self._runtime_report)

    async def setup(self, environment):
        self._runtime_report = {
            "schema_version": 2,
            "harness": self.cli_harness,
            "status": "preparing",
        }
        try:
            await super().setup(environment)
            observed = await self._inspect_runtime(environment)
            self._runtime_report["observed"] = observed
            if not self._matches(observed):
                raise RuntimeError("Agent identity changed during setup configuration")
            self._runtime_report["status"] = "completed"
        except BaseException as exc:
            self._runtime_report.update(status="error", error_type=type(exc).__name__)
            raise
        finally:
            self._save_runtime()

    def _probe_prefix(self):
        if self.cli_harness == "codex":
            # Match Harbor's native run command, including any image-provided nvm PATH.
            return 'if [ -s "$HOME/.nvm/nvm.sh" ]; then . "$HOME/.nvm/nvm.sh"; fi; '
        return 'export PATH="$HOME/.local/bin:$PATH"; '

    async def _inspect_runtime(self, environment):
        artifact = self._artifact()
        script = REMOTE_HASH_HELPERS
        script += f"expected={artifact!r}\ncommand={self.cli_command!r}\n"
        script += """
result={"platform":{"system":platform.system(),"machine":platform.machine(),"libc":list(platform.libc_ver())},"uid":os.geteuid(),"executable":None}
binary=shutil.which(command)
if binary:
    path=Path(binary).resolve()
    digest=file_hash(path)
    cli={"path":binary,"resolved_path":str(path),"sha256":digest,"version_output":None,"tree_sha256":None}
    parts=Path(expected["binary"]).parts
    if digest==expected["sha256"] and path.parts[-len(parts):]==parts:
        payload=path.parents[len(parts)-1]
        cli["payload_path"]=str(payload)
        cli["tree_sha256"]=package_digest(payload)
        if cli["tree_sha256"]==expected["tree_sha256"]:
            process=subprocess.run([binary,"--version"],capture_output=True,text=True,timeout=30)
            if process.returncode==0: cli["version_output"]=process.stdout.strip()
    result["executable"]=cli
print(json.dumps(result))
"""
        result = await self.exec_as_agent(
            environment,
            command=self._probe_prefix() + "python3 -c " + shlex.quote(script),
            timeout_sec=120,
        )
        observed = json.loads(result.stdout)
        if cli := observed["executable"]:
            version = cli.pop("version_output")
            cli["version"] = self.parse_version(version) if version else None
        return observed

    def _matches(self, observed):
        cli = observed["executable"]
        return bool(
            cli
            and cli["version"] == self.options.version
            and cli["sha256"] == self.options.runtime.sha256
            and cli.get("tree_sha256") == self.options.runtime.tree_sha256
        )

    async def _prepare_npm(self, environment, destination):
        temporary = "/tmp/hvb-npm-" + uuid4().hex + ".tgz"
        script = f"""import shutil,urllib.request
with urllib.request.urlopen({self._artifact()["url"]!r}, timeout=60) as source, open({temporary!r}, "wb") as target:
    shutil.copyfileobj(source, target)
"""
        try:
            await self.exec_as_agent(
                environment, command="python3 -c " + shlex.quote(script), timeout_sec=600
            )
            await environment.download_file(temporary, destination)
        finally:
            await self.exec_as_root(
                environment, command="rm -f " + shlex.quote(temporary), timeout_sec=30
            )

    async def _upload_package(self, environment, payload):
        await asyncio.to_thread(verify_package, payload, self._artifact())
        temporary = "/tmp/hvb-cli-" + uuid4().hex
        relative = ".local/share/hvb-agents/" + self.cli_command + "-" + uuid4().hex
        command = self.cli_command
        binary = self._artifact()["binary"]
        verification = REMOTE_HASH_HELPERS + (
            f"\nif package_digest(Path.home() / {relative!r}) != {self.options.runtime.tree_sha256!r}:\n"
            "    raise ValueError('Uploaded npm payload failed SHA-256 verification')\n"
        )
        try:
            await environment.upload_dir(payload, temporary)
            await self.exec_as_root(
                environment, command="chmod -R a+rX " + shlex.quote(temporary), timeout_sec=120
            )
            # Publish the executable link only after the entire auxiliary payload is copied.
            await self.exec_as_agent(
                environment,
                command=(
                    'set -e; mkdir -p "$HOME/.local/bin" "$HOME/.local/share/hvb-agents"; '
                    f'cp -R {shlex.quote(temporary)} "$HOME/{relative}"; '
                    f"python3 -c {shlex.quote(verification)}; "
                    f'ln -s "$HOME/{relative}/{binary}" "$HOME/.local/bin/.{command}-{Path(temporary).name}"; '
                    f'mv -fT "$HOME/.local/bin/.{command}-{Path(temporary).name}" "$HOME/.local/bin/{command}"'
                ),
                timeout_sec=180,
            )
            if self.cli_harness == "codex":
                # Harbor sources nvm before invoking codex. Replace that selected CLI entry
                # as well, so an old npm wrapper cannot shadow the verified payload.
                result = await self.exec_as_agent(
                    environment,
                    command=self._probe_prefix()
                    + 'printf "%s\\n" "$HOME/.local/bin/codex"; command -v codex || true',
                )
                paths = result.stdout.strip().splitlines()
                source, target = paths[0], paths[1] if len(paths) > 1 else "/usr/local/bin/codex"
                if not all(Path(path).is_absolute() for path in (source, target)):
                    raise ValueError("Codex entry point must be an absolute executable path")
                if source != target:
                    await self.exec_as_root(
                        environment, command=f"ln -sfT {shlex.quote(source)} {shlex.quote(target)}"
                    )
        except BaseException:
            await self.exec_as_agent(
                environment,
                command=(
                    f'if [ "$(readlink "$HOME/.local/bin/{command}")" = "$HOME/{relative}/{binary}" ]; '
                    f'then rm -f "$HOME/.local/bin/{command}"; fi; '
                    f'rm -rf "$HOME/{relative}"'
                ),
                timeout_sec=30,
            )
            raise
        finally:
            await self.exec_as_agent(
                environment,
                command=f'rm -f "$HOME/.local/bin/.{command}-{Path(temporary).name}"',
                timeout_sec=30,
            )
            await self.exec_as_root(
                environment, command="rm -rf " + shlex.quote(temporary), timeout_sec=30
            )

    async def install(self, environment):
        artifact = self._artifact()
        self._runtime_report = {
            "schema_version": 2,
            "harness": self.cli_harness,
            "agent_class": f"{type(self).__module__}:{type(self).__name__}",
            "status": "preparing",
            "requested": {"source": "npm", "cli_version": self.options.version, **artifact},
            "configured_model": self.model_name,
            "model_identity_verified": False,
            "effective_options": {
                name: getattr(self.options, name)
                for name in ("reasoning_effort", "max_thinking_tokens", "max_turns")
                if hasattr(self.options, name)
            },
            "pinned_version": True,
            "pinned_sha256": True,
            "identity_scope": "npm archive, complete payload files/executable bits and selected CLI version",
            "cache_hit": False,
            "reused_environment": False,
        }
        try:
            observed = await self._inspect_runtime(environment)
            self._runtime_report["observed"] = observed
            platform = observed["platform"]
            if platform["system"] != "Linux" or platform["machine"] != "x86_64":
                raise ValueError("Reviewed npm runtime packages require Linux x86_64")
            if self.cli_harness == "claude-code" and platform["libc"][0] != "glibc":
                raise ValueError("The reviewed Claude npm package requires glibc")
            if self._matches(observed):
                self._runtime_report["reused_environment"] = True
            else:
                identity = {"source": "npm", "harness": self.cli_harness, **artifact}

                async def prepare(destination):
                    await self._prepare_npm(environment, destination)

                payload, hit = await cached_package(
                    self.options.runtime.cache_dir, identity, prepare
                )
                self._runtime_report.update(cache_hit=hit, cache_key=payload.parent.name)
                await self._upload_package(environment, payload)
            observed = await self._inspect_runtime(environment)
            self._runtime_report["observed"] = observed
            if not self._matches(observed):
                raise RuntimeError("Prepared agent does not match the requested version/SHA-256")
            self._runtime_report["status"] = "prepared"
        except BaseException as exc:
            self._runtime_report.update(status="error", error_type=type(exc).__name__)
            raise
        finally:
            self._save_runtime()
