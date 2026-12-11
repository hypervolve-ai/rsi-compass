"""Claude Code preparation on Harbor's native setup and research lifecycle."""

from pathlib import PurePosixPath
import shlex

from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from pydantic import ConfigDict, Field, model_validator

from infra.agent_experience import installed_experience
from infra.cli_preparation import PreparedCLIMixin
from infra.agent_runtime import (
    DEFAULT_CLAUDE_VERSION,
    ExperienceSpec,
    RuntimeSpec,
    resolve_runtime,
)


class PreparedClaudeOptions(ClaudeCodeOptions):
    model_config = ConfigDict(hide_input_in_errors=True)
    version: str | None = DEFAULT_CLAUDE_VERSION
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    # A research-system snapshot may carry an experience package produced by an outer-loop update.
    # It is placed in Claude's config directory before the research session starts, so it loads as
    # user memory and skills; absent, the session is exactly the base system.
    experience: ExperienceSpec | None = None

    @model_validator(mode="after")
    def validate_runtime(self):
        return resolve_runtime(self, "claude-code")


class PreparedClaude(PreparedCLIMixin, ClaudeCode):
    cli_harness = "claude-code"
    cli_command = "claude"
    options_model = PreparedClaudeOptions

    async def run(self, instruction, environment, context):
        async with installed_experience(self, environment):
            return await super().run(instruction, environment, context)

    async def acp_install(self, environment):
        if self.options.experience is not None:
            raise ValueError("Experience packages require the native Claude runner, not ACP")
        return await super().acp_install(environment)

    def _save_experience(self, record):
        self._runtime_report["experience"] = record
        self._save_runtime()

    def _experience_links(self, instruction_file, staging, files):
        config = self.environment_logs_dir / "sessions"
        source = PurePosixPath(staging)
        links = [(config / "CLAUDE.md", source / instruction_file)]
        names = sorted(
            {PurePosixPath(name).parts[1] for name in files if name.startswith("skills/")}
        )
        links.extend((config / "skills" / name, source / "skills" / name) for name in names)
        return links

    async def _install_experience(self, environment, spec, instruction_file, staging, files):
        await environment.upload_dir(spec.path, staging)
        await self.exec_as_root(environment, command="chmod -R a+rX " + shlex.quote(staging))
        links = self._experience_links(instruction_file, staging, files)
        conflicts = [shlex.quote(str(target)) for target, _ in links]
        # Native Claude also copies these sources after this hook. Check them
        # before linking, otherwise that copy can overwrite uploaded experience.
        for target, _ in links[1:]:
            conflicts.append('"$HOME/.claude/skills"/' + shlex.quote(target.name))
            if self.skills_dir:
                conflicts.append(shlex.quote(str(PurePosixPath(self.skills_dir) / target.name)))
        checks = [
            f"if [ -e {path} ] || [ -L {path} ]; then "
            "echo 'Existing Claude guidance or skill conflicts with the experience package' >&2; "
            "exit 1; fi"
            for path in conflicts
        ]
        config = shlex.quote(str(self.environment_logs_dir / "sessions"))
        commands = checks + [f"mkdir -p {config}/skills"]
        commands.extend(
            f"ln -sT {shlex.quote(str(source))} {shlex.quote(str(target))}"
            for target, source in links
        )
        await self.exec_as_agent(
            environment, command="set -e; " + "; ".join(commands), timeout_sec=60
        )

    async def _cleanup_experience(self, environment, instruction_file, staging, files):
        commands = []
        for target, source in self._experience_links(instruction_file, staging, files):
            target, source = shlex.quote(str(target)), shlex.quote(str(source))
            commands.append(f'if [ "$(readlink {target})" = {source} ]; then rm -f {target}; fi')
        try:
            await self.exec_as_agent(
                environment, command="set -e; " + "; ".join(commands), timeout_sec=30
            )
        finally:
            await self.exec_as_root(
                environment, command="rm -rf " + shlex.quote(staging), timeout_sec=30
            )
