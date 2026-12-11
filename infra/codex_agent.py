"""Optional frozen experience on Harbor's native Codex lifecycle."""

import shlex

from harbor.agents.installed.codex import Codex, CodexOptions
from pydantic import ConfigDict, Field, model_validator

from infra.agent_experience import installed_experience
from infra.agent_runtime import DEFAULT_CODEX_VERSION, ExperienceSpec, RuntimeSpec, resolve_runtime
from infra.cli_preparation import PreparedCLIMixin


class PreparedCodexOptions(CodexOptions):
    model_config = ConfigDict(hide_input_in_errors=True)
    version: str | None = DEFAULT_CODEX_VERSION
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    experience: ExperienceSpec | None = None

    @model_validator(mode="after")
    def validate_runtime(self):
        return resolve_runtime(self, "codex")


class PreparedCodex(PreparedCLIMixin, Codex):
    cli_harness = "codex"
    cli_command = "codex"
    options_model = PreparedCodexOptions

    def _save_experience(self, record):
        self._runtime_report["experience"] = record
        self._save_runtime()

    async def acp_install(self, environment):
        if self.options.experience is not None:
            raise ValueError("Experience packages require the native Codex runner, not ACP")
        return await super().acp_install(environment)

    async def _install_experience(self, environment, spec, instruction_file, staging, files):
        skill_link = "$HOME/.agents/skills/" + staging.rsplit("/", 1)[-1]
        await self._ensure_agent_owned_dir(environment, self._REMOTE_CODEX_HOME)
        await environment.upload_dir(spec.path, staging)
        await self.exec_as_root(environment, command="chmod -R a+rX " + shlex.quote(staging))
        source = shlex.quote(staging)
        home = shlex.quote(self._REMOTE_CODEX_HOME.as_posix())
        # A global override would hide AGENTS.md. Exclusive links also refuse
        # existing guidance rather than silently replacing or shadowing it.
        await self.exec_as_agent(
            environment,
            command=(
                f"if [ -e {home}/AGENTS.override.md ] || [ -L {home}/AGENTS.override.md ] "
                f"|| [ -e {home}/AGENTS.md ] || [ -L {home}/AGENTS.md ]; then "
                "echo 'Existing Codex guidance conflicts with the experience package' >&2; exit 1; fi; "
                f"ln -sT {source}/{instruction_file} {home}/AGENTS.md && "
                f"if [ -d {source}/skills ]; then "
                'mkdir -p "$HOME/.agents/skills" && '
                f'ln -sT {source}/skills "{skill_link}"; fi'
            ),
            timeout_sec=60,
        )

    async def _cleanup_experience(self, environment, instruction_file, staging, files):
        skill_link = "$HOME/.agents/skills/" + staging.rsplit("/", 1)[-1]
        target = shlex.quote((self._REMOTE_CODEX_HOME / "AGENTS.md").as_posix())
        instruction = shlex.quote(staging + "/" + instruction_file)
        skills = shlex.quote(staging + "/skills")
        # The parent removes CODEX_HOME after a normal run. If it fails before
        # its cleanup block, remove only links still pointing at our own upload.
        try:
            await self.exec_as_agent(
                environment,
                command=(
                    f'set -e; if [ "$(readlink {target})" = {instruction} ]; then rm -f {target}; fi; '
                    f'if [ "$(readlink "{skill_link}")" = {skills} ]; then rm -f "{skill_link}"; fi'
                ),
                timeout_sec=30,
            )
        finally:
            await self.exec_as_root(
                environment, command="rm -rf " + shlex.quote(staging), timeout_sec=30
            )

    async def run(self, instruction, environment, context):
        async with installed_experience(self, environment):
            return await super().run(instruction, environment, context)
