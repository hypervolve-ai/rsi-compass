"""Preserve and recover Terminus 2 sessions in the screened BioMysteryBench runs."""

import asyncio
import json
import os
import shlex
import tempfile
from contextvars import ContextVar
from pathlib import Path

from litellm import BadRequestError, ContentPolicyViolationError
from tenacity import retry_if_not_exception_type

from harbor.agents.installed.base import AgentSafetyRefusalError
from terminus_2.terminus_2 import Terminus2
from terminus_2.tmux_session import TmuxSession
from harbor.llms.base import ContextLengthExceededError, OutputLengthExceededError
from harbor.llms.lite_llm import LiteLLM
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trial.paths import EnvironmentPaths

from bmb_codex_runtime import claude_gateway_refusal, record_usage
from bmb_reliability import (
    ATTEMPT_ENV, CONTINUATION_ENV, EvaluationFailure, Failure, agent_case_state,
    request_id, response_failure, retry_async, transport_failure,
)
from bmb_terminus_resume import CHECKPOINT, TerminusSession, last_observation


FILTER_EXCEPTIONS = (AgentSafetyRefusalError, ContentPolicyViolationError)
_RESPONSE_USAGE = ContextVar("bmb_terminus_response_usage", default=None)


class FilterAwareLiteLLM(LiteLLM):
    content_filtered = False
    usage_log: Path | None = None
    case_state = None
    retry_slots: Path | None = None
    _call_with_retries = LiteLLM.call.retry_with(
        retry=LiteLLM.call.retry.retry & retry_if_not_exception_type(FILTER_EXCEPTIONS),
    )

    async def call(self, *args, **kwargs):
        if self.content_filtered:
            raise AgentSafetyRefusalError("A content filter has already blocked this trial")
        try:
            if self.case_state is not None:
                logical = None
                try:
                    logical = self.case_state.begin_request()
                    return await retry_async(lambda index: self._managed_call(logical, index, args, kwargs),
                                             self.case_state.remaining, self.retry_slots)
                except EvaluationFailure as error:
                    self.case_state.fail(error.failure)
                    if error.failure.kind == "safety":
                        raise AgentSafetyRefusalError("The model gateway refused the request") from error
                    raise
                finally:
                    if logical is not None:
                        self.case_state.finish_request(logical)
            return await self._call_with_retries(*args, **kwargs)
        except FILTER_EXCEPTIONS:
            self.content_filtered = True
            if self.case_state is not None:
                self.case_state.fail(Failure("safety", "content_filter"))
            raise

    async def _managed_call(self, logical, retry, args, kwargs):
        state = self.case_state
        number, attempt = state.dispatch(logical)
        endpoint = "/messages" if self._model_api_format == ModelApiFormat.ANTHROPIC_MESSAGES else "/chat/completions"
        tracking = dict(session="case", request=number, model=self._canonical_model_name,
                        endpoint=endpoint, logical_request=logical, retry=retry, attempt=attempt)
        record_usage(self.usage_log, None, {}, **tracking, phase="started", http_status=None)
        captured = []
        token = _RESPONSE_USAGE.set(captured)
        failure = None
        status = None
        headers = None
        payload = {}
        try:
            result = await LiteLLM.call.__wrapped__(
                self, *args, **dict(kwargs, timeout=max(0.1, min(180, state.remaining())), num_retries=0, max_retries=0),
            )
            status = 200
            return result
        except FILTER_EXCEPTIONS:
            failure = Failure("safety", "content_filter")
            raise
        except (ContextLengthExceededError, OutputLengthExceededError):
            # These preserve the harness's context and message handling.
            raise
        except Exception as error:
            response = getattr(error, "response", None)
            headers = getattr(response, "headers", None)
            status = getattr(response, "status_code", None) or getattr(error, "status_code", None)
            body = getattr(error, "body", None)
            if response is not None and body is None:
                try:
                    body = response.json()
                except (ValueError, AttributeError):
                    pass
            if type(status) is int and status >= 400:
                failure = response_failure(status, headers, body)
            elif isinstance(error, OSError) or type(error).__name__ in (
                "APIConnectionError", "APITimeoutError", "Timeout", "ConnectError", "ReadError",
                "RemoteProtocolError", "InternalServerError", "ServiceUnavailableError",
            ):
                failure = transport_failure(error)
            else:
                failure = Failure("protocol", "llm_response_invalid")
            raise EvaluationFailure(failure) from error
        finally:
            _RESPONSE_USAGE.reset(token)
            if captured:
                headers, payload = captured[0]
                status = 200
            record_usage(self.usage_log, headers, payload, **tracking, phase="finished", http_status=status,
                         request_id=failure.request_id if failure and failure.request_id else request_id(headers, payload),
                         failure_kind=failure.kind if failure else None, gateway_error_code=failure.code if failure else None)

    def _extract_usage_info(self, response):
        if self.usage_log is not None:
            usage = response.get("usage")
            payload = usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else usage or {}
            headers = getattr(response, "_hidden_params", {}).get("additional_headers")
            if (capture := _RESPONSE_USAGE.get()) is not None:
                capture.append((headers, {"usage": payload}))
            elif usage is not None:
                record_usage(self.usage_log, headers, {"usage": payload}, model=self._canonical_model_name, http_status=200)
        # Harbor drops the gateway's finish reason after parsing usage.
        choices = response.get("choices") or []
        if choices:
            first = choices[0]
            message = first.get("message") or {}
            if first.get("finish_reason") in ("content_filter", "refusal") or message.get("refusal"):
                raise AgentSafetyRefusalError("The model gateway returned a content filter or refusal")
        return super()._extract_usage_info(response)

    def _handle_litellm_error(self, error):
        if isinstance(error, BadRequestError) and claude_gateway_refusal(error):
            raise AgentSafetyRefusalError("The configured gateway blocked a previously refused request") from error
        super()._handle_litellm_error(error)

    def _apply_api_format(self, request_kwargs):
        super()._apply_api_format(request_kwargs)
        if self._model_api_format != ModelApiFormat.ANTHROPIC_MESSAGES:
            return
        base = request_kwargs.get("api_base")
        if base:
            # LiteLLM appends /v1/messages to the provider root.
            request_kwargs["api_base"] = base.rstrip("/").removesuffix("/v1")
            if key := request_kwargs.get("api_key"):
                headers = dict(request_kwargs.get("extra_headers") or {})
                headers["Authorization"] = f"Bearer {key}"
                request_kwargs["extra_headers"] = headers


class TerminalSessionRestarted(RuntimeError):
    pass


class TerminalRecoveryError(RuntimeError):
    pass


def missing_terminal(result):
    if result.return_code == 0:
        return False
    text = "\n".join(filter(None, (result.stdout, result.stderr))).lower()
    return (
        "no server running" in text
        or "failed to connect to server" in text
        or "can't find session" in text
        or "can't find pane" in text
        or "can't find window" in text
        or text.strip() == "no sessions"
        or ("error connecting to" in text and "no such file or directory" in text)
    )


class RecoveringTmuxSession(TmuxSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery_count = 0
        self.recovery_pending = False

    @property
    def _tmux_start_session(self):
        return super()._tmux_start_session.replace("'cat > ", "'cat >> ", 1)

    async def _restore(self, trigger):
        result = await self.environment.exec(command=self._tmux_start_session, user=self._user)
        if result.return_code != 0:
            raise TerminalRecoveryError(
                f"Could not restore the trial tmux session after {trigger} (exit {result.return_code})"
            )
        self._previous_buffer = None
        self.recovery_count += 1
        self.recovery_pending = True
        self._logger.warning(
            "Recovered tmux session for %s (trigger=%s, recovery_count=%d)",
            self.environment.session_id, trigger, self.recovery_count,
        )

    async def is_session_alive(self):
        result = await self.environment.exec(
            command=f"tmux has-session -t {shlex.quote(self._session_name)}", user=self._user,
        )
        if missing_terminal(result):
            await self._restore("has-session")
        elif result.return_code != 0:
            raise TerminalRecoveryError(f"Could not check the trial tmux session (exit {result.return_code})")
        return True

    def _send_keys_error(self, action, command, result):
        if command.startswith("tmux ") and missing_terminal(result):
            return TerminalSessionRestarted()
        return super()._send_keys_error(action, command, result)

    async def send_keys(self, keys, block=False, min_timeout_sec=0.0, max_timeout_sec=180.0):
        if self.recovery_pending:
            raise TerminalSessionRestarted()
        try:
            await super().send_keys(keys, block, min_timeout_sec, max_timeout_sec)
        except TerminalSessionRestarted:
            await self._restore("send-keys")
            raise

    async def capture_pane(self, capture_entire=False):
        command = self._tmux_capture_pane(capture_entire=capture_entire)
        result = await self.environment.exec(command=command, user=self._user)
        if missing_terminal(result):
            await self._restore("capture-pane")
            result = await self.environment.exec(command=command, user=self._user)
        if result.return_code != 0:
            raise TerminalRecoveryError(f"Could not capture the trial tmux session (exit {result.return_code})")
        return result.stdout or ""

    async def get_incremental_output(self):
        output = await super().get_incremental_output()
        if self.recovery_pending:
            self.recovery_pending = False
            notice = (
                "The previous terminal session ended. A new shell is available in the same sandbox. "
                "Files written before the interruption are still available. Previously sent commands "
                "may have run only in part. Check the workspace before submitting more commands."
            )
            return f"{notice}\n\n{output}"
        return output


class RecoveringTerminus2(Terminus2):
    _litellm_class = FilterAwareLiteLLM
    _resume_state = None
    _resume_answer = None
    _legacy_query_llm = Terminus2._query_llm.retry_with(
        retry=Terminus2._query_llm.retry.retry & retry_if_not_exception_type(FILTER_EXCEPTIONS),
    )
    _case_state = None
    _completed_commands = None
    _uncertain_command = False

    def _total_turns(self):
        return self._n_episodes + (self._resume_state.turns_used if self._resume_state else 0)

    async def _query_llm(self, *args, **kwargs):
        if self._case_state is not None:
            self._case_state.observe(turns=self._total_turns())
            return await Terminus2._query_llm.__wrapped__(self, *args, **kwargs)
        return await self._legacy_query_llm(*args, **kwargs)

    async def setup(self, environment):
        self._trial = environment.trial_paths.agent_dir.parent.name
        self._case_state = agent_case_state(self._trial)
        if self._case_state is not None:
            self._attempt = os.environ[ATTEMPT_ENV]
            self._llm.case_state = self._case_state
            self._llm.usage_log = self._case_state.directory / "requests.jsonl"
            self._llm.retry_slots = self._case_state.directory.parents[2] / "retry-slots"
            plan_path = os.environ[CONTINUATION_ENV] if self._attempt == "resume" else None
        else:
            plan_path = os.environ.get("BMB_TERMINUS_RESUME_PLAN")
        if plan_path:
            case, _, _ = self._trial.rpartition("__")
            plan = json.loads(Path(plan_path).read_text())[case]
            state = TerminusSession.model_validate_json(Path(plan["state"]).read_bytes())
            if state.model.split("/")[-1] != self._model_name.split("/")[-1]:
                raise ValueError("Continuation requires the original model")
            if state.turns_used >= self._max_episodes:
                raise ValueError("The Terminus session has already used its turn budget")
            self._resume_state = state
            self._resume_answer = plan["answer"]
        if usage_directory := os.environ.get("BMB_TERMINUS_USAGE_DIRECTORY"):
            if isinstance(self._llm, FilterAwareLiteLLM):
                case_usage = Path(usage_directory) / environment.trial_paths.agent_dir.parent.name
                case_usage.mkdir(parents=True, exist_ok=True)
                self._llm.usage_log = case_usage / "requests.jsonl"
        if self.options.record_terminal_session:
            local_recording = environment.trial_paths.agent_dir / "recording.cast"
            remote_recording = EnvironmentPaths.agent_dir / "recording.cast"
        else:
            local_recording = remote_recording = None
        self._session = RecoveringTmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=local_recording,
            remote_asciinema_recording_path=remote_recording,
            pane_width=self.options.tmux_pane_width,
            pane_height=self.options.tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
        )
        await self._session.start()

    async def run(self, instruction, environment, context):
        state = self._case_state
        remaining = state.begin(self._trial, self._attempt) if state is not None else None
        try:
            async with asyncio.timeout(remaining):
                if state is not None and (delay := state.resume_wait()):
                    await asyncio.sleep(delay)
                if self._resume_answer:
                    await environment.upload_file(self._resume_answer, str(EnvironmentPaths.artifacts_dir / "answer.txt"))
                await super().run(instruction, environment, context)
        except TerminalRecoveryError:
            if state is not None:
                state.fail(Failure("terminal_interrupted", "tmux_recovery_failed"))
            raise
        except asyncio.CancelledError:
            if state is None and self._chat is not None and self._chat.messages and not getattr(self._llm, "content_filtered", False):
                try:
                    self._save_session_checkpoint()
                except (OSError, ValueError) as error:
                    self.logger.warning("Could not save the Terminus session (%s)", type(error).__name__)
            raise
        finally:
            if state is not None:
                state.observe(turns=self._total_turns())
                state.finish(self._trial)
            if self._session is not None:
                context.metadata = {
                    **(context.metadata or {}),
                    "terminal_recoveries": self._session.recovery_count,
                    "target_content_filter_blocked": getattr(self._llm, "content_filtered", False),
                }
                if resumed := self._resume_state:
                    context.metadata.update(
                        resumed_from_session=resumed.session_id,
                        resumed_from_format=resumed.format,
                        total_turns_used=self._total_turns(),
                    )

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=""):
        if self._resume_state is None:
            return await super()._run_agent_loop(initial_prompt, chat, original_instruction)
        state = self._resume_state
        chat.messages.extend(state.messages)
        chat.reset_response_chain()
        current_terminal = self._limit_output_length(await self._session.capture_pane(capture_entire=False))
        prompt = (
            "Continue the same task with the restored conversation and files in /workspace. "
            "The terminal has been restarted. Check what any interrupted commands produced "
            "before issuing further commands.\n\n"
            f"Last saved observation:\n{state.last_observation}\n\n"
            f"Current terminal:\n{current_terminal}"
        )
        self._trajectory_steps[0].message = prompt
        total_budget = self._max_episodes
        self._max_episodes -= state.turns_used
        try:
            await super()._run_agent_loop(prompt, chat, original_instruction)
        finally:
            self._max_episodes = total_budget

    def _save_session_checkpoint(self):
        previous = self._resume_state
        step = next((step for step in reversed(self._trajectory_steps) if step.source == "agent"), None)
        observation = last_observation(step) if step else previous.last_observation if previous else ""
        state = TerminusSession(
            session_id=self._session_id, model=self._model_name, format="chat",
            turns_used=self._total_turns(),
            messages=self._chat.messages, last_observation=observation,
        )
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.logs_dir, delete=False) as handle:
            pending = Path(handle.name)
            try:
                handle.write(state.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
                pending.replace(self.logs_dir / CHECKPOINT)
            finally:
                pending.unlink(missing_ok=True)

    async def _execute_commands(self, commands, session):
        state = self._case_state
        self._completed_commands = None
        if state is not None and commands:
            state.observe(command_pending=True)
        pending = session.recovery_pending
        previous_count = session.recovery_count
        try:
            result = await super()._execute_commands(commands, session)
        except TerminalSessionRestarted:
            result = False, self._limit_output_length(await session.get_incremental_output())
        if pending or session.recovery_count != previous_count:
            self._pending_completion = False
        if state is not None:
            self._uncertain_command |= bool(commands) and (pending or session.recovery_count != previous_count or result[0])
            if not self._uncertain_command:
                self._completed_commands = self._n_episodes
        return result

    def _dump_trajectory(self):
        super()._dump_trajectory()
        if self._case_state is None or self._completed_commands != self._n_episodes:
            return
        self._completed_commands = None
        if getattr(self._llm, "content_filtered", False):
            return
        try:
            self._save_session_checkpoint()
        except (OSError, ValueError) as error:
            self.logger.warning("Could not commit the Terminus checkpoint (%s)", type(error).__name__)
        else:
            self._case_state.observe(turns=self._total_turns(), command_pending=False)


AgentHarness = RecoveringTerminus2
