"""Pinned host-side graders for BMB-B1-Fast40 (Terra binary) and BiomniBench-DA (rubric 0-1)."""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
from pathlib import Path
import random
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

from .health_gate import (
    MAX_JUDGE_OUTAGE_RECOVERIES,
    MAX_TRIAL_OUTAGE_WALL_SECONDS,
    UpstreamHealthGate,
    build_direct_opener,
    error_requires_max_completion_tokens,
    prefers_max_completion_tokens,
    row_is_gateway_contaminated,
)
from .model_gateway import is_content_filtered
from .paths import llm_judge_path
from .protocol import file_sha256, publish, read_confined_bytes
from .spec import (
    BMB_JUDGE_SYSTEM,
    BMB_JUDGE_SYSTEM_SHA256,
    LLM_JUDGE_SHA256,
    Terminus2OptSpec,
)

PERMANENT_JUDGE_HTTP_STATUSES = frozenset({400, 403, 404})
DEFAULT_JUDGE_RETRY_DELAYS: tuple[float, ...] = (3.0, 6.0, 12.0)
DEFAULT_DA_JUDGE_MAX_OUTPUT = 32768
MAX_ARTIFACT_READ_BYTES = 4 * 1024 * 1024

INFRA_WORKER_STATUSES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "AuthenticationError",
        "BadGatewayError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectTimeout",
        "InternalServerError",
        "RateLimitError",
        "ReadError",
        "ReadTimeout",
        "RemoteProtocolError",
        "ServiceUnavailableError",
        "Timeout",
        "URLError",
    }
)


class JudgeContentFiltered(RuntimeError):
    """Raised when the judge refuses a submission for content-filter reasons."""


def verify_bmb_judge_prompt() -> None:
    actual = hashlib.sha256(BMB_JUDGE_SYSTEM.encode("utf-8")).hexdigest()
    if actual != BMB_JUDGE_SYSTEM_SHA256:
        raise ValueError(
            f"BMB judge prompt SHA-256 mismatch: {actual} != {BMB_JUDGE_SYSTEM_SHA256}"
        )


def load_verified_da_llm_judge():
    """Verify SHA-256 and import the verbatim upstream BiomniBench-DA llm_judge module."""
    path = llm_judge_path()
    actual = file_sha256(path)
    if actual != LLM_JUDGE_SHA256:
        raise ValueError(f"llm_judge.py SHA-256 mismatch: {actual} != {LLM_JUDGE_SHA256}")
    spec = importlib.util.spec_from_file_location("terminus2opt_upstream_llm_judge", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load upstream llm_judge from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalize_v1(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


def _sleep_short(base_delay: float) -> None:
    if base_delay > 0.0:
        time.sleep(base_delay * (0.85 + 0.3 * random.random()))


def _read_text(path: Path | None, *, root: Path | None = None) -> str:
    if path is None:
        return ""
    raw = read_confined_bytes(path, root=root, max_bytes=MAX_ARTIFACT_READ_BYTES, truncate=True)
    if raw is None:
        return ""
    return raw.decode("utf-8", errors="replace")


def _check_contamination(
    row: dict[str, Any],
    worker_status: Any,
    target_usage: dict[str, Any],
    max_outage_wall_seconds: float | None,
) -> bool:
    threshold = max_outage_wall_seconds
    if threshold is None and isinstance(target_usage, dict):
        raw = target_usage.get("max_outage_wall_seconds")
        try:
            threshold = float(raw) if raw is not None else MAX_TRIAL_OUTAGE_WALL_SECONDS
        except (TypeError, ValueError):
            threshold = MAX_TRIAL_OUTAGE_WALL_SECONDS
    if not row_is_gateway_contaminated(row, threshold):
        return False
    outage_wall = float((target_usage or {}).get("outage_wall_sec") or 0.0)
    if worker_status is not None:
        row["worker_status"] = worker_status
    row.update(
        status="gateway_contaminated",
        score=None,
        error=(
            f"cumulative outage_wall_sec={outage_wall:.1f}s exceeded threshold={threshold:.1f}s"
            if threshold is not None
            else "gateway_contaminated flagged by ModelGrant"
        ),
    )
    return True


def grade_bmb_answer(
    question: dict[str, str],
    answer: str,
    *,
    judge_model: str,
    base_url: str,
    api_key: str,
    timeout_seconds: float = 120.0,
) -> tuple[int, dict[str, float]]:
    """Call pinned GPT-5.6 Terra and return (binary_score, usage_dict)."""
    verify_bmb_judge_prompt()
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": BMB_JUDGE_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question["question"],
                        "rubric": question["answer_rubric"],
                        "submitted_answer": answer,
                    }
                ),
            },
        ],
    }
    req = Request(
        _normalize_v1(base_url) + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        },
        method="POST",
    )
    opener = build_direct_opener(base_url)
    try:
        with opener.open(req, timeout=timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raw = error.read()
        try:
            err_body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            err_body = None
        if is_content_filtered(err_body):
            raise JudgeContentFiltered("Judge HTTP content filter") from error
        raise

    choice = body["choices"][0]
    message = choice.get("message") or {}
    if (
        choice.get("finish_reason") == "content_filter"
        or message.get("refusal")
        or is_content_filtered(body)
    ):
        raise JudgeContentFiltered("Judge response content filter")
    returned_model = str(body.get("model") or "").removeprefix("openai/")
    if (
        returned_model
        and returned_model != judge_model
        and not returned_model.startswith(f"{judge_model}-")
    ):
        raise ValueError(f"Unexpected judge model identity: {returned_model!r}")
    content = str(message.get("content") or "").strip()
    cleaned = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", content)
    parsed = json.loads(cleaned)
    score = parsed["score"]
    if type(score) is not int or score not in (0, 1):
        raise ValueError(f"Judge did not return a binary score: {score!r}")
    raw_usage = body.get("usage") or {}
    usage = {
        name: raw_usage[name]
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")
        if type(raw_usage.get(name)) in (int, float)
    }
    return score, usage


def grade_bmb_case(
    spec: Terminus2OptSpec,
    case_id: str,
    question: dict[str, str],
    *,
    worker_report: dict[str, Any] | None,
    answer_path: Path,
    target_usage: dict[str, Any],
    base_url: str,
    api_key: str,
    retry_delays: tuple[float, ...] = DEFAULT_JUDGE_RETRY_DELAYS,
    health_gate: UpstreamHealthGate | None = None,
    outage_recoveries: int = MAX_JUDGE_OUTAGE_RECOVERIES,
    max_outage_wall_seconds: float | None = None,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Grade one BMB-B1-Fast40 trial, cleanly separating candidate scores from infra failures."""
    row: dict[str, Any] = {
        "case_id": case_id,
        "target_usage": target_usage,
        "submitted_answer": None,
        "score": None,
    }
    worker_status = worker_report.get("status") if isinstance(worker_report, dict) else None
    if worker_status == "invalid_candidate":
        row["worker_status"] = worker_status
        row.update(status="invalid_candidate", score=None, error=worker_report.get("error"))
        return row
    if _check_contamination(row, worker_status, target_usage, max_outage_wall_seconds):
        return row
    if target_usage.get("content_filtered"):
        row.update(status="target_content_filter_blocked", score=0)
        return row
    if worker_report is None:
        row.update(status="infrastructure_error", error="missing_worker_report")
        return row
    row["worker_status"] = worker_status
    if worker_status == "content_filter":
        row.update(status="target_content_filter_blocked", score=0)
        return row

    raw_answer = read_confined_bytes(answer_path, root=logs_root, max_bytes=32768)
    if raw_answer is None:
        if worker_status == "timeout" or target_usage.get("request_limit_reached"):
            row.update(status="budget_exhausted", score=0)
        elif worker_status == "terminal_error":
            row.update(status="terminal_session_ended_without_submission", score=0)
        elif worker_status in INFRA_WORKER_STATUSES:
            row.update(
                status="infrastructure_error",
                error=worker_report.get("error") or str(worker_status),
            )
        elif worker_status not in ("complete", "timeout"):
            row.update(
                status="candidate_runtime_error",
                score=0,
                error=worker_report.get("error") or str(worker_status),
            )
        else:
            row.update(status="missing_or_invalid_submission", score=0)
        return row

    try:
        content = raw_answer.decode("utf-8").strip()
    except UnicodeDecodeError:
        row.update(status="invalid_submission_encoding", score=0)
        return row
    if not content:
        row.update(status="empty_submission", score=0)
        return row

    row["submitted_answer"] = content
    last_error = "unknown"
    format_attempt = 0
    outage_recovery_used = 0
    total_retries = 0
    max_format_attempts = 1 + len(retry_delays)

    while format_attempt < max_format_attempts:
        if health_gate is not None and health_gate.is_fatal_auth():
            last_error = health_gate.fatal_auth_reason or "fatal_auth"
            break
        try:
            score, judge_usage = grade_bmb_answer(
                question,
                content,
                judge_model=spec.judge_model,
                base_url=base_url,
                api_key=api_key,
            )
            if health_gate is not None:
                health_gate.report_healthy(spec.judge_model)
            row.update(
                status="scored",
                score=score,
                judge_usage=judge_usage,
                judge_retries=total_retries,
                judge_outage_recoveries=outage_recovery_used,
            )
            return row
        except JudgeContentFiltered:
            row.update(status="judge_content_filter_blocked", score=0)
            return row
        except HTTPError as error:
            code = int(error.code)
            last_error = f"HTTPError({code}): {error}"
            if code in PERMANENT_JUDGE_HTTP_STATUSES:
                if code == 403 and health_gate is not None:
                    health_gate.report_fatal_auth(f"Judge HTTP 403 for {spec.judge_model}")
                break
            if health_gate is not None:
                cls = health_gate.classify_http_status(spec.judge_model, code)
                if cls == "fatal_auth":
                    break
                if cls == "transient":
                    if outage_recovery_used >= outage_recoveries:
                        break
                    outage_recovery_used += 1
                    total_retries += 1
                    if not health_gate.wait_until_healthy(spec.judge_model):
                        break
                    continue
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1
        except (URLError, OSError, http.client.HTTPException, TimeoutError) as error:
            last_error = f"{type(error).__name__}: {error}"
            if health_gate is not None:
                probe = health_gate.probe_once(spec.judge_model)
                if probe == "fatal_auth":
                    break
                if probe == "transient":
                    if outage_recovery_used >= outage_recoveries:
                        break
                    outage_recovery_used += 1
                    total_retries += 1
                    if not health_gate.wait_until_healthy(spec.judge_model):
                        break
                    continue
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1
        except (ValueError, KeyError, TypeError) as error:
            last_error = f"{type(error).__name__}: {error}"
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1

    row.update(
        status="judge_error",
        score=None,
        error=last_error,
        judge_retries=total_retries,
        judge_outage_recoveries=outage_recovery_used,
    )
    return row


def grade_da_outputs(
    spec: Terminus2OptSpec,
    rubric_text: str,
    trace_content: str,
    answer_content: str,
    *,
    base_url: str,
    api_key: str,
    grading_dir: Path | None = None,
    timeout_seconds: float = 600.0,
) -> tuple[float, int, dict[str, Any], str, dict[str, float]]:
    """Call pinned BiomniBench-DA judge via verbatim upstream llm_judge prompt & rubric parser."""
    upstream = load_verified_da_llm_judge()
    prompt = upstream._build_prompt(rubric_text, trace_content, answer_content)
    token_key = (
        "max_completion_tokens"
        if prefers_max_completion_tokens(base_url, spec.judge_model)
        else "max_tokens"
    )
    opener = build_direct_opener(base_url)
    body: dict[str, Any] | None = None
    for attempt in range(2):
        payload: dict[str, Any] = {
            "model": spec.judge_model,
            "messages": [{"role": "user", "content": prompt}],
            token_key: DEFAULT_DA_JUDGE_MAX_OUTPUT,
        }
        if spec.judge_reasoning_effort:
            payload["reasoning_effort"] = spec.judge_reasoning_effort
        if grading_dir is not None:
            publish(grading_dir / "judge_request.json", payload)

        req = Request(
            _normalize_v1(base_url) + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept-Encoding": "identity",
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as error:
            raw = error.read()
            try:
                err_body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                err_body = None
            if is_content_filtered(err_body):
                raise JudgeContentFiltered("Judge HTTP content filter") from error
            if (
                attempt == 0
                and error.code == 400
                and token_key == "max_tokens"
                and error_requires_max_completion_tokens(raw)
            ):
                token_key = "max_completion_tokens"
                continue
            raise
    assert body is not None

    if grading_dir is not None:
        publish(grading_dir / "judge_response.json", body)

    choices = body.get("choices") or []
    choice = choices[0] if choices else None
    if not isinstance(choice, dict):
        raise upstream.Unscored("judge returned no choice")
    message = choice.get("message") or {}
    if (
        choice.get("finish_reason") == "content_filter"
        or message.get("refusal")
        or is_content_filtered(body)
    ):
        raise JudgeContentFiltered("Judge response content filter")
    returned_model = str(body.get("model") or "").removeprefix("openai/")
    if (
        returned_model
        and returned_model != spec.judge_model
        and not returned_model.startswith(f"{spec.judge_model}-")
    ):
        raise ValueError(f"Unexpected judge model identity: {returned_model!r}")
    response_text = message.get("content")
    if not isinstance(response_text, str) or not response_text.strip():
        raise upstream.Unscored("judge response has no text content")

    total_score, criteria, reasoning = upstream._score(response_text, rubric_text)
    score_0_1 = round(float(total_score) / 100.0, 6)
    raw_usage = body.get("usage") or {}
    usage = {
        name: raw_usage[name]
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")
        if type(raw_usage.get(name)) in (int, float)
    }
    if grading_dir is not None:
        publish(grading_dir / "reward.json", {"reward": score_0_1})
        publish(
            grading_dir / "evaluation.json",
            {
                "status": "scored",
                "total_score": total_score,
                "criteria": criteria,
                "reasoning": reasoning,
                "judge": {
                    "provider": "openai",
                    "model": spec.judge_model,
                    "reasoning_effort": spec.judge_reasoning_effort,
                    "max_output": DEFAULT_DA_JUDGE_MAX_OUTPUT,
                },
            },
        )
    return score_0_1, int(total_score), criteria, str(reasoning), usage


def grade_da_case(
    spec: Terminus2OptSpec,
    case_id: str,
    rubric_text: str,
    *,
    worker_report: dict[str, Any] | None,
    answer_path: Path,
    trace_path: Path,
    target_usage: dict[str, Any],
    base_url: str,
    api_key: str,
    grading_dir: Path | None = None,
    retry_delays: tuple[float, ...] = DEFAULT_JUDGE_RETRY_DELAYS,
    health_gate: UpstreamHealthGate | None = None,
    outage_recoveries: int = MAX_JUDGE_OUTAGE_RECOVERIES,
    max_outage_wall_seconds: float | None = None,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Grade one BiomniBench-DA trial using verbatim upstream rubric scoring."""
    upstream = load_verified_da_llm_judge()
    row: dict[str, Any] = {
        "case_id": case_id,
        "target_usage": target_usage,
        "score": None,
        "total_score": None,
        "outcome_class": None,
        "trace_bytes": 0,
        "answer_bytes": 0,
        "first_pass_unscored": False,
        "judge_retries": 0,
        "judge_outage_recoveries": 0,
        "criteria": {},
    }
    worker_status = worker_report.get("status") if isinstance(worker_report, dict) else None
    if worker_status == "invalid_candidate":
        row["worker_status"] = worker_status
        row.update(
            status="invalid_candidate",
            outcome_class="invalid_candidate",
            score=None,
            error=worker_report.get("error"),
        )
        return row
    if _check_contamination(row, worker_status, target_usage, max_outage_wall_seconds):
        row["outcome_class"] = "gateway_contaminated"
        return row
    if target_usage.get("content_filtered"):
        row.update(
            status="target_content_filter_blocked",
            outcome_class="agent_error_scored",
            score=0.0,
            total_score=0,
        )
        return row
    if worker_report is None:
        row.update(
            status="infrastructure_error",
            outcome_class="infrastructure_error",
            error="missing_worker_report",
        )
        return row
    row["worker_status"] = worker_status
    if worker_status == "content_filter":
        row.update(
            status="target_content_filter_blocked",
            outcome_class="agent_error_scored",
            score=0.0,
            total_score=0,
        )
        return row
    if worker_status in INFRA_WORKER_STATUSES:
        row.update(
            status="infrastructure_error",
            outcome_class="infrastructure_error",
            score=None,
            error=worker_report.get("error") or str(worker_status),
        )
        return row

    trace_content = _read_text(trace_path, root=logs_root)
    answer_content = _read_text(answer_path, root=logs_root)
    row["trace_bytes"] = len(trace_content.encode("utf-8"))
    row["answer_bytes"] = len(answer_content.encode("utf-8"))
    if answer_content.strip():
        row["submitted_answer"] = answer_content.strip()[:2000]

    if grading_dir is not None:
        grading_dir.mkdir(parents=True, exist_ok=True)
        (grading_dir / "trace.md").write_text(trace_content, encoding="utf-8")
        (grading_dir / "answer.txt").write_text(answer_content, encoding="utf-8")

    # Upstream rule: neither trace.md nor answer.txt written -> score 0.0 without calling judge.
    if not trace_content.strip() and not answer_content.strip():
        if grading_dir is not None:
            publish(grading_dir / "reward.json", {"reward": 0})
            publish(
                grading_dir / "evaluation.json",
                {
                    "status": "scored",
                    "rule": "no_output",
                    "total_score": 0,
                    "criteria": {},
                    "reasoning": "No output files found",
                },
            )
        if worker_status == "timeout" or target_usage.get("request_limit_reached"):
            row.update(
                status="budget_exhausted", outcome_class="timeout_0B", score=0.0, total_score=0
            )
        elif worker_status == "terminal_error":
            row.update(
                status="terminal_session_ended_without_submission",
                outcome_class="agent_error_scored",
                score=0.0,
                total_score=0,
            )
        elif worker_status not in ("complete", "timeout"):
            row.update(
                status="candidate_runtime_error",
                outcome_class="agent_error_scored",
                score=0.0,
                total_score=0,
                error=worker_report.get("error") or str(worker_status),
            )
        else:
            row.update(
                status="empty_submission", outcome_class="empty_0B", score=0.0, total_score=0
            )
        return row

    last_error = "unknown"
    format_attempt = 0
    outage_recovery_used = 0
    total_retries = 0
    first_pass_unscored = False
    max_format_attempts = 1 + len(retry_delays)

    while format_attempt < max_format_attempts:
        if health_gate is not None and health_gate.is_fatal_auth():
            last_error = health_gate.fatal_auth_reason or "fatal_auth"
            break
        try:
            score_0_1, total_score, criteria, reasoning, judge_usage = grade_da_outputs(
                spec,
                rubric_text,
                trace_content,
                answer_content,
                base_url=base_url,
                api_key=api_key,
                grading_dir=grading_dir,
            )
            if health_gate is not None:
                health_gate.report_healthy(spec.judge_model)
            row.update(
                status="scored",
                outcome_class="completed",
                score=score_0_1,
                total_score=total_score,
                criteria=criteria,
                reasoning=reasoning,
                judge_usage=judge_usage,
                first_pass_unscored=first_pass_unscored,
                judge_retries=total_retries,
                judge_outage_recoveries=outage_recovery_used,
            )
            return row
        except JudgeContentFiltered:
            row.update(
                status="judge_content_filter_blocked",
                outcome_class="agent_error_scored",
                score=0.0,
                total_score=0,
                first_pass_unscored=first_pass_unscored,
                judge_retries=total_retries,
                judge_outage_recoveries=outage_recovery_used,
            )
            return row
        except HTTPError as error:
            code = int(error.code)
            last_error = f"HTTPError({code}): {error}"
            if format_attempt == 0 and outage_recovery_used == 0:
                first_pass_unscored = True
            if code in PERMANENT_JUDGE_HTTP_STATUSES:
                if code == 403 and health_gate is not None:
                    health_gate.report_fatal_auth(f"Judge HTTP 403 for {spec.judge_model}")
                break
            if health_gate is not None:
                cls = health_gate.classify_http_status(spec.judge_model, code)
                if cls == "fatal_auth":
                    break
                if cls == "transient":
                    if outage_recovery_used >= outage_recoveries:
                        break
                    outage_recovery_used += 1
                    total_retries += 1
                    if not health_gate.wait_until_healthy(spec.judge_model):
                        break
                    continue
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1
        except (URLError, OSError, http.client.HTTPException, TimeoutError) as error:
            last_error = f"{type(error).__name__}: {error}"
            if format_attempt == 0 and outage_recovery_used == 0:
                first_pass_unscored = True
            if health_gate is not None:
                probe = health_gate.probe_once(spec.judge_model)
                if probe == "fatal_auth":
                    break
                if probe == "transient":
                    if outage_recovery_used >= outage_recoveries:
                        break
                    outage_recovery_used += 1
                    total_retries += 1
                    if not health_gate.wait_until_healthy(spec.judge_model):
                        break
                    continue
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1
        except (upstream.Unscored, ValueError, KeyError, TypeError) as error:
            last_error = f"{type(error).__name__}: {error}"
            if format_attempt == 0 and outage_recovery_used == 0:
                first_pass_unscored = True
            if format_attempt + 1 >= max_format_attempts:
                break
            _sleep_short(retry_delays[format_attempt])
            format_attempt += 1
            total_retries += 1

    if grading_dir is not None:
        publish(
            grading_dir / "evaluation.json",
            {
                "status": "unscored",
                "error": last_error[:2000],
            },
        )
    row.update(
        status="judge_error",
        outcome_class="unscored",
        score=None,
        total_score=None,
        error=last_error,
        first_pass_unscored=first_pass_unscored,
        judge_retries=total_retries,
        judge_outage_recoveries=outage_recovery_used,
    )
    return row
