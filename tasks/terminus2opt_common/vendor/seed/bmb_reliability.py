"""Retry policy and durable per-case state for screened benchmark runs."""

import asyncio
import errno
import fcntl
import json
import math
import os
import random
import re
import socket
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError


POLICY_VERSION = 1
RETRY_DELAYS = (2, 8)
FILTER_CODES = frozenset({"content_filter", "content_policy_violation", "responsibleaipolicyviolation",
                          "claude_refusal_blocked", "refusal"})
TRANSIENT_STATUS = {429, 502, 503, 504, 529}
TRANSIENT_CODES = {"rate_limit_error", "overloaded_error", "service_unavailable", "upstream_unavailable", "server_error"}
PERMANENT_CODES = {"insufficient_quota", "billing_error", "quota_exceeded", "enforced_spend_limit_reached"}
BUDGET_CODE = "bmb_model_request_limit"
STATE_DIRECTORY_ENV = "BMB_MANAGED_TARGET_DIR"
ATTEMPT_ENV = "BMB_MANAGED_ATTEMPT"
CONTINUATION_ENV = "BMB_MANAGED_RESUME_PLAN"


def safe_id(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) else None


def header_value(headers, name):
    return next((v for k, v in (headers or {}).items() if k.lower() == name), None)


def request_id(headers, payload):
    return safe_id(header_value(headers, "x-request-id") or header_value(headers, "request-id") or
                   (payload.get("request_id") if isinstance(payload, dict) else None))


def retry_after(headers):
    value = header_value(headers, "retry-after")
    if value is None:
        return None
    try:
        if str(value).isdigit():
            seconds = float(value)
            return seconds if math.isfinite(seconds) else None
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (OverflowError, ValueError, TypeError):
        return None


@dataclass(frozen=True)
class Failure:
    kind: str
    code: str
    http_status: int | None = None
    request_id: str | None = None
    wait: float | None = None

    @property
    def can_retry(self):
        return self.kind in ("transient_http", "transient_connect")

    @property
    def can_resume(self):
        return self.can_retry or self.kind in ("stream_interrupted", "ambiguous_transport", "terminal_interrupted")


class EvaluationFailure(RuntimeError):
    def __init__(self, failure):
        self.failure = failure
        super().__init__(f"{failure.kind}: {failure.code}")


def response_failure(status, headers=None, payload=None):
    obj = payload if isinstance(payload, dict) else {}
    error = obj.get("error", obj)
    error = error if isinstance(error, dict) else {}
    details = error.get("details")
    codes = [safe_id(details.get("error_code")) if isinstance(details, dict) else None,
             safe_id(error.get("code")), safe_id(error.get("type"))]
    codes = [code.lower() for code in codes if code]
    code = next(iter(codes), "upstream_error")
    should_retry = str(header_value(headers, "x-should-retry") or "").lower()
    if FILTER_CODES.intersection(codes):
        kind, code = "safety", "content_filter"
    elif BUDGET_CODE in codes:
        kind, code = "budget", BUDGET_CODE
    elif status in (401, 402, 403, 404) or PERMANENT_CODES.intersection(codes):
        kind = "configuration"
    elif should_retry != "false" and (
        status in TRANSIENT_STATUS or status == 500 and should_retry == "true"
        or status == 200 and TRANSIENT_CODES.intersection(codes)
    ):
        kind = "transient_http"
    elif status == 400:
        kind = "unknown_400" if code == "upstream_error" else "request_rejected"
    else:
        kind = "request_rejected"
    return Failure(kind, code, status, request_id(headers, obj), retry_after(headers))


def http_failure(error):
    with error:
        try:
            payload = json.loads(error.read(65536))
        except (OSError, TypeError, ValueError):
            payload = None
    return response_failure(error.code, error.headers, payload)


def transport_failure(error):
    if isinstance(error, HTTPError):
        return http_failure(error)
    cause = error.reason if isinstance(error, URLError) else error
    visited = set()
    while isinstance(cause, BaseException) and id(cause) not in visited:
        visited.add(id(cause))
        if isinstance(cause, socket.gaierror):
            if cause.errno == socket.EAI_AGAIN:
                return Failure("transient_connect", "dns_temporary")
            return Failure("configuration", "dns_resolution_failed")
        if isinstance(cause, ConnectionRefusedError) or getattr(cause, "errno", None) in (
            errno.ENETUNREACH, errno.EHOSTUNREACH,
        ) or type(cause).__name__ in ("ConnectTimeout", "PoolTimeout"):
            return Failure("transient_connect", "connect_failed")
        if type(cause).__name__ in ("SSLError", "SSLCertVerificationError", "CertificateError"):
            return Failure("configuration", "tls_verification_failed")
        cause = cause.__cause__ or cause.__context__
    return Failure("ambiguous_transport", "request_delivery_unknown")


def retry_delay(failure, index, remaining):
    if not failure.can_retry or index >= len(RETRY_DELAYS):
        return None
    delay = max(RETRY_DELAYS[index] + random.uniform(0, 0.5), failure.wait or 0)
    return delay if delay + 0.1 < remaining else None


@contextmanager
def retry_slot(directory):
    """One of four shared retry slots. A dead process releases its lock."""
    if directory is None:
        yield True
        return
    for i in range(4):
        with (directory / f"retry-{i}.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield True
            return
    yield False


def retry_call(call, remaining, slots=None):
    for index in range(len(RETRY_DELAYS) + 1):
        while True:
            with retry_slot(slots if index else None) as acquired:
                if acquired:
                    try:
                        return call(index)
                    except EvaluationFailure as error:
                        if index and error.failure.kind == "budget":
                            raise previous from error
                        previous = error
                    break
            if remaining() <= 0.1:
                raise previous
            time.sleep(max(0, min(0.2, remaining())))
        delay = retry_delay(previous.failure, index, remaining())
        if delay is None:
            raise previous
        time.sleep(delay)


async def retry_async(call, remaining, slots=None):
    for index in range(len(RETRY_DELAYS) + 1):
        while True:
            with retry_slot(slots if index else None) as acquired:
                if acquired:
                    try:
                        return await call(index)
                    except EvaluationFailure as error:
                        if index and error.failure.kind == "budget":
                            raise previous from error
                        previous = error
                    break
            if remaining() <= 0.1:
                raise previous
            await asyncio.sleep(max(0, min(0.2, remaining())))
        delay = retry_delay(previous.failure, index, remaining())
        if delay is None:
            raise previous
        await asyncio.sleep(delay)


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        try:
            json.dump(value, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(handle.name, path)
        finally:
            if os.path.exists(handle.name):
                os.unlink(handle.name)


def agent_case_state(trial):
    directory = os.environ.get(STATE_DIRECTORY_ENV)
    if directory is None:
        return None
    case, split, unique_id = trial.rpartition("__")
    if not split or not unique_id or not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError("A managed evaluation requires a named Harbor trial")
    return CaseState(Path(directory) / case)


class CaseState:
    def __init__(self, directory):
        self.directory = directory
        self.path = directory / "state.json"

    def initialize(self, seconds, turns, request_limit, *, turns_are_generations=False):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "state.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if self.path.exists():
                raise FileExistsError("The case already has a budget ledger")
            atomic_json(self.path, {
                "version": POLICY_VERSION, "seconds": seconds, "turn_limit": turns, "request_limit": request_limit,
                "turns_are_generations": turns_are_generations,
                "seconds_used": 0, "turns_used": 0, "generations": 0, "requests": 0,
                "active": None, "attempts": {}, "resume": None, "failure": None,
                "command_pending": False, "request_pending": None, "retry_not_before": None,
            })

    def bind_workspace(self, path):
        info = path.stat()
        with self.edit() as data:
            if "workspace" in data:
                raise ValueError("The case workspace is already bound")
            data["workspace"] = {"path": str(path.resolve(strict=True)), "identity": [info.st_dev, info.st_ino]}

    def workspace(self):
        saved = self.read()["workspace"]
        path = Path(saved["path"])
        info = path.stat()
        if not path.is_dir() or path.resolve(strict=True) != path or [info.st_dev, info.st_ino] != saved["identity"]:
            raise ValueError("The original case workspace has changed")
        return path

    def read(self):
        data = json.loads(self.path.read_text())
        if data.get("version") != POLICY_VERSION:
            raise ValueError("Unexpected case ledger version")
        return data

    @contextmanager
    def edit(self):
        with (self.directory / "state.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            data = self.read()
            yield data
            atomic_json(self.path, data)

    def begin(self, trial, phase):
        with self.edit() as data:
            if data["active"] or data["request_pending"] is not None or phase in data["attempts"] or (data["failure"] or {}).get("kind") == "safety":
                raise EvaluationFailure(Failure("configuration", "case_lease_conflict"))
            previous = data["attempts"]
            allowed = (phase in ("baseline", "infra-retry", "probe") and not previous or
                       phase == "resume" and data["resume"] is not None and len(previous) == 1)
            if not allowed:
                raise EvaluationFailure(Failure("configuration", "case_attempt_not_reserved"))
            remaining = data["seconds"] - data["seconds_used"]
            if self.exhausted(data) or remaining <= 0:
                raise EvaluationFailure(Failure("budget", BUDGET_CODE))
            now = time.time()
            hold_until = data["resume"].get("not_before") if phase == "resume" else None
            entry = {"trial": trial, "started_at": now, "deadline": now + remaining, "phase": phase,
                     "hold_until": hold_until}
            data.update(active=entry, failure=None, retry_not_before=None)
            data["attempts"][phase] = entry
            return remaining

    def finish(self, trial):
        with self.edit() as data:
            active = data["active"]
            if active is None or active["trial"] != trial:
                raise ValueError("Cannot close a different case lease")
            elapsed = max(0, time.time() - active["started_at"])
            data["seconds_used"] = min(data["seconds"], data["seconds_used"] + elapsed)
            data["attempts"][active["phase"]].update(elapsed_seconds=elapsed, failure=data["failure"])
            data["active"] = None

    def remaining(self):
        active = self.read()["active"]
        return max(0, active["deadline"] - time.time()) if active else 0

    def resume_wait(self):
        active = self.read()["active"] or {}
        return max(0, (active.get("hold_until") or 0) - time.time())

    @staticmethod
    def exhausted(data):
        limit = data["request_limit"]
        return data["turns_used"] >= data["turn_limit"] or (limit is not None and data["generations"] >= limit)

    def reserve_resume(self, source, spent, turns):
        with self.edit() as data:
            if (data["active"] or data["resume"] is not None or len(data["attempts"]) != 1
                    or data["command_pending"] or data["request_pending"] is not None
                    or (data["failure"] or {}).get("kind") == "safety"):
                return None
            data["seconds_used"] = min(data["seconds"], max(data["seconds_used"], spent))
            data["turns_used"] = max(data["turns_used"], turns)
            remaining = data["seconds"] - data["seconds_used"]
            not_before = data.get("retry_not_before")
            hold = max(0, (not_before or 0) - time.time())
            if self.exhausted(data) or remaining < hold + 1:
                return None
            data["resume"] = {"source": source, "seconds_left": remaining, "not_before": not_before}
            return remaining

    def begin_request(self, generate=True):
        with self.edit() as data:
            if (failure := data["failure"]) is not None and (generate or failure["kind"] == "safety"):
                raise EvaluationFailure(Failure(**failure))
            if data["request_pending"] is not None:
                raise EvaluationFailure(Failure("ambiguous_transport", "request_outcome_unverified"))
            if data["active"] is None or time.time() >= data["active"]["deadline"]:
                raise EvaluationFailure(Failure("budget", BUDGET_CODE))
            if time.time() < (data["active"].get("hold_until") or 0):
                raise EvaluationFailure(Failure("configuration", "resume_requested_before_retry_after"))
            logical = data["requests"] + 1
            data["request_pending"] = logical
            return logical

    def finish_request(self, logical):
        with self.edit() as data:
            if data["request_pending"] != logical:
                raise ValueError("Cannot close a different logical request")
            data["request_pending"] = None

    def dispatch(self, logical, generate=True, turns=None):
        with self.edit() as data:
            if data["request_pending"] != logical:
                raise EvaluationFailure(Failure("configuration", "request_lease_conflict"))
            if (failure := data["failure"]) is not None and (generate or failure["kind"] == "safety"):
                raise EvaluationFailure(Failure(**failure))
            active = data["active"]
            if turns is not None:
                if turns < data["turns_used"]:
                    raise EvaluationFailure(Failure("configuration", "session_turn_count_regressed"))
                data["turns_used"] = turns
            request_limit = data["request_limit"]
            if (active is None or time.time() >= active["deadline"] or generate and (
                request_limit is not None and data["generations"] >= request_limit
                or turns is not None and turns > data["turn_limit"]
            )):
                raise EvaluationFailure(Failure("budget", BUDGET_CODE))
            data["generations"] += int(generate)
            data["requests"] += 1
            if data.get("turns_are_generations"):
                data["turns_used"] = data["generations"]
            return data["requests"], active["phase"]

    def fail(self, failure):
        with self.edit() as data:
            fields = asdict(failure)
            if (data["failure"] or {}).get("kind") != "safety" and data["failure"] != fields:
                data["failure"] = fields
                data["retry_not_before"] = time.time() + failure.wait if failure.wait else None

    def observe(self, *, turns=None, command_pending=None):
        with self.edit() as data:
            if turns is not None:
                data["turns_used"] = max(turns, data["turns_used"])
            if command_pending is not None:
                data["command_pending"] = command_pending
