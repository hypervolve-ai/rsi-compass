"""Public upstream health gate, retry backoff schedules, and contamination helpers."""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from typing import Any
import urllib.error
from urllib.parse import urlsplit
import urllib.request
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 520, 522, 524, 529})
FATAL_HTTP_CODES = frozenset({401, 403})
# Cumulative proxy backoff: 3+6+12+24+48 + 9*60 = 633s (~10.5 min).
PROXY_RETRY_BACKOFFS: tuple[float, ...] = (
    3,
    6,
    12,
    24,
    48,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
)
# Cumulative health probe backoff: 5+10+15+30+30 + 9*60 = 630s (~10.5 min).
HEALTH_PROBE_BACKOFFS: tuple[float, ...] = (
    5,
    10,
    15,
    30,
    30,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
    60,
)
MAX_TRIAL_RECOVERY_ATTEMPTS = 2
MAX_CONTAMINATION_RECOVERY_ATTEMPTS = 2
MAX_JUDGE_OUTAGE_RECOVERIES = 2
# Score-blind per-trial cumulative outage stop-loss threshold for Terminus2OPT.
MAX_TRIAL_OUTAGE_WALL_SECONDS = 360.0
CONTAMINATION_COOLDOWN_SECONDS = 45.0
UPSTREAM_REQUEST_TIMEOUT_SECONDS = 420.0


class NoRedirect(HTTPRedirectHandler):
    """Refuse HTTP redirects on model/judge API requests so credentials never follow redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Blocked redirect: {msg}", headers, fp)


def resolve_outage_threshold(override: float | None = None) -> float:
    """Resolve cumulative per-trial outage stop-loss seconds from override or environment."""
    if override is not None:
        return max(0.0, float(override))
    raw = os.environ.get("T2OPT_MAX_OUTAGE_WALL_SEC", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return MAX_TRIAL_OUTAGE_WALL_SECONDS


def prefers_max_completion_tokens(base_url: str, model: str) -> bool:
    """Return True when official OpenAI reasoning models require max_completion_tokens."""
    host = (urlsplit(base_url).hostname or "").lower()
    if host != "api.openai.com":
        return False
    lower = model.strip().lower().removeprefix("openai/")
    return lower.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))


def error_requires_max_completion_tokens(raw_body: bytes | str | None) -> bool:
    """Detect HTTP 400 bodies asking callers to use max_completion_tokens instead of max_tokens."""
    if not raw_body:
        return False
    text = (
        raw_body.decode("utf-8", errors="replace") if isinstance(raw_body, bytes) else str(raw_body)
    )
    lower = text.lower()
    return "max_completion_tokens" in lower and "max_tokens" in lower


def build_direct_opener(base_url: str, *, allow_redirects: bool = False):
    """Build a urllib opener respecting NO_PROXY and bypassing proxies for loopback addresses."""
    host = (urlsplit(base_url).hostname or "").lower()
    handlers: list[Any] = []
    no_proxy_entries = [
        item.strip().lower()
        for item in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").split(",")
        if item.strip()
    ]
    bypass = host in ("127.0.0.1", "localhost", "::1") or any(
        host == entry.lstrip(".") or host.endswith("." + entry.lstrip("."))
        for entry in no_proxy_entries
        if entry != "*"
    )
    if bypass:
        handlers.append(ProxyHandler({}))
    if not allow_redirects:
        handlers.append(NoRedirect())
    return build_opener(*handlers)


def row_is_gateway_contaminated(
    row: dict[str, Any], threshold: float | None = MAX_TRIAL_OUTAGE_WALL_SECONDS
) -> bool:
    """Return True when a trial exceeded the score-blind cumulative upstream outage budget."""
    usage = row.get("target_usage") if isinstance(row, dict) else None
    if not isinstance(usage, dict):
        return False
    if usage.get("gateway_contaminated"):
        return True
    if threshold is None or threshold <= 0:
        return False
    try:
        outage_wall = float(usage.get("outage_wall_sec") or 0.0)
    except (TypeError, ValueError):
        return False
    return outage_wall >= threshold


class UpstreamHealthGate:
    """Single-flight upstream health probe and instant recovery wake-up across concurrent slots."""

    def __init__(
        self,
        upstream_base: str,
        api_key: str,
        *,
        opener=None,
        probe_backoffs: tuple[float, ...] = HEALTH_PROBE_BACKOFFS,
        probe_timeout_sec: float = 45.0,
    ) -> None:
        self.upstream_base = upstream_base.rstrip("/")
        if not self.upstream_base.endswith("/v1"):
            self.upstream_base += "/v1"
        self.api_key = api_key
        self.probe_backoffs = tuple(probe_backoffs)
        self.probe_timeout_sec = float(probe_timeout_sec)
        self.opener = opener if opener is not None else build_direct_opener(self.upstream_base)
        self._cond = threading.Condition()
        self._probing: set[str] = set()
        self._unhealthy: set[str] = set()
        self._healthy_seq: dict[str, int] = {}
        self._probe_round: dict[str, int] = {}
        self._next_probe_at: dict[str, float] = {}
        self._fatal_auth = False
        self.fatal_auth_reason: str | None = None

    def is_fatal_auth(self) -> bool:
        with self._cond:
            return self._fatal_auth

    def report_healthy(self, model: str) -> None:
        with self._cond:
            self._unhealthy.discard(model)
            self._next_probe_at[model] = 0.0
            self._healthy_seq[model] = self._healthy_seq.get(model, 0) + 1
            self._cond.notify_all()

    def report_transient(self, model: str) -> None:
        with self._cond:
            self._unhealthy.add(model)

    def report_fatal_auth(self, reason: str = "fatal_auth") -> None:
        with self._cond:
            self._fatal_auth = True
            self.fatal_auth_reason = reason
            self._cond.notify_all()

    def classify_http_status(self, model: str, status_code: int) -> str:
        """Classify an HTTP error status, verifying 401/403 via a quick probe before failing."""
        if status_code in TRANSIENT_HTTP_CODES or 500 <= status_code < 600:
            return "transient"
        if status_code in FATAL_HTTP_CODES:
            probe = self.probe_once(model)
            if probe == "fatal_auth":
                self.report_fatal_auth(f"HTTP {status_code} confirmed by probe for {model}")
                return "fatal_auth"
            return probe
        return "other"

    def wait_for_recovery_or_delay(
        self, model: str, delay_sec: float, *, allow_early_wake: bool = True
    ) -> bool:
        """Sleep up to delay_sec; wake early when any sibling reports healthy or fatal auth."""
        delay_sec = max(0.0, float(delay_sec))
        with self._cond:
            if self._fatal_auth:
                return False
            seq0 = self._healthy_seq.get(model, 0)
            if not allow_early_wake:
                self._cond.wait_for(lambda: self._fatal_auth, timeout=delay_sec)
                return not self._fatal_auth
            floor = min(delay_sec, 3.0)
            if floor > 0:
                self._cond.wait_for(lambda: self._fatal_auth, timeout=floor)
                if self._fatal_auth:
                    return False
            rem = delay_sec - floor
            if rem > 0:
                self._cond.wait_for(
                    lambda: self._fatal_auth or self._healthy_seq.get(model, 0) > seq0,
                    timeout=rem,
                )
            return not self._fatal_auth

    def probe_once(self, model: str) -> str:
        """Send one minimal health probe to /chat/completions and classify the response."""
        token_key = (
            "max_completion_tokens"
            if prefers_max_completion_tokens(self.upstream_base, model)
            else "max_tokens"
        )
        for attempt in range(2):
            body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                token_key: 16,
            }
            if model.lower().startswith("glm-"):
                body["reasoning_effort"] = "low"
            req = urllib.request.Request(
                f"{self.upstream_base}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept-Encoding": "identity",
                },
                method="POST",
            )
            try:
                with self.opener.open(req, timeout=self.probe_timeout_sec) as resp:
                    resp.read()
                    if 200 <= resp.status < 300:
                        return "healthy"
                    if resp.status in FATAL_HTTP_CODES:
                        return "fatal_auth"
                    if resp.status in TRANSIENT_HTTP_CODES or 500 <= resp.status < 600:
                        return "transient"
                    return "permanent_error"
            except urllib.error.HTTPError as err:
                raw_err = b""
                try:
                    raw_err = err.read()
                except Exception:
                    pass
                try:
                    err.close()
                except Exception:
                    pass
                if (
                    attempt == 0
                    and err.code == 400
                    and token_key == "max_tokens"
                    and error_requires_max_completion_tokens(raw_err)
                ):
                    token_key = "max_completion_tokens"
                    continue
                if err.code in FATAL_HTTP_CODES:
                    return "fatal_auth"
                if err.code in TRANSIENT_HTTP_CODES or 500 <= err.code < 600:
                    return "transient"
                return "permanent_error"
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
                return "transient"
        return "permanent_error"

    def wait_until_healthy(self, model: str, *, backoffs: tuple[float, ...] | None = None) -> bool:
        """Block until upstream responds healthy (single-flight per model, up to ~10.5 min)."""
        schedule = self.probe_backoffs if backoffs is None else tuple(backoffs)
        max_rounds = len(schedule) + 1
        with self._cond:
            if self._fatal_auth:
                return False
            seq0 = self._healthy_seq.get(model, 0)
            round0 = self._probe_round.get(model, 0)

        while True:
            delay = 0.0
            with self._cond:
                while True:
                    if self._fatal_auth:
                        return False
                    if self._healthy_seq.get(model, 0) > seq0:
                        return True
                    elapsed_rounds = self._probe_round.get(model, 0) - round0
                    if elapsed_rounds >= max_rounds:
                        return False
                    cooldown_rem = self._next_probe_at.get(model, 0.0) - time.monotonic()
                    if model not in self._probing and cooldown_rem <= 0:
                        self._probing.add(model)
                        delay = schedule[elapsed_rounds] if elapsed_rounds < len(schedule) else 0.0
                        break
                    wait_sec = (
                        cooldown_rem
                        if model not in self._probing and cooldown_rem > 0
                        else (schedule[min(elapsed_rounds, len(schedule) - 1)] if schedule else 5.0)
                    )
                    self._cond.wait(timeout=max(0.01, wait_sec))

            status = "transient"
            try:
                status = self.probe_once(model)
            finally:
                with self._cond:
                    if status == "transient":
                        self._probe_round[model] = self._probe_round.get(model, 0) + 1
                        if delay > 0:
                            self._next_probe_at[model] = max(
                                self._next_probe_at.get(model, 0.0), time.monotonic() + delay
                            )
                    self._probing.discard(model)
                    self._cond.notify_all()

            if status == "healthy":
                self.report_healthy(model)
                return True
            if status == "fatal_auth":
                self.report_fatal_auth(f"Health probe returned fatal auth for {model}")
                return False
            if status == "permanent_error":
                return False
            self.report_transient(model)

    def wait_for_congestion_relief(
        self,
        model: str,
        *,
        cooldown_sec: float = CONTAMINATION_COOLDOWN_SECONDS,
        required_healthy_probes: int = 2,
        fast_probe_sec: float = 15.0,
    ) -> bool:
        """Cool down after cumulative outage contamination, then require fast healthy probes."""
        if not self.wait_for_recovery_or_delay(model, cooldown_sec, allow_early_wake=False):
            return False
        consecutive = 0
        max_checks = max(required_healthy_probes * 3, 6)
        for _ in range(max_checks):
            if self.is_fatal_auth():
                return False
            t0 = time.monotonic()
            status = self.probe_once(model)
            elapsed = time.monotonic() - t0
            if status == "fatal_auth":
                self.report_fatal_auth(f"Congestion probe returned fatal auth for {model}")
                return False
            if status == "permanent_error":
                return False
            if status == "healthy" and elapsed <= fast_probe_sec:
                consecutive += 1
                if consecutive >= required_healthy_probes:
                    self.report_healthy(model)
                    return True
                continue
            consecutive = 0
            self.report_transient(model)
            if not self.wait_until_healthy(model):
                return False
        return self.wait_until_healthy(model)
