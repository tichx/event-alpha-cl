"""Server-Side Cutoff-Locked Proxy & MCP Tool Handler for Epochal Time Portal.

Enforces strict point-in-time (PIT) anti-leakage invariants for EventAlpha-CL:
1. Locked `Accept-Datetime` header set exclusively from the harness's `cutoff_utc`.
   Candidate agents cannot supply or override `Accept-Datetime` or query post-cutoff ranges.
2. Process-isolated API key (`EPOCHAL_API_KEY`) hidden from `__repr__`, tool schemas,
   responses, errors, and audit traces.
3. Defense-in-depth post-cutoff filtering: every returned search result or fetched page
   with a non-null `published_at` is verified `<= cutoff_utc` (fail-closed on malformed dates).
4. Hard per-episode query budgets (`max_searches`, `max_fetches`).
5. Cryptographically hash-chained, immutable `query_audit_trace` for CoT verification.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Callable
import urllib.error
import urllib.request

DEFAULT_EPOCHAL_BASE_URL = "https://api.epochal.com"
DEFAULT_EPOCHAL_ENV_PATH = (
    "/home/antigravity/.gemini/jetski/brain/"
    "v1/default/jetski_remote_agents_3p_devbox/"
    "a7279c76-9f16-4ecd-9bf2-8fca6ffb2d42/scratch/.epochal_env"
)
MIN_EPOCH_UTC = datetime(1970, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

FORBIDDEN_OVERRIDE_KEYS = frozenset(
    {
        "accept_datetime",
        "as_of",
        "cutoff",
        "cutoff_utc",
        "headers",
        "http_headers",
        "extra_headers",
        "request_headers",
        "api_key",
        "x_api_key",
        "epochal_api_key",
        "authorization",
        "base_url",
        "endpoint",
        "transport",
    }
)

ALLOWED_SEARCH_OPTION_KEYS = frozenset(
    {
        "domains",
        "exclude_domains",
        "languages",
        "published_after",
        "published_before",
        "categories",
        "include_text",
        "max_snippet_characters",
    }
)

ALLOWED_FETCH_OPTION_KEYS = frozenset({"format"})


class TimePortalGatewayError(Exception):
    """Base exception for Epochal Time Portal Gateway failures."""


class CutoffViolationError(TimePortalGatewayError):
    """Raised when an agent attempts to override cutoff_utc or request post-cutoff data."""


class PostCutoffContentBlockedError(CutoffViolationError):
    """Raised when upstream content carries a post-cutoff or unverifiable published_at."""


class BudgetExceededError(TimePortalGatewayError):
    """Raised when an agent exceeds max_searches or max_fetches."""


def load_epochal_api_key(env_file_path: str | None = None) -> str:
    """Load EPOCHAL_API_KEY from environment or secure scratch file without logging it."""
    env_val = os.environ.get("EPOCHAL_API_KEY", "").strip()
    if env_val:
        return env_val

    candidate_path = env_file_path or os.environ.get(
        "EPOCHAL_ENV_FILE", DEFAULT_EPOCHAL_ENV_PATH
    )
    if candidate_path and os.path.isfile(candidate_path):
        with open(candidate_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key.strip() == "EPOCHAL_API_KEY":
                    cleaned = val.strip().strip('"').strip("'").strip()
                    if cleaned:
                        return cleaned

    raise TimePortalGatewayError(
        "EPOCHAL_API_KEY is not configured in environment or secure env file."
    )


def parse_utc_timestamp(value: str, *, date_only_end_of_day: bool = False) -> datetime:
    """Parse an RFC-3339 / ISO-8601 timestamp string into a UTC-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty string.")
    text = value.strip()

    # Handle bare YYYY-MM-DD dates
    if len(text) == 10 and text[4] == "-" and text[7] == "-" and "T" not in text:
        base_dt = datetime.strptime(text, "%Y-%m-%d")
        if date_only_end_of_day:
            return base_dt.replace(
                hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc
            )
        return base_dt.replace(tzinfo=timezone.utc)

    iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    dt = datetime.fromisoformat(iso_text)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include explicit UTC/timezone offset: {value!r}")
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a UTC datetime as canonical RFC-3339 string ending in Z."""
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.microsecond:
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_param_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _freeze_value(val: Any) -> Any:
    """Convert arbitrary JSON-like values into deeply immutable tuples/primitives."""
    if isinstance(val, dict):
        return tuple(
            sorted((str(k), _freeze_value(v)) for k, v in val.items())
        )
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_value(item) for item in val)
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


def _thaw_value(val: Any) -> Any:
    """Reconstruct plain JSON-serializable dicts/lists from frozen tuples."""
    if isinstance(val, tuple):
        if val and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in val
        ):
            # Distinguish key-value pairs from plain list tuples via explicit wrapper where needed
            pass
        return [_thaw_value(item) for item in val]
    return val


def _sanitize_params_for_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Scrub any sensitive or header-like keys from audit trace parameters."""
    sanitized: dict[str, Any] = {}
    for k, v in params.items():
        norm = _normalize_param_key(str(k))
        if norm in {
            "api_key",
            "x_api_key",
            "epochal_api_key",
            "authorization",
            "headers",
            "http_headers",
            "extra_headers",
            "request_headers",
        }:
            sanitized[str(k)] = "<REDACTED>"
        else:
            sanitized[str(k)] = copy.deepcopy(v)
    return sanitized


@dataclass(frozen=True)
class AuditTraceEntry:
    """Immutable, hash-chained audit record of a Time Portal tool invocation."""

    seq_id: int
    timestamp_utc: str
    tool_name: str
    locked_cutoff_utc: str
    status: str
    sanitized_params_json: str
    raw_result_count: int
    returned_result_count: int
    filtered_post_cutoff_count: int
    request_id: str | None
    detail: str
    prev_entry_sha256: str
    entry_sha256: str

    @property
    def sanitized_params(self) -> dict[str, Any]:
        return json.loads(self.sanitized_params_json)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "timestamp_utc": self.timestamp_utc,
            "tool_name": self.tool_name,
            "locked_cutoff_utc": self.locked_cutoff_utc,
            "status": self.status,
            "sanitized_params": json.loads(self.sanitized_params_json),
            "raw_result_count": self.raw_result_count,
            "returned_result_count": self.returned_result_count,
            "filtered_post_cutoff_count": self.filtered_post_cutoff_count,
            "request_id": self.request_id,
            "detail": self.detail,
            "prev_entry_sha256": self.prev_entry_sha256,
            "entry_sha256": self.entry_sha256,
        }


TransportCallable = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


class EpochalTimePortalGateway:
    """Cutoff-locked proxy and MCP JSON-RPC handler for Epochal Time Portal."""

    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        cutoff_utc: str,
        max_searches: int = 5,
        max_fetches: int = 5,
        *,
        api_key: str | None = None,
        env_file_path: str | None = None,
        base_url: str = DEFAULT_EPOCHAL_BASE_URL,
        timeout_seconds: float = 25.0,
        transport: TransportCallable | None = None,
        strict_reject_override: bool = True,
    ) -> None:
        cutoff_dt = parse_utc_timestamp(cutoff_utc)
        if cutoff_dt < MIN_EPOCH_UTC:
            raise ValueError("cutoff_utc must be >= 1970-01-01T00:00:00Z")
        if max_searches < 0 or max_fetches < 0:
            raise ValueError("max_searches and max_fetches must be non-negative integers")

        resolved_key = api_key if (api_key is not None and api_key.strip()) else None
        if resolved_key is None:
            resolved_key = load_epochal_api_key(env_file_path=env_file_path)

        self._cutoff_dt: datetime = cutoff_dt
        self._cutoff_utc: str = format_utc_timestamp(cutoff_dt)
        self._max_searches: int = int(max_searches)
        self._max_fetches: int = int(max_fetches)
        self._searches_used: int = 0
        self._fetches_used: int = 0
        self.__api_key: str = resolved_key.strip()
        self._base_url: str = base_url.rstrip("/")
        self._timeout_seconds: float = float(timeout_seconds)
        self._transport: TransportCallable | None = transport
        self._strict_reject_override: bool = bool(strict_reject_override)
        self._audit_trace: list[AuditTraceEntry] = []

    def __repr__(self) -> str:
        return (
            f"EpochalTimePortalGateway(cutoff_utc={self._cutoff_utc!r}, "
            f"searches={self._searches_used}/{self._max_searches}, "
            f"fetches={self._fetches_used}/{self._max_fetches}, "
            f"api_key='<REDACTED>')"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def cutoff_utc(self) -> str:
        return self._cutoff_utc

    @property
    def cutoff_dt(self) -> datetime:
        return self._cutoff_dt

    @property
    def max_searches(self) -> int:
        return self._max_searches

    @property
    def max_fetches(self) -> int:
        return self._max_fetches

    @property
    def searches_used(self) -> int:
        return self._searches_used

    @property
    def fetches_used(self) -> int:
        return self._fetches_used

    @property
    def remaining_searches(self) -> int:
        return max(0, self._max_searches - self._searches_used)

    @property
    def remaining_fetches(self) -> int:
        return max(0, self._max_fetches - self._fetches_used)

    @property
    def query_audit_trace(self) -> tuple[AuditTraceEntry, ...]:
        """Return an immutable snapshot of the hash-chained query audit trace."""
        return tuple(self._audit_trace)

    def budget_summary(self) -> dict[str, int]:
        return {
            "max_searches": self._max_searches,
            "searches_used": self._searches_used,
            "remaining_searches": self.remaining_searches,
            "max_fetches": self._max_fetches,
            "fetches_used": self._fetches_used,
            "remaining_fetches": self.remaining_fetches,
        }

    def _record_audit(
        self,
        *,
        tool_name: str,
        status: str,
        params: dict[str, Any],
        raw_result_count: int = 0,
        returned_result_count: int = 0,
        filtered_post_cutoff_count: int = 0,
        request_id: str | None = None,
        detail: str = "",
    ) -> AuditTraceEntry:
        seq_id = len(self._audit_trace) + 1
        now_utc = format_utc_timestamp(datetime.now(timezone.utc))
        sanitized = _sanitize_params_for_audit(params)
        sanitized_json = json.dumps(sanitized, sort_keys=True, separators=(",", ":"))
        prev_hash = (
            self._audit_trace[-1].entry_sha256
            if self._audit_trace
            else self.GENESIS_HASH
        )
        canonical_payload = json.dumps(
            {
                "seq_id": seq_id,
                "timestamp_utc": now_utc,
                "tool_name": tool_name,
                "locked_cutoff_utc": self._cutoff_utc,
                "status": status,
                "sanitized_params_json": sanitized_json,
                "raw_result_count": raw_result_count,
                "returned_result_count": returned_result_count,
                "filtered_post_cutoff_count": filtered_post_cutoff_count,
                "request_id": request_id,
                "detail": detail,
                "prev_entry_sha256": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        entry_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        entry = AuditTraceEntry(
            seq_id=seq_id,
            timestamp_utc=now_utc,
            tool_name=tool_name,
            locked_cutoff_utc=self._cutoff_utc,
            status=status,
            sanitized_params_json=sanitized_json,
            raw_result_count=raw_result_count,
            returned_result_count=returned_result_count,
            filtered_post_cutoff_count=filtered_post_cutoff_count,
            request_id=request_id,
            detail=detail,
            prev_entry_sha256=prev_hash,
            entry_sha256=entry_hash,
        )
        self._audit_trace.append(entry)
        return entry

    def verify_audit_trace(self) -> bool:
        """Verify cryptographic hash-chain integrity across all audit entries."""
        prev_hash = self.GENESIS_HASH
        for idx, entry in enumerate(self._audit_trace, start=1):
            if entry.seq_id != idx or entry.prev_entry_sha256 != prev_hash:
                return False
            if entry.locked_cutoff_utc != self._cutoff_utc:
                return False
            canonical_payload = json.dumps(
                {
                    "seq_id": entry.seq_id,
                    "timestamp_utc": entry.timestamp_utc,
                    "tool_name": entry.tool_name,
                    "locked_cutoff_utc": entry.locked_cutoff_utc,
                    "status": entry.status,
                    "sanitized_params_json": entry.sanitized_params_json,
                    "raw_result_count": entry.raw_result_count,
                    "returned_result_count": entry.returned_result_count,
                    "filtered_post_cutoff_count": entry.filtered_post_cutoff_count,
                    "request_id": entry.request_id,
                    "detail": entry.detail,
                    "prev_entry_sha256": entry.prev_entry_sha256,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            expected = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
            if expected != entry.entry_sha256:
                return False
            prev_hash = entry.entry_sha256
        return True

    def export_audit_report(self) -> dict[str, Any]:
        """Export a serializable CoT verification report (with zero secrets)."""
        return {
            "locked_cutoff_utc": self._cutoff_utc,
            "budget": self.budget_summary(),
            "chain_verified": self.verify_audit_trace(),
            "head_sha256": (
                self._audit_trace[-1].entry_sha256
                if self._audit_trace
                else self.GENESIS_HASH
            ),
            "entries": [entry.to_dict() for entry in self._audit_trace],
        }

    def _scrub_secret(self, message: str) -> str:
        if self.__api_key and self.__api_key in message:
            return message.replace(self.__api_key, "<REDACTED>")
        return message

    def _dispatch_upstream(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send POST request with locked Accept-Datetime header and hidden API key."""
        url = f"{self._base_url}{path}"
        # Outbound headers are constructed unconditionally from locked state
        locked_headers = {
            "x-api-key": self.__api_key,
            "Accept-Datetime": self._cutoff_utc,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "EventAlphaBench-TimePortalGateway/1.0",
        }
        if self._transport is not None:
            # Pass a copy of headers so custom transports cannot mutate internal state
            return self._transport(url, dict(locked_headers), copy.deepcopy(payload))

        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body_bytes, headers=locked_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                err_body = ""
            safe_msg = self._scrub_secret(
                f"Epochal Time Portal HTTP {exc.code} on {path}: {err_body}"
            )
            raise TimePortalGatewayError(safe_msg) from None
        except Exception as exc:
            safe_msg = self._scrub_secret(
                f"Epochal Time Portal transport error on {path}: {exc}"
            )
            raise TimePortalGatewayError(safe_msg) from None

    def _validate_no_override_keys(
        self, tool_name: str, raw_kwargs: dict[str, Any], audit_params: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Reject (or strip/overwrite when strict_reject_override=False) forbidden keys."""
        cleaned: dict[str, Any] = {}
        overwritten = False
        for key, val in raw_kwargs.items():
            norm = _normalize_param_key(key)
            if norm in FORBIDDEN_OVERRIDE_KEYS:
                if self._strict_reject_override:
                    self._record_audit(
                        tool_name=tool_name,
                        status="rejected_cutoff_override",
                        params=audit_params,
                        detail=f"Forbidden override parameter rejected: {key!r}",
                    )
                    raise CutoffViolationError(
                        f"Security violation: candidate agents cannot supply or override {key!r}. "
                        f"Accept-Datetime is locked to {self._cutoff_utc}."
                    )
                overwritten = True
                continue
            cleaned[key] = val
        return cleaned, overwritten

    def pit_web_search(
        self,
        query: str,
        num_results: int = 5,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute a cutoff-locked point-in-time search via `/v1/time-portal/search`."""
        audit_params: dict[str, Any] = {
            "query": query,
            "num_results": num_results,
            **kwargs,
        }
        cleaned_kwargs, overwritten = self._validate_no_override_keys(
            "pit_web_search", kwargs, audit_params
        )

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if len(query) > 1000:
            raise ValueError("query must be <= 1000 characters.")
        if not isinstance(num_results, int) or isinstance(num_results, bool) or not (1 <= num_results <= 20):
            raise ValueError("num_results must be an integer between 1 and 20.")

        unknown_keys = set(cleaned_kwargs.keys()) - ALLOWED_SEARCH_OPTION_KEYS
        if unknown_keys:
            raise ValueError(
                f"Unsupported pit_web_search arguments: {sorted(unknown_keys)}"
            )

        # Validate date bounds strictly against locked cutoff_utc
        effective_upper_dt = self._cutoff_dt
        published_after_str: str | None = None

        if "published_after" in cleaned_kwargs and cleaned_kwargs["published_after"] is not None:
            try:
                pa_dt = parse_utc_timestamp(str(cleaned_kwargs["published_after"]))
            except ValueError as exc:
                self._record_audit(
                    tool_name="pit_web_search",
                    status="rejected_cutoff_override",
                    params=audit_params,
                    detail=f"Invalid published_after timestamp: {exc}",
                )
                raise CutoffViolationError(
                    f"Invalid published_after timestamp: {exc}"
                ) from None

            if pa_dt >= self._cutoff_dt:
                self._record_audit(
                    tool_name="pit_web_search",
                    status="rejected_cutoff_override",
                    params=audit_params,
                    detail=(
                        f"Post-cutoff published_after={format_utc_timestamp(pa_dt)} "
                        f">= locked cutoff {self._cutoff_utc}"
                    ),
                )
                raise CutoffViolationError(
                    f"Post-cutoff query rejected: published_after ({format_utc_timestamp(pa_dt)}) "
                    f"must be strictly earlier than locked cutoff_utc ({self._cutoff_utc})."
                )
            published_after_str = format_utc_timestamp(pa_dt)

        if "published_before" in cleaned_kwargs and cleaned_kwargs["published_before"] is not None:
            try:
                pb_dt = parse_utc_timestamp(str(cleaned_kwargs["published_before"]))
            except ValueError as exc:
                self._record_audit(
                    tool_name="pit_web_search",
                    status="rejected_cutoff_override",
                    params=audit_params,
                    detail=f"Invalid published_before timestamp: {exc}",
                )
                raise CutoffViolationError(
                    f"Invalid published_before timestamp: {exc}"
                ) from None

            if pb_dt > self._cutoff_dt:
                if self._strict_reject_override:
                    self._record_audit(
                        tool_name="pit_web_search",
                        status="rejected_cutoff_override",
                        params=audit_params,
                        detail=(
                            f"Post-cutoff published_before={format_utc_timestamp(pb_dt)} "
                            f"> locked cutoff {self._cutoff_utc}"
                        ),
                    )
                    raise CutoffViolationError(
                        f"Post-cutoff query rejected: published_before ({format_utc_timestamp(pb_dt)}) "
                        f"exceeds locked cutoff_utc ({self._cutoff_utc})."
                    )
                pb_dt = self._cutoff_dt
                overwritten = True
            effective_upper_dt = min(effective_upper_dt, pb_dt)

        # Enforce search budget strictly
        if self._searches_used >= self._max_searches:
            self._record_audit(
                tool_name="pit_web_search",
                status="rejected_budget_exceeded",
                params=audit_params,
                detail=f"Search budget exhausted ({self._searches_used}/{self._max_searches}).",
            )
            raise BudgetExceededError(
                f"Search budget exceeded: {self._searches_used}/{self._max_searches} searches used."
            )

        self._searches_used += 1

        # Build upstream Epochal /v1/time-portal/search body (never send published_before as unknown field)
        payload: dict[str, Any] = {
            "query": query.strip(),
            "num_results": num_results,
        }
        if published_after_str is not None:
            payload["published_after"] = published_after_str
        for opt_key in (
            "domains",
            "exclude_domains",
            "languages",
            "categories",
            "include_text",
            "max_snippet_characters",
        ):
            if opt_key in cleaned_kwargs and cleaned_kwargs[opt_key] is not None:
                payload[opt_key] = cleaned_kwargs[opt_key]

        try:
            upstream_resp = self._dispatch_upstream("/v1/time-portal/search", payload)
        except Exception as exc:
            self._record_audit(
                tool_name="pit_web_search",
                status="upstream_error",
                params=audit_params,
                detail=self._scrub_secret(str(exc)),
            )
            raise

        # Verify echoed as_of does not exceed locked cutoff
        as_of_raw = upstream_resp.get("as_of")
        if as_of_raw is not None:
            try:
                as_of_dt = parse_utc_timestamp(str(as_of_raw))
            except ValueError:
                as_of_dt = None
            if as_of_dt is None or as_of_dt > self._cutoff_dt:
                self._record_audit(
                    tool_name="pit_web_search",
                    status="blocked_post_cutoff_result",
                    params=audit_params,
                    request_id=upstream_resp.get("request_id"),
                    detail=f"Upstream echoed invalid or post-cutoff as_of={as_of_raw!r}",
                )
                raise PostCutoffContentBlockedError(
                    f"Upstream echoed post-cutoff or invalid as_of={as_of_raw!r}"
                )

        raw_results = upstream_resp.get("results") or []
        safe_results: list[dict[str, Any]] = []
        filtered_count = 0

        for item in raw_results:
            if not isinstance(item, dict):
                filtered_count += 1
                continue
            pub_raw = item.get("published_at")
            if pub_raw is not None:
                try:
                    pub_dt = parse_utc_timestamp(
                        str(pub_raw), date_only_end_of_day=True
                    )
                except ValueError:
                    # Fail-closed on malformed non-null published_at
                    filtered_count += 1
                    continue
                if pub_dt > effective_upper_dt:
                    filtered_count += 1
                    continue
            safe_results.append(copy.deepcopy(item))

        audit_status = "overwritten_cutoff_override" if overwritten else "ok"
        self._record_audit(
            tool_name="pit_web_search",
            status=audit_status,
            params=audit_params,
            raw_result_count=len(raw_results),
            returned_result_count=len(safe_results),
            filtered_post_cutoff_count=filtered_count,
            request_id=upstream_resp.get("request_id"),
            detail=(
                f"Filtered {filtered_count} post-cutoff results."
                if filtered_count
                else "All results verified <= cutoff_utc."
            ),
        )

        return {
            "as_of": self._cutoff_utc,
            "request_id": upstream_resp.get("request_id"),
            "results": safe_results,
            "filtered_post_cutoff_count": filtered_count,
            "remaining_searches": self.remaining_searches,
        }

    def pit_web_fetch(
        self,
        url: str,
        max_characters: int = 8000,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute a cutoff-locked point-in-time page fetch via `/v1/time-portal/fetch`."""
        audit_params: dict[str, Any] = {
            "url": url,
            "max_characters": max_characters,
            **kwargs,
        }
        cleaned_kwargs, overwritten = self._validate_no_override_keys(
            "pit_web_fetch", kwargs, audit_params
        )

        if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
            raise ValueError("url must be a valid http:// or https:// URL string.")
        if (
            not isinstance(max_characters, int)
            or isinstance(max_characters, bool)
            or not (1 <= max_characters <= 1_000_000)
        ):
            raise ValueError("max_characters must be an integer between 1 and 1,000,000.")

        unknown_keys = set(cleaned_kwargs.keys()) - ALLOWED_FETCH_OPTION_KEYS
        if unknown_keys:
            raise ValueError(
                f"Unsupported pit_web_fetch arguments: {sorted(unknown_keys)}"
            )

        fmt = cleaned_kwargs.get("format", "structured")
        if fmt not in ("structured", "page"):
            raise ValueError("format must be 'structured' or 'page'.")

        # Enforce fetch budget strictly
        if self._fetches_used >= self._max_fetches:
            self._record_audit(
                tool_name="pit_web_fetch",
                status="rejected_budget_exceeded",
                params=audit_params,
                detail=f"Fetch budget exhausted ({self._fetches_used}/{self._max_fetches}).",
            )
            raise BudgetExceededError(
                f"Fetch budget exceeded: {self._fetches_used}/{self._max_fetches} fetches used."
            )

        self._fetches_used += 1

        payload: dict[str, Any] = {
            "url": url.strip(),
            "max_characters": max_characters,
        }
        if fmt != "structured":
            payload["format"] = fmt

        try:
            upstream_resp = self._dispatch_upstream("/v1/time-portal/fetch", payload)
        except Exception as exc:
            self._record_audit(
                tool_name="pit_web_fetch",
                status="upstream_error",
                params=audit_params,
                detail=self._scrub_secret(str(exc)),
            )
            raise

        as_of_raw = upstream_resp.get("as_of")
        if as_of_raw is not None:
            try:
                as_of_dt = parse_utc_timestamp(str(as_of_raw))
            except ValueError:
                as_of_dt = None
            if as_of_dt is None or as_of_dt > self._cutoff_dt:
                self._record_audit(
                    tool_name="pit_web_fetch",
                    status="blocked_post_cutoff_result",
                    params=audit_params,
                    raw_result_count=1,
                    returned_result_count=0,
                    filtered_post_cutoff_count=1,
                    request_id=upstream_resp.get("request_id"),
                    detail=f"Upstream echoed invalid or post-cutoff as_of={as_of_raw!r}",
                )
                raise PostCutoffContentBlockedError(
                    f"Upstream echoed post-cutoff or invalid as_of={as_of_raw!r}"
                )

        pub_raw = upstream_resp.get("published_at")
        if pub_raw is not None:
            try:
                pub_dt = parse_utc_timestamp(str(pub_raw), date_only_end_of_day=True)
            except ValueError:
                self._record_audit(
                    tool_name="pit_web_fetch",
                    status="blocked_post_cutoff_result",
                    params=audit_params,
                    raw_result_count=1,
                    returned_result_count=0,
                    filtered_post_cutoff_count=1,
                    request_id=upstream_resp.get("request_id"),
                    detail=f"Malformed non-null published_at={pub_raw!r} blocked fail-closed.",
                )
                raise PostCutoffContentBlockedError(
                    "Fetched page blocked: malformed non-null published_at timestamp."
                )
            if pub_dt > self._cutoff_dt:
                self._record_audit(
                    tool_name="pit_web_fetch",
                    status="blocked_post_cutoff_result",
                    params=audit_params,
                    raw_result_count=1,
                    returned_result_count=0,
                    filtered_post_cutoff_count=1,
                    request_id=upstream_resp.get("request_id"),
                    detail=(
                        f"Blocked post-cutoff page published_at={format_utc_timestamp(pub_dt)} "
                        f"> cutoff {self._cutoff_utc}"
                    ),
                )
                raise PostCutoffContentBlockedError(
                    f"Fetched page blocked: published_at ({format_utc_timestamp(pub_dt)}) "
                    f"exceeds locked cutoff_utc ({self._cutoff_utc})."
                )

        audit_status = "overwritten_cutoff_override" if overwritten else "ok"
        self._record_audit(
            tool_name="pit_web_fetch",
            status=audit_status,
            params=audit_params,
            raw_result_count=1,
            returned_result_count=1,
            filtered_post_cutoff_count=0,
            request_id=upstream_resp.get("request_id"),
            detail="Fetched archived page verified <= cutoff_utc.",
        )

        safe_page = copy.deepcopy(upstream_resp)
        safe_page["as_of"] = self._cutoff_utc
        safe_page["remaining_fetches"] = self.remaining_fetches
        return safe_page

    # ------------------------------------------------------------------
    # MCP (Model Context Protocol) JSON-RPC 2.0 Tool Definitions & Router
    # ------------------------------------------------------------------

    def get_mcp_tools(self) -> list[dict[str, Any]]:
        """Return MCP-compatible tool definitions with locked cutoff description."""
        return [
            {
                "name": "pit_web_search",
                "description": (
                    f"Point-in-time historical web search locked strictly at or before "
                    f"{self._cutoff_utc}. Candidate agents cannot supply or override "
                    f"Accept-Datetime. Remaining budget: {self.remaining_searches}/{self._max_searches}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string (1 to 1,000 characters).",
                            "minLength": 1,
                            "maxLength": 1000,
                        },
                        "num_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (1 to 20).",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 5,
                        },
                        "domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional domain allowlist.",
                        },
                        "exclude_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional domain blocklist.",
                        },
                        "published_after": {
                            "type": "string",
                            "description": (
                                f"Optional RFC-3339 lower bound timestamp (must be < {self._cutoff_utc})."
                            ),
                        },
                        "categories": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "news",
                                    "finance",
                                    "legal",
                                    "publications",
                                    "companies",
                                    "people",
                                    "maps",
                                ],
                            },
                            "description": "Optional Epochal vertical categories.",
                        },
                        "max_snippet_characters": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10000,
                            "description": "Maximum snippet character length per result.",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "pit_web_fetch",
                "description": (
                    f"Point-in-time historical web page fetch locked strictly at or before "
                    f"{self._cutoff_utc}. Candidate agents cannot supply or override "
                    f"Accept-Datetime. Remaining budget: {self.remaining_fetches}/{self._max_fetches}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Full http:// or https:// URL to retrieve from the point-in-time archive.",
                        },
                        "max_characters": {
                            "type": "integer",
                            "description": "Maximum markdown content characters to return.",
                            "minimum": 1,
                            "maximum": 1000000,
                            "default": 8000,
                        },
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            },
        ]

    def call_mcp_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke an MCP tool by name and return an MCP CallToolResult payload."""
        args = dict(arguments or {})
        try:
            if name == "pit_web_search":
                if "query" not in args:
                    raise ValueError("Missing required argument: 'query'")
                query = args.pop("query")
                num_results = args.pop("num_results", 5)
                result = self.pit_web_search(query=query, num_results=num_results, **args)
            elif name == "pit_web_fetch":
                if "url" not in args:
                    raise ValueError("Missing required argument: 'url'")
                url = args.pop("url")
                max_characters = args.pop("max_characters", 8000)
                result = self.pit_web_fetch(
                    url=url, max_characters=max_characters, **args
                )
            else:
                return {
                    "isError": True,
                    "errorType": "UnknownToolError",
                    "content": [
                        {"type": "text", "text": f"Unknown MCP tool: {name!r}"}
                    ],
                }

            return {
                "isError": False,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result, ensure_ascii=False),
                    }
                ],
                "structuredContent": result,
            }
        except (
            CutoffViolationError,
            BudgetExceededError,
            TimePortalGatewayError,
            ValueError,
        ) as exc:
            return {
                "isError": True,
                "errorType": type(exc).__name__,
                "content": [
                    {
                        "type": "text",
                        "text": self._scrub_secret(str(exc)),
                    }
                ],
            }

    def handle_mcp_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Handle an MCP JSON-RPC 2.0 request (`initialize`, `tools/list`, `tools/call`)."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if request.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "event-alpha-epochal-time-portal-gateway",
                        "version": "1.0.0",
                        "lockedCutoffUtc": self._cutoff_utc,
                    },
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.get_mcp_tools()},
            }

        if method == "tools/call":
            if not isinstance(params, dict) or "name" not in params:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'name' is required for tools/call",
                    },
                }
            tool_name = str(params["name"])
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'arguments' must be an object",
                    },
                }
            tool_result = self.call_mcp_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": tool_result,
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
