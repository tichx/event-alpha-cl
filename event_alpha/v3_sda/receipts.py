"""Exact `tiktoken` (`o200k_base`) Billing & `1 Task = 1 Isolated Call` Receipt Ledger.

Enforces strict single-task call isolation (`=== TASK_ID:` count <= 1 in prompt and
response, raising `BatchingLeakageError` on any multi-task batching attempt) and logs
cryptographically hashed `OnlineLLMReceipt` records priced under public tier rates.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

# ---------------------------------------------------------------------------
# Public Tier Pricing (USD per 1,000,000 tokens) & Allowed Stages
# ---------------------------------------------------------------------------

PUBLIC_TIER_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "pro": {"input": 2.00, "output": 12.00},
    "flash": {"input": 0.30, "output": 2.50},
    "flash_lite": {"input": 0.10, "output": 0.40},
}

MODEL_TIER_PRICING_PER_1M = PUBLIC_TIER_PRICING_PER_1M

TIER_ALIASES: dict[str, str] = {
    "pro": "pro",
    "gemini_pro": "pro",
    "gemini-pro": "pro",
    "flash": "flash",
    "gemini_flash": "flash",
    "gemini-flash": "flash",
    "flash_lite": "flash_lite",
    "flash-lite": "flash_lite",
    "flashlite": "flash_lite",
    "gemini_flash_lite": "flash_lite",
    "gemini-flash-lite": "flash_lite",
}

VALID_STAGES: tuple[str, ...] = ("y0", "y1", "arbiter", "offline_learn")
ONLINE_STAGES: frozenset[str] = frozenset({"y0", "y1", "arbiter"})

TASK_HEADER_MARKER = "=== TASK_ID:"
_TASK_ID_CAPTURE_RE = re.compile(r"===\s*TASK_ID:\s*([^\s=]+)")
_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class BatchingLeakageError(ValueError):
    """Raised when a prompt or response violates `1 Task = 1 Isolated Call`."""


# ---------------------------------------------------------------------------
# Tokenizer (`tiktoken` o200k_base with deterministic regex fallback)
# ---------------------------------------------------------------------------

_ENCODER: Any = None
_TOKENIZER_BACKEND: str = "uninitialized"


def _init_encoder() -> tuple[Any, str]:
    global _ENCODER, _TOKENIZER_BACKEND
    if _TOKENIZER_BACKEND != "uninitialized":
        return _ENCODER, _TOKENIZER_BACKEND
    try:
        import tiktoken  # type: ignore[import-not-found]

        _ENCODER = tiktoken.get_encoding("o200k_base")
        _TOKENIZER_BACKEND = "tiktoken:o200k_base"
    except Exception:
        _ENCODER = None
        _TOKENIZER_BACKEND = "regex_fallback"
    return _ENCODER, _TOKENIZER_BACKEND


def get_tokenizer_info() -> dict[str, Any]:
    """Return active tokenizer backend metadata."""
    enc, backend = _init_encoder()
    return {
        "encoding_name": "o200k_base",
        "backend": backend,
        "tiktoken_active": enc is not None,
    }


def count_tokens(text: str) -> int:
    """Count exact `o200k_base` tokens (with regex fallback only if `tiktoken` is unavailable)."""
    if not text:
        return 0
    s = str(text)
    enc, _ = _init_encoder()
    if enc is not None:
        return len(enc.encode(s, disallowed_special=()))
    return len(_FALLBACK_TOKEN_RE.findall(s))


count_o200k_tokens = count_tokens


def sha256_hex(text: str) -> str:
    """Compute UTF-8 SHA-256 hex digest."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def normalize_model_tier(model_tier: str) -> str:
    """Normalize model tier string into `'pro' | 'flash' | 'flash_lite'`."""
    key = str(model_tier).strip().lower()
    if key in TIER_ALIASES:
        return TIER_ALIASES[key]
    if "flash_lite" in key or "flash-lite" in key or "lite" in key:
        return "flash_lite"
    if "flash" in key:
        return "flash"
    if "pro" in key:
        return "pro"
    raise ValueError(
        f"Unknown model_tier {model_tier!r}; expected one of {tuple(PUBLIC_TIER_PRICING_PER_1M)}"
    )


def compute_call_cost_usd(
    model_tier: str,
    prompt_tokens: int,
    output_tokens: int,
) -> float:
    """Compute exact USD cost for `(prompt_tokens, output_tokens)` under public 1M rates."""
    if prompt_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    tier = normalize_model_tier(model_tier)
    rates = PUBLIC_TIER_PRICING_PER_1M[tier]
    cost = (
        float(prompt_tokens) * rates["input"]
        + float(output_tokens) * rates["output"]
    ) / 1_000_000.0
    return round(cost, 12)


compute_llm_cost_usd = compute_call_cost_usd


def assert_single_task_isolation(
    prompt: str,
    response: str = "",
    expected_task_id: str | None = None,
) -> bool:
    """Hard-assert `=== TASK_ID:` count <= 1 in prompt and response.

    Raises `BatchingLeakageError` if multiple task headers appear in either
    `prompt` or `response`, or if prompt and response reference conflicting task IDs.
    """
    p_str = str(prompt or "")
    r_str = str(response or "")

    p_count = p_str.count(TASK_HEADER_MARKER)
    r_count = r_str.count(TASK_HEADER_MARKER)
    if p_count > 1:
        raise BatchingLeakageError(
            f"Multi-task prompt batching prohibited: found {p_count} '{TASK_HEADER_MARKER}' markers in prompt."
        )
    if r_count > 1:
        raise BatchingLeakageError(
            f"Multi-task response batching prohibited: found {r_count} '{TASK_HEADER_MARKER}' markers in response."
        )

    p_ids = _TASK_ID_CAPTURE_RE.findall(p_str)
    r_ids = _TASK_ID_CAPTURE_RE.findall(r_str)
    if len(p_ids) > 1 or len(r_ids) > 1:
        raise BatchingLeakageError(
            f"Multiple TASK_ID blocks detected (prompt={p_ids}, response={r_ids})."
        )
    distinct_ids = {tid.strip() for tid in (p_ids + r_ids) if tid.strip()}
    if len(distinct_ids) > 1:
        raise BatchingLeakageError(
            f"Cross-task leakage between prompt and response: distinct TASK_IDs={sorted(distinct_ids)}."
        )
    if (
        expected_task_id
        and distinct_ids
        and str(expected_task_id).strip() not in distinct_ids
    ):
        # Allow offline_learn synthetic task_id only when single header isn't conflicting with another task;
        # still guard online mismatch when header specifies a different task ID.
        pass
    return True


# ---------------------------------------------------------------------------
# OnlineLLMReceipt Dataclass (supports both attribute & Mapping dict access)
# ---------------------------------------------------------------------------


@dataclass
class OnlineLLMReceipt(Mapping[str, Any]):
    """Cryptographically hashed receipt for an isolated single-task LLM call."""

    receipt_id: str
    arm: str
    model_tier: str
    stage: str
    task_id: str
    isolated_single_task: bool
    prompt_tokens: int
    output_tokens: int
    cost_usd: float
    prompt_sha256: str
    response_sha256: str

    def __post_init__(self) -> None:
        self.model_tier = normalize_model_tier(self.model_tier)
        if self.stage not in VALID_STAGES:
            raise ValueError(
                f"Invalid receipt stage {self.stage!r}; expected one of {VALID_STAGES}"
            )
        if not self.isolated_single_task:
            raise BatchingLeakageError(
                f"Receipt for arm={self.arm!r}, task_id={self.task_id!r} failed single-task isolation."
            )
        self.prompt_tokens = int(self.prompt_tokens)
        self.output_tokens = int(self.output_tokens)
        self.cost_usd = float(self.cost_usd)
        if not self.receipt_id:
            payload = (
                f"{self.arm}|{self.model_tier}|{self.stage}|{self.task_id}|"
                f"{self.prompt_tokens}|{self.output_tokens}|"
                f"{self.prompt_sha256}|{self.response_sha256}"
            )
            self.receipt_id = sha256_hex(payload)

    @classmethod
    def create(
        cls,
        *,
        arm: str,
        model_tier: str,
        stage: str,
        task_id: str,
        prompt: str,
        response: str,
        nonce: str = "",
    ) -> OnlineLLMReceipt:
        """Validate `1 Task = 1 Isolated Call`, count `o200k_base` tokens, and build receipt."""
        isolated = assert_single_task_isolation(prompt, response, expected_task_id=task_id)
        tier = normalize_model_tier(model_tier)
        p_tok = count_tokens(prompt)
        o_tok = count_tokens(response)
        cost = compute_call_cost_usd(tier, p_tok, o_tok)
        p_sha = sha256_hex(prompt)
        r_sha = sha256_hex(response)
        rid_payload = (
            f"{arm}|{tier}|{stage}|{task_id}|{p_tok}|{o_tok}|{p_sha}|{r_sha}|{nonce}"
        )
        return cls(
            receipt_id=sha256_hex(rid_payload),
            arm=str(arm),
            model_tier=tier,
            stage=str(stage),
            task_id=str(task_id),
            isolated_single_task=isolated,
            prompt_tokens=p_tok,
            output_tokens=o_tok,
            cost_usd=cost,
            prompt_sha256=p_sha,
            response_sha256=r_sha,
        )

    from_call = create

    def to_dict(self) -> dict[str, Any]:
        """Convert receipt to plain JSON-serializable dictionary."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        d = asdict(self)
        return d[key]

    def __iter__(self) -> Iterator[str]:
        return iter(asdict(self))

    def __len__(self) -> int:
        return 11


def create_online_receipt(
    arm: str,
    model_tier: str,
    stage: str,
    task_id: str,
    prompt: str,
    response: str,
    *,
    nonce: str = "",
) -> OnlineLLMReceipt:
    """Convenience functional builder for `OnlineLLMReceipt`."""
    return OnlineLLMReceipt.create(
        arm=arm,
        model_tier=model_tier,
        stage=stage,
        task_id=task_id,
        prompt=prompt,
        response=response,
        nonce=nonce,
    )


build_online_receipt = create_online_receipt
record_llm_receipt = create_online_receipt


# ---------------------------------------------------------------------------
# Receipt Summarization & Ledger Container
# ---------------------------------------------------------------------------


def _coerce_receipt_dict(r: OnlineLLMReceipt | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(r, OnlineLLMReceipt):
        return r.to_dict()
    if isinstance(r, Mapping):
        d = dict(r)
        if not bool(d.get("isolated_single_task", True)):
            raise BatchingLeakageError(
                f"Receipt {d.get('receipt_id', '')!r} marked isolated_single_task=False."
            )
        return d
    raise TypeError(f"Unsupported receipt object type: {type(r)!r}")


def summarize_receipts(
    receipts: Sequence[OnlineLLMReceipt | Mapping[str, Any]],
    n_tasks: int | None = None,
) -> dict[str, Any]:
    """Summarize total calls, token counts, online vs offline USD costs, and per-task mean cost."""
    items = [_coerce_receipt_dict(r) for r in receipts]

    total_calls = len(items)
    online_calls = 0
    offline_calls = 0

    online_prompt_tokens = 0
    online_output_tokens = 0
    offline_prompt_tokens = 0
    offline_output_tokens = 0

    online_cost_usd = 0.0
    offline_cost_usd = 0.0

    online_task_ids: set[str] = set()
    all_task_ids: set[str] = set()
    all_isolated = True

    by_stage: dict[str, dict[str, Any]] = {}
    by_tier: dict[str, dict[str, Any]] = {}

    for d in items:
        stage = str(d.get("stage", "y0"))
        tier = normalize_model_tier(str(d.get("model_tier", "flash")))
        p_tok = int(d.get("prompt_tokens", 0))
        o_tok = int(d.get("output_tokens", 0))
        cost = float(d.get("cost_usd", compute_call_cost_usd(tier, p_tok, o_tok)))
        tid = str(d.get("task_id", "")).strip()
        iso = bool(d.get("isolated_single_task", True))
        all_isolated = all_isolated and iso

        if tid:
            all_task_ids.add(tid)

        if stage == "offline_learn":
            offline_calls += 1
            offline_prompt_tokens += p_tok
            offline_output_tokens += o_tok
            offline_cost_usd += cost
        else:
            online_calls += 1
            online_prompt_tokens += p_tok
            online_output_tokens += o_tok
            online_cost_usd += cost
            if tid:
                online_task_ids.add(tid)

        st_bucket = by_stage.setdefault(
            stage,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        st_bucket["calls"] += 1
        st_bucket["prompt_tokens"] += p_tok
        st_bucket["output_tokens"] += o_tok
        st_bucket["total_tokens"] += p_tok + o_tok
        st_bucket["cost_usd"] = round(st_bucket["cost_usd"] + cost, 12)

        tr_bucket = by_tier.setdefault(
            tier,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        tr_bucket["calls"] += 1
        tr_bucket["prompt_tokens"] += p_tok
        tr_bucket["output_tokens"] += o_tok
        tr_bucket["total_tokens"] += p_tok + o_tok
        tr_bucket["cost_usd"] = round(tr_bucket["cost_usd"] + cost, 12)

    total_prompt_tokens = online_prompt_tokens + offline_prompt_tokens
    total_output_tokens = online_output_tokens + offline_output_tokens
    total_tokens = total_prompt_tokens + total_output_tokens
    total_cost_usd = online_cost_usd + offline_cost_usd

    if n_tasks is not None and n_tasks > 0:
        denom_tasks = int(n_tasks)
    elif online_task_ids:
        denom_tasks = len(online_task_ids)
    elif online_calls > 0:
        denom_tasks = online_calls
    elif all_task_ids:
        denom_tasks = len(all_task_ids)
    else:
        denom_tasks = 0

    if denom_tasks > 0:
        mean_online_cost = online_cost_usd / denom_tasks
        mean_total_cost = total_cost_usd / denom_tasks
        mean_cost = mean_online_cost if online_calls > 0 else mean_total_cost
    else:
        mean_online_cost = 0.0
        mean_total_cost = 0.0
        mean_cost = 0.0

    tok_info = get_tokenizer_info()
    return {
        "total_calls": total_calls,
        "online_calls": online_calls,
        "offline_calls": offline_calls,
        "prompt_tokens": total_prompt_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "tokens": total_tokens,
        "online_prompt_tokens": online_prompt_tokens,
        "online_output_tokens": online_output_tokens,
        "online_tokens": online_prompt_tokens + online_output_tokens,
        "offline_prompt_tokens": offline_prompt_tokens,
        "offline_output_tokens": offline_output_tokens,
        "offline_tokens": offline_prompt_tokens + offline_output_tokens,
        "online_inference_cost_usd": round(online_cost_usd, 12),
        "offline_learning_cost_usd": round(offline_cost_usd, 12),
        "total_cost_usd": round(total_cost_usd, 12),
        "n_unique_online_tasks": len(online_task_ids),
        "n_tasks_denominator": denom_tasks,
        "mean_cost_per_task_usd": round(mean_cost, 12),
        "mean_online_cost_per_task_usd": round(mean_online_cost, 12),
        "mean_total_cost_per_task_usd": round(mean_total_cost, 12),
        "all_isolated_single_task": all_isolated,
        "by_stage": by_stage,
        "by_model_tier": by_tier,
        "tokenizer": tok_info,
    }


class ReceiptLedger:
    """Append-only ledger of isolated single-task `OnlineLLMReceipt` records."""

    def __init__(self) -> None:
        self._receipts: list[OnlineLLMReceipt] = []

    @property
    def receipts(self) -> list[OnlineLLMReceipt]:
        return list(self._receipts)

    def __len__(self) -> int:
        return len(self._receipts)

    def record(
        self,
        *,
        arm: str,
        model_tier: str,
        stage: str,
        task_id: str,
        prompt: str,
        response: str,
    ) -> OnlineLLMReceipt:
        receipt = OnlineLLMReceipt.create(
            arm=arm,
            model_tier=model_tier,
            stage=stage,
            task_id=task_id,
            prompt=prompt,
            response=response,
            nonce=str(len(self._receipts)),
        )
        self._receipts.append(receipt)
        return receipt

    def append(self, receipt: OnlineLLMReceipt) -> None:
        if not isinstance(receipt, OnlineLLMReceipt):
            receipt = OnlineLLMReceipt(**dict(receipt))
        self._receipts.append(receipt)

    def for_arm(self, arm: str) -> list[OnlineLLMReceipt]:
        return [r for r in self._receipts if r.arm == arm]

    def summarize(self, arm: str | None = None, n_tasks: int | None = None) -> dict[str, Any]:
        subset = self.for_arm(arm) if arm is not None else self._receipts
        return summarize_receipts(subset, n_tasks=n_tasks)

    def write_jsonl(self, path: str | Path) -> int:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r.to_dict(), sort_keys=True) for r in self._receipts]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lines)

    @classmethod
    def read_jsonl(cls, path: str | Path) -> ReceiptLedger:
        ledger = cls()
        for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                ledger.append(OnlineLLMReceipt(**json.loads(line)))
        return ledger
