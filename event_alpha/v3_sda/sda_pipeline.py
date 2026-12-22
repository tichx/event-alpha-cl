"""EventAlpha-SDA v3 — Single-Task Isolated Prompt Builder & Symmetric Double-Draft Arbitration.

Implements the 3-Stage Symmetric Double-Draft Arbitration (SDA) inference architecture:
  - Stage 0 (`build_single_task_y0_prompt`):
      Strictly isolated 1-task anchor draft `y0` (forbids multi-task `=== TASK_ID:` batching).
  - Stage R1 (`stage_r1_recall`):
      Selective Gated Recall over `ACTIVE_MOUNT` cards matching `(track, regime_stationarity,
      fingerprint_tags)` OR walk-forward quant tool divergence (`|p_quant - p_y0| >= 0.055` or
      action flip across the execution cost band). Cleanly bypasses (`bypass=True`, `0` extra
      LLM calls) when neither fires.
  - Stage R2a (`build_single_task_r2a_y1_prompt` + `assert_zero_y0_contamination`):
      Strictly independent Second Draft `y1` seeing ONLY the original `task["prompt"]` +
      `PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE (<= 2KB)` + `VALIDATED WALK-FORWARD QUANT
      DIAGNOSTIC` (pure numbers, zero mention of `y0`). Guarded at runtime by
      `assert_zero_y0_contamination`.
  - Stage R2b (`build_single_task_r2b_arbiter_prompt` + `resolve_r2b_arbiter_decision`):
      Blinded position-randomized symmetric arbitration mapping `(y0, y1)` uniformly at random
      to `(Candidate_Alpha, Candidate_Beta)` (`alpha_is` recorded externally, hidden from prompt),
      providing programmatic numerical diff `(p_Alpha vs p_Beta, action_Alpha vs action_Beta,
      edge_vs_cost_band)` and supporting `rejected_misleading_card_ids` for 1-step poison kill.

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Callable, Iterator, Mapping, Sequence

from event_alpha.v3_sda.memory_lifecycle import (
    MAX_TOTAL_MEMORY_BYTES,
    STATUS_ACTIVE_MOUNT,
    ContrastivePairRecord,
    DualSpeedMemory,
    MemoryCard,
    SlowStationaryCard,
    extract_task_fingerprint_tags,
    extract_task_market_features,
    extract_task_regime_stationarity,
    extract_task_track,
)

QUANT_PROB_DISCREPANCY_THRESHOLD: float = 0.055
MIN_CONTAMINATION_SUBSTRING_LEN: int = 35


class ContaminationError(ValueError):
    """Raised when `y0` reasoning, draft markers, or answer payload leaks into Stage R2a."""


# ---------------------------------------------------------------------------
# Output Parsing & Canonical Probability / Action / Cost-Band Helpers
# ---------------------------------------------------------------------------

def parse_sda_submission(raw_text: str) -> dict[str, Any]:
    """Extract `<worked_solution>` (or `<thinking>`) and `<answer_json>` from model output."""
    src = str(raw_text or "")
    ws_matches = re.findall(r"<worked_solution>(.*?)</worked_solution>", src, flags=re.S | re.I)
    if not ws_matches:
        ws_matches = re.findall(r"<thinking>(.*?)</thinking>", src, flags=re.S | re.I)
    worked_solution = "\n".join(m.strip() for m in ws_matches if m.strip()).strip()

    ans_matches = re.findall(r"<answer_json>(.*?)</answer_json>", src, flags=re.S | re.I)
    if ans_matches:
        candidate = ans_matches[-1].strip()
    else:
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", src, flags=re.S)
        if fenced:
            candidate = fenced[-1].strip()
        else:
            brace = re.search(r"(\{.*\})", src, flags=re.S)
            candidate = brace.group(1).strip() if brace else "{}"

    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip())
    if not worked_solution and "<answer_json>" in src:
        worked_solution = src.split("<answer_json>", 1)[0].strip()

    answer = json.loads(candidate)
    if not isinstance(answer, dict):
        raise ValueError("Parsed <answer_json> must be a JSON object.")
    return {
        "raw_text": src,
        "worked_solution": worked_solution,
        "answer": answer,
    }


def _unwrap_answer_dict(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    if isinstance(payload.get("answer"), Mapping):
        return dict(payload["answer"])
    if isinstance(payload.get("parsed_answer"), Mapping):
        return dict(payload["parsed_answer"])
    return dict(payload)


def extract_primary_prob(
    payload: Mapping[str, Any] | None,
    task: Mapping[str, Any] | None = None,
) -> float | None:
    """Extract canonical scalar event/outperformance probability in `[0, 1]`."""
    if not isinstance(payload, Mapping):
        return None
    ans = _unwrap_answer_dict(payload)
    for key in (
        "p_primary",
        "p_quant",
        "calibrated_prob",
        "p_pred",
        "prob",
        "p_yes",
        "p_yes_ai",
        "probability",
        "p_outperform_factor_neutral",
        "prob_outperform_spy",
        "p_outperform_spy",
        "p_outperform",
        "p_eps_beat",
    ):
        val = ans.get(key, payload.get(key))
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)

    strikes = ans.get("strike_probabilities")
    if isinstance(strikes, Mapping) and strikes:
        best_id = ans.get("best_contract_id")
        if best_id in strikes and isinstance(strikes[best_id], (int, float)):
            return float(strikes[best_id])
        first_val = next(iter(strikes.values()))
        if isinstance(first_val, (int, float)):
            return float(first_val)

    cand_x = ans.get("cand_x")
    if isinstance(cand_x, Mapping) and isinstance(cand_x.get("p_outperform"), (int, float)):
        return float(cand_x["p_outperform"])

    if task is not None:
        return extract_task_market_features(task)["p_mid"]
    return None


def extract_primary_action(payload: Mapping[str, Any] | None) -> str | None:
    """Extract raw primary decision string (`long_yes`, `short_no`, `abstain`, `long`, `short`, `buy_yes`, `buy_no`, etc.)."""
    if not isinstance(payload, Mapping):
        return None
    ans = _unwrap_answer_dict(payload)
    for key in (
        "action",
        "quant_action",
        "recommended_action",
        "recommended_side",
        "decision",
    ):
        val = ans.get(key, payload.get(key))
        if isinstance(val, str) and val.strip():
            return val.strip().lower()

    decisions = ans.get("decisions")
    if isinstance(decisions, Mapping):
        inst1 = decisions.get("INST_1_FACTOR_EQUITY")
        if isinstance(inst1, str) and inst1.strip():
            return inst1.strip().lower()

    cand_x = ans.get("cand_x")
    if isinstance(cand_x, Mapping) and isinstance(cand_x.get("action"), str):
        return cand_x["action"].strip().lower()

    return None


def canonical_action_direction(action: str | None) -> int:
    """Map action labels across tracks to `{-1, 0, +1}`."""
    if not action:
        return 0
    a = action.strip().lower().replace("-", "_").replace(" ", "_")
    if a in ("long_yes", "long", "buy_yes", "yes", "buy", "long_stock_short_sector", "long_pead"):
        return 1
    if a in ("short_no", "long_no", "short_yes", "short", "buy_no", "no", "sell", "short_stock_long_sector", "short_pead"):
        return -1
    return 0


def compute_cost_band(task: Mapping[str, Any]) -> dict[str, float]:
    """Compute `[lower_no_trade_bound, upper_no_trade_bound]` probability/hurdle cost band."""
    mf = extract_task_market_features(task)
    p_mid = mf["p_mid"]
    spread = mf["spread"]

    if task.get("half_spread_cost") is not None:
        c = abs(float(task["half_spread_cost"]))
        half_band = c / 100.0 if c > 0.5 else c
        return {
            "p_mid": p_mid,
            "spread": 2.0 * half_band,
            "cost_hurdle": half_band,
            "lower_bound": max(0.0, p_mid - half_band),
            "upper_bound": min(1.0, p_mid + half_band),
        }

    if task.get("executable_yes_ask") is not None and task.get("executable_no_ask") is not None:
        yes_ask = float(task["executable_yes_ask"])
        no_ask = float(task["executable_no_ask"])
        c_book = max(0.0, 0.5 * ((yes_ask - p_mid) + (no_ask - (1.0 - p_mid))))
        return {
            "p_mid": p_mid,
            "spread": 2.0 * c_book,
            "cost_hurdle": c_book,
            "lower_bound": max(0.0, 1.0 - no_ask),
            "upper_bound": min(1.0, yes_ask),
        }

    if task.get("round_trip_cost_pct") is not None:
        half_band = abs(float(task["round_trip_cost_pct"])) / 200.0
        return {
            "p_mid": p_mid,
            "spread": 2.0 * half_band,
            "cost_hurdle": half_band,
            "lower_bound": max(0.0, p_mid - half_band),
            "upper_bound": min(1.0, p_mid + half_band),
        }

    explicit_band = task.get("cost_band", task.get("cost_hurdle", task.get("min_edge_hurdle")))
    if explicit_band is not None:
        half_band = max(0.0, float(explicit_band))
    elif task.get("yes_ask") is not None and task.get("yes_bid") is not None:
        ask = float(task["yes_ask"])
        bid = float(task["yes_bid"])
        tau = float(task.get("tau_domain", 0.0))
        return {
            "p_mid": p_mid,
            "spread": max(0.0, ask - bid),
            "cost_hurdle": max(0.0, (ask - p_mid) + tau),
            "lower_bound": max(0.0, bid - tau),
            "upper_bound": min(1.0, ask + tau),
        }
    else:
        track = extract_task_track(task)
        if "pm" in track.lower() or "prediction" in track.lower() or "kalshi" in track.lower() or "poly" in track.lower():
            half_band = max(spread / 2.0, 0.015)
        else:
            # Map equity bp friction hurdle onto probability band around 0.50
            half_band = max(spread, 0.025)

    return {
        "p_mid": p_mid,
        "spread": spread,
        "cost_hurdle": half_band,
        "lower_bound": max(0.0, p_mid - half_band),
        "upper_bound": min(1.0, p_mid + half_band),
    }


def infer_direction_from_prob_and_band(
    prob: float | None, band: Mapping[str, float]
) -> int:
    if prob is None:
        return 0
    if prob > float(band["upper_bound"]) + 1e-12:
        return 1
    if prob < float(band["lower_bound"]) - 1e-12:
        return -1
    return 0


# ---------------------------------------------------------------------------
# 1. Zero-`y0` Contamination Firewall (`assert_zero_y0_contamination`)
# ---------------------------------------------------------------------------

_Y0_EXPLICIT_MARKER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("y0_draft", re.compile(r"\by0_draft\b", re.IGNORECASE)),
    ("draft_y0", re.compile(r"\bdraft_y0\b", re.IGNORECASE)),
    ("y0_answer", re.compile(r"\by0_answer\b", re.IGNORECASE)),
    ("y0_prediction", re.compile(r"\by0_prediction\b", re.IGNORECASE)),
    ("y0_worked_solution", re.compile(r"\by0_worked_solution\b", re.IGNORECASE)),
    ("y0_raw", re.compile(r"\by0_raw\b", re.IGNORECASE)),
    ("initial_draft", re.compile(r"\binitial_draft\b", re.IGNORECASE)),
    ("previous_draft", re.compile(r"\bprevious_draft\b", re.IGNORECASE)),
    ("first_draft_y0", re.compile(r"\bfirst\s+draft\b", re.IGNORECASE)),
)

_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "<worked_solution>...</worked_solution>",
    "<answer_json>...</answer_json>",
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _extract_y0_reasoning_segments(y0_raw_text: str) -> str:
    src = str(y0_raw_text or "")
    ws = re.findall(r"<worked_solution>(.*?)</worked_solution>", src, flags=re.S | re.I)
    th = re.findall(r"<thinking>(.*?)</thinking>", src, flags=re.S | re.I)
    if ws or th:
        combined = " ".join([*ws, *th])
    elif "<answer_json>" in src:
        combined = src.split("<answer_json>", 1)[0]
    else:
        combined = src
    for bp in _BOILERPLATE_PHRASES:
        combined = combined.replace(bp, " ")
    return _normalize_ws(combined)


def _sliding_windows(text: str, win_len: int) -> set[str]:
    if len(text) < win_len:
        return set()
    return {text[i : i + win_len] for i in range(len(text) - win_len + 1)}


def assert_zero_y0_contamination(
    r2a_prompt: str,
    y0_raw_text: str,
    y0_answer: Mapping[str, Any] | None,
    *,
    task_prompt: str | None = None,
) -> None:
    """Verify strictly zero `y0` contamination inside `r2a_prompt`.

    Raises `ContaminationError` if:
      1. Any `y0_draft` / `y0_answer` / `initial_draft` marker appears in `r2a_prompt`
         (or standalone `y0` token appears in the supplemental R2a sections),
      2. Any contiguous substring `>= 35` characters from `y0`'s `<worked_solution>`
         that is unique to `y0` (i.e., not verbatim in `task_prompt`) appears in `r2a_prompt`,
      3. `y0_answer`'s serialized JSON payload (unique to `y0`) is embedded in `r2a_prompt`.
    """
    prompt_str = str(r2a_prompt or "")

    # 1. Explicit y0_draft / initial_draft markers anywhere in r2a_prompt
    for label, pat in _Y0_EXPLICIT_MARKER_PATTERNS:
        if pat.search(prompt_str):
            raise ContaminationError(
                f"Forbidden y0 marker {label!r} leaked into Stage R2a prompt."
            )

    # Check standalone `\by0\b` in supplemental non-task sections
    if task_prompt and prompt_str.startswith(task_prompt):
        supplemental = prompt_str[len(task_prompt) :]
    elif "### PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE" in prompt_str:
        supplemental = prompt_str.split("### PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE", 1)[1]
    else:
        supplemental = ""
    if supplemental and re.search(r"(?<![A-Za-z0-9])y0(?![A-Za-z0-9])", supplemental, flags=re.IGNORECASE):
        raise ContaminationError(
            "Standalone or underscore-delimited 'y0' reference leaked into Stage R2a supplemental context."
        )

    # 2. Substring >= 35 chars unique to y0's <worked_solution>
    norm_r2a = _normalize_ws(prompt_str)
    norm_task = _normalize_ws(task_prompt) if task_prompt else ""
    y0_reasoning = _extract_y0_reasoning_segments(y0_raw_text)

    if len(y0_reasoning) >= MIN_CONTAMINATION_SUBSTRING_LEN:
        task_windows = (
            _sliding_windows(norm_task, MIN_CONTAMINATION_SUBSTRING_LEN)
            if norm_task
            else set()
        )
        r2a_windows = _sliding_windows(norm_r2a, MIN_CONTAMINATION_SUBSTRING_LEN)
        y0_unique_windows = (
            _sliding_windows(y0_reasoning, MIN_CONTAMINATION_SUBSTRING_LEN) - task_windows
        )
        leaked = y0_unique_windows & r2a_windows
        if leaked:
            sample_leak = sorted(leaked)[0]
            raise ContaminationError(
                f"Leaked >=35-char y0 worked_solution substring into R2a prompt: {sample_leak!r}"
            )

    # 3. Serialized y0_answer payload leak check
    if isinstance(y0_answer, Mapping) and y0_answer:
        unwrapped = _unwrap_answer_dict(y0_answer)
        for candidate_json in (
            json.dumps(unwrapped, sort_keys=True),
            json.dumps(unwrapped, separators=(",", ":"), sort_keys=True),
            json.dumps(dict(unwrapped)),
        ):
            norm_json = _normalize_ws(candidate_json)
            if len(norm_json) >= 16 and norm_json not in norm_task and norm_json in norm_r2a:
                raise ContaminationError(
                    f"Serialized y0_answer JSON leaked into R2a prompt: {norm_json[:80]!r}"
                )


# ---------------------------------------------------------------------------
# 2. Stage R1: Selective Gated Recall (`stage_r1_recall`)
# ---------------------------------------------------------------------------

@dataclass
class StageR1Result:
    """Output of Stage R1 Selective Gated Recall & Bypass Check."""

    bypass: bool
    recalled_cards: list[MemoryCard] = field(default_factory=list)
    recalled_card_ids: list[str] = field(default_factory=list)
    recalled_memory_text: str = ""
    recalled_memory_bytes: int = 0
    quant_triggered: bool = False
    quant_prob_diff: float = 0.0
    quant_action_changed: bool = False
    trigger_reasons: list[str] = field(default_factory=list)
    extra_llm_calls: int = 0
    passthrough_answer: dict[str, Any] | None = None

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bypass": self.bypass,
            "recalled_card_ids": list(self.recalled_card_ids),
            "recalled_cards": [c.to_dict() for c in self.recalled_cards],
            "recalled_memory_text": self.recalled_memory_text,
            "recalled_memory_bytes": self.recalled_memory_bytes,
            "quant_triggered": self.quant_triggered,
            "quant_prob_diff": round(self.quant_prob_diff, 6),
            "quant_action_changed": self.quant_action_changed,
            "trigger_reasons": list(self.trigger_reasons),
            "extra_llm_calls": self.extra_llm_calls,
            "passthrough_answer": copy.deepcopy(self.passthrough_answer),
        }


def _quant_output_is_active(quant_tool_output: Mapping[str, Any] | None) -> bool:
    if not isinstance(quant_tool_output, Mapping) or not quant_tool_output:
        return False
    for gate_key in ("gate_passed", "validated", "active", "enabled"):
        if quant_tool_output.get(gate_key) is False:
            return False
    return (
        extract_primary_prob(quant_tool_output) is not None
        or extract_primary_action(quant_tool_output) is not None
    )


def _card_matches_task(
    card: MemoryCard,
    *,
    task_track: str,
    explicit_task_regime: str | None,
    task_tags: set[str],
) -> bool:
    if card.status != STATUS_ACTIVE_MOUNT or card.graveyard_locked:
        return False
    if card.track not in (task_track, "all", "*"):
        return False
    if (
        explicit_task_regime is not None
        and card.regime_stationarity not in (explicit_task_regime, "all", "*")
    ):
        return False
    card_tags = set(card.fingerprint_tags)
    if not card_tags:
        return False
    return bool(card_tags & task_tags)


def stage_r1_recall(
    task: Mapping[str, Any],
    y0_answer: Mapping[str, Any],
    dual_memory: DualSpeedMemory | Mapping[str, Any] | None,
    quant_tool_output: Mapping[str, Any] | None = None,
) -> StageR1Result:
    """Execute Stage R1 Selective Gated Recall.

    Fires Stage R2 (`bypass = False`) iff:
      - At least one `ACTIVE_MOUNT` card in `dual_memory` matches `task`'s `track`,
        `regime_stationarity`, and `fingerprint_tags`, OR
      - Active `quant_tool_output` disagrees with `y0_answer` by
        `|p_quant - p_y0| >= 0.055` or changes `action` across the cost band.
    Otherwise returns `bypass = True` (`0` extra LLM calls, passing `y0_answer` straight through).
    """
    if isinstance(dual_memory, Mapping):
        mem_obj: DualSpeedMemory | None = DualSpeedMemory.from_dict(dual_memory)
    else:
        mem_obj = dual_memory

    task_track = extract_task_track(task)
    explicit_regime = (
        str(task["regime_stationarity"]) if task.get("regime_stationarity") is not None else None
    )
    task_tags = set(extract_task_fingerprint_tags(task))

    recalled_cards: list[MemoryCard] = []
    if mem_obj is not None:
        pool: list[MemoryCard] = [*mem_obj.active_slow_cards(), *mem_obj.active_fast_pairs()]
        for card in pool:
            if _card_matches_task(
                card,
                task_track=task_track,
                explicit_task_regime=explicit_regime,
                task_tags=task_tags,
            ):
                recalled_cards.append(card)

    recalled_text = (
        mem_obj.render_active_memory(recalled_cards=recalled_cards)
        if (mem_obj is not None and recalled_cards)
        else ""
    )
    recalled_bytes = len(recalled_text.encode("utf-8"))
    assert recalled_bytes <= MAX_TOTAL_MEMORY_BYTES

    # Quant discrepancy check
    quant_triggered = False
    quant_prob_diff = 0.0
    quant_action_changed = False
    trigger_reasons: list[str] = []

    if recalled_cards:
        trigger_reasons.append(
            f"memory_recall:{','.join(c.card_id for c in recalled_cards)}"
        )

    if _quant_output_is_active(quant_tool_output):
        assert quant_tool_output is not None
        band = compute_cost_band(task)
        p_y0 = extract_primary_prob(y0_answer, task=task)
        p_quant = extract_primary_prob(quant_tool_output)

        if p_y0 is not None and p_quant is not None:
            quant_prob_diff = abs(float(p_quant) - float(p_y0))
            if quant_prob_diff >= QUANT_PROB_DISCREPANCY_THRESHOLD - 1e-12:
                quant_triggered = True
                trigger_reasons.append(f"quant_prob_diff:{quant_prob_diff:.4f}")

        raw_act_y0 = extract_primary_action(y0_answer)
        dir_y0 = (
            canonical_action_direction(raw_act_y0)
            if raw_act_y0 is not None
            else infer_direction_from_prob_and_band(p_y0, band)
        )
        raw_act_q = extract_primary_action(quant_tool_output)
        dir_quant = (
            canonical_action_direction(raw_act_q)
            if raw_act_q is not None
            else infer_direction_from_prob_and_band(p_quant, band)
        )
        if dir_quant != dir_y0:
            quant_action_changed = True
            quant_triggered = True
            trigger_reasons.append(f"quant_action_flip:{dir_y0}->{dir_quant}")

    bypass = (len(recalled_cards) == 0) and (not quant_triggered)
    unwrapped_y0 = _unwrap_answer_dict(y0_answer)
    return StageR1Result(
        bypass=bypass,
        recalled_cards=recalled_cards,
        recalled_card_ids=[c.card_id for c in recalled_cards],
        recalled_memory_text=recalled_text,
        recalled_memory_bytes=recalled_bytes,
        quant_triggered=quant_triggered,
        quant_prob_diff=quant_prob_diff,
        quant_action_changed=quant_action_changed,
        trigger_reasons=trigger_reasons,
        extra_llm_calls=0,
        passthrough_answer=copy.deepcopy(unwrapped_y0) if bypass else None,
    )


# ---------------------------------------------------------------------------
# 3. Single-Task Isolated Prompt Builders (`y0`, `R2a y1`, `R2b Arbiter`)
# ---------------------------------------------------------------------------

_MULTI_TASK_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "=== NEXT_TASK:",
    "=== BATCH_TASK",
)
_TASK_ID_HEADER_RE = re.compile(r"===\s*TASK_ID:\s*([^\s=]+)")


def _assert_strictly_single_task_prompt(prompt: str) -> None:
    for marker in _MULTI_TASK_FORBIDDEN_MARKERS:
        if marker in prompt:
            raise ValueError(
                f"Multi-task batching marker {marker!r} is forbidden in single-task SDA prompts."
            )
    if prompt.count("=== TASK_ID:") > 1:
        raise ValueError(
            "Multi-task batching marker '=== TASK_ID:' appeared more than once in single-task SDA prompt."
        )
    task_ids = {tid.strip() for tid in _TASK_ID_HEADER_RE.findall(prompt) if tid.strip()}
    if len(task_ids) > 1:
        raise ValueError(
            f"Multiple distinct TASK_ID markers {sorted(task_ids)} forbidden in single-task SDA prompt."
        )
    pit_headers = re.findall(r"^#\s+Real-PIT Benchmark Task\b", prompt, flags=re.M)
    if len(pit_headers) > 1:
        raise ValueError(
            f"Found {len(pit_headers)} Real-PIT task headers in a single prompt; strictly 1 allowed."
        )


def build_single_task_y0_prompt(task: Mapping[str, Any]) -> str:
    """Build strictly isolated 1-task Stage-0 prompt (verifies zero `=== TASK_ID:` markers)."""
    if not isinstance(task, Mapping):
        raise TypeError("task must be a mapping.")

    raw_prompt = task.get("prompt")
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        prompt = raw_prompt.strip()
    elif isinstance(task.get("pit_bundle"), Mapping):
        from event_alpha.real_pit.prompt_builder import build_pit_prompt

        prompt = build_pit_prompt(dict(task["pit_bundle"])).strip()
    else:
        tid = str(task.get("task_id") or task.get("market_id") or task.get("ticker") or "TASK_001")
        track = extract_task_track(task)
        question = str(task.get("question") or task.get("title") or tid)
        mf = extract_task_market_features(task)
        band = compute_cost_band(task)
        prompt = "\n\n".join(
            [
                f"# EventAlpha-SDA Single-Task Forecast `{tid}` (`{track}`)",
                f"**Question / Event:** {question}",
                f"**Pre-Cutoff Market Snapshot:** Implied Midpoint = `{mf['p_mid']:.4f}` | "
                f"Spread / Friction = `{mf['spread']:.4f}` | "
                f"No-Trade Cost Band = `[{band['lower_bound']:.4f}, {band['upper_bound']:.4f}]`",
                "Write your step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, "
                "followed immediately by `<answer_json>...</answer_json>`:\n"
                f'```json\n{{\n  "p_primary": {mf["p_mid"]:.4f},\n  "p_world_catalyst": {mf["p_mid"]:.4f},\n'
                '  "expected_net_edge_pct": 0.0,\n  "action": "abstain",\n'
                '  "position_fraction": 0.0,\n  "key_driver": "within_cost_band"\n}\n``` '
                '(where `action` is one of `"long_yes" | "short_no" | "abstain"`).',
            ]
        )

    _assert_strictly_single_task_prompt(prompt)
    return prompt


_QUANT_PROSE_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "key_driver",
        "rationale",
        "worked_solution",
        "raw_text",
        "prose",
        "reasoning",
        "thinking",
    }
)


def _format_pure_quant_diagnostic_block(
    quant_diagnostic_dict: Mapping[str, Any] | None,
) -> str:
    """Render pure numeric walk-forward quant diagnostics (never referencing `y0` or prose)."""
    if not _quant_output_is_active(quant_diagnostic_dict):
        return "- Walk-Forward Quant Tool Status: `INACTIVE_OR_GATED_OFF` (rely on pre-cutoff fundamentals & empirical archive)."

    assert quant_diagnostic_dict is not None
    lines: list[str] = []
    for key in sorted(quant_diagnostic_dict.keys()):
        if str(key) in _QUANT_PROSE_STRIP_KEYS:
            continue
        val = quant_diagnostic_dict[key]
        # Check if caller accidentally passed a y0-keyed string so contamination guard catches or rejects
        if re.search(r"(?<![A-Za-z0-9])y0(?![A-Za-z0-9])|initial_draft", str(key), flags=re.I):
            raise ContaminationError(
                f"Forbidden y0 key {key!r} passed inside quant_diagnostic_dict for Stage R2a."
            )
        if isinstance(val, bool):
            lines.append(f"- `{key}`: `{str(val).lower()}`")
        elif isinstance(val, int):
            lines.append(f"- `{key}`: `{val}`")
        elif isinstance(val, float):
            lines.append(f"- `{key}`: `{val:.6f}`")
        elif isinstance(val, str):
            lines.append(f"- `{key}`: `{val}`")
    if not lines:
        return "- Walk-Forward Quant Tool Status: `NO_SCALAR_DIAGNOSTICS`"
    return "\n".join(lines)


def build_single_task_r2a_y1_prompt(
    task: Mapping[str, Any],
    recalled_memory_text: str,
    quant_diagnostic_dict: Mapping[str, Any] | None,
    y0_raw_for_guard: str,
    y0_ans_for_guard: Mapping[str, Any] | None,
) -> str:
    """Construct strictly independent Second-Draft (`y1`) prompt for Stage R2a.

    Presents ONLY:
      1. Original single-task `task["prompt"]`,
      2. `PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE (<= 2KB)`,
      3. `VALIDATED WALK-FORWARD QUANT DIAGNOSTIC` (pure numbers, zero mention of `y0`).
    Calls `assert_zero_y0_contamination(...)` before returning.
    """
    base_prompt = build_single_task_y0_prompt(task)

    mem_clean = str(recalled_memory_text or "").strip()
    mem_bytes = len(mem_clean.encode("utf-8"))
    if mem_bytes > MAX_TOTAL_MEMORY_BYTES:
        raise ValueError(
            f"recalled_memory_text ({mem_bytes} bytes) exceeds MAX_TOTAL_MEMORY_BYTES ({MAX_TOTAL_MEMORY_BYTES})."
        )
    archive_body = (
        mem_clean
        if mem_clean
        else "No prior archive cards matched this setup's track and feature fingerprint."
    )
    quant_body = _format_pure_quant_diagnostic_block(quant_diagnostic_dict)

    r2a_prompt = "\n\n".join(
        [
            base_prompt,
            "---",
            "### PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE (<= 2KB)\n"
            "*(Historical settled observations for reference only — treat as falsifiable empirical context, not imperative rules.)*\n"
            f"{archive_body}",
            "### VALIDATED WALK-FORWARD QUANT DIAGNOSTIC\n"
            f"{quant_body}",
            "### Independent Quantitative Derivation Instruction\n"
            "Derive your calibrated forecast from first principles using the strictly pre-cutoff task facts, "
            "evaluating whether the historical contrastive archive and walk-forward quantitative diagnostic "
            "apply to this specific event's microstructure and execution friction. "
            "Emit `<worked_solution>...</worked_solution>` followed immediately by `<answer_json>...</answer_json>` "
            "matching the task's exact JSON schema.",
        ]
    )

    _assert_strictly_single_task_prompt(r2a_prompt)
    assert_zero_y0_contamination(
        r2a_prompt,
        y0_raw_for_guard,
        y0_ans_for_guard,
        task_prompt=base_prompt,
    )
    return r2a_prompt


# ---------------------------------------------------------------------------
# 4. Stage R2b: Blinded Position-Randomized Symmetric Arbitration
# ---------------------------------------------------------------------------

@dataclass
class R2bArbiterBundle:
    """Blinded Stage R2b prompt + external candidate identity mapping (`alpha_is` hidden from prompt)."""

    prompt: str
    alpha_is: str  # "y0" | "y1"
    beta_is: str   # "y1" | "y0"
    candidate_map: dict[str, str]
    numerical_diff: dict[str, Any]
    recalled_card_ids: list[str]

    def __iter__(self) -> Iterator[Any]:
        yield self.prompt
        yield self.to_metadata_dict()

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, int):
            return (self.prompt, self.to_metadata_dict())[key]
        return self.to_dict()[key]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "alpha_is": self.alpha_is,
            "beta_is": self.beta_is,
            "candidate_map": dict(self.candidate_map),
            "numerical_diff": copy.deepcopy(self.numerical_diff),
            "recalled_card_ids": list(self.recalled_card_ids),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            **self.to_metadata_dict(),
        }


def _normalize_parsed_candidate(cand: Mapping[str, Any] | str) -> dict[str, Any]:
    if isinstance(cand, str):
        return parse_sda_submission(cand)
    worked = str(
        cand.get("worked_solution")
        or cand.get("thinking")
        or cand.get("worked_solution_cot")
        or cand.get("rationale")
        or ""
    ).strip()
    if not worked and isinstance(cand.get("raw_text"), str):
        try:
            worked = parse_sda_submission(cand["raw_text"])["worked_solution"]
        except Exception:
            worked = ""
    answer = _unwrap_answer_dict(cand)
    # Remove wrapper keys if `cand` had no nested `answer` key
    for meta_key in ("raw_text", "worked_solution", "thinking", "worked_solution_cot"):
        answer.pop(meta_key, None)
    return {"worked_solution": worked, "answer": answer}


def _blind_coin_flip_alpha_is_y0(rng_seed: int | str) -> bool:
    digest = hashlib.sha256(f"event_alpha_sda_r2b_blind_v3:{rng_seed}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") & 1) == 0


def _summarize_task_for_arbiter(task: Mapping[str, Any]) -> str:
    tid = str(task.get("task_id") or task.get("market_id") or task.get("ticker") or "TASK")
    track = extract_task_track(task)
    band = compute_cost_band(task)
    base_prompt = build_single_task_y0_prompt(task)
    return "\n".join(
        [
            f"- **Task ID:** `{tid}` | **Track:** `{track}`",
            f"- **Market Midpoint (`p_mid`):** `{band['p_mid']:.4f}` | "
            f"**Spread / Execution Friction:** `{band['spread']:.4f}` | "
            f"**Cost Hurdle (`half_band`):** `{band['cost_hurdle']:.4f}` | "
            f"**No-Trade Band:** `[{band['lower_bound']:.4f}, {band['upper_bound']:.4f}]`",
            "",
            "#### Original Pre-Cutoff Task Context",
            base_prompt,
        ]
    )


def build_single_task_r2b_arbiter_prompt(
    task: Mapping[str, Any],
    y0_parsed: Mapping[str, Any] | str,
    y1_parsed: Mapping[str, Any] | str,
    recalled_cards: Sequence[MemoryCard | Mapping[str, Any]] | None,
    quant_diagnostic_dict: Mapping[str, Any] | None,
    rng_seed: int | str,
) -> R2bArbiterBundle:
    """Build blinded Stage R2b Symmetric Arbiter prompt with randomized `(Candidate_Alpha, Candidate_Beta)`."""
    c0 = _normalize_parsed_candidate(y0_parsed)
    c1 = _normalize_parsed_candidate(y1_parsed)

    if _blind_coin_flip_alpha_is_y0(rng_seed):
        alpha_is, beta_is = "y0", "y1"
        cand_alpha, cand_beta = c0, c1
    else:
        alpha_is, beta_is = "y1", "y0"
        cand_alpha, cand_beta = c1, c0

    band = compute_cost_band(task)
    p_alpha = extract_primary_prob(cand_alpha["answer"], task=task)
    p_beta = extract_primary_prob(cand_beta["answer"], task=task)
    act_alpha = extract_primary_action(cand_alpha["answer"]) or "abstain"
    act_beta = extract_primary_action(cand_beta["answer"]) or "abstain"

    edge_alpha = (
        round(abs(p_alpha - band["p_mid"]) - band["cost_hurdle"], 6)
        if p_alpha is not None
        else None
    )
    edge_beta = (
        round(abs(p_beta - band["p_mid"]) - band["cost_hurdle"], 6)
        if p_beta is not None
        else None
    )
    delta_p = (
        round(p_alpha - p_beta, 6)
        if (p_alpha is not None and p_beta is not None)
        else None
    )

    numerical_diff: dict[str, Any] = {
        "p_Alpha": round(p_alpha, 6) if p_alpha is not None else None,
        "p_Beta": round(p_beta, 6) if p_beta is not None else None,
        "p_Alpha_minus_p_Beta": delta_p,
        "action_Alpha": act_alpha,
        "action_Beta": act_beta,
        "actions_agree": canonical_action_direction(act_alpha) == canonical_action_direction(act_beta),
        "p_mid": round(band["p_mid"], 6),
        "cost_hurdle": round(band["cost_hurdle"], 6),
        "no_trade_band": [round(band["lower_bound"], 6), round(band["upper_bound"], 6)],
        "net_edge_vs_cost_band_Alpha": edge_alpha,
        "net_edge_vs_cost_band_Beta": edge_beta,
        "Alpha_clears_cost_band": bool(edge_alpha is not None and edge_alpha > 0.0),
        "Beta_clears_cost_band": bool(edge_beta is not None and edge_beta > 0.0),
    }

    card_ids: list[str] = []
    card_lines: list[str] = []
    for item in recalled_cards or ():
        if isinstance(item, (SlowStationaryCard, ContrastivePairRecord)):
            card_ids.append(item.card_id)
            card_lines.append(f"- `{item.card_id}`: {item.render_line()}")
        elif isinstance(item, Mapping) and item.get("card_id"):
            cid = str(item["card_id"])
            card_ids.append(cid)
            summary = str(
                item.get("empirical_past_summary")
                or item.get("discriminating_observable")
                or ""
            )
            card_lines.append(f"- `{cid}`: {summary}")

    cards_section = (
        "\n".join(card_lines)
        if card_lines
        else "- None (`[]` — triggered purely by walk-forward quant discrepancy)."
    )
    quant_section = _format_pure_quant_diagnostic_block(quant_diagnostic_dict)

    alpha_json_str = json.dumps(cand_alpha["answer"], indent=2, sort_keys=True)
    beta_json_str = json.dumps(cand_beta["answer"], indent=2, sort_keys=True)

    arbiter_prompt = "\n\n".join(
        [
            "# EventAlpha-SDA Stage R2b — Blinded Symmetric Double-Draft Arbitration",
            "You are an impartial quantitative portfolio arbiter comparing two blinded candidate "
            "derivations (`Candidate_Alpha` and `Candidate_Beta`) assigned in randomized order.",
            "### 1. Task Summary, Market Price & Execution Spread Hurdle\n"
            f"{_summarize_task_for_arbiter(task)}",
            "### 2. Blinded `Candidate_Alpha`\n"
            f"#### Reasoning (`Candidate_Alpha`)\n{cand_alpha['worked_solution'] or '(No reasoning text)'}\n\n"
            f"#### Structured JSON (`Candidate_Alpha`)\n```json\n{alpha_json_str}\n```",
            "### 3. Blinded `Candidate_Beta`\n"
            f"#### Reasoning (`Candidate_Beta`)\n{cand_beta['worked_solution'] or '(No reasoning text)'}\n\n"
            f"#### Structured JSON (`Candidate_Beta`)\n```json\n{beta_json_str}\n```",
            "### 4. Programmatic Numerical Diff (`Candidate_Alpha` vs `Candidate_Beta` vs Cost Band)\n"
            f"```json\n{json.dumps(numerical_diff, indent=2)}\n```",
            "### 5. Validated Walk-Forward Quant Check\n"
            f"{quant_section}",
            "### 6. Recalled Memory Card IDs Available for Audit\n"
            f"{cards_section}",
            "### 7. Symmetric Arbitration & Poison-Card Rejection Contract\n"
            "1. Audit algebraic & accounting accuracy, pre-cutoff evidence fidelity, calibration vs "
            "market midpoint, and execution friction discipline (abstain if true net edge does not "
            "clear the cost band).\n"
            "2. Select `\"Candidate_Alpha\"` or `\"Candidate_Beta\"` on quantitative merit without "
            "positional preference, and emit `final_answer` matching the task's exact JSON schema.\n"
            "3. If any recalled memory card ID above misled a candidate into an unsupported or "
            "regime-mismatched conclusion on this task, list its ID in `rejected_misleading_card_ids` "
            "(otherwise output `[]`).\n\n"
            "Emit `<worked_solution>...</worked_solution>` followed immediately by `<answer_json>...</answer_json>`:\n"
            "```json\n"
            "{\n"
            '  "selected_candidate": "Candidate_Alpha",\n'
            '  "final_answer": {},\n'
            '  "rejected_misleading_card_ids": []\n'
            "}\n"
            "```",
        ]
    )

    _assert_strictly_single_task_prompt(arbiter_prompt)
    candidate_map = {"Candidate_Alpha": alpha_is, "Candidate_Beta": beta_is}
    return R2bArbiterBundle(
        prompt=arbiter_prompt,
        alpha_is=alpha_is,
        beta_is=beta_is,
        candidate_map=candidate_map,
        numerical_diff=numerical_diff,
        recalled_card_ids=card_ids,
    )


def resolve_r2b_arbiter_decision(
    arbiter_output: str | Mapping[str, Any],
    arbiter_bundle: R2bArbiterBundle | Mapping[str, Any],
    y0_parsed: Mapping[str, Any] | str,
    y1_parsed: Mapping[str, Any] | str,
) -> dict[str, Any]:
    """De-anonymize Stage R2b arbiter decision back to `y0` or `y1` and extract rejected card IDs."""
    parsed_arb = (
        parse_sda_submission(arbiter_output)
        if isinstance(arbiter_output, str)
        else {
            "worked_solution": str(arbiter_output.get("worked_solution", "")),
            "answer": _unwrap_answer_dict(arbiter_output),
        }
    )
    arb_ans = parsed_arb["answer"]

    if isinstance(arbiter_bundle, R2bArbiterBundle):
        cand_map = arbiter_bundle.candidate_map
        alpha_is = arbiter_bundle.alpha_is
        valid_card_ids = set(arbiter_bundle.recalled_card_ids)
    else:
        cand_map = dict(arbiter_bundle["candidate_map"])
        alpha_is = str(arbiter_bundle["alpha_is"])
        valid_card_ids = set(arbiter_bundle.get("recalled_card_ids") or [])

    raw_sel = str(arb_ans.get("selected_candidate", "Candidate_Alpha")).strip()
    if raw_sel not in ("Candidate_Alpha", "Candidate_Beta"):
        low = raw_sel.lower()
        selected_candidate = "Candidate_Beta" if "beta" in low else "Candidate_Alpha"
    else:
        selected_candidate = raw_sel

    selected_origin = cand_map[selected_candidate]
    c0 = _normalize_parsed_candidate(y0_parsed)
    c1 = _normalize_parsed_candidate(y1_parsed)
    fallback_answer = c0["answer"] if selected_origin == "y0" else c1["answer"]

    final_answer = arb_ans.get("final_answer")
    if not isinstance(final_answer, Mapping) or not final_answer:
        final_answer = copy.deepcopy(fallback_answer)
    else:
        final_answer = dict(final_answer)

    raw_rej = arb_ans.get("rejected_misleading_card_ids") or []
    rejected_ids: list[str] = []
    if isinstance(raw_rej, Sequence) and not isinstance(raw_rej, (str, bytes)):
        for item in raw_rej:
            cid = str(item).strip()
            if cid and (not valid_card_ids or cid in valid_card_ids):
                rejected_ids.append(cid)
    rejected_ids = list(dict.fromkeys(rejected_ids))

    return {
        "selected_candidate": selected_candidate,
        "selected_origin": selected_origin,
        "alpha_is": alpha_is,
        "final_answer": final_answer,
        "rejected_misleading_card_ids": rejected_ids,
        "arbiter_worked_solution": parsed_arb["worked_solution"],
    }


def run_sda_single_task(
    task: Mapping[str, Any],
    dual_memory: DualSpeedMemory | None,
    llm_call_fn: Callable[[str], str],
    *,
    quant_tool_output: Mapping[str, Any] | None = None,
    cached_y0: Mapping[str, Any] | str | None = None,
    rng_seed: int | str = 0,
    apply_arbiter_rejections: bool = False,
) -> dict[str, Any]:
    """Execute full Stage 0 -> Stage R1 (bypass check) -> Stage R2a -> Stage R2b on a single task."""
    llm_calls = 0
    if cached_y0 is None:
        y0_prompt = build_single_task_y0_prompt(task)
        y0_raw = llm_call_fn(y0_prompt)
        llm_calls += 1
        y0_parsed = parse_sda_submission(y0_raw)
    elif isinstance(cached_y0, str):
        y0_raw = cached_y0
        y0_parsed = parse_sda_submission(cached_y0)
    else:
        y0_norm = _normalize_parsed_candidate(cached_y0)
        y0_raw = str(
            cached_y0.get("raw_text")
            or f"<worked_solution>{y0_norm['worked_solution']}</worked_solution>"
            f"<answer_json>{json.dumps(y0_norm['answer'])}</answer_json>"
        )
        y0_parsed = {"raw_text": y0_raw, **y0_norm}

    r1 = stage_r1_recall(
        task=task,
        y0_answer=y0_parsed["answer"],
        dual_memory=dual_memory,
        quant_tool_output=quant_tool_output,
    )
    if r1.bypass:
        return {
            "bypass": True,
            "extra_llm_calls": 0,
            "total_llm_calls": llm_calls,
            "selected_origin": "y0",
            "final_answer": copy.deepcopy(y0_parsed["answer"]),
            "r1": r1.to_dict(),
            "r2b": None,
        }

    r2a_prompt = build_single_task_r2a_y1_prompt(
        task=task,
        recalled_memory_text=r1.recalled_memory_text,
        quant_diagnostic_dict=quant_tool_output,
        y0_raw_for_guard=y0_raw,
        y0_ans_for_guard=y0_parsed["answer"],
    )
    y1_raw = llm_call_fn(r2a_prompt)
    llm_calls += 1
    y1_parsed = parse_sda_submission(y1_raw)

    r2b_bundle = build_single_task_r2b_arbiter_prompt(
        task=task,
        y0_parsed=y0_parsed,
        y1_parsed=y1_parsed,
        recalled_cards=r1.recalled_cards,
        quant_diagnostic_dict=quant_tool_output,
        rng_seed=rng_seed,
    )
    arbiter_raw = llm_call_fn(r2b_bundle.prompt)
    llm_calls += 1
    resolved = resolve_r2b_arbiter_decision(
        arbiter_output=arbiter_raw,
        arbiter_bundle=r2b_bundle,
        y0_parsed=y0_parsed,
        y1_parsed=y1_parsed,
    )

    feedback_receipts = None
    if (
        apply_arbiter_rejections
        and dual_memory is not None
        and resolved["rejected_misleading_card_ids"]
    ):
        feedback_receipts = dual_memory.apply_feedback(
            rejected_misleading_card_ids=resolved["rejected_misleading_card_ids"]
        )

    return {
        "bypass": False,
        "extra_llm_calls": 2,
        "total_llm_calls": llm_calls,
        "selected_origin": resolved["selected_origin"],
        "final_answer": resolved["final_answer"],
        "r1": r1.to_dict(),
        "r2b": {
            **resolved,
            "numerical_diff": r2b_bundle.numerical_diff,
        },
        "feedback_receipts": feedback_receipts,
    }
