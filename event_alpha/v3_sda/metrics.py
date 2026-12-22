"""Murphy-Frontier Theorem, Alpha-First Scorecard, SEI-6D Risk Engine, Cross-Swap & Cluster Bootstrap.

Zero-dependency Python 3.12 standard-library econometric evaluation engine for EventAlpha-SDA V3:
  1. `parse_v3_submission` / `format_v3_submission`
  2. `murphy_decomposition` (exact + binned Murphy UNC/REL/RES, WBV/WBC, Brier index, clipped log-loss,
     finite-sample oracle floor)
  3. `cost_band_penetration_diagnosis` (outside/inside cost-band accuracy, excess Resolution vs market,
     defensive Reliability loss avoidance vs offensive Resolution edge creation)
  4. `compute_alpha_scorecard` (unit-size headline + clipped Kelly-sized PnL, Pearson/Spearman IC,
     breakeven hit rate, anti-luck `ex_top3` PnL, breakdowns by `track` and `regime_stationarity`)
  5. `compute_sei_6d_metrics` (`PCG`, `ECM`, power-law `EEM`, `NTR`, `NTS`, `CVaR_5pct_pnl/brier`)
  6. `cluster_bootstrap_paired_diff` (5,000-draw event-cluster paired bootstrap)
  7. `build_changed_actions_ledger` & `evaluate_2x2_cross_swap` (`FF`, `UF`, `FU`, `UU` Möbius synergy)
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import json
import math
import random
import re
import statistics
from typing import Any

from event_alpha.v3_sda.receipts import summarize_receipts

VALID_ACTIONS: tuple[str, ...] = ("long_yes", "short_no", "abstain")
ACTIVE_ACTIONS: frozenset[str] = frozenset({"long_yes", "short_no"})

_ACTION_ALIASES: dict[str, str] = {
    "long_yes": "long_yes",
    "buy_yes": "long_yes",
    "yes": "long_yes",
    "long": "long_yes",
    "short_no": "short_no",
    "buy_no": "short_no",
    "long_no": "short_no",
    "short_yes": "short_no",
    "no": "short_no",
    "short": "short_no",
    "abstain": "abstain",
    "pass": "abstain",
    "hold": "abstain",
    "flat": "abstain",
    "none": "abstain",
}

_WORKED_SOLUTION_RE = re.compile(
    r"<worked_solution>\s*(.*?)\s*</worked_solution>",
    re.IGNORECASE | re.DOTALL,
)
_THINKING_RE = re.compile(
    r"<thinking>\s*(.*?)\s*</thinking>",
    re.IGNORECASE | re.DOTALL,
)
_ANSWER_JSON_RE = re.compile(
    r"<answer_json>\s*(.*?)\s*</answer_json>",
    re.IGNORECASE | re.DOTALL,
)
_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.IGNORECASE | re.DOTALL,
)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def normalize_action(raw_action: Any) -> str:
    """Normalize raw action token into `'long_yes' | 'short_no' | 'abstain'`."""
    key = str(raw_action or "abstain").strip().lower().replace("-", "_").replace(" ", "_")
    return _ACTION_ALIASES.get(key, "abstain")


def _extract_balanced_json_candidates(text: str) -> list[str]:
    """Extract balanced `{...}` substrings from `text` in reverse order."""
    candidates: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for idx, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start : idx + 1])
                    start = -1
    candidates.reverse()
    return candidates


def _try_load_json_dict(snippet: str) -> dict[str, Any] | None:
    cleaned = snippet.strip()
    fence_match = _FENCED_JSON_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    for attempt in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _normalize_answer_dict(raw_ans: Mapping[str, Any]) -> dict[str, Any]:
    p_primary = _clamp(_safe_float(raw_ans.get("p_primary"), 0.5), 0.0, 1.0)
    p_world = _clamp(
        _safe_float(raw_ans.get("p_world_catalyst"), p_primary),
        0.0,
        1.0,
    )
    expected_edge = _safe_float(raw_ans.get("expected_net_edge_pct"), 0.0)
    action = normalize_action(raw_ans.get("action", "abstain"))
    raw_frac = _safe_float(
        raw_ans.get("position_fraction"),
        1.0 if action in ACTIVE_ACTIONS else 0.0,
    )
    pos_frac = 0.0 if action == "abstain" else _clamp(raw_frac, 0.0, 1.0)
    key_driver = str(raw_ans.get("key_driver", "") or "").strip()
    return {
        "p_primary": p_primary,
        "p_world_catalyst": p_world,
        "expected_net_edge_pct": expected_edge,
        "action": action,
        "position_fraction": pos_frac,
        "key_driver": key_driver,
    }


def parse_v3_submission(raw_text: str | Mapping[str, Any]) -> dict[str, Any]:
    """Extract `worked_solution` and canonical `answer` dict robustly from a V3 submission."""
    if isinstance(raw_text, Mapping):
        if "answer" in raw_text and isinstance(raw_text["answer"], Mapping):
            return {
                "worked_solution": str(raw_text.get("worked_solution", "") or "").strip(),
                "answer": _normalize_answer_dict(raw_text["answer"]),
                "parse_ok": bool(raw_text.get("parse_ok", True)),
                "parse_error": raw_text.get("parse_error"),
            }
        return {
            "worked_solution": str(raw_text.get("worked_solution", "") or "").strip(),
            "answer": _normalize_answer_dict(raw_text),
            "parse_ok": True,
            "parse_error": None,
        }

    text = str(raw_text or "")
    ws_match = _WORKED_SOLUTION_RE.search(text)
    if ws_match:
        worked_solution = ws_match.group(1).strip()
    else:
        th_match = _THINKING_RE.search(text)
        if th_match:
            worked_solution = th_match.group(1).strip()
        else:
            open_idx = text.lower().find("<worked_solution>")
            ans_idx = text.lower().find("<answer_json>")
            if open_idx >= 0:
                end_idx = ans_idx if ans_idx > open_idx else len(text)
                worked_solution = text[open_idx + len("<worked_solution>") : end_idx].strip()
            elif ans_idx > 0:
                worked_solution = text[:ans_idx].strip()
            else:
                worked_solution = ""

    parsed_obj: dict[str, Any] | None = None
    ans_match = _ANSWER_JSON_RE.search(text)
    if ans_match:
        parsed_obj = _try_load_json_dict(ans_match.group(1))
        if parsed_obj is None:
            for cand in _extract_balanced_json_candidates(ans_match.group(1)):
                parsed_obj = _try_load_json_dict(cand)
                if parsed_obj is not None:
                    break

    if parsed_obj is None:
        for fence_m in _FENCED_JSON_RE.finditer(text):
            obj = _try_load_json_dict(fence_m.group(1))
            if obj is not None and ("p_primary" in obj or "action" in obj):
                parsed_obj = obj

    if parsed_obj is None:
        for cand in _extract_balanced_json_candidates(text):
            obj = _try_load_json_dict(cand)
            if obj is not None and ("p_primary" in obj or "action" in obj):
                parsed_obj = obj
                break

    if parsed_obj is None:
        return {
            "worked_solution": worked_solution,
            "answer": _normalize_answer_dict(
                {
                    "p_primary": 0.5,
                    "p_world_catalyst": 0.5,
                    "expected_net_edge_pct": 0.0,
                    "action": "abstain",
                    "position_fraction": 0.0,
                    "key_driver": "fallback_unparseable_submission",
                }
            ),
            "parse_ok": False,
            "parse_error": "Failed to locate valid answer_json object.",
        }

    return {
        "worked_solution": worked_solution,
        "answer": _normalize_answer_dict(parsed_obj),
        "parse_ok": True,
        "parse_error": None,
    }


def format_v3_submission(worked_solution: str, answer: Mapping[str, Any]) -> str:
    """Serialize `worked_solution` and `answer` into canonical V3 XML+JSON format."""
    norm = _normalize_answer_dict(answer)
    return (
        f"<worked_solution>\n{str(worked_solution).strip()}\n</worked_solution>\n"
        f"<answer_json>{json.dumps(norm, sort_keys=False)}</answer_json>"
    )


def _align_submissions(
    tasks: Sequence[Mapping[str, Any]],
    submissions: Any,
) -> list[dict[str, Any]]:
    """Align submissions (`Sequence` or `{task_id: sub}` `Mapping`) 1-to-1 with `tasks`."""
    if isinstance(submissions, Mapping):
        aligned: list[dict[str, Any]] = []
        for task in tasks:
            tid = str(task["task_id"])
            if tid not in submissions:
                raise KeyError(f"Missing submission for task_id={tid!r}")
            sub_val = submissions[tid]
            if isinstance(sub_val, (int, float)):
                aligned.append(
                    parse_v3_submission(
                        {
                            "p_primary": float(sub_val),
                            "p_world_catalyst": float(sub_val),
                            "action": _canonical_cost_band_action(task, float(sub_val)),
                            "position_fraction": 1.0,
                        }
                    )
                )
            else:
                aligned.append(parse_v3_submission(sub_val))
        return aligned

    seq = list(submissions)
    if len(seq) != len(tasks):
        raise ValueError(
            f"Length mismatch: len(tasks)={len(tasks)} vs len(submissions)={len(seq)}."
        )
    out: list[dict[str, Any]] = []
    for task, item in zip(tasks, seq):
        if isinstance(item, (int, float)):
            p_val = float(item)
            out.append(
                parse_v3_submission(
                    {
                        "p_primary": p_val,
                        "p_world_catalyst": p_val,
                        "action": _canonical_cost_band_action(task, p_val),
                        "position_fraction": 1.0,
                    }
                )
            )
        else:
            out.append(parse_v3_submission(item))
    return out


def _task_cost_band_prob(task: Mapping[str, Any]) -> float:
    """Extract probability-space half-spread cost band `c_i` for `|p_i - m_i| > c_i`."""
    if "half_spread_cost" in task and task["half_spread_cost"] is not None:
        c = abs(float(task["half_spread_cost"]))
        return c / 100.0 if c > 0.5 else c
    m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
    yes_ask = _safe_float(task.get("executable_yes_ask"), m)
    no_ask = _safe_float(task.get("executable_no_ask"), 1.0 - m)
    c_book = max(0.0, 0.5 * ((yes_ask - m) + (no_ask - (1.0 - m))))
    if c_book > 0.0:
        return c_book
    rt_pct = abs(_safe_float(task.get("round_trip_cost_pct"), 0.0))
    return rt_pct / 200.0


def _canonical_cost_band_action(
    task: Mapping[str, Any],
    prob: float,
    hurdle_override: float | None = None,
) -> str:
    m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
    c = _task_cost_band_prob(task) if hurdle_override is None else float(hurdle_override)
    if prob - m > c:
        return "long_yes"
    if m - prob > c:
        return "short_no"
    return "abstain"


def realized_task_pnl_pct(
    task: Mapping[str, Any],
    answer: Mapping[str, Any],
) -> tuple[float, float]:
    """Return `(unit_size_net_pnl_pct, sized_net_pnl_pct)` for a single task and answer.

    Active `position_fraction` is clipped to `[0.25, 1.0]`; `"abstain"` yields `(0.0, 0.0)`.
    """
    gt = task["ground_truth"]
    action = normalize_action(answer.get("action", "abstain"))
    if action == "long_yes":
        unit_pnl = float(gt["long_yes_net_pnl_pct"])
    elif action == "short_no":
        unit_pnl = float(gt["short_no_net_pnl_pct"])
    else:
        return float(gt.get("abstain_net_pnl_pct", 0.0)), 0.0

    raw_frac = _safe_float(answer.get("position_fraction"), 1.0)
    eff_frac = _clamp(raw_frac if raw_frac > 0.0 else 0.25, 0.25, 1.0)
    return unit_pnl, eff_frac * unit_pnl


# ---------------------------------------------------------------------------
# 1. Exact & Binned Murphy Decomposition
# ---------------------------------------------------------------------------


def murphy_decomposition(
    probs: Sequence[float],
    outcomes: Sequence[int | float],
    n_bins: int = 8,
) -> dict[str, Any]:
    """Compute exact Brier score and Murphy (1973) / Stephenson (2008) decomposition.

    Satisfies exact algebraic identity:
      `brier_score == brier_approx + within_bin_variance - within_bin_covariance`
    where `brier_approx = uncertainty + reliability - resolution`.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    if len(probs) != len(outcomes):
        raise ValueError(
            f"Length mismatch: len(probs)={len(probs)} vs len(outcomes)={len(outcomes)}."
        )
    n = len(probs)
    if n == 0:
        return {
            "n_samples": 0,
            "n_bins": n_bins,
            "k_nonempty": 0,
            "mean_prob": 0.0,
            "base_rate": 0.0,
            "uncertainty": 0.0,
            "reliability": 0.0,
            "resolution": 0.0,
            "unc": 0.0,
            "rel": 0.0,
            "res": 0.0,
            "within_bin_variance": 0.0,
            "within_bin_covariance": 0.0,
            "brier_approx": 0.0,
            "brier_score": 0.0,
            "brier_index_pct": 100.0,
            "clipped_log_loss": 0.0,
            "finite_sample_rel_oracle_floor": 0.0,
            "rel_above_oracle_floor": 0.0,
            "bins": [],
        }

    ps = [_clamp(float(p), 0.0, 1.0) for p in probs]
    ys = [_clamp(float(y), 0.0, 1.0) for y in outcomes]

    p_bar = sum(ps) / n
    y_bar = sum(ys) / n
    uncertainty = y_bar * (1.0 - y_bar)

    exact_brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    brier_index_pct = (1.0 - math.sqrt(max(0.0, exact_brier))) * 100.0

    log_loss_acc = 0.0
    sharpness_acc = 0.0
    bin_members: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]

    for p, y in zip(ps, ys):
        pc = _clamp(p, 0.01, 0.99)
        log_loss_acc -= y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)
        sharpness_acc += p * (1.0 - p)
        b_idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bin_members[b_idx].append((p, y))

    clipped_log_loss = log_loss_acc / n

    rel_sum = 0.0
    res_sum = 0.0
    wbv_sum = 0.0
    wbc2_sum = 0.0
    k_nonempty = 0
    bin_reports: list[dict[str, Any]] = []

    for k, items in enumerate(bin_members):
        low = k / n_bins
        high = (k + 1) / n_bins
        nk = len(items)
        if nk == 0:
            bin_reports.append(
                {
                    "bin_index": k,
                    "low": low,
                    "high": high,
                    "count": 0,
                    "mean_prob": None,
                    "empirical_rate": None,
                    "rel_contrib": 0.0,
                    "res_contrib": 0.0,
                }
            )
            continue

        k_nonempty += 1
        p_bar_k = sum(pt[0] for pt in items) / nk
        y_bar_k = sum(pt[1] for pt in items) / nk
        rel_k = (nk / n) * ((p_bar_k - y_bar_k) ** 2)
        res_k = (nk / n) * ((y_bar_k - y_bar) ** 2)
        rel_sum += rel_k
        res_sum += res_k

        for p_i, y_i in items:
            dp = p_i - p_bar_k
            dy = y_i - y_bar_k
            wbv_sum += dp * dp
            wbc2_sum += 2.0 * dp * dy

        bin_reports.append(
            {
                "bin_index": k,
                "low": low,
                "high": high,
                "count": nk,
                "mean_prob": p_bar_k,
                "empirical_rate": y_bar_k,
                "rel_contrib": rel_k,
                "res_contrib": res_k,
            }
        )

    within_bin_variance = wbv_sum / n
    within_bin_covariance = wbc2_sum / n
    brier_approx = uncertainty + rel_sum - res_sum
    oracle_rel_floor = (k_nonempty / n) * (sharpness_acc / n)

    return {
        "n_samples": n,
        "n_bins": n_bins,
        "k_nonempty": k_nonempty,
        "mean_prob": p_bar,
        "base_rate": y_bar,
        "uncertainty": uncertainty,
        "reliability": rel_sum,
        "resolution": res_sum,
        "unc": uncertainty,
        "rel": rel_sum,
        "res": res_sum,
        "within_bin_variance": within_bin_variance,
        "within_bin_covariance": within_bin_covariance,
        "brier_approx": brier_approx,
        "brier_score": exact_brier,
        "brier_index_pct": brier_index_pct,
        "clipped_log_loss": clipped_log_loss,
        "finite_sample_rel_oracle_floor": oracle_rel_floor,
        "rel_above_oracle_floor": rel_sum - oracle_rel_floor,
        "bins": bin_reports,
    }


# ---------------------------------------------------------------------------
# 2. Changed-Actions Ledger & Cost-Band Penetration Diagnosis
# ---------------------------------------------------------------------------


def build_changed_actions_ledger(
    tasks: Sequence[Mapping[str, Any]],
    m0_subs: Any,
    arm_subs: Any,
) -> dict[str, Any]:
    """Build exact task-by-task ledger decomposing `PnL_arm - PnL_M0` across action transitions."""
    n = len(tasks)
    m0_parsed = _align_submissions(tasks, m0_subs)
    arm_parsed = _align_submissions(tasks, arm_subs)

    changed_records: list[dict[str, Any]] = []
    n_def_abstain = 0
    n_off_entry = 0
    n_off_flip = 0

    def_unit_cum = 0.0
    def_gross_losses_avoided_cum = 0.0
    def_missed_winners_cum = 0.0
    off_unit_cum = 0.0

    def_sized_cum = 0.0
    off_sized_cum = 0.0
    same_action_sizing_cum = 0.0

    total_m0_unit_cum = 0.0
    total_arm_unit_cum = 0.0
    total_m0_sized_cum = 0.0
    total_arm_sized_cum = 0.0

    for task, m0_s, arm_s in zip(tasks, m0_parsed, arm_parsed):
        m0_ans = m0_s["answer"]
        arm_ans = arm_s["answer"]
        a_m0 = m0_ans["action"]
        a_arm = arm_ans["action"]

        u_m0, s_m0 = realized_task_pnl_pct(task, m0_ans)
        u_arm, s_arm = realized_task_pnl_pct(task, arm_ans)
        total_m0_unit_cum += u_m0
        total_arm_unit_cum += u_arm
        total_m0_sized_cum += s_m0
        total_arm_sized_cum += s_arm

        du = u_arm - u_m0
        ds = s_arm - s_m0

        if a_arm == a_m0:
            same_action_sizing_cum += ds
            continue

        if a_m0 != "abstain" and a_arm == "abstain":
            transition = "defensive_abstain"
            n_def_abstain += 1
            def_unit_cum += du
            def_sized_cum += ds
            if u_m0 < 0.0:
                def_gross_losses_avoided_cum += -u_m0
            elif u_m0 > 0.0:
                def_missed_winners_cum += -u_m0
        elif a_m0 == "abstain" and a_arm != "abstain":
            transition = "offensive_entry"
            n_off_entry += 1
            off_unit_cum += du
            off_sized_cum += ds
        else:
            transition = "offensive_flip"
            n_off_flip += 1
            off_unit_cum += du
            off_sized_cum += ds

        changed_records.append(
            {
                "task_id": str(task["task_id"]),
                "track": str(task.get("track", "UNKNOWN")),
                "regime_stationarity": str(task.get("regime_stationarity", "stationary")),
                "cutoff_utc": str(task.get("cutoff_utc", "")),
                "market_prior_prob": float(task.get("market_prior_prob", 0.5)),
                "half_spread_cost": _task_cost_band_prob(task),
                "outcome_binary": int(task["ground_truth"]["outcome_binary"]),
                "m0_p_primary": m0_ans["p_primary"],
                "arm_p_primary": arm_ans["p_primary"],
                "m0_action": a_m0,
                "arm_action": a_arm,
                "transition_type": transition,
                "m0_unit_pnl_pct": u_m0,
                "arm_unit_pnl_pct": u_arm,
                "unit_pnl_delta_pct": du,
                "m0_sized_pnl_pct": s_m0,
                "arm_sized_pnl_pct": s_arm,
                "sized_pnl_delta_pct": ds,
                "arm_key_driver": arm_ans["key_driver"],
            }
        )

    denom = max(1, n)
    net_unit_cum = total_arm_unit_cum - total_m0_unit_cum
    net_sized_cum = total_arm_sized_cum - total_m0_sized_cum

    return {
        "n_tasks": n,
        "n_changed_actions": len(changed_records),
        "changed_count": len(changed_records),
        "changed_rate": len(changed_records) / denom if n > 0 else 0.0,
        "n_defensive_abstentions": n_def_abstain,
        "n_offensive_new_entries": n_off_entry,
        "n_offensive_side_flips": n_off_flip,
        "defensive_rel_loss_avoidance_pct": def_unit_cum / denom if n > 0 else 0.0,
        "offensive_res_edge_creation_pct": off_unit_cum / denom if n > 0 else 0.0,
        "net_unit_pnl_delta_pct": net_unit_cum / denom if n > 0 else 0.0,
        "defensive_rel_loss_avoidance_cum_pct": def_unit_cum,
        "defensive_gross_losses_avoided_cum_pct": def_gross_losses_avoided_cum,
        "defensive_missed_winners_cost_cum_pct": def_missed_winners_cum,
        "offensive_res_edge_creation_cum_pct": off_unit_cum,
        "net_unit_pnl_delta_cum_pct": net_unit_cum,
        "defensive_sized_loss_avoidance_pct": def_sized_cum / denom if n > 0 else 0.0,
        "offensive_sized_edge_creation_pct": off_sized_cum / denom if n > 0 else 0.0,
        "same_action_sizing_delta_pct": same_action_sizing_cum / denom if n > 0 else 0.0,
        "net_sized_pnl_delta_pct": net_sized_cum / denom if n > 0 else 0.0,
        "net_sized_pnl_delta_cum_pct": net_sized_cum,
        "changed_actions": changed_records,
        "entries": changed_records,
    }


def cost_band_penetration_diagnosis(
    tasks: Sequence[Mapping[str, Any]],
    preds: Any,
    m0_preds: Any = None,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Murphy x Trading Cost-Band Penetration Diagnosis.

    Measures:
      - Fraction of tasks outside executable cost band `|p_i - m_i| > c_i`
      - Directional & binary accuracy outside vs inside cost band
      - `excess_res_vs_market = res_ai - res_market`
      - Decomposition of `PnL_arm - PnL_M0` on `changed_actions` into
        `defensive_rel_loss_avoidance_pct` and `offensive_res_edge_creation_pct`.
    """
    arm_input = preds
    m0_input = m0_preds
    if (
        m0_input is None
        and isinstance(preds, Mapping)
        and "arm" in preds
        and "m0" in preds
    ):
        arm_input = preds["arm"]
        m0_input = preds["m0"]

    n = len(tasks)
    if n == 0:
        return {
            "n_tasks": 0,
            "n_outside_cost_band": 0,
            "n_inside_cost_band": 0,
            "fraction_outside_cost_band": 0.0,
            "fraction_inside_cost_band": 0.0,
            "accuracy_outside_cost_band": 0.0,
            "accuracy_inside_cost_band": 0.0,
            "res_ai": 0.0,
            "res_market": 0.0,
            "rel_ai": 0.0,
            "rel_market": 0.0,
            "excess_res_vs_market": 0.0,
            "defensive_rel_loss_avoidance_pct": 0.0,
            "offensive_res_edge_creation_pct": 0.0,
            "defensive_rel_loss_avoidance_cum_pct": 0.0,
            "offensive_res_edge_creation_cum_pct": 0.0,
            "changed_actions_pnl_delta_pct": 0.0,
            "changed_actions_pnl_delta_cum_pct": 0.0,
            "n_changed_actions": 0,
        }

    arm_parsed = _align_submissions(tasks, arm_input)

    if m0_input is not None:
        m0_parsed = _align_submissions(tasks, m0_input)
        m0_source = "explicit_m0"
    elif all("m0_submission" in t for t in tasks):
        m0_parsed = _align_submissions(tasks, [t["m0_submission"] for t in tasks])
        m0_source = "task_embedded_m0"
    else:
        # Fallback baseline: uncalibrated naive market-tilt baseline (trades small tilt without cost gate)
        # or market-prior cost-band baseline when m0_preds is omitted in 2-arg call.
        m0_parsed = [
            parse_v3_submission(
                {
                    "p_primary": float(t.get("market_prior_prob", 0.5)),
                    "p_world_catalyst": float(t.get("market_prior_prob", 0.5)),
                    "action": "abstain",
                    "position_fraction": 0.0,
                }
            )
            for t in tasks
        ]
        m0_source = "market_abstain_default"

    p_ai: list[float] = []
    p_mkt: list[float] = []
    ys: list[int] = []

    outside_hits: list[float] = []
    inside_hits: list[float] = []
    outside_bin05_hits: list[float] = []
    inside_bin05_hits: list[float] = []
    outside_briers: list[float] = []
    inside_briers: list[float] = []

    for task, sub in zip(tasks, arm_parsed):
        p = sub["answer"]["p_primary"]
        m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
        c = _task_cost_band_prob(task)
        y = int(task["ground_truth"]["outcome_binary"])

        p_ai.append(p)
        p_mkt.append(m)
        ys.append(y)

        if p > m:
            dir_hit = 1.0 if y == 1 else 0.0
        elif p < m:
            dir_hit = 1.0 if y == 0 else 0.0
        else:
            dir_hit = 0.5

        bin05_hit = 1.0 if ((p >= 0.5 and y == 1) or (p < 0.5 and y == 0)) else 0.0
        sq_err = (p - y) ** 2

        if abs(p - m) > c:
            outside_hits.append(dir_hit)
            outside_bin05_hits.append(bin05_hit)
            outside_briers.append(sq_err)
        else:
            inside_hits.append(dir_hit)
            inside_bin05_hits.append(bin05_hit)
            inside_briers.append(sq_err)

    murphy_ai = murphy_decomposition(p_ai, ys, n_bins=n_bins)
    murphy_mkt = murphy_decomposition(p_mkt, ys, n_bins=n_bins)
    ledger = build_changed_actions_ledger(tasks, m0_parsed, arm_parsed)

    n_out = len(outside_hits)
    n_in = len(inside_hits)

    return {
        "n_tasks": n,
        "m0_baseline_source": m0_source,
        "n_outside_cost_band": n_out,
        "n_inside_cost_band": n_in,
        "fraction_outside_cost_band": n_out / n,
        "fraction_inside_cost_band": n_in / n,
        "accuracy_outside_cost_band": statistics.fmean(outside_hits) if outside_hits else 0.0,
        "accuracy_inside_cost_band": statistics.fmean(inside_hits) if inside_hits else 0.0,
        "binary_05_accuracy_outside_cost_band": (
            statistics.fmean(outside_bin05_hits) if outside_bin05_hits else 0.0
        ),
        "binary_05_accuracy_inside_cost_band": (
            statistics.fmean(inside_bin05_hits) if inside_bin05_hits else 0.0
        ),
        "brier_outside_cost_band": statistics.fmean(outside_briers) if outside_briers else 0.0,
        "brier_inside_cost_band": statistics.fmean(inside_briers) if inside_briers else 0.0,
        "res_ai": murphy_ai["resolution"],
        "res_market": murphy_mkt["resolution"],
        "rel_ai": murphy_ai["reliability"],
        "rel_market": murphy_mkt["reliability"],
        "brier_ai": murphy_ai["brier_score"],
        "brier_market": murphy_mkt["brier_score"],
        "excess_res_vs_market": murphy_ai["resolution"] - murphy_mkt["resolution"],
        "excess_brier_skill_vs_market": murphy_mkt["brier_score"] - murphy_ai["brier_score"],
        "n_changed_actions": ledger["n_changed_actions"],
        "n_defensive_abstentions": ledger["n_defensive_abstentions"],
        "n_offensive_new_entries": ledger["n_offensive_new_entries"],
        "n_offensive_side_flips": ledger["n_offensive_side_flips"],
        "defensive_rel_loss_avoidance_pct": ledger["defensive_rel_loss_avoidance_pct"],
        "offensive_res_edge_creation_pct": ledger["offensive_res_edge_creation_pct"],
        "changed_actions_pnl_delta_pct": ledger["net_unit_pnl_delta_pct"],
        "defensive_rel_loss_avoidance_cum_pct": ledger["defensive_rel_loss_avoidance_cum_pct"],
        "defensive_gross_losses_avoided_cum_pct": ledger["defensive_gross_losses_avoided_cum_pct"],
        "defensive_missed_winners_cost_cum_pct": ledger["defensive_missed_winners_cost_cum_pct"],
        "offensive_res_edge_creation_cum_pct": ledger["offensive_res_edge_creation_cum_pct"],
        "changed_actions_pnl_delta_cum_pct": ledger["net_unit_pnl_delta_cum_pct"],
    }


# ---------------------------------------------------------------------------
# 3. Information Coefficients & Alpha-First Trading Scorecard
# ---------------------------------------------------------------------------


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Zero-dependency Pearson correlation returning `0.0` on degenerate variance."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    vx = 0.0
    vy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        vx += dx * dx
        vy += dy * dy
    denom = math.sqrt(vx * vy)
    if denom <= 1e-15:
        return 0.0
    return _clamp(num / denom, -1.0, 1.0)


def _average_ranks(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + (j - 1)) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Zero-dependency tie-aware Spearman rank correlation."""
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    return pearson_corr(_average_ranks(xs), _average_ranks(ys))


def _compute_core_scorecard(
    tasks: Sequence[Mapping[str, Any]],
    parsed_subs: Sequence[Mapping[str, Any]],
    n_bins: int = 8,
    include_task_vectors: bool = True,
) -> dict[str, Any]:
    n = len(tasks)
    if n == 0:
        base: dict[str, Any] = {
            "n_tasks": 0,
            "parse_success_rate": 1.0,
            "brier_score": 0.0,
            "brier_index_pct": 100.0,
            "clipped_log_loss": 0.0,
            "world_catalyst_brier_score": 0.0,
            "pearson_ic": 0.0,
            "spearman_rank_ic": 0.0,
            "pearson_ic_long_yes_pnl": 0.0,
            "spearman_rank_ic_long_yes_pnl": 0.0,
            "active_trades": 0,
            "coverage_rate": 0.0,
            "active_hit_rate": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_abs_pct": 0.0,
            "breakeven_hit_rate": 0.0,
            "hit_rate_minus_breakeven_pp": 0.0,
            "unit_size_net_pnl_pct": 0.0,
            "unit_size_per_active_trade_net_pct": 0.0,
            "unit_size_cumulative_net_pct": 0.0,
            "unit_size_ex_top3_per_opportunity_net_pct": 0.0,
            "unit_size_ex_top3_cumulative_net_pct": 0.0,
            "per_active_trade_net_pct": 0.0,
            "per_opportunity_net_pct": 0.0,
            "cumulative_net_pct": 0.0,
            "ex_top3_per_opportunity_net_pct": 0.0,
            "ex_top3_cumulative_net_pct": 0.0,
            "murphy": murphy_decomposition([], [], n_bins=n_bins),
            "world_catalyst_murphy": murphy_decomposition([], [], n_bins=n_bins),
        }
        if include_task_vectors:
            base.update(
                {
                    "task_unit_pnls_pct": [],
                    "task_sized_pnls_pct": [],
                    "task_brier_losses": [],
                    "task_probs": [],
                    "task_outcomes": [],
                    "task_actions": [],
                }
            )
        return base

    probs: list[float] = []
    world_probs: list[float] = []
    outcomes: list[int] = []
    world_outcomes: list[int] = []
    actions: list[str] = []

    signed_signals: list[float] = []
    signed_outcome_residuals: list[float] = []
    long_yes_pnls: list[float] = []

    unit_pnls: list[float] = []
    sized_pnls: list[float] = []
    active_unit_pnls: list[float] = []
    active_sized_pnls: list[float] = []
    brier_losses: list[float] = []
    parse_ok_count = 0

    for task, sub in zip(tasks, parsed_subs):
        if sub.get("parse_ok", True):
            parse_ok_count += 1
        ans = sub["answer"]
        gt = task["ground_truth"]

        p_prim = ans["p_primary"]
        p_world = ans["p_world_catalyst"]
        act = ans["action"]
        m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
        y = int(gt["outcome_binary"])
        y_world = int(gt.get("world_catalyst_binary", y))
        ly_pnl = float(gt["long_yes_net_pnl_pct"])

        probs.append(p_prim)
        world_probs.append(p_world)
        outcomes.append(y)
        world_outcomes.append(y_world)
        actions.append(act)
        brier_losses.append((p_prim - y) ** 2)

        signed_signals.append(p_prim - m)
        signed_outcome_residuals.append(float(y) - m)
        long_yes_pnls.append(ly_pnl)

        u_pnl, s_pnl = realized_task_pnl_pct(task, ans)
        unit_pnls.append(u_pnl)
        sized_pnls.append(s_pnl)
        if act in ACTIVE_ACTIONS:
            active_unit_pnls.append(u_pnl)
            active_sized_pnls.append(s_pnl)

    murphy = murphy_decomposition(probs, outcomes, n_bins=n_bins)
    world_murphy = murphy_decomposition(world_probs, world_outcomes, n_bins=n_bins)

    pearson_ic = pearson_corr(signed_signals, signed_outcome_residuals)
    spearman_ic = spearman_rank_corr(signed_signals, signed_outcome_residuals)
    pearson_ic_pnl = pearson_corr(signed_signals, long_yes_pnls)
    spearman_ic_pnl = spearman_rank_corr(signed_signals, long_yes_pnls)

    active_trades = len(active_sized_pnls)
    coverage_rate = active_trades / n

    # Direction-invariant hit rate (note: eff_frac in [0.25, 1.0] > 0 so sign(s_pnl) == sign(u_pnl))
    wins_sized = [x for x in active_sized_pnls if x > 0.0]
    losses_sized_abs = [abs(x) for x in active_sized_pnls if x < 0.0]
    active_hit_rate = (len(wins_sized) / active_trades) if active_trades > 0 else 0.0
    avg_win_pct = statistics.fmean(wins_sized) if wins_sized else 0.0
    avg_loss_abs_pct = statistics.fmean(losses_sized_abs) if losses_sized_abs else 0.0

    if avg_win_pct + avg_loss_abs_pct > 1e-15:
        breakeven_hit_rate = avg_loss_abs_pct / (avg_win_pct + avg_loss_abs_pct)
    else:
        breakeven_hit_rate = 0.0
    hit_rate_minus_breakeven_pp = (active_hit_rate - breakeven_hit_rate) * 100.0

    # Unit-size headline PnL & anti-luck ex-top-3 winners
    unit_cum = sum(unit_pnls)
    unit_per_opp = unit_cum / n
    unit_per_active = (unit_cum / active_trades) if active_trades > 0 else 0.0
    unit_pos_wins = sorted([x for x in active_unit_pnls if x > 0.0], reverse=True)
    unit_ex_top3_cum = unit_cum - sum(unit_pos_wins[:3])
    unit_ex_top3_per_opp = unit_ex_top3_cum / n

    # Position-sized PnL (`position_fraction` clipped `[0.25, 1.0]`) & anti-luck ex-top-3 winners
    sized_cum = sum(sized_pnls)
    sized_per_opp = sized_cum / n
    sized_per_active = (sized_cum / active_trades) if active_trades > 0 else 0.0
    sized_pos_wins = sorted(wins_sized, reverse=True)
    sized_ex_top3_cum = sized_cum - sum(sized_pos_wins[:3])
    sized_ex_top3_per_opp = sized_ex_top3_cum / n

    result: dict[str, Any] = {
        "n_tasks": n,
        "parse_success_rate": parse_ok_count / n,
        "brier_score": murphy["brier_score"],
        "brier_index_pct": murphy["brier_index_pct"],
        "clipped_log_loss": murphy["clipped_log_loss"],
        "world_catalyst_brier_score": world_murphy["brier_score"],
        "pearson_ic": pearson_ic,
        "spearman_rank_ic": spearman_ic,
        "pearson_ic_long_yes_pnl": pearson_ic_pnl,
        "spearman_rank_ic_long_yes_pnl": spearman_ic_pnl,
        "ic_details": {
            "vs_outcome_residual": {
                "pearson_ic": pearson_ic,
                "spearman_rank_ic": spearman_ic,
            },
            "vs_long_yes_net_pnl_pct": {
                "pearson_ic": pearson_ic_pnl,
                "spearman_rank_ic": spearman_ic_pnl,
            },
        },
        "active_trades": active_trades,
        "coverage_rate": coverage_rate,
        "active_hit_rate": active_hit_rate,
        "avg_win_pct": avg_win_pct,
        "avg_loss_abs_pct": avg_loss_abs_pct,
        "breakeven_hit_rate": breakeven_hit_rate,
        "hit_rate_minus_breakeven_pp": hit_rate_minus_breakeven_pp,
        # Primary direction-pure fixed 1.0 unit-size headline
        "unit_size_net_pnl_pct": unit_per_opp,
        "unit_size_per_active_trade_net_pct": unit_per_active,
        "unit_size_cumulative_net_pct": unit_cum,
        "unit_size_ex_top3_per_opportunity_net_pct": unit_ex_top3_per_opp,
        "unit_size_ex_top3_cumulative_net_pct": unit_ex_top3_cum,
        # Position-sized ([0.25, 1.0] clipped when active) realized metrics
        "per_active_trade_net_pct": sized_per_active,
        "per_opportunity_net_pct": sized_per_opp,
        "cumulative_net_pct": sized_cum,
        "ex_top3_per_opportunity_net_pct": sized_ex_top3_per_opp,
        "ex_top3_cumulative_net_pct": sized_ex_top3_cum,
        "murphy": murphy,
        "world_catalyst_murphy": world_murphy,
    }
    if include_task_vectors:
        result.update(
            {
                "task_unit_pnls_pct": unit_pnls,
                "task_sized_pnls_pct": sized_pnls,
                "task_brier_losses": brier_losses,
                "task_probs": probs,
                "task_outcomes": outcomes,
                "task_actions": actions,
            }
        )
    return result


def compute_alpha_scorecard(
    tasks: Sequence[Mapping[str, Any]],
    submissions: Any,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Compute complete Alpha-First Trading Scorecard with track and stationarity breakdowns."""
    parsed_subs = _align_submissions(tasks, submissions)
    overall = _compute_core_scorecard(
        tasks,
        parsed_subs,
        n_bins=n_bins,
        include_task_vectors=True,
    )

    by_track_groups: dict[str, tuple[list[Mapping[str, Any]], list[dict[str, Any]]]] = {}
    by_regime_groups: dict[str, tuple[list[Mapping[str, Any]], list[dict[str, Any]]]] = {}

    for task, sub in zip(tasks, parsed_subs):
        tr = str(task.get("track", "UNKNOWN"))
        rg = str(task.get("regime_stationarity", "stationary"))
        t_pair = by_track_groups.setdefault(tr, ([], []))
        t_pair[0].append(task)
        t_pair[1].append(sub)

        r_pair = by_regime_groups.setdefault(rg, ([], []))
        r_pair[0].append(task)
        r_pair[1].append(sub)

    by_track = {
        tr: _compute_core_scorecard(t_list, s_list, n_bins=n_bins, include_task_vectors=False)
        for tr, (t_list, s_list) in sorted(by_track_groups.items())
    }
    by_regime = {
        rg: _compute_core_scorecard(t_list, s_list, n_bins=n_bins, include_task_vectors=False)
        for rg, (t_list, s_list) in sorted(by_regime_groups.items())
    }

    overall["by_track"] = by_track
    overall["by_regime_stationarity"] = by_regime
    overall["by_regime"] = by_regime
    return overall


# ---------------------------------------------------------------------------
# 4. SEI-6D Risk-Adjusted & Compute-Arbitrage Engine
# ---------------------------------------------------------------------------


def _solve_constrained_linear_power_law(
    ns: Sequence[float],
    bs: Sequence[float],
    alpha: float,
    n0: float,
    b_inf_max: float,
) -> tuple[float, float, float]:
    """Solve `min_{b_inf, A >= 0} sum_k (b_inf + A * (N_k + n0)^(-alpha) - b_k)^2`."""
    m = len(ns)
    xs = [math.pow(max(1e-6, n_val + n0), -alpha) for n_val in ns]
    mx = sum(xs) / m
    mb = sum(bs) / m
    var_x = sum((x - mx) ** 2 for x in xs)
    cov_xb = sum((x - mx) * (b - mb) for x, b in zip(xs, bs))

    if var_x <= 1e-18:
        b_inf = _clamp(mb, 0.0, b_inf_max)
        a_val = 0.0
    else:
        a_val = max(0.0, cov_xb / var_x)
        b_inf = mb - a_val * mx
        if b_inf < 0.0:
            b_inf = 0.0
            sum_x2 = sum(x * x for x in xs)
            a_val = max(0.0, sum(x * b for x, b in zip(xs, bs)) / max(1e-18, sum_x2))
        elif b_inf > b_inf_max:
            b_inf = b_inf_max
            sum_x2 = sum(x * x for x in xs)
            a_val = max(
                0.0,
                sum(x * (b - b_inf) for x, b in zip(xs, bs)) / max(1e-18, sum_x2),
            )

    sse = sum((b_inf + a_val * x - b) ** 2 for x, b in zip(xs, bs))
    return b_inf, a_val, sse


def fit_brier_scaling_curve(scaling_curve: Any) -> dict[str, Any] | None:
    """Fit `B(N) = B_inf + A * (N + N_0)^(-alpha)` by 2D grid + coordinate least squares."""
    if scaling_curve is None:
        return None

    points: list[tuple[float, float]] = []
    if isinstance(scaling_curve, Mapping):
        if "points" in scaling_curve and isinstance(scaling_curve["points"], (Sequence, Mapping)):
            return fit_brier_scaling_curve(scaling_curve["points"])
        for k, v in scaling_curve.items():
            try:
                n_val = float(k)
                b_val = float(v)
                if n_val > 0.0 and math.isfinite(b_val):
                    points.append((n_val, b_val))
            except (TypeError, ValueError):
                continue
    elif isinstance(scaling_curve, Sequence):
        for item in scaling_curve:
            if isinstance(item, Mapping):
                n_raw = item.get("n_train", item.get("n", item.get("N")))
                b_raw = item.get("brier_score", item.get("brier", item.get("B")))
                if n_raw is not None and b_raw is not None:
                    n_val = float(n_raw)
                    b_val = float(b_raw)
                    if n_val > 0.0 and math.isfinite(b_val):
                        points.append((n_val, b_val))
            elif isinstance(item, Sequence) and len(item) >= 2:
                n_val = float(item[0])
                b_val = float(item[1])
                if n_val > 0.0 and math.isfinite(b_val):
                    points.append((n_val, b_val))

    points.sort(key=lambda pair: pair[0])
    if len(points) < 2:
        return None

    ns = [pt[0] for pt in points]
    bs = [pt[1] for pt in points]
    b_inf_max = min(0.5, max(0.0, min(bs)))

    alpha_grid = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.35, 1.75, 2.20)
    n0_grid = (0.0, 0.5, 2.0, 5.0, 12.0, 25.0, 50.0, 100.0)

    best_alpha = 0.5
    best_n0 = 1.0
    best_b_inf, best_a, best_sse = _solve_constrained_linear_power_law(
        ns, bs, best_alpha, best_n0, b_inf_max
    )

    for alpha in alpha_grid:
        for n0 in n0_grid:
            b_inf, a_val, sse = _solve_constrained_linear_power_law(
                ns, bs, alpha, n0, b_inf_max
            )
            if sse < best_sse:
                best_sse = sse
                best_b_inf = b_inf
                best_a = a_val
                best_alpha = alpha
                best_n0 = n0

    # Coordinate refinement over (alpha, n0)
    step_alpha = 0.12
    step_n0 = max(1.0, 0.25 * max(1.0, best_n0))
    for _ in range(24):
        improved = False
        for d_a in (-step_alpha, step_alpha):
            cand_a = _clamp(best_alpha + d_a, 0.05, 3.0)
            b_inf, a_val, sse = _solve_constrained_linear_power_law(
                ns, bs, cand_a, best_n0, b_inf_max
            )
            if sse + 1e-15 < best_sse:
                best_sse = sse
                best_b_inf = b_inf
                best_a = a_val
                best_alpha = cand_a
                improved = True
        for d_n0 in (-step_n0, step_n0):
            cand_n0 = _clamp(best_n0 + d_n0, 0.0, 250.0)
            b_inf, a_val, sse = _solve_constrained_linear_power_law(
                ns, bs, best_alpha, cand_n0, b_inf_max
            )
            if sse + 1e-15 < best_sse:
                best_sse = sse
                best_b_inf = b_inf
                best_a = a_val
                best_n0 = cand_n0
                improved = True
        if not improved:
            step_alpha *= 0.5
            step_n0 *= 0.5
            if step_alpha < 1e-4 and step_n0 < 1e-3:
                break

    return {
        "b_inf": best_b_inf,
        "A": best_a,
        "n0": best_n0,
        "alpha": best_alpha,
        "rmse": math.sqrt(best_sse / len(ns)),
        "n_min": min(ns),
        "n_max": max(ns),
        "n_points": len(ns),
    }


def _extract_eval_summary(ev: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize flexible arm evaluation bundle into canonical vectors and scalars."""
    sc = ev["scorecard"] if ("scorecard" in ev and isinstance(ev["scorecard"], Mapping)) else ev

    if "tasks" in ev and "submissions" in ev and "brier_score" not in sc:
        sc = compute_alpha_scorecard(ev["tasks"], ev["submissions"])

    task_unit_pnls: list[float] = list(
        sc.get(
            "task_unit_pnls_pct",
            ev.get(
                "task_unit_pnls_pct",
                sc.get("task_pnls", ev.get("task_pnls", sc.get("task_sized_pnls_pct", []))),
            ),
        )
    )
    task_sized_pnls: list[float] = list(
        sc.get("task_sized_pnls_pct", ev.get("task_sized_pnls_pct", task_unit_pnls))
    )
    task_briers: list[float] = list(
        sc.get(
            "task_brier_losses",
            ev.get("task_brier_losses", sc.get("task_briers", ev.get("task_briers", []))),
        )
    )

    if "unit_size_net_pnl_pct" in sc:
        unit_pnl = float(sc["unit_size_net_pnl_pct"])
    elif "per_opportunity_net_pct" in sc:
        unit_pnl = float(sc["per_opportunity_net_pct"])
    elif "mean_pnl_pct" in ev:
        unit_pnl = float(ev["mean_pnl_pct"])
    elif task_unit_pnls:
        unit_pnl = statistics.fmean(task_unit_pnls)
    else:
        unit_pnl = 0.0

    if "per_opportunity_net_pct" in sc:
        sized_pnl = float(sc["per_opportunity_net_pct"])
    elif task_sized_pnls:
        sized_pnl = statistics.fmean(task_sized_pnls)
    else:
        sized_pnl = unit_pnl

    if "brier_score" in sc:
        brier = float(sc["brier_score"])
    elif "murphy" in sc and isinstance(sc["murphy"], Mapping) and "brier_score" in sc["murphy"]:
        brier = float(sc["murphy"]["brier_score"])
    elif "brier_score" in ev:
        brier = float(ev["brier_score"])
    elif task_briers:
        brier = statistics.fmean(task_briers)
    else:
        brier = 0.25

    online_cost: float | None = None
    for cost_key in ("online_inference_cost_usd", "online_cost_usd", "cost_usd"):
        if cost_key in ev and ev[cost_key] is not None:
            online_cost = float(ev[cost_key])
            break
        if cost_key in sc and sc[cost_key] is not None:
            online_cost = float(sc[cost_key])
            break
    if online_cost is None:
        if "receipt_summary" in ev and isinstance(ev["receipt_summary"], Mapping):
            online_cost = float(ev["receipt_summary"].get("online_inference_cost_usd", 0.0))
        elif "receipts" in ev and isinstance(ev["receipts"], Sequence):
            online_cost = float(summarize_receipts(ev["receipts"])["online_inference_cost_usd"])

    n_train_exp = ev.get("n_train_tasks", ev.get("n_train", sc.get("n_train_tasks")))

    return {
        "unit_pnl_pct": unit_pnl,
        "sized_pnl_pct": sized_pnl,
        "brier_score": brier,
        "task_unit_pnls": [float(x) for x in task_unit_pnls],
        "task_sized_pnls": [float(x) for x in task_sized_pnls],
        "task_briers": [float(x) for x in task_briers],
        "online_cost_usd": online_cost,
        "n_train_exp": float(n_train_exp) if n_train_exp is not None else None,
    }


def _worst_tail_mean(values: Sequence[float], alpha: float = 0.05, worst_is_low: bool = True) -> float:
    """Compute empirical CVaR at tail fraction `alpha` (mean of worst `ceil(alpha * N)` items)."""
    n = len(values)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(alpha * n)))
    ordered = sorted(values, reverse=not worst_is_low)
    return statistics.fmean(ordered[:k])


def compute_sei_6d_metrics(
    arm_eval: Mapping[str, Any],
    baseline_m0_eval: Mapping[str, Any],
    pro_stateless_eval: Mapping[str, Any] | None = None,
    scaling_curve: Any = None,
    epsilon_pct: float = 0.05,
) -> dict[str, Any]:
    """Compute SEI 6-Dimensional Continual & Compute-Arbitrage Metrics.

    Dimensions:
      1. `PCG_pnl_pct` & `PCG_brier`: Persistent Capability Gain vs same-model `M0`
      2. `ECM`: Effective Compute Multiplier vs `pro_stateless` (+ quality retention `%`)
      3. `EEM`: Effective Experience Multiplier from fitted `B(N) = B_inf + A(N + N_0)^(-alpha)`
      4. `NTR`: Negative Transfer Rate (`Pr(pnl_arm - pnl_m0 < -epsilon_pct)` and `Pr(brier_arm - brier_m0 > 0.01)`)
      5. `NTS`: Negative Transfer Severity (`E[|Delta| | negative transfer]`)
      6. `CVaR_5pct_pnl` & `CVaR_5pct_brier`: Mean of worst 5% task-level `Delta`
    """
    arm = _extract_eval_summary(arm_eval)
    m0 = _extract_eval_summary(baseline_m0_eval)

    # 1. Persistent Capability Gain (positive = improvement over M0)
    pcg_pnl_pct = arm["unit_pnl_pct"] - m0["unit_pnl_pct"]
    pcg_sized_pnl_pct = arm["sized_pnl_pct"] - m0["sized_pnl_pct"]
    pcg_brier = m0["brier_score"] - arm["brier_score"]

    # 2. Effective Compute Multiplier (ECM) vs Pro Stateless
    ecm: float | None = None
    ecm_raw_ratio: float | None = None
    ecm_quality_retention_pct: float | None = None
    ecm_parity_achieved = False
    if pro_stateless_eval is not None:
        pro = _extract_eval_summary(pro_stateless_eval)
        brier_idx_arm = (1.0 - math.sqrt(max(0.0, arm["brier_score"]))) * 100.0
        brier_idx_pro = (1.0 - math.sqrt(max(0.0, pro["brier_score"]))) * 100.0
        brier_ret = (
            100.0 * (brier_idx_arm / max(1e-9, brier_idx_pro))
            if brier_idx_pro > 0.0
            else 100.0
        )
        if pro["unit_pnl_pct"] > 1e-9:
            pnl_ret = max(0.0, 100.0 * (arm["unit_pnl_pct"] / pro["unit_pnl_pct"]))
            ecm_quality_retention_pct = max(brier_ret, pnl_ret)
        else:
            ecm_quality_retention_pct = max(0.0, brier_ret)

        beats_brier = arm["brier_score"] <= pro["brier_score"] + 1e-12
        beats_pnl = arm["unit_pnl_pct"] >= pro["unit_pnl_pct"] - 1e-12
        ecm_parity_achieved = bool(beats_brier or beats_pnl)

        arm_cost = arm["online_cost_usd"]
        pro_cost = pro["online_cost_usd"]
        if arm_cost is not None and pro_cost is not None and arm_cost > 0.0 and pro_cost > 0.0:
            ecm_raw_ratio = pro_cost / arm_cost
            ecm = ecm_raw_ratio if ecm_parity_achieved else 0.0

    # 3. Effective Experience Multiplier (EEM) from power-law scaling curve
    fit = fit_brier_scaling_curve(scaling_curve)
    eem: float | None = None
    n_eff: float | None = None
    if fit is not None:
        n_ref = arm["n_train_exp"]
        if n_ref is None and isinstance(scaling_curve, Mapping) and "n_arm" in scaling_curve:
            n_ref = float(scaling_curve["n_arm"])
        if n_ref is None or n_ref <= 0.0:
            n_ref = float(fit["n_max"])
        a_coef = float(fit["A"])
        b_inf = float(fit["b_inf"])
        n0 = float(fit["n0"])
        alpha = float(fit["alpha"])
        if a_coef <= 1e-12:
            n_eff = n_ref
            eem = 1.0
        elif arm["brier_score"] <= b_inf + 1e-9:
            eem = 100.0
            n_eff = 100.0 * n_ref
        else:
            ratio = a_coef / (arm["brier_score"] - b_inf)
            n_eff = max(0.0, math.pow(ratio, 1.0 / alpha) - n0)
            eem = _clamp(n_eff / max(1e-9, n_ref), 0.0, 100.0)

    # 4, 5, 6. Task-level Negative Transfer Rate (NTR), Severity (NTS), and 5% Tail CVaR
    n_pnl_pairs = min(len(arm["task_unit_pnls"]), len(m0["task_unit_pnls"]))
    if n_pnl_pairs > 0:
        pnl_deltas = [
            arm["task_unit_pnls"][i] - m0["task_unit_pnls"][i]
            for i in range(n_pnl_pairs)
        ]
        neg_pnl_deltas = [abs(d) for d in pnl_deltas if d < -float(epsilon_pct)]
        ntr_pnl = len(neg_pnl_deltas) / n_pnl_pairs
        nts_pnl = statistics.fmean(neg_pnl_deltas) if neg_pnl_deltas else 0.0
        cvar_5pct_pnl = _worst_tail_mean(pnl_deltas, alpha=0.05, worst_is_low=True)
    else:
        pnl_deltas = []
        ntr_pnl = 1.0 if pcg_pnl_pct < -float(epsilon_pct) else 0.0
        nts_pnl = abs(pcg_pnl_pct) if pcg_pnl_pct < -float(epsilon_pct) else 0.0
        cvar_5pct_pnl = pcg_pnl_pct

    n_brier_pairs = min(len(arm["task_briers"]), len(m0["task_briers"]))
    if n_brier_pairs > 0:
        brier_deltas = [
            arm["task_briers"][i] - m0["task_briers"][i]
            for i in range(n_brier_pairs)
        ]
        neg_brier_deltas = [abs(db) for db in brier_deltas if db > 0.01]
        ntr_brier = len(neg_brier_deltas) / n_brier_pairs
        nts_brier = statistics.fmean(neg_brier_deltas) if neg_brier_deltas else 0.0
        cvar_5pct_brier = _worst_tail_mean(brier_deltas, alpha=0.05, worst_is_low=False)
    else:
        delta_b = arm["brier_score"] - m0["brier_score"]
        ntr_brier = 1.0 if delta_b > 0.01 else 0.0
        nts_brier = abs(delta_b) if delta_b > 0.01 else 0.0
        cvar_5pct_brier = delta_b

    return {
        "PCG_pnl_pct": pcg_pnl_pct,
        "PCG_sized_pnl_pct": pcg_sized_pnl_pct,
        "PCG_brier": pcg_brier,
        "delta_brier_arm_minus_m0": -pcg_brier,
        "ECM": ecm,
        "ECM_raw_cost_ratio": ecm_raw_ratio,
        "ECM_parity_achieved": ecm_parity_achieved,
        "ECM_quality_retention_pct": ecm_quality_retention_pct,
        "EEM": eem,
        "EEM_effective_n_tasks": n_eff,
        "scaling_curve_fit": fit,
        "epsilon_pct": float(epsilon_pct),
        "NTR": ntr_pnl,
        "NTR_pnl": ntr_pnl,
        "NTR_brier": ntr_brier,
        "NTS": nts_pnl,
        "NTS_pnl_pct": nts_pnl,
        "NTS_brier": nts_brier,
        "CVaR_5pct_pnl": cvar_5pct_pnl,
        "CVaR_5pct_brier": cvar_5pct_brier,
    }


# ---------------------------------------------------------------------------
# 5. 5,000-Draw Event-Cluster Paired Bootstrap
# ---------------------------------------------------------------------------


def _empirical_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = _clamp(q, 0.0, 1.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _resolve_cluster_ids(
    tasks: Sequence[Mapping[str, Any]],
    cluster_by: str = "auto",
) -> list[str]:
    if cluster_by == "cutoff_date":
        return [
            str(t.get("cutoff_utc", ""))[:10] or f"idx_{i}"
            for i, t in enumerate(tasks)
        ]
    if cluster_by == "event_cluster_id":
        return [
            str(t.get("event_cluster_id", "")).strip()
            or str(t.get("cutoff_utc", ""))[:10]
            or f"idx_{i}"
            for i, t in enumerate(tasks)
        ]

    # Auto mode: prefer `event_cluster_id` when populated; fallback to `cutoff_utc[:10]`
    ec_ids = [str(t.get("event_cluster_id", "")).strip() for t in tasks]
    if any(ec_ids):
        return [
            ec if ec else (str(t.get("cutoff_utc", ""))[:10] or f"idx_{i}")
            for i, (ec, t) in enumerate(zip(ec_ids, tasks))
        ]
    return [
        str(t.get("cutoff_utc", ""))[:10] or f"idx_{i}"
        for i, t in enumerate(tasks)
    ]


def cluster_bootstrap_paired_diff(
    tasks: Sequence[Mapping[str, Any]],
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """5,000-draw event-cluster paired bootstrap for `E[vals_a - vals_b]`.

    Clusters by `event_cluster_id` or `cutoff_utc[:10]` (event date).
    """
    n = len(tasks)
    if len(vals_a) != n or len(vals_b) != n:
        raise ValueError(
            f"Length mismatch: tasks={n}, vals_a={len(vals_a)}, vals_b={len(vals_b)}."
        )
    if n_boot < 10:
        raise ValueError("n_boot must be >= 10.")
    if n == 0:
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "two_sided_p_value": 1.0,
            "boot_se": 0.0,
            "n_tasks": 0,
            "n_clusters": 0,
            "n_boot": n_boot,
        }

    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    mean_diff = sum(diffs) / n
    cluster_ids = _resolve_cluster_ids(tasks)

    cluster_buckets: dict[str, list[float]] = collections.OrderedDict()
    for cid, d in zip(cluster_ids, diffs):
        cluster_buckets.setdefault(cid, []).append(d)

    cluster_stats: list[tuple[float, int]] = [
        (sum(vals), len(vals)) for vals in cluster_buckets.values()
    ]
    g = len(cluster_stats)

    if all(abs(d) <= 1e-15 for d in diffs):
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "two_sided_p_value": 1.0,
            "boot_se": 0.0,
            "n_tasks": n,
            "n_clusters": g,
            "n_boot": n_boot,
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    le_zero = 0
    ge_zero = 0
    choices_fn = rng.choices

    for _ in range(n_boot):
        drawn = choices_fn(cluster_stats, k=g)
        s_num = 0.0
        s_den = 0
        for c_sum, c_cnt in drawn:
            s_num += c_sum
            s_den += c_cnt
        bm = s_num / s_den if s_den > 0 else 0.0
        boot_means.append(bm)
        if bm <= 0.0:
            le_zero += 1
        if bm >= 0.0:
            ge_zero += 1

    boot_means.sort()
    ci95_low = _empirical_quantile(boot_means, 0.025)
    ci95_high = _empirical_quantile(boot_means, 0.975)
    boot_se = statistics.pstdev(boot_means) if len(boot_means) > 1 else 0.0

    p_lower = (le_zero + 1.0) / (n_boot + 1.0)
    p_upper = (ge_zero + 1.0) / (n_boot + 1.0)
    two_sided_p = min(1.0, 2.0 * min(p_lower, p_upper))

    return {
        "mean_diff": mean_diff,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "two_sided_p_value": two_sided_p,
        "boot_se": boot_se,
        "n_tasks": n,
        "n_clusters": g,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# 6. 2x2 Counterfactual Module Cross-Swap & Möbius Compositional Interaction
# ---------------------------------------------------------------------------


def _infer_reaction_hurdle(
    task: Mapping[str, Any],
    p_primary: float,
    action: str,
) -> float:
    """Infer reaction/execution hurdle `tau` so `(w, delta, tau)` reproduces `(p_primary, action)`."""
    m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
    c = _task_cost_band_prob(task)
    edge = abs(p_primary - m)
    eps = 1e-9
    if action == "abstain":
        return max(c, edge + eps)
    if (action == "long_yes" and p_primary > m) or (action == "short_no" and p_primary < m):
        return min(c, max(0.0, edge - eps))
    return c


def evaluate_2x2_cross_swap(
    tasks: Sequence[Mapping[str, Any]],
    frozen_subs: Any,
    cl_subs: Any,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Evaluate 2x2 counterfactual cross-swap (`FF`, `UF`, `FU`, `UU`) and Möbius interaction.

    Factorization per task `i`:
      - World catalyst forecast: `w_i = p_world_catalyst`
      - Conditional market reaction shift: `delta_i = p_primary - p_world_catalyst`
      - Counterfactual primary probability: `p_primary(W, R) = clip_{[0, 1]}(w_i^W + delta_i^R)`
      - Möbius interaction: `I(J) = J(UU) - J(UF) - J(FU) + J(FF)`.
    """
    f_parsed = _align_submissions(tasks, frozen_subs)
    u_parsed = _align_submissions(tasks, cl_subs)

    arm_subs: dict[str, list[dict[str, Any]]] = {
        "FF": [],
        "UF": [],
        "FU": [],
        "UU": [],
    }

    for task, f_sub, u_sub in zip(tasks, f_parsed, u_parsed):
        f_ans = f_sub["answer"]
        u_ans = u_sub["answer"]

        w_f = f_ans["p_world_catalyst"]
        p_f = f_ans["p_primary"]
        delta_f = p_f - w_f
        tau_f = _infer_reaction_hurdle(task, p_f, f_ans["action"])

        w_u = u_ans["p_world_catalyst"]
        p_u = u_ans["p_primary"]
        delta_u = p_u - w_u
        tau_u = _infer_reaction_hurdle(task, p_u, u_ans["action"])

        m = _clamp(_safe_float(task.get("market_prior_prob"), 0.5), 0.0, 1.0)
        c = _task_cost_band_prob(task)

        # FF: Frozen World x Frozen Reaction
        arm_subs["FF"].append({"worked_solution": "", "answer": dict(f_ans), "parse_ok": True})

        # UU: Updated CL World x Updated CL Reaction
        arm_subs["UU"].append({"worked_solution": "", "answer": dict(u_ans), "parse_ok": True})

        # UF: Updated CL World + Frozen Reaction Shift
        p_uf = _clamp(w_u + delta_f, 0.0, 1.0)
        act_uf = _canonical_cost_band_action(task, p_uf, hurdle_override=tau_f)
        arm_subs["UF"].append(
            {
                "worked_solution": "",
                "answer": {
                    "p_primary": p_uf,
                    "p_world_catalyst": w_u,
                    "expected_net_edge_pct": (abs(p_uf - m) - c) * 100.0,
                    "action": act_uf,
                    "position_fraction": f_ans["position_fraction"]
                    if act_uf in ACTIVE_ACTIONS and f_ans["position_fraction"] > 0.0
                    else (1.0 if act_uf in ACTIVE_ACTIONS else 0.0),
                    "key_driver": "cross_swap_UF",
                },
                "parse_ok": True,
            }
        )

        # FU: Frozen World + Updated CL Reaction Shift
        p_fu = _clamp(w_f + delta_u, 0.0, 1.0)
        act_fu = _canonical_cost_band_action(task, p_fu, hurdle_override=tau_u)
        arm_subs["FU"].append(
            {
                "worked_solution": "",
                "answer": {
                    "p_primary": p_fu,
                    "p_world_catalyst": w_f,
                    "expected_net_edge_pct": (abs(p_fu - m) - c) * 100.0,
                    "action": act_fu,
                    "position_fraction": u_ans["position_fraction"]
                    if act_fu in ACTIVE_ACTIONS and u_ans["position_fraction"] > 0.0
                    else (1.0 if act_fu in ACTIVE_ACTIONS else 0.0),
                    "key_driver": "cross_swap_FU",
                },
                "parse_ok": True,
            }
        )

    scorecards = {
        code: _compute_core_scorecard(tasks, subs, n_bins=n_bins, include_task_vectors=True)
        for code, subs in arm_subs.items()
    }

    j_pnl = {code: sc["unit_size_net_pnl_pct"] for code, sc in scorecards.items()}
    j_cum_pnl = {code: sc["unit_size_cumulative_net_pct"] for code, sc in scorecards.items()}
    j_brier = {code: sc["brier_score"] for code, sc in scorecards.items()}
    j_brier_skill = {code: -sc["brier_score"] for code, sc in scorecards.items()}
    j_brier_idx = {code: sc["brier_index_pct"] for code, sc in scorecards.items()}

    mobius_pnl = j_pnl["UU"] - j_pnl["UF"] - j_pnl["FU"] + j_pnl["FF"]
    mobius_cum_pnl = j_cum_pnl["UU"] - j_cum_pnl["UF"] - j_cum_pnl["FU"] + j_cum_pnl["FF"]
    mobius_brier_skill = (
        j_brier_skill["UU"]
        - j_brier_skill["UF"]
        - j_brier_skill["FU"]
        + j_brier_skill["FF"]
    )
    mobius_brier_raw = j_brier["UU"] - j_brier["UF"] - j_brier["FU"] + j_brier["FF"]
    mobius_brier_idx = (
        j_brier_idx["UU"]
        - j_brier_idx["UF"]
        - j_brier_idx["FU"]
        + j_brier_idx["FF"]
    )

    n = len(tasks)
    task_mobius_pnl = [
        scorecards["UU"]["task_unit_pnls_pct"][i]
        - scorecards["UF"]["task_unit_pnls_pct"][i]
        - scorecards["FU"]["task_unit_pnls_pct"][i]
        + scorecards["FF"]["task_unit_pnls_pct"][i]
        for i in range(n)
    ]
    mobius_boot = cluster_bootstrap_paired_diff(
        tasks,
        task_mobius_pnl,
        [0.0] * n,
        n_boot=2000 if n > 0 else 100,
        seed=42,
    )

    arms_summary = {
        code: {
            "brier_score": sc["brier_score"],
            "brier_index_pct": sc["brier_index_pct"],
            "world_catalyst_brier_score": sc["world_catalyst_brier_score"],
            "reliability": sc["murphy"]["reliability"],
            "resolution": sc["murphy"]["resolution"],
            "unit_size_net_pnl_pct": sc["unit_size_net_pnl_pct"],
            "unit_size_cumulative_net_pct": sc["unit_size_cumulative_net_pct"],
            "per_opportunity_net_pct": sc["per_opportunity_net_pct"],
            "active_trades": sc["active_trades"],
            "coverage_rate": sc["coverage_rate"],
            "active_hit_rate": sc["active_hit_rate"],
        }
        for code, sc in scorecards.items()
    }

    return {
        "n_tasks": n,
        "arms": arms_summary,
        "world_main_effect_pnl_pct": j_pnl["UF"] - j_pnl["FF"],
        "reaction_main_effect_pnl_pct": j_pnl["FU"] - j_pnl["FF"],
        "total_cl_gain_pnl_pct": j_pnl["UU"] - j_pnl["FF"],
        "mobius_interaction_pnl_pct": mobius_pnl,
        "mobius_interaction_cum_pnl_pct": mobius_cum_pnl,
        "world_main_effect_brier_skill": j_brier_skill["UF"] - j_brier_skill["FF"],
        "reaction_main_effect_brier_skill": j_brier_skill["FU"] - j_brier_skill["FF"],
        "total_cl_gain_brier_skill": j_brier_skill["UU"] - j_brier_skill["FF"],
        "mobius_interaction_brier_skill": mobius_brier_skill,
        "mobius_interaction_brier_raw": mobius_brier_raw,
        "mobius_interaction_brier_index_pct": mobius_brier_idx,
        "mobius_pnl_cluster_bootstrap": mobius_boot,
    }
