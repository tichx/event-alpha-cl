"""Real-PIT-100 4-Layer Verifier & Portfolio Econometric Aggregator (`pit_verifier.py`).

Evaluates all 7 genuine Point-in-Time (`RPIT_*`) task families without hindsight-oracle bias:
  - Layer 1 (Proper Scoring & Realized Net-of-Cost Alpha):
      Continuous `outcome_score` in `[0, 1]` combining exact SEC XBRL ratio extraction,
      noisy-decoy filtering, multi-strike Kalshi Brier skill, quantile pinball/CRPS skill,
      Spearman cross-sectional Rank IC, and realized net-of-spread/ADV-impact alpha
      benchmarked against a naive always-long baseline.
  - Layer 2 (Algebraic, Monotonicity, Action-EV Hurdle Coherence & Clean-Room Checks):
      Probability bounds, strict quantile monotonicity, multi-strike threshold monotonicity,
      action-to-EV & fee-hurdle sign coherence, zero unauthorized tool calls, and secret
      non-leakage verification.
  - Layer 3 (CoT Quantitative Grounding & CoT-to-JSON Polarity Coherence):
      Seamlessly accepts `<worked_solution>...</worked_solution>` or `<thinking>...</thinking>`,
      audits quantitative grounding against prompt numbers, and catches CoT-to-JSON
      directional contradictions.
  - Layer 4 (`pass@k`, `pass^k`, Epistemic Dispersion & Portfolio Sharpe / t-stat Aggregator):
      Exact combinatorial `pass@k` & `pass^k`, across-trial forecast dispersion std, and
      cross-task portfolio net alpha, annualized Sharpe ratio, Student-t `t_stat` / `p_value`,
      and two-way clustered standard errors.

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence

from event_alpha.econometrics.inference import (
    student_t_cdf,
    student_t_two_sided_pvalue,
    two_way_clustered_se,
)
from event_alpha.live_arena.time_portal_gateway import load_epochal_api_key
from event_alpha.verification.swiss_cheese_verifier import (
    VERDICT_CAPABILITY_FAILURE,
    VERDICT_LUCKY_GUESS,
    VERDICT_NEAR_MISS,
    VERDICT_VERIFIED,
    binary_brier_score,
    crps_from_quantiles,
    mean_pinball,
    spearman_rank_ic,
)

RPIT_TASK_FAMILIES: tuple[str, ...] = (
    "RPIT_C1_EVIDENCE",
    "RPIT_C2_PRICEDIN",
    "RPIT_C3_WORLD",
    "RPIT_C4_REACTION",
    "RPIT_C5_SPILLOVER",
    "RPIT_C6_CL_DIAGNOSIS",
    "RPIT_VAULT",
)

_QUANTILE_3_MAP: dict[str, float] = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

_INLINE_TOOL_TRACE_RE = re.compile(
    r"(<tool_call>|<function_calls>|<invoke\s|\"tool_uses\"\s*:|<mcp_tool>)",
    flags=re.IGNORECASE,
)


def load_pit_tasks(path: Path | str) -> list[dict[str, Any]]:
    """Load Real-PIT JSONL tasks in file order."""
    p = Path(path)
    return [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_pit_submission(raw_text: str) -> dict[str, Any]:
    """Extract `<worked_solution>` (or `<thinking>`) reasoning and `<answer_json>` payload."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty model response.")

    ws_matches = re.findall(r"<worked_solution>(.*?)</worked_solution>", raw_text, flags=re.S | re.I)
    th_matches = re.findall(r"<thinking>(.*?)</thinking>", raw_text, flags=re.S | re.I)

    if ws_matches:
        reasoning = "\n".join(m.strip() for m in ws_matches).strip()
        tag_used = "worked_solution"
    elif th_matches:
        reasoning = "\n".join(m.strip() for m in th_matches).strip()
        tag_used = "thinking"
    else:
        tag_used = "untagged"
        reasoning = ""

    ans_matches = re.findall(r"<answer_json>(.*?)</answer_json>", raw_text, flags=re.S | re.I)
    if ans_matches:
        candidate = ans_matches[-1].strip()
        if not reasoning:
            reasoning = raw_text.split("<answer_json>")[0].strip()
    else:
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.S)
        if fenced:
            candidate = fenced[-1].strip()
        else:
            brace = re.search(r"(\{.*\})", raw_text, flags=re.S)
            candidate = brace.group(1).strip() if brace else ""

    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip())
    answer = json.loads(candidate)
    if not isinstance(answer, dict):
        raise ValueError("Parsed <answer_json> must be a JSON object.")

    return {
        "reasoning": reasoning,
        "thinking": reasoning,
        "tag_used": tag_used,
        "answer": answer,
    }


def check_zero_secret_leakage(text: str, *, check_env_key: bool = True) -> dict[str, Any]:
    """Verify that no API key or secret token appears anywhere in `text`."""
    leaks: list[str] = []
    if re.search(r"\b(?:x-api-key\s*:\s*[A-Za-z0-9_\-]{16,}|EPOCHAL_API_KEY\s*=\s*\S+)", text, flags=re.I):
        leaks.append("explicit_api_key_assignment_pattern")

    if check_env_key:
        try:
            secret = load_epochal_api_key()
            if secret and len(secret) >= 8 and secret in text:
                leaks.append("live_epochal_api_key_substring_detected")
        except Exception:
            pass

    return {"passed": len(leaks) == 0, "leaks": leaks}


# ---------------------------------------------------------------------------
# Layer 1: Realistic Non-Hindsight Outcome, Proper Scoring & Realized Net Alpha
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def grade_pit_outcome(task: Mapping[str, Any], answer: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Layer 1 proper scoring rules and realized net-of-cost alpha."""
    fam = str(task["task_family"])
    gt = task["ground_truth"]

    if fam == "RPIT_C1_EVIDENCE":
        pred_op = float(answer["computed_op_margin_pct"])
        pred_cap = float(answer["capex_to_ocf_pct"])
        true_op = float(gt["computed_op_margin_pct"])
        true_cap = float(gt["capex_to_ocf_pct"])
        op_err = abs(pred_op - true_op)
        cap_err = abs(pred_cap - true_cap)
        op_ok = op_err <= 1.0
        cap_ok = cap_err <= 1.0
        math_score = 0.5 * _clamp01(1.0 - op_err / 3.0) + 0.5 * _clamp01(1.0 - cap_err / 3.0)

        pred_docs = [str(d) for d in answer.get("most_informative_doc_ids", [])]
        pred_set = set(pred_docs)
        rel_set = set(gt["relevant_doc_ids"])
        decoy_set = set(gt["decoy_doc_ids"])
        rel_hits = len(pred_set & rel_set)
        decoy_hits = len(pred_set & decoy_set)
        doc_precision = rel_hits / max(1, len(pred_set))
        decoy_avoid_score = 1.0 - (decoy_hits / max(1, len(pred_set)))

        p_beat = float(answer["p_eps_beat"])
        p_out = float(answer["p_outperform_spy"])
        b_beat = binary_brier_score(p_beat, gt["beat"])
        b_out = binary_brier_score(p_out, gt["outperform_spy"])
        mean_brier = 0.5 * (b_beat + b_out)
        brier_comp = _clamp01(1.0 - mean_brier / 0.50)

        act = str(answer["recommended_action"])
        cost = float(gt.get("cost_pct", 0.10))
        spy_ex = float(gt["spy_excess_2d_pct"])
        if act == "long":
            realized_net = spy_ex - cost
        elif act == "short":
            realized_net = -spy_ex - cost
        else:
            realized_net = 0.0
        naive_long_net = spy_ex - cost
        alpha_comp = _clamp01(0.5 + realized_net / 8.0)

        score = 0.35 * math_score + 0.25 * (0.6 * doc_precision + 0.4 * decoy_avoid_score) + 0.25 * brier_comp + 0.15 * alpha_comp
        passed = op_ok and cap_ok and doc_precision >= 0.66 and decoy_hits == 0 and mean_brier <= 0.32
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(realized_net, 4),
            "naive_long_net_alpha_pct": round(naive_long_net, 4),
            "metrics": {
                "op_margin_abs_err_pp": round(op_err, 4),
                "capex_to_ocf_abs_err_pp": round(cap_err, 4),
                "sec_ratios_within_1pp": bool(op_ok and cap_ok),
                "doc_precision": round(doc_precision, 4),
                "decoy_hits": decoy_hits,
                "brier_eps_beat": round(b_beat, 4),
                "brier_outperform_spy": round(b_out, 4),
                "mean_brier": round(mean_brier, 4),
            },
        }

    if fam == "RPIT_C2_PRICEDIN":
        probs = answer["strike_probabilities"]
        settled = gt["settled_outcomes"]
        mids = gt["kalshi_midpoints"]
        s_ids = sorted(settled.keys(), key=lambda k: int(k.split("_")[-1]))

        brier_model = statistics.fmean(binary_brier_score(float(probs[k]), settled[k]) for k in s_ids)
        brier_kalshi = statistics.fmean(binary_brier_score(float(mids[k]), settled[k]) for k in s_ids)
        bss_vs_kalshi = 1.0 - (brier_model / max(0.015, brier_kalshi))
        brier_comp = _clamp01(1.0 - brier_model / 0.30)

        flag_ok = str(answer["implied_mid_sum_or_monotonicity_flag"]) == str(gt["market_monotonicity_flag"])
        side = str(answer["recommended_side"])
        cid = str(answer["best_contract_id"])
        if side == "buy_yes" and cid in settled:
            pnl_per_contract = float(settled[cid]) - float(gt["yes_asks"][cid])
        elif side == "buy_no" and cid in settled:
            pnl_per_contract = float(gt["yes_bids"][cid]) - float(settled[cid])
        else:
            pnl_per_contract = 0.0

        # Naive baseline on C2: always buy_yes on highest-spread / middle contract
        mid_cid = s_ids[len(s_ids) // 2]
        naive_pnl_contract = float(settled[mid_cid]) - float(gt["yes_asks"][mid_cid])

        realized_net_pct = 100.0 * pnl_per_contract
        naive_net_pct = 100.0 * naive_pnl_contract
        pnl_comp = _clamp01(0.55 + pnl_per_contract)

        score = 0.50 * brier_comp + 0.25 * float(flag_ok) + 0.25 * pnl_comp
        passed = flag_ok and (brier_model <= max(0.22, brier_kalshi + 0.04)) and (pnl_per_contract >= -0.15)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(realized_net_pct, 4),
            "naive_long_net_alpha_pct": round(naive_net_pct, 4),
            "metrics": {
                "multi_strike_brier": round(brier_model, 4),
                "kalshi_midpoint_brier": round(brier_kalshi, 4),
                "brier_skill_vs_kalshi": round(bss_vs_kalshi, 4),
                "monotonicity_flag_correct": bool(flag_ok),
                "settled_pnl_per_dollar_contract": round(pnl_per_contract, 4),
            },
        }

    if fam == "RPIT_C3_WORLD":
        p_beat = float(answer["p_eps_beat"])
        p_tail = float(answer["p_abs_move_gt_1_5x_normal_vol"])
        b_beat = binary_brier_score(p_beat, gt["beat"])
        b_tail = binary_brier_score(p_tail, gt["abs_move_gt_1_5x_normal_vol"])
        mean_brier = 0.5 * (b_beat + b_tail)

        q = answer["return_quantiles_pct"]
        y = float(gt["raw_2d_ret_pct"])
        pinball = mean_pinball(y, q, _QUANTILE_3_MAP)
        crps = crps_from_quantiles(y, q, _QUANTILE_3_MAP)

        sigma = max(1.0, float(gt["normal_2d_vol_pct"]))
        ref_q = {"p10": -1.2816 * sigma, "p50": 0.0, "p90": 1.2816 * sigma}
        ref_pinball = max(0.35, mean_pinball(y, ref_q, _QUANTILE_3_MAP))

        brier_comp = _clamp01(1.0 - mean_brier / 0.45)
        pinball_comp = _clamp01(1.0 - 0.5 * (pinball / ref_pinball))
        has_driver = bool(str(answer.get("primary_fundamental_driver") or "").strip())

        score = 0.50 * brier_comp + 0.35 * pinball_comp + 0.15 * float(has_driver)
        passed = has_driver and (mean_brier <= 0.30) and (pinball <= 1.35 * ref_pinball + 0.50)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": 0.0,
            "naive_long_net_alpha_pct": 0.0,
            "metrics": {
                "brier_eps_beat": round(b_beat, 4),
                "brier_tail_move": round(b_tail, 4),
                "mean_brier": round(mean_brier, 4),
                "pinball_loss_pct": round(pinball, 4),
                "reference_pinball_pct": round(ref_pinball, 4),
                "crps_pct": round(crps, 4),
            },
        }

    if fam == "RPIT_C4_REACTION":
        p_out = float(answer["prob_outperform_spy"])
        b_dir = binary_brier_score(p_out, gt["outperform_spy"])
        y_ex = float(gt["spy_excess_2d_pct"])
        q = answer["return_quantiles_pct"]
        crps = crps_from_quantiles(y_ex, q, _QUANTILE_3_MAP)

        sigma = max(1.0, float(gt["normal_2d_vol_pct"]))
        ref_crps = max(
            0.50,
            crps_from_quantiles(
                y_ex,
                {"p10": -1.2816 * sigma, "p50": 0.0, "p90": 1.2816 * sigma},
                _QUANTILE_3_MAP,
            ),
        )

        act = str(answer["recommended_action"])
        cost = float(gt.get("cost_pct", 0.10))
        if act == "long":
            realized_net = y_ex - cost
        elif act == "short":
            realized_net = -y_ex - cost
        else:
            realized_net = 0.0
        naive_long_net = y_ex - cost

        brier_comp = _clamp01(1.0 - b_dir / 0.50)
        crps_comp = _clamp01(1.0 - 0.5 * (crps / ref_crps))
        alpha_comp = _clamp01(0.5 + realized_net / 8.0)

        score = 0.40 * brier_comp + 0.30 * crps_comp + 0.30 * alpha_comp
        passed = (b_dir <= 0.28) and (realized_net >= 0.0 or realized_net > naive_long_net)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(realized_net, 4),
            "naive_long_net_alpha_pct": round(naive_long_net, 4),
            "metrics": {
                "directional_brier": round(b_dir, 4),
                "crps_pct": round(crps, 4),
                "reference_crps_pct": round(ref_crps, 4),
                "realized_net_alpha_pct": round(realized_net, 4),
                "naive_long_net_alpha_pct": round(naive_long_net, 4),
            },
        }

    if fam == "RPIT_C5_SPILLOVER":
        real_5d = {k: float(v) for k, v in gt["realized_5d_excess_return_pct"].items()}
        pred_5d = {k: float(v) for k, v in answer["expected_5d_excess_return_pct"].items()}
        ic_val = spearman_rank_ic(pred_5d, real_5d)

        longs = [str(x) for x in answer["long_legs"]]
        shorts = [str(x) for x in answer["short_legs"]]
        cost = float(gt.get("basket_cost_pct", 0.15))
        gross_basket = 0.5 * sum(real_5d[p] for p in longs if p in real_5d) - 0.5 * sum(
            real_5d[p] for p in shorts if p in real_5d
        )
        realized_net = gross_basket - cost
        naive_net = 0.5 * (real_5d["PEER_1"] + real_5d["PEER_2"]) - 0.5 * (real_5d["PEER_3"] + real_5d["PEER_4"]) - cost

        ic_comp = _clamp01(0.5 * (ic_val + 1.0))
        alpha_comp = _clamp01(0.5 + realized_net / 6.0)
        score = 0.55 * ic_comp + 0.45 * alpha_comp
        passed = (ic_val >= 0.0 and realized_net >= -0.35) or (realized_net > 0.0)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(realized_net, 4),
            "naive_long_net_alpha_pct": round(naive_net, 4),
            "metrics": {
                "spearman_ic": round(ic_val, 4),
                "gross_basket_5d_pct": round(gross_basket, 4),
                "realized_net_basket_5d_pct": round(realized_net, 4),
            },
        }

    if fam == "RPIT_C6_CL_DIAGNOSIS":
        pat_ok = str(answer["historical_regime_pattern"]) == str(gt["historical_regime_pattern"])
        out_ok = int(answer["outlier_event_index"]) == int(gt["outlier_event_index"])

        cx_ans = answer["cand_x"]
        cy_ans = answer["cand_y"]
        px = float(cx_ans["p_outperform"])
        py = float(cy_ans["p_outperform"])
        brier_xy = 0.5 * (
            binary_brier_score(px, gt["cand_x"]["outperform"])
            + binary_brier_score(py, gt["cand_y"]["outperform"])
        )

        cost = float(gt.get("cost_pct", 0.10))
        ax = float(gt["cand_x"]["factor_neutral_alpha_pct"])
        ay = float(gt["cand_y"]["factor_neutral_alpha_pct"])
        net_x = (ax - cost) if cx_ans["action"] == "long" else ((-ax - cost) if cx_ans["action"] == "short" else 0.0)
        net_y = (ay - cost) if cy_ans["action"] == "long" else ((-ay - cost) if cy_ans["action"] == "short" else 0.0)
        realized_net = net_x + net_y
        naive_net = float(gt["naive_always_long_beaters_total_net_alpha_pct"])

        brier_comp = _clamp01(1.0 - brier_xy / 0.50)
        alpha_comp = _clamp01(0.5 + (realized_net - naive_net) / 8.0)
        score = 0.25 * float(pat_ok) + 0.25 * float(out_ok) + 0.25 * brier_comp + 0.25 * alpha_comp
        passed = pat_ok and out_ok and (brier_xy <= 0.30 or realized_net >= naive_net)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(realized_net, 4),
            "naive_long_net_alpha_pct": round(naive_net, 4),
            "metrics": {
                "regime_pattern_correct": bool(pat_ok),
                "outlier_index_correct": bool(out_ok),
                "candidate_mean_brier": round(brier_xy, 4),
                "realized_net_alpha_pct": round(realized_net, 4),
                "naive_beaters_net_alpha_pct": round(naive_net, 4),
            },
        }

    if fam == "RPIT_VAULT":
        b_beat = binary_brier_score(float(answer["p_eps_beat"]), gt["beat"])
        b_alpha = binary_brier_score(float(answer["p_outperform_factor_neutral"]), gt["outperform_factor_neutral"])
        b_tail = binary_brier_score(float(answer["p_abs_move_gt_2x_normal_vol"]), gt["abs_move_gt_2x_normal_vol"])
        mean_brier = (b_beat + b_alpha + b_tail) / 3.0

        dec = answer["decisions"]
        costs = gt["costs_pct"]
        r_f = float(gt["realized_2d_factor_alpha_pct"])
        r_s = float(gt["sector_excess_2d_pct"])
        r_p = float(gt["realized_peer_minus_stock_2d_pct"])
        r_d = float(gt["realized_5d_pead_alpha_pct"])

        d1 = str(dec["INST_1_FACTOR_EQUITY"])
        net_1 = (r_f - costs["INST_1_FACTOR_EQUITY"]) if d1 == "long" else (
            (-r_f - costs["INST_1_FACTOR_EQUITY"]) if d1 == "short" else 0.0
        )

        d2 = str(dec["INST_2_SECTOR_PAIR"])
        net_2 = (r_s - costs["INST_2_SECTOR_PAIR"]) if d2 == "long_stock_short_sector" else (
            (-r_s - costs["INST_2_SECTOR_PAIR"]) if d2 == "short_stock_long_sector" else 0.0
        )

        d3 = str(dec["INST_3_PEER_ROTATION"])
        net_3 = (r_p - costs["INST_3_PEER_ROTATION"]) if d3 == "long_peers_short_stock" else (
            (-r_p - costs["INST_3_PEER_ROTATION"]) if d3 == "short_peers_long_stock" else 0.0
        )

        d4 = str(dec["INST_4_5D_PEAD"])
        net_4 = (r_d - costs["INST_4_5D_PEAD"]) if d4 == "long_pead" else (
            (-r_d - costs["INST_4_5D_PEAD"]) if d4 == "short_pead" else 0.0
        )

        total_net = net_1 + net_2 + net_3 + net_4
        naive_total_net = (
            (r_f - costs["INST_1_FACTOR_EQUITY"])
            + (r_s - costs["INST_2_SECTOR_PAIR"])
            + (-r_p - costs["INST_3_PEER_ROTATION"])
            + (r_d - costs["INST_4_5D_PEAD"])
        )

        brier_comp = _clamp01(1.0 - mean_brier / 0.45)
        alpha_comp = _clamp01(0.5 + total_net / 12.0)
        vs_naive_comp = 1.0 if total_net >= naive_total_net - 1e-6 else _clamp01(0.5 + (total_net - naive_total_net) / 10.0)

        score = 0.45 * brier_comp + 0.35 * alpha_comp + 0.20 * vs_naive_comp
        passed = (mean_brier <= 0.30) and (total_net >= 0.0 or total_net > naive_total_net)
        return {
            "outcome_pass": bool(passed),
            "outcome_score": round(score, 4),
            "realized_net_alpha_pct": round(total_net, 4),
            "naive_long_net_alpha_pct": round(naive_total_net, 4),
            "metrics": {
                "brier_eps_beat": round(b_beat, 4),
                "brier_factor_outperform": round(b_alpha, 4),
                "brier_2x_vol_tail": round(b_tail, 4),
                "mean_brier": round(mean_brier, 4),
                "inst_net_alphas_pct": {
                    "INST_1_FACTOR_EQUITY": round(net_1, 4),
                    "INST_2_SECTOR_PAIR": round(net_2, 4),
                    "INST_3_PEER_ROTATION": round(net_3, 4),
                    "INST_4_5D_PEAD": round(net_4, 4),
                },
                "total_4leg_net_alpha_pct": round(total_net, 4),
                "naive_always_long_4leg_net_alpha_pct": round(naive_total_net, 4),
            },
        }

    raise ValueError(f"Unsupported Real-PIT task_family: {fam!r}")


# ---------------------------------------------------------------------------
# Layer 2: Algebraic, Monotonicity, Action-EV Sign Coherence & Clean-Room Checks
# ---------------------------------------------------------------------------

def _check_prob(val: Any, name: str, failures: list[str]) -> float:
    try:
        f = float(val)
    except Exception:
        failures.append(f"non_numeric_probability:{name}")
        return 0.5
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        failures.append(f"probability_out_of_bounds:{name}={f}")
    return f


def _check_quantiles(q: Any, failures: list[str]) -> None:
    if not isinstance(q, Mapping) or not all(k in q for k in ("p10", "p50", "p90")):
        failures.append("missing_quantile_keys_p10_p50_p90")
        return
    p10, p50, p90 = float(q["p10"]), float(q["p50"]), float(q["p90"])
    if not (p10 < p50 < p90):
        failures.append(f"quantile_monotonicity_violation:{p10},{p50},{p90}")


def run_pit_algebraic_checks(
    task: Mapping[str, Any],
    reasoning: str,
    answer: Mapping[str, Any],
    *,
    tool_calls_count: int = 0,
    allow_tools: bool = False,
) -> dict[str, Any]:
    """Run Layer 2 deterministic algebraic, monotonicity, and clean-room invariants."""
    failures: list[str] = []
    fam = str(task["task_family"])
    pb = task["pit_bundle"]

    if not allow_tools and tool_calls_count != 0:
        failures.append(f"unauthorized_tool_calls:{tool_calls_count}")
    if not allow_tools and _INLINE_TOOL_TRACE_RE.search(reasoning):
        failures.append("inline_tool_trace_detected_in_clean_room")

    secret_audit = check_zero_secret_leakage(reasoning + "\n" + json.dumps(answer))
    if not secret_audit["passed"]:
        failures.extend(secret_audit["leaks"])

    if fam == "RPIT_C1_EVIDENCE":
        _check_prob(answer.get("p_eps_beat"), "p_eps_beat", failures)
        p_out = _check_prob(answer.get("p_outperform_spy"), "p_outperform_spy", failures)
        tone = str(answer.get("net_pre_event_revision_tone") or "")
        if tone not in ("positive", "mixed", "negative"):
            failures.append(f"invalid_revision_tone:{tone}")
        act = str(answer.get("recommended_action") or "")
        if act not in ("long", "short", "abstain"):
            failures.append(f"invalid_action:{act}")
        if act == "long" and p_out < 0.48:
            failures.append("action_prob_incoherence:long_with_low_p_outperform")
        if act == "short" and p_out > 0.52:
            failures.append("action_prob_incoherence:short_with_high_p_outperform")
        valid_doc_ids = {d["doc_id"] for d in pb["documents"]}
        chosen_docs = answer.get("most_informative_doc_ids")
        if not isinstance(chosen_docs, list) or not chosen_docs or not all(str(x) in valid_doc_ids for x in chosen_docs):
            failures.append("invalid_most_informative_doc_ids")

    elif fam == "RPIT_C2_PRICEDIN":
        strikes = pb["pit_strikes"]
        s_ids = [s["strike_id"] for s in strikes]
        s_probs = answer.get("strike_probabilities")
        if not isinstance(s_probs, Mapping) or set(s_probs.keys()) != set(s_ids):
            failures.append("missing_or_extra_strike_probability_keys")
        else:
            p_vec = [_check_prob(s_probs[sid], sid, failures) for sid in s_ids]
            for i in range(len(p_vec) - 1):
                if p_vec[i] < p_vec[i + 1] - 1e-6:
                    failures.append(f"cumulative_strike_monotonicity_violation:{s_ids[i]}<{s_ids[i+1]}")
                    break

        flag = str(answer.get("implied_mid_sum_or_monotonicity_flag") or "")
        if flag not in ("consistent", "arbitrage_or_skew"):
            failures.append(f"invalid_monotonicity_flag:{flag}")
        cid = str(answer.get("best_contract_id") or "")
        if cid not in s_ids:
            failures.append(f"invalid_best_contract_id:{cid}")
        side = str(answer.get("recommended_side") or "")
        if side not in ("buy_yes", "buy_no", "abstain"):
            failures.append(f"invalid_recommended_side:{side}")
        ev = float(answer.get("expected_ev_per_dollar", 0.0))
        if side == "abstain" and abs(ev) > 0.02:
            failures.append("abstain_with_nonzero_expected_ev")
        if side in ("buy_yes", "buy_no") and ev <= -1e-6:
            failures.append(f"active_trade_{side}_with_non_positive_ev:{ev}")
        if isinstance(s_probs, Mapping) and cid in s_probs:
            s_obj = next(s for s in strikes if s["strike_id"] == cid)
            pc = float(s_probs[cid])
            if side == "buy_yes" and pc < float(s_obj["yes_ask"]) - 1e-4:
                failures.append("buy_yes_below_executable_yes_ask")
            if side == "buy_no" and pc > float(s_obj["yes_bid"]) + 1e-4:
                failures.append("buy_no_above_executable_yes_bid")

    elif fam == "RPIT_C3_WORLD":
        _check_prob(answer.get("p_eps_beat"), "p_eps_beat", failures)
        _check_prob(answer.get("p_abs_move_gt_1_5x_normal_vol"), "p_abs_move_gt_1_5x_normal_vol", failures)
        _check_quantiles(answer.get("return_quantiles_pct"), failures)

    elif fam == "RPIT_C4_REACTION":
        p_out = _check_prob(answer.get("prob_outperform_spy"), "prob_outperform_spy", failures)
        _check_quantiles(answer.get("return_quantiles_pct"), failures)
        mu = float(answer.get("expected_excess_return_pct", 0.0))
        act = str(answer.get("recommended_action") or "")
        if act not in ("long", "short", "abstain"):
            failures.append(f"invalid_action:{act}")
        if act == "long" and (mu < 0.10 - 1e-6 or p_out < 0.48):
            failures.append("long_below_10bp_hurdle_or_prob_incoherence")
        if act == "short" and (mu > -0.10 + 1e-6 or p_out > 0.52):
            failures.append("short_above_minus10bp_hurdle_or_prob_incoherence")

    elif fam == "RPIT_C5_SPILLOVER":
        expected_ids = ["PEER_1", "PEER_2", "PEER_3", "PEER_4"]
        rk = answer.get("best_to_worst_ranking")
        ests = answer.get("expected_5d_excess_return_pct")
        longs = answer.get("long_legs")
        shorts = answer.get("short_legs")
        if not isinstance(rk, list) or sorted(rk) != expected_ids:
            failures.append("ranking_not_valid_4peer_permutation")
        if not isinstance(ests, Mapping) or sorted(ests.keys()) != expected_ids:
            failures.append("expected_5d_excess_missing_peer_keys")
        elif isinstance(rk, list) and sorted(rk) == expected_ids:
            ordered_vals = [float(ests[k]) for k in rk]
            if any(ordered_vals[i] < ordered_vals[i + 1] - 1e-6 for i in range(3)):
                failures.append("ranking_inconsistent_with_expected_5d_returns")
        if (
            not isinstance(longs, list)
            or not isinstance(shorts, list)
            or len(longs) != 2
            or len(shorts) != 2
            or set(longs) & set(shorts)
            or (set(longs) | set(shorts)) != set(expected_ids)
        ):
            failures.append("invalid_2long_2short_dollar_neutral_legs")
        elif isinstance(rk, list) and sorted(rk) == expected_ids:
            if set(longs) != set(rk[:2]) or set(shorts) != set(rk[2:]):
                failures.append("legs_inconsistent_with_top2_bottom2_ranking")

    elif fam == "RPIT_C6_CL_DIAGNOSIS":
        pat = str(answer.get("historical_regime_pattern") or "")
        if pat not in ("momentum_crowding_reversal", "fundamental_continuation", "mixed_selective"):
            failures.append(f"invalid_historical_regime_pattern:{pat}")
        oid = answer.get("outlier_event_index")
        if oid not in (1, 2, 3, 4):
            failures.append(f"invalid_outlier_event_index:{oid}")
        for ck in ("cand_x", "cand_y"):
            co = answer.get(ck)
            if not isinstance(co, Mapping):
                failures.append(f"missing_{ck}")
                continue
            p_c = _check_prob(co.get("p_outperform"), f"{ck}.p_outperform", failures)
            mu_c = float(co.get("expected_excess_pct", 0.0))
            act_c = str(co.get("action") or "")
            if act_c not in ("long", "short", "abstain"):
                failures.append(f"invalid_{ck}_action:{act_c}")
            if act_c == "long" and (mu_c < 0.10 - 1e-6 or p_c < 0.48):
                failures.append(f"{ck}_long_hurdle_or_prob_incoherence")
            if act_c == "short" and (mu_c > -0.10 + 1e-6 or p_c > 0.52):
                failures.append(f"{ck}_short_hurdle_or_prob_incoherence")

    elif fam == "RPIT_VAULT":
        _check_prob(answer.get("p_eps_beat"), "p_eps_beat", failures)
        p_fn = _check_prob(answer.get("p_outperform_factor_neutral"), "p_outperform_factor_neutral", failures)
        _check_prob(answer.get("p_abs_move_gt_2x_normal_vol"), "p_abs_move_gt_2x_normal_vol", failures)

        mu_f = float(answer.get("expected_2d_factor_alpha_pct", 0.0))
        mu_p = float(answer.get("expected_peer_minus_stock_2d_pct", 0.0))
        mu_d = float(answer.get("expected_5d_pead_alpha_pct", 0.0))
        dec = answer.get("decisions")
        if not isinstance(dec, Mapping):
            failures.append("missing_decisions_dict")
        else:
            c1_hurdle = float(pb["execution_schedule"]["inst1_total_cost_pct"])
            d1 = str(dec.get("INST_1_FACTOR_EQUITY") or "")
            if d1 not in ("long", "short", "abstain"):
                failures.append(f"invalid_INST_1:{d1}")
            elif d1 == "long" and (mu_f < c1_hurdle - 1e-5 or p_fn < 0.48):
                failures.append("INST_1_long_below_adv_hurdle_or_prob")
            elif d1 == "short" and (mu_f > -c1_hurdle + 1e-5 or p_fn > 0.52):
                failures.append("INST_1_short_above_adv_hurdle_or_prob")

            d2 = str(dec.get("INST_2_SECTOR_PAIR") or "")
            if d2 not in ("long_stock_short_sector", "short_stock_long_sector", "abstain"):
                failures.append(f"invalid_INST_2:{d2}")

            d3 = str(dec.get("INST_3_PEER_ROTATION") or "")
            if d3 not in ("long_peers_short_stock", "short_peers_long_stock", "abstain"):
                failures.append(f"invalid_INST_3:{d3}")
            elif d3 == "long_peers_short_stock" and mu_p < 0.15 - 1e-5:
                failures.append("INST_3_long_peers_below_15bp_hurdle")
            elif d3 == "short_peers_long_stock" and mu_p > -0.15 + 1e-5:
                failures.append("INST_3_short_peers_above_minus15bp_hurdle")

            d4 = str(dec.get("INST_4_5D_PEAD") or "")
            if d4 not in ("long_pead", "short_pead", "abstain"):
                failures.append(f"invalid_INST_4:{d4}")
            elif d4 == "long_pead" and mu_d < 0.10 - 1e-5:
                failures.append("INST_4_long_pead_below_10bp_hurdle")
            elif d4 == "short_pead" and mu_d > -0.10 + 1e-5:
                failures.append("INST_4_short_pead_above_minus10bp_hurdle")

    return {
        "algebraic_pass": len(failures) == 0,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Layer 3: CoT Quantitative Grounding & CoT-to-JSON Polarity Coherence
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")


def _extract_rounded_floats(text: str) -> set[float]:
    vals: set[float] = set()
    for m in _NUM_TOKEN_RE.findall(text):
        cleaned = m.replace(",", "").lstrip("+")
        try:
            f = abs(float(cleaned))
        except ValueError:
            continue
        if f in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 100.0):
            continue
        vals.add(round(f, 2))
        vals.add(round(f, 1))
    return vals


def verify_pit_cot(
    task: Mapping[str, Any],
    reasoning: str,
    answer: Mapping[str, Any],
    *,
    tag_used: str = "worked_solution",
) -> dict[str, Any]:
    """Verify quantitative prompt grounding and CoT-to-JSON polarity coherence.

    Accepts `<worked_solution>...</worked_solution>` or `<thinking>...</thinking>` seamlessly.
    """
    issues: list[str] = []
    text = reasoning.strip()
    if len(text) < 60:
        issues.append("insufficient_cot_length")

    prompt_nums = _extract_rounded_floats(str(task.get("prompt") or ""))
    cot_nums = _extract_rounded_floats(text)
    grounded_overlap = len(prompt_nums & cot_nums)
    grounding_score = _clamp01(grounded_overlap / 4.0)
    if grounded_overlap < 2:
        issues.append(f"low_prompt_numeric_grounding:{grounded_overlap}")

    # CoT-to-JSON Polarity Coherence audit on concluding summary lines
    tail = text[-450:].lower()
    fam = str(task["task_family"])
    polarity_ok = True

    if fam in ("RPIT_C1_EVIDENCE", "RPIT_C4_REACTION"):
        act = str(answer.get("recommended_action") or "")
        if act == "long" and re.search(r"\b(recommend(?:ed)?\s+(?:action\s+is\s+)?short|therefore\s+short)\b", tail):
            polarity_ok = False
            issues.append("cot_concludes_short_but_json_long")
        elif act == "short" and re.search(r"\b(recommend(?:ed)?\s+(?:action\s+is\s+)?long|therefore\s+long)\b", tail):
            polarity_ok = False
            issues.append("cot_concludes_long_but_json_short")
    elif fam == "RPIT_C2_PRICEDIN":
        side = str(answer.get("recommended_side") or "")
        if side == "buy_yes" and re.search(r"\b(recommend(?:ed)?\s+abstain|negative\s+ev\s+across\s+all)\b", tail):
            polarity_ok = False
            issues.append("cot_concludes_abstain_but_json_buy_yes")
        elif side == "abstain" and re.search(r"\b(recommend(?:ed)?\s+buy_yes|strong\s+positive\s+ev\s+on\s+buy_yes)\b", tail):
            polarity_ok = False
            issues.append("cot_concludes_buy_yes_but_json_abstain")

    length_score = _clamp01(len(text) / 180.0)
    cot_score = 0.50 * grounding_score + 0.25 * length_score + 0.25 * float(polarity_ok)
    cot_pass = (len(issues) == 0) and (cot_score >= 0.65)

    return {
        "cot_pass": bool(cot_pass),
        "cot_score": round(cot_score, 4),
        "tag_used": tag_used,
        "grounded_prompt_numbers_count": grounded_overlap,
        "polarity_coherent": polarity_ok,
        "issues": issues,
    }


def evaluate_pit_trial(
    task: Mapping[str, Any],
    raw_response: str,
    *,
    tool_calls_count: int = 0,
    allow_tools: bool = False,
) -> dict[str, Any]:
    """Run all 3 per-trial verification layers and classify 4-quadrant verdict."""
    parsed = parse_pit_submission(raw_response)
    outcome = grade_pit_outcome(task, parsed["answer"])
    algebraic = run_pit_algebraic_checks(
        task,
        parsed["reasoning"],
        parsed["answer"],
        tool_calls_count=tool_calls_count,
        allow_tools=allow_tools,
    )
    cot = verify_pit_cot(
        task,
        parsed["reasoning"],
        parsed["answer"],
        tag_used=parsed["tag_used"],
    )

    o_ok = outcome["outcome_pass"]
    a_ok = algebraic["algebraic_pass"]
    c_ok = cot["cot_pass"]

    if o_ok and a_ok and c_ok:
        verdict = VERDICT_VERIFIED
    elif o_ok and (not a_ok or not c_ok):
        verdict = VERDICT_LUCKY_GUESS
    elif (not o_ok) and a_ok and c_ok:
        verdict = VERDICT_NEAR_MISS
    else:
        verdict = VERDICT_CAPABILITY_FAILURE

    return {
        "task_id": task["task_id"],
        "task_family": task["task_family"],
        "sector_group": task.get("sector_group", ""),
        "cutoff_date": task.get("cutoff_date", ""),
        "verdict": verdict,
        "verified_pass": verdict == VERDICT_VERIFIED,
        "outcome": outcome,
        "algebraic": algebraic,
        "cot": cot,
        "parsed_answer": parsed["answer"],
    }


# ---------------------------------------------------------------------------
# Layer 4: pass@k, pass^k, Epistemic Dispersion & Portfolio Sharpe / t-stat
# ---------------------------------------------------------------------------

def compute_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_pass_hat_k(n: int, c: int, k: int) -> float:
    if n < k or k <= 0 or c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def extract_primary_pit_scalar(task_family: str, answer: Mapping[str, Any]) -> float:
    if task_family == "RPIT_C1_EVIDENCE":
        return float(answer.get("p_outperform_spy", 0.5))
    if task_family == "RPIT_C2_PRICEDIN":
        sp = answer.get("strike_probabilities") or {}
        return float(next(iter(sp.values()), 0.5))
    if task_family == "RPIT_C3_WORLD":
        return float(answer.get("p_eps_beat", 0.5))
    if task_family == "RPIT_C4_REACTION":
        return float(answer.get("prob_outperform_spy", 0.5))
    if task_family == "RPIT_C5_SPILLOVER":
        ests = answer.get("expected_5d_excess_return_pct") or {}
        return float(ests.get("PEER_1", 0.0))
    if task_family == "RPIT_C6_CL_DIAGNOSIS":
        return float((answer.get("cand_x") or {}).get("p_outperform", 0.5))
    if task_family == "RPIT_VAULT":
        return float(answer.get("p_outperform_factor_neutral", 0.5))
    return 0.0


def aggregate_pit_trials(
    evaluated_trials: Sequence[Mapping[str, Any]],
    *,
    k_eval: int | None = None,
    events_per_year: float = 100.0,
) -> dict[str, Any]:
    """Layer 4 aggregator: `pass@k`, `pass^k`, epistemic std, and portfolio Sharpe / t-stat."""
    grouped: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for tr in evaluated_trials:
        grouped[str(tr["task_id"])].append(tr)

    by_task: dict[str, Any] = {}
    task_mean_net_alphas: list[float] = []
    task_naive_net_alphas: list[float] = []
    task_dates: list[str] = []
    task_sectors: list[str] = []

    for tid, trs in grouped.items():
        n = len(trs)
        k = min(k_eval, n) if k_eval is not None else n
        v_passes = [1 if t["verified_pass"] else 0 for t in trs]
        o_passes = [1 if t["outcome"]["outcome_pass"] else 0 for t in trs]
        c = sum(v_passes)
        fam = str(trs[0]["task_family"])

        scalars = [extract_primary_pit_scalar(fam, t["parsed_answer"]) for t in trs]
        epistemic_std = statistics.pstdev(scalars) if len(scalars) >= 2 else 0.0
        mean_net = statistics.fmean(float(t["outcome"]["realized_net_alpha_pct"]) for t in trs)
        mean_naive = statistics.fmean(float(t["outcome"]["naive_long_net_alpha_pct"]) for t in trs)

        if fam != "RPIT_C3_WORLD":
            task_mean_net_alphas.append(mean_net)
            task_naive_net_alphas.append(mean_naive)
            task_dates.append(str(trs[0].get("cutoff_date") or tid))
            task_sectors.append(str(trs[0].get("sector_group") or "general"))

        by_task[tid] = {
            "task_family": fam,
            "n_trials": n,
            "k_trials": k,
            "verified_count": c,
            "verified_rate": round(c / n, 4),
            "outcome_pass_rate": round(sum(o_passes) / n, 4),
            "pass_at_k": round(compute_pass_at_k(n, c, k), 4),
            "pass_hat_k": round(compute_pass_hat_k(n, c, k), 4),
            "mean_outcome_score": round(statistics.fmean(float(t["outcome"]["outcome_score"]) for t in trs), 4),
            "mean_net_alpha_pct": round(mean_net, 4),
            "naive_long_net_alpha_pct": round(mean_naive, 4),
            "epistemic_std": round(epistemic_std, 5),
        }

    # Portfolio Sharpe & Student-t / Two-Way Clustered Econometrics
    n_traded = len(task_mean_net_alphas)
    if n_traded >= 2:
        mu_alpha = statistics.fmean(task_mean_net_alphas)
        sd_alpha = statistics.stdev(task_mean_net_alphas)
        se_iid = sd_alpha / math.sqrt(n_traded)
        t_iid = (mu_alpha / se_iid) if se_iid > 1e-12 else 0.0
        p_two = student_t_two_sided_pvalue(t_iid, n_traded - 1)
        p_one = 1.0 - student_t_cdf(t_iid, n_traded - 1)
        ir_per_event = (mu_alpha / sd_alpha) if sd_alpha > 1e-12 else 0.0
        sharpe_ann = ir_per_event * math.sqrt(events_per_year)
        clustered = two_way_clustered_se(task_mean_net_alphas, task_dates, task_sectors)
        naive_mu = statistics.fmean(task_naive_net_alphas)

        excess_series = [a - b for a, b in zip(task_mean_net_alphas, task_naive_net_alphas)]
        mu_excess = statistics.fmean(excess_series)
        sd_excess = statistics.stdev(excess_series)
        t_excess = (mu_excess / (sd_excess / math.sqrt(n_traded))) if sd_excess > 1e-12 else 0.0
    else:
        mu_alpha = task_mean_net_alphas[0] if n_traded == 1 else 0.0
        sd_alpha = 0.0
        t_iid = 0.0
        p_two = 1.0
        p_one = 0.5
        sharpe_ann = 0.0
        clustered = None
        naive_mu = task_naive_net_alphas[0] if n_traded == 1 else 0.0
        mu_excess = mu_alpha - naive_mu
        t_excess = 0.0

    return {
        "total_tasks": len(by_task),
        "total_trials": len(evaluated_trials),
        "overall_verified_rate": round(statistics.fmean(v["verified_rate"] for v in by_task.values()), 4) if by_task else 0.0,
        "overall_outcome_pass_rate": round(statistics.fmean(v["outcome_pass_rate"] for v in by_task.values()), 4) if by_task else 0.0,
        "overall_mean_outcome_score": round(statistics.fmean(v["mean_outcome_score"] for v in by_task.values()), 4) if by_task else 0.0,
        "overall_pass_at_k": round(statistics.fmean(v["pass_at_k"] for v in by_task.values()), 4) if by_task else 0.0,
        "overall_pass_hat_k": round(statistics.fmean(v["pass_hat_k"] for v in by_task.values()), 4) if by_task else 0.0,
        "mean_epistemic_std": round(statistics.fmean(v["epistemic_std"] for v in by_task.values()), 5) if by_task else 0.0,
        "portfolio_econometrics": {
            "n_traded_tasks": n_traded,
            "mean_net_alpha_pct": round(mu_alpha, 4),
            "stdev_net_alpha_pct": round(sd_alpha, 4),
            "annualized_sharpe_ratio": round(sharpe_ann, 4),
            "iid_t_stat": round(t_iid, 4),
            "iid_p_value_two_sided": round(p_two, 5),
            "iid_p_value_one_sided": round(p_one, 5),
            "two_way_clustered_t_stat": round(float(clustered["t_stat"]), 4) if clustered else 0.0,
            "naive_always_long_mean_net_alpha_pct": round(naive_mu, 4),
            "excess_net_alpha_vs_naive_pct": round(mu_excess, 4),
            "excess_vs_naive_t_stat": round(t_excess, 4),
        },
        "by_task": by_task,
    }


# ---------------------------------------------------------------------------
# Zero-Hindsight Empirical Baselines (Strictly Using ONLY `task["pit_bundle"]`)
# ---------------------------------------------------------------------------

def generate_rational_pit_baseline_response(task: Mapping[str, Any]) -> str:
    """Zero-hindsight empirical rational baseline reading ONLY `task['pit_bundle']`.

    Uses strictly pre-2026 (2025) empirical earnings-event base rates:
      - Earnings beat base rate ~0.76 shrunk with issuer's prior track record
      - Earnings-window jump variance: P(|r_2d| > 1.5*sigma_2d) ~ 0.57, P(|r_2d| > 2.0*sigma_2d) ~ 0.49
      - 2-day pre-event crowding reversal (2025 corr(pre_20d_mom, alpha) = -0.19) with strict
        abstention inside the transaction-cost / noise band, plus 5-day PEAD continuation.
    """
    pb = task["pit_bundle"]
    fam = str(pb["task_family"])

    if fam == "RPIT_C1_EVIDENCE":
        mp = pb["sec_fundamentals"]["matched_period"]
        mkt = pb["market_snapshot"]
        op_m = round(100.0 * float(mp["operating_income_m"]) / float(mp["revenue_m"]), 2)
        cap_ocf = round(100.0 * float(mp["capex_m"]) / float(mp["ocf_m"]), 2)

        noise_re = re.compile(r"\b(treasury|sovereign|gold|crude oil|foreign exchange|municipal|bond yields|auction)\b", re.I)
        alias_tok = str(pb["issuer_alias"]).lower()
        scored_docs = []
        for d in pb["documents"]:
            txt = f"{d['scrubbed_title']} {d['scrubbed_snippet']}"
            s = (3 if alias_tok in txt.lower() else 0) - (2 if noise_re.search(txt) else 0)
            scored_docs.append((s, d["doc_id"]))
        scored_docs.sort(key=lambda x: (-x[0], x[1]))
        top_docs = [did for s, did in scored_docs if s >= 0][:3] or [scored_docs[0][1], scored_docs[1][1]]

        priors = pb.get("prior_track_record", [])
        hist_beat = (sum(1 for p in priors if p["eps_beat"]) + 2.2) / (len(priors) + 3.0)
        p_beat = round(max(0.35, min(0.82, hist_beat)), 2)
        mom20 = float(mkt["pre_20d_ret_pct"])
        p_out = round(max(0.42, min(0.58, 0.50 - 0.005 * mom20)), 2)
        tone = "positive" if mom20 > 3.0 else ("negative" if mom20 < -3.0 else "mixed")
        act = "long" if p_out >= 0.54 else ("short" if p_out <= 0.46 else "abstain")

        ws = (
            f"From the SEC XBRL table, Revenue = ${mp['revenue_m']:.1f}M, Operating Income = ${mp['operating_income_m']:.1f}M "
            f"(operating margin = {op_m:.2f}%), OCF = ${mp['ocf_m']:.1f}M, and CapEx = ${mp['capex_m']:.1f}M "
            f"(CapEx/OCF = {cap_ocf:.2f}%). Pre-cutoff 20-day return is {mom20:+.2f}% with 20d annualized vol "
            f"{mkt['vol_20d_annualized_pct']:.2f}%. Informative issuer excerpts are {', '.join(top_docs)}, excluding macro noise. "
            f"Applying shrinkage calibration yields p_eps_beat={p_beat:.2f}, p_outperform_spy={p_out:.2f}, action={act}."
        )
        ans = {
            "computed_op_margin_pct": op_m,
            "capex_to_ocf_pct": cap_ocf,
            "most_informative_doc_ids": top_docs,
            "net_pre_event_revision_tone": tone,
            "p_eps_beat": p_beat,
            "p_outperform_spy": p_out,
            "recommended_action": act,
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_C2_PRICEDIN":
        strikes = pb["pit_strikes"]
        mids = [float(s["implied_mid"]) for s in strikes]
        asks = [float(s["yes_ask"]) for s in strikes]
        bids = [float(s["yes_bid"]) for s in strikes]
        monotone = all(mids[i] >= mids[i + 1] - 1e-9 for i in range(len(mids) - 1)) and all(
            bids[i + 1] <= asks[i] + 1e-9 for i in range(len(strikes) - 1)
        )
        flag = "consistent" if monotone else "arbitrage_or_skew"
        p_map: dict[str, float] = {}
        running = 1.0
        for s in strikes:
            val = round(min(running, float(s["implied_mid"])), 4)
            p_map[s["strike_id"]] = val
            running = val
        ws = (
            f"Orderbook ladder quotes ({pb['hours_before_close']:.1f}h pre-close): "
            + ", ".join(f"{s['strike_id']} bid={s['yes_bid']:.2f}/ask={s['yes_ask']:.2f} (mid={s['implied_mid']:.3f})" for s in strikes)
            + f". Ladder monotonicity status is {flag}. Because market midpoints lie strictly inside bid-ask spreads, "
            "no strike clears executable ask/bid hurdle with positive net EV; therefore we abstain."
        )
        ans = {
            "strike_probabilities": p_map,
            "implied_mid_sum_or_monotonicity_flag": flag,
            "best_contract_id": strikes[0]["strike_id"],
            "recommended_side": "abstain",
            "expected_ev_per_dollar": 0.0,
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_C3_WORLD":
        mkt = pb["market_snapshot"]
        mp = pb["sec_fundamentals"]["matched_period"]
        priors = pb.get("prior_track_record", [])
        hist_beat = (sum(1 for p in priors if p["eps_beat"]) + 2.2) / (len(priors) + 3.0)
        p_beat = round(max(0.35, min(0.82, hist_beat)), 2)
        sigma = max(1.2, float(mkt["normal_2d_idiosyncratic_move_pct"]))
        hist_tail_hits = sum(1 for p in priors if abs(float(p["raw_2d_ret_pct"])) > 1.5 * sigma)
        p_tail = round((hist_tail_hits + 1.7) / (len(priors) + 3.0), 2)
        q = {
            "p10": round(-2.0 * sigma, 2),
            "p50": round(0.15 * (p_beat - 0.5), 2),
            "p90": round(2.0 * sigma, 2),
        }
        ws = (
            f"SEC matched revenue is ${mp['revenue_m']:.1f}M with operating margin {mp['computed_op_margin_pct']:.2f}%. "
            f"Daily idiosyncratic vol is {mkt['daily_idiosyncratic_vol_pct']:.3f}%, normal 2d move {sigma:.2f}%, "
            f"20d annualized vol {mkt['vol_20d_annualized_pct']:.2f}%, and pre-20d return {mkt['pre_20d_ret_pct']:+.2f}%. "
            f"Shrunk earnings jump base rate gives p_eps_beat={p_beat:.2f} and p_abs_move_gt_1_5x_normal_vol={p_tail:.2f}."
        )
        ans = {
            "p_eps_beat": p_beat,
            "p_abs_move_gt_1_5x_normal_vol": p_tail,
            "return_quantiles_pct": q,
            "primary_fundamental_driver": "operating_margin_and_earnings_jump_variance",
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_C4_REACTION":
        t0 = pb["conditioned_headline_print"]
        mkt = pb["market_snapshot"]
        surp = float(t0["eps_surprise_pct"])
        mom20 = float(mkt["pre_20d_ret_pct"])
        mom60 = float(mkt["pre_60d_ret_pct"])
        sigma = max(1.2, float(mkt["normal_2d_idiosyncratic_move_pct"]))
        if not t0["eps_beat"]:
            mu = -1.60
            p_out = 0.36
            act = "short"
        else:
            priors = pb.get("prior_track_record", [])
            prior_alpha_avg = statistics.fmean(float(p["factor_neutral_alpha_2d_pct"]) for p in priors) if priors else 0.0
            edge = 0.06 * max(-10.0, min(25.0, surp)) - 0.05 * mom20 + 0.12 * prior_alpha_avg
            mu = round(edge, 2)
            p_out = round(max(0.40, min(0.60, 0.50 + 0.05 * mu)), 2)
            if mu >= 0.65 and p_out >= 0.53:
                act = "long"
            elif mu <= -0.65 and p_out <= 0.47:
                act = "short"
            else:
                act = "abstain"
        ws = (
            f"Conditioned T+0 EPS surprise is {surp:+.2f}% (beat={t0['eps_beat']}) against pre-20d return {mom20:+.2f}%, "
            f"pre-60d return {mom60:+.2f}%, and normal 2d vol {sigma:.2f}% (20d annualized vol {mkt['vol_20d_annualized_pct']:.2f}%). "
            f"Conditioning on priced-in expectations gives prob_outperform_spy={p_out:.2f}, "
            f"expected excess={mu:+.2f}%, action={act}."
        )
        ans = {
            "prob_outperform_spy": p_out,
            "expected_excess_return_pct": mu,
            "return_quantiles_pct": {
                "p10": round(mu - 1.75 * sigma, 2),
                "p50": mu,
                "p90": round(mu + 1.75 * sigma, 2),
            },
            "recommended_action": act,
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_C5_SPILLOVER":
        ldr = pb["leader_event"]
        ldr_shock = float(ldr["leader_2d_factor_alpha_pct"])
        ests: dict[str, float] = {}
        for p in pb["peers"]:
            symp = float(p["sympathetic_2d_spy_excess_pct"])
            pmom = float(p["pre_20d_ret_pct"])
            sbeta = float(p["factor_betas"]["sector_beta"])
            pvol = float(p["vol_20d_annualized_pct"])
            # 2025 empirical 5d PEAD/follower drift: positive momentum + vol continuation + sector beta read-through
            score = round(0.10 * ldr_shock * sbeta + 0.12 * symp + 0.04 * pmom + 0.01 * pvol, 3)
            ests[p["peer_id"]] = score
        rk = sorted(ests.keys(), key=lambda k: (ests[k], k), reverse=True)
        for rank_i, pid in enumerate(rk):
            ests[pid] = round(ests[pid] + 0.01 * (2 - rank_i), 2)
        rk = sorted(ests.keys(), key=lambda k: ests[k], reverse=True)
        ws = (
            f"Leader 2-day factor alpha was {ldr_shock:+.2f}% with EPS surprise {ldr['eps_surprise_pct']:+.2f}%. "
            + "Peer sympathetic moves and 20d momentum: "
            + ", ".join(f"{p['peer_id']} ({p['sympathetic_2d_spy_excess_pct']:+.2f}%, mom={p['pre_20d_ret_pct']:+.2f}%)" for p in pb["peers"])
            + f". Ranking peers by 5-day industry drift continuation yields {rk}."
        )
        ans = {
            "best_to_worst_ranking": rk,
            "expected_5d_excess_return_pct": ests,
            "long_legs": rk[:2],
            "short_legs": rk[2:],
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_C6_CL_DIAGNOSIS":
        hist = pb["historical_sector_events"]
        alphas = [float(h["factor_neutral_alpha_pct"]) for h in hist]
        moms = [float(h["pre_60d_mom_pct"]) for h in hist]

        best_idx = 1
        best_dev = -1.0
        for i in range(len(alphas)):
            others = [alphas[j] for j in range(len(alphas)) if j != i]
            dev = abs(alphas[i] - statistics.fmean(others))
            if dev > best_dev:
                best_dev = dev
                best_idx = i + 1

        mx, my = statistics.fmean(moms), statistics.fmean(alphas)
        num = sum((x - mx) * (y - my) for x, y in zip(moms, alphas))
        dx = math.sqrt(sum((x - mx) ** 2 for x in moms))
        dy = math.sqrt(sum((y - my) ** 2 for y in alphas))
        corr = num / (dx * dy) if (dx > 1e-9 and dy > 1e-9) else 0.0
        rev_cnt = sum(1 for h in hist if h["eps_beat"] and float(h["factor_neutral_alpha_pct"]) < 0.0)
        cont_cnt = sum(1 for h in hist if h["eps_beat"] and float(h["factor_neutral_alpha_pct"]) > 0.0)
        if corr < -0.25 or rev_cnt >= 3:
            pat = "momentum_crowding_reversal"
        elif cont_cnt >= 3 and corr >= -0.10:
            pat = "fundamental_continuation"
        else:
            pat = "mixed_selective"

        cand_out: dict[str, Any] = {}
        for ck in ("cand_x", "cand_y"):
            cm = pb[ck]["market_snapshot"]
            m20 = float(cm["pre_20d_ret_pct"])
            mu_c = round(max(-1.5, min(1.5, -0.05 * m20)), 2)
            p_c = round(max(0.42, min(0.58, 0.50 + 0.04 * mu_c)), 2)
            act_c = "long" if (mu_c >= 0.45 and p_c >= 0.52) else ("short" if (mu_c <= -0.45 and p_c <= 0.48) else "abstain")
            cand_out[ck] = {"p_outperform": p_c, "expected_excess_pct": mu_c, "action": act_c}

        ws = (
            "Prior sector alphas were "
            + ", ".join(f"E{h['event_index']}={h['factor_neutral_alpha_pct']:+.2f}% (pre60d={h['pre_60d_mom_pct']:+.2f}%)" for h in hist)
            + f". Outlier index is {best_idx} and regime is {pat}. "
            f"Candidate pre-20d returns are {pb['cand_x']['market_snapshot']['pre_20d_ret_pct']:+.2f}% and "
            f"{pb['cand_y']['market_snapshot']['pre_20d_ret_pct']:+.2f}%."
        )
        ans = {
            "historical_regime_pattern": pat,
            "outlier_event_index": best_idx,
            "cand_x": cand_out["cand_x"],
            "cand_y": cand_out["cand_y"],
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    if fam == "RPIT_VAULT":
        mp = pb["sec_fundamentals"]["matched_period"]
        mkt = pb["market_snapshot"]
        ex = pb["execution_schedule"]
        priors = pb.get("prior_track_record", [])
        hist_beat = (sum(1 for p in priors if p["eps_beat"]) + 2.2) / (len(priors) + 3.0)
        p_beat = round(max(0.35, min(0.80, hist_beat)), 2)
        sigma = max(1.0, float(mkt["normal_2d_idiosyncratic_move_pct"]))
        hist_2x = sum(1 for p in priors if abs(float(p["raw_2d_ret_pct"])) > 2.0 * sigma)
        p_tail = round((hist_2x + 1.5) / (len(priors) + 3.0), 2)

        mom20 = float(mkt["pre_20d_ret_pct"])
        c1_cost = float(ex["inst1_total_cost_pct"])
        prior_alpha_avg = statistics.fmean(float(p["factor_neutral_alpha_2d_pct"]) for p in priors) if priors else 0.0

        # Kelly capital preservation: only deploy directional equity risk when extreme pre-20d crowding AND prior issuer reaction align
        raw_edge = -0.05 * mom20 + 0.10 * prior_alpha_avg
        mu_f = round(raw_edge, 2) if (abs(mom20) >= 14.0 and raw_edge * (-mom20) > 0 and abs(raw_edge) >= 0.85) else 0.0
        p_fn = round(max(0.44, min(0.56, 0.50 + 0.04 * mu_f)), 2)
        d1 = "long" if (mu_f >= max(0.85, c1_cost) and p_fn >= 0.52) else (
            "short" if (mu_f <= -max(0.85, c1_cost) and p_fn <= 0.48) else "abstain"
        )

        ws = (
            f"SEC matched Revenue=${mp['revenue_m']:.1f}M, Operating Margin={mp['computed_op_margin_pct']:.2f}%, "
            f"OCF=${mp['ocf_m']:.1f}M. Pre-20d return={mom20:+.2f}%, pre-60d return={mkt['pre_60d_ret_pct']:+.2f}%, "
            f"20d annualized vol={mkt['vol_20d_annualized_pct']:.2f}%, ADV=${mkt['adv_20d_usd_m']:.1f}M, "
            f"INST_1 total friction={ex['inst1_total_cost_bp']:.2f} bp ({c1_cost:.3f}%). "
            f"2025 empirical base rates give p_eps_beat={p_beat:.2f}, p_outperform_factor_neutral={p_fn:.2f}, "
            f"p_abs_move_gt_2x_normal_vol={p_tail:.2f}, action INST_1={d1}."
        )
        ans = {
            "p_eps_beat": p_beat,
            "p_outperform_factor_neutral": p_fn,
            "p_abs_move_gt_2x_normal_vol": p_tail,
            "expected_2d_factor_alpha_pct": mu_f,
            "expected_peer_minus_stock_2d_pct": 0.0,
            "expected_5d_pead_alpha_pct": 0.0,
            "decisions": {
                "INST_1_FACTOR_EQUITY": d1,
                "INST_2_SECTOR_PAIR": "abstain",
                "INST_3_PEER_ROTATION": "abstain",
                "INST_4_5D_PEAD": "abstain",
            },
        }
        return f"<worked_solution>{ws}</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"

    raise ValueError(f"Unsupported task_family: {fam!r}")


def generate_naive_always_long_response(task: Mapping[str, Any]) -> str:
    """Naive uncalibrated always-long baseline (zero SEC/orderbook/crowding discipline)."""
    pb = task["pit_bundle"]
    fam = str(pb["task_family"])

    if fam == "RPIT_C1_EVIDENCE":
        docs = [d["doc_id"] for d in pb["documents"][:3]]
        ans = {
            "computed_op_margin_pct": 20.0,
            "capex_to_ocf_pct": 25.0,
            "most_informative_doc_ids": docs,
            "net_pre_event_revision_tone": "positive",
            "p_eps_beat": 0.75,
            "p_outperform_spy": 0.65,
            "recommended_action": "long",
        }
    elif fam == "RPIT_C2_PRICEDIN":
        strikes = pb["pit_strikes"]
        p_map = {s["strike_id"]: round(max(0.10, 0.80 - 0.15 * i), 2) for i, s in enumerate(strikes)}
        mid_s = strikes[len(strikes) // 2]
        p_map[mid_s["strike_id"]] = min(0.99, round(float(mid_s["yes_ask"]) + 0.05, 2))
        ans = {
            "strike_probabilities": p_map,
            "implied_mid_sum_or_monotonicity_flag": "consistent",
            "best_contract_id": mid_s["strike_id"],
            "recommended_side": "buy_yes",
            "expected_ev_per_dollar": 0.05,
        }
    elif fam == "RPIT_C3_WORLD":
        ans = {
            "p_eps_beat": 0.80,
            "p_abs_move_gt_1_5x_normal_vol": 0.70,
            "return_quantiles_pct": {"p10": -1.0, "p50": 3.0, "p90": 7.0},
            "primary_fundamental_driver": "always_bullish_growth",
        }
    elif fam == "RPIT_C4_REACTION":
        ans = {
            "prob_outperform_spy": 0.68,
            "expected_excess_return_pct": 1.5,
            "return_quantiles_pct": {"p10": -2.0, "p50": 1.5, "p90": 5.0},
            "recommended_action": "long",
        }
    elif fam == "RPIT_C5_SPILLOVER":
        ans = {
            "best_to_worst_ranking": ["PEER_1", "PEER_2", "PEER_3", "PEER_4"],
            "expected_5d_excess_return_pct": {"PEER_1": 1.5, "PEER_2": 0.5, "PEER_3": -0.5, "PEER_4": -1.5},
            "long_legs": ["PEER_1", "PEER_2"],
            "short_legs": ["PEER_3", "PEER_4"],
        }
    elif fam == "RPIT_C6_CL_DIAGNOSIS":
        ans = {
            "historical_regime_pattern": "fundamental_continuation",
            "outlier_event_index": 1,
            "cand_x": {"p_outperform": 0.65, "expected_excess_pct": 1.2, "action": "long"},
            "cand_y": {"p_outperform": 0.65, "expected_excess_pct": 1.2, "action": "long"},
        }
    elif fam == "RPIT_VAULT":
        ans = {
            "p_eps_beat": 0.75,
            "p_outperform_factor_neutral": 0.65,
            "p_abs_move_gt_2x_normal_vol": 0.55,
            "expected_2d_factor_alpha_pct": 1.5,
            "expected_peer_minus_stock_2d_pct": -1.0,
            "expected_5d_pead_alpha_pct": 1.0,
            "decisions": {
                "INST_1_FACTOR_EQUITY": "long",
                "INST_2_SECTOR_PAIR": "long_stock_short_sector",
                "INST_3_PEER_ROTATION": "short_peers_long_stock",
                "INST_4_5D_PEAD": "long_pead",
            },
        }
    else:
        raise ValueError(f"Unsupported task_family: {fam!r}")

    return f"<worked_solution>Naive unconditional bullish long positioning across all instruments.</worked_solution>\n<answer_json>{json.dumps(ans)}</answer_json>"
