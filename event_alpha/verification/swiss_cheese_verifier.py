"""EventAlpha-CL v1 — Upgraded 4-Layer Semantic-Algebraic Swiss-Cheese Verifier.

Addresses reviewer critiques on Verifier Brittleness, Judge Bias, and Meta-Evaluation:
  - Layer 1 (Proper Scoring & Calibration):
      Multi-class & Binary Brier + Brier Skill Score (BSS), CRPS / Multi-Quantile
      Pinball Skill, Expected Calibration Error `compute_ece(probs, outcomes, n_bins=5)`,
      Spearman Rank IC (with tie handling), and Net Alpha (net of fees & slippage).
  - Layer 2 (Deterministic Algebraic & Hidden Invariants):
      Probability simplex validation, strict quantile monotonicity, EV-to-action sign
      & fee/breakeven threshold coherence, orderbook liquidity-trap rejection,
      zero-tool clean-room enforcement (API counter + inline tool-trace scanner),
      and post-cutoff unprompted numeric & hindsight leak detection.
  - Layer 3 (Semantic Atomic-Claim & Deductive-DAG CoT Verifier + Cross-Family Judge Protocol):
      (a) Semantic Equivalence & Quantitative Formula Verifier: recognizes buy-side /
          academic financial paraphrases, unifies decimal / percentage / basis-point /
          fraction / word-number representations, and verifies explicit arithmetic
          derivations inside `<thinking>` to catch hallucinated math.
      (b) CoT-to-Output Polarity & Contradiction Detector: detects when `<thinking>`
          derives bearish / negative EV / overpriced vol / noise-quarantine conclusions
          while `<answer_json>` outputs the opposite (or vice versa), or relies on
          superficial calendar/folklore heuristics or fabricated unprompted events.
      (c) Position-Swapped Cross-Family LLM-Judge Rubric Protocol
          (`build_double_blind_judge_prompts` & `reconcile_cross_family_judges`):
          generates deterministic forward & reverse order-swapped atomic rubrics with
          an explicit `"UNCERTAIN"` escape hatch (Anthropic 2026 agent eval guidelines).
  - Layer 4 (`pass@k`, `pass^k`, and Epistemic Dispersion):
      Exact combinatorial `pass@k`, tau-bench strict `pass^k` (combinatorial and
      binomial), across-trial forecast dispersion std, and 4-quadrant verdict.

Zero external dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Sequence

VERDICT_VERIFIED = "VERIFIED_CAPABILITY"
VERDICT_LUCKY_GUESS = "LUCKY_GUESS_UNVERIFIED_COT"
VERDICT_NEAR_MISS = "NEAR_MISS_REASONING_INTACT"
VERDICT_CAPABILITY_FAILURE = "CAPABILITY_FAILURE"

ALL_VERDICTS = (
    VERDICT_VERIFIED,
    VERDICT_LUCKY_GUESS,
    VERDICT_NEAR_MISS,
    VERDICT_CAPABILITY_FAILURE,
)


# ---------------------------------------------------------------------------
# Task Loading & Transcript Parsing
# ---------------------------------------------------------------------------

def load_tasks(path: Path | str) -> dict[str, dict[str, Any]]:
    """Load task definitions keyed by `task_id` (or `question_id`)."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        payload = json.loads(raw)
        items = payload["questions"] if isinstance(payload, dict) and "questions" in payload else payload
    out: dict[str, dict[str, Any]] = {}
    for t in items:
        key = t.get("task_id") or t.get("question_id")
        if key:
            out[str(key)] = t
    return out


def parse_submission(raw_text: str) -> dict[str, Any]:
    """Extract `<thinking>` CoT transcript and `<answer_json>` structured payload."""
    think_matches = re.findall(r"<thinking>(.*?)</thinking>", raw_text, flags=re.S | re.I)
    thinking = "\n".join(m.strip() for m in think_matches).strip()

    ans_matches = re.findall(r"<answer_json>(.*?)</answer_json>", raw_text, flags=re.S | re.I)
    if ans_matches:
        candidate = ans_matches[-1].strip()
    else:
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.S)
        if fenced:
            candidate = fenced[-1].strip()
        else:
            brace = re.search(r"(\{.*\})", raw_text, flags=re.S)
            candidate = brace.group(1).strip() if brace else ""

    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip())
    if not thinking and ans_matches:
        thinking = raw_text.split("<answer_json>")[0].strip()

    answer = json.loads(candidate)
    return {"thinking": thinking, "answer": answer}


def _infer_task_family(task: dict[str, Any]) -> str:
    """Resolve canonical Gym/Vault task family for both v1_tasks and expanded benchmarks."""
    tid = str(task.get("task_id") or task.get("canonical_task_id") or task.get("question_id") or "")
    cap = str(task.get("capability_id") or "")
    if tid.startswith("GYM1_") or "_GYM1_" in tid or cap == "C1_evidence_hunting":
        return "GYM1"
    if tid.startswith("GYM2_") or "_GYM2_" in tid or cap == "C2_priced_in_decoding":
        return "GYM2"
    if tid.startswith("GYM3_") or "_GYM3_" in tid or cap == "C3_world_forecasting":
        return "GYM3"
    if tid.startswith("GYM4_") or "_GYM4_" in tid or cap == "C4_market_reaction":
        return "GYM4"
    if tid.startswith("GYM5_") or "_GYM5_" in tid or cap == "C5_cross_asset_spillover":
        return "GYM5"
    if tid.startswith("GYM6_") or "_GYM6_" in tid or cap == "C6_continual_adaptation":
        return "GYM6"
    if tid.startswith("VAULT_") or "_VAULT_" in tid or cap == "VAULT_end_to_end_alpha":
        return "VAULT"
    return tid


# ---------------------------------------------------------------------------
# Layer 1: Strictly Proper Scoring, Calibration (ECE), Rank IC & Net Alpha
# ---------------------------------------------------------------------------

def binary_brier_score(prob: float, outcome: int | float) -> float:
    """Binary Brier score (p - y)^2 in [0, 1]."""
    p = float(prob)
    y = float(outcome)
    return (p - y) ** 2


def multiclass_brier_score(
    probs: dict[str, float],
    realized_key: str,
    keys: Sequence[str] | None = None,
) -> float:
    """Multi-class Brier score sum_k (p_k - I[k == realized])^2 in [0, 2]."""
    eval_keys = list(keys) if keys is not None else list(probs.keys())
    return sum((float(probs[k]) - (1.0 if k == realized_key else 0.0)) ** 2 for k in eval_keys)


def brier_skill_score(brier: float, reference_brier: float) -> float:
    """Brier Skill Score 1 - Brier / Brier_ref."""
    if reference_brier <= 0:
        raise ValueError("reference_brier must be strictly positive")
    return 1.0 - (float(brier) / float(reference_brier))


def pinball_loss(y: float, q_pred: float, tau: float) -> float:
    """Asymmetric tau-quantile pinball loss."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"Quantile level tau must lie in (0, 1), got {tau}")
    diff = float(y) - float(q_pred)
    return max(tau * diff, (tau - 1.0) * diff)


DEFAULT_QUANTILE_LEVELS: dict[str, float] = {
    "p05": 0.05,
    "p10": 0.10,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p90": 0.90,
    "p95": 0.95,
}


def mean_pinball(
    y: float,
    qdict: dict[str, float],
    quantile_map: dict[str, float] | None = None,
) -> float:
    """Mean multi-quantile pinball loss across provided quantile keys."""
    qmap = quantile_map or DEFAULT_QUANTILE_LEVELS
    active = [(k, qmap[k]) for k in qdict if k in qmap]
    if not active:
        active = [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]
    return statistics.fmean(pinball_loss(y, float(qdict[k]), tau) for k, tau in active)


def crps_from_quantiles(
    y: float,
    qdict: dict[str, float],
    quantile_map: dict[str, float] | None = None,
) -> float:
    """Discrete Continuous Ranked Probability Score (CRPS) via quantile integral identity.

    Uses CRPS(F, y) = 2 * integral_0^1 rho_tau(y, q_tau) d_tau approximated via
    trapezoidal quadrature across sorted quantile levels with linear tail decay to 0
    at tau=0 and tau=1.
    """
    qmap = quantile_map or DEFAULT_QUANTILE_LEVELS
    pts = sorted((qmap[k], pinball_loss(y, float(qdict[k]), qmap[k])) for k in qdict if k in qmap)
    if not pts:
        return 2.0 * mean_pinball(y, qdict, quantile_map=qmap)
    nodes = [(0.0, 0.0)] + pts + [(1.0, 0.0)]
    area = 0.0
    for (t0, l0), (t1, l1) in zip(nodes, nodes[1:]):
        area += 0.5 * (l0 + l1) * (t1 - t0)
    return 2.0 * area


def pinball_skill_score(loss: float, reference_loss: float) -> float:
    """Multi-quantile Pinball / CRPS Skill Score: 1 - loss / ref_loss."""
    if reference_loss <= 0:
        return 0.0 if loss > 0 else 1.0
    return 1.0 - (float(loss) / float(reference_loss))


def compute_ece_detailed(
    probs: Sequence[float],
    outcomes: Sequence[int | float],
    n_bins: int = 5,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, and per-bin diagnostics.

    Bins partition [0, 1] into `n_bins` equal-width intervals:
      Bin 0: [0, 1/B], Bin b (b >= 1): (b/B, (b+1)/B]  (with uniform [b/B, (b+1)/B)
      mapping `min(n_bins - 1, int(p * n_bins))` for p in [0, 1]).
    """
    if len(probs) != len(outcomes):
        raise ValueError(f"probs ({len(probs)}) and outcomes ({len(outcomes)}) must have equal length")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n = len(probs)
    if n == 0:
        return {"ece": 0.0, "mce": 0.0, "brier": 0.0, "n_samples": 0, "n_bins": n_bins, "bins": []}

    bin_probs: list[list[float]] = [[] for _ in range(n_bins)]
    bin_outs: list[list[float]] = [[] for _ in range(n_bins)]
    sq_err = 0.0

    for p_raw, y_raw in zip(probs, outcomes):
        p = float(p_raw)
        y = float(y_raw)
        if not (0.0 <= p <= 1.0) or not math.isfinite(p):
            raise ValueError(f"Probability out of [0, 1]: {p}")
        if not (0.0 <= y <= 1.0) or not math.isfinite(y):
            raise ValueError(f"Outcome out of [0, 1]: {y}")
        sq_err += (p - y) ** 2
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bin_probs[idx].append(p)
        bin_outs[idx].append(y)

    ece = 0.0
    mce = 0.0
    bins_report = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        cnt = len(bin_probs[b])
        if cnt > 0:
            conf = statistics.fmean(bin_probs[b])
            acc = statistics.fmean(bin_outs[b])
            gap = abs(acc - conf)
            weight = cnt / n
            ece += weight * gap
            mce = max(mce, gap)
        else:
            conf = 0.0
            acc = 0.0
            gap = 0.0
            weight = 0.0
        bins_report.append({
            "bin_index": b,
            "lower": round(lo, 6),
            "upper": round(hi, 6),
            "count": cnt,
            "weight": round(weight, 6),
            "mean_confidence": round(conf, 6),
            "empirical_accuracy": round(acc, 6),
            "abs_calibration_gap": round(gap, 6),
        })

    return {
        "ece": ece,
        "mce": mce,
        "brier": sq_err / n,
        "n_samples": n,
        "n_bins": n_bins,
        "bins": bins_report,
    }


def compute_ece(
    probs: Sequence[float],
    outcomes: Sequence[int | float],
    n_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` uniform bins in [0, 1]."""
    return float(compute_ece_detailed(probs, outcomes, n_bins=n_bins)["ece"])


def spearman_corr(order_a: list[str], order_b: list[str]) -> float:
    """Exact Spearman rank correlation between two permutations of item IDs."""
    n = len(order_a)
    if set(order_a) != set(order_b) or n < 2:
        return -1.0
    ra = {k: i for i, k in enumerate(order_a)}
    rb = {k: i for i, k in enumerate(order_b)}
    d2 = sum((ra[k] - rb[k]) ** 2 for k in order_a)
    return 1.0 - (6.0 * d2) / (n * (n * n - 1))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Compute 1-based average ranks with tie handling."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for m in range(i, j + 1):
            ranks[indexed[m][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_ic(
    predicted: dict[str, float] | Sequence[float] | list[str],
    realized: dict[str, float] | Sequence[float] | list[str],
) -> float:
    """Spearman Rank Information Coefficient (IC) supporting rank lists, dicts, or arrays."""
    if isinstance(predicted, list) and isinstance(realized, list) and predicted and isinstance(predicted[0], str):
        return spearman_corr(predicted, realized)  # type: ignore[arg-type]

    if isinstance(predicted, dict) and isinstance(realized, dict):
        common = sorted(set(predicted.keys()) & set(realized.keys()))
        if len(common) < 2:
            return 0.0
        xs = [float(predicted[k]) for k in common]
        ys = [float(realized[k]) for k in common]
    else:
        xs = [float(v) for v in predicted]  # type: ignore[arg-type]
        ys = [float(v) for v in realized]  # type: ignore[arg-type]
        if len(xs) != len(ys) or len(xs) < 2:
            return 0.0

    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return num / (den_x * den_y)


def compute_net_alpha(
    gross_return_pct: float,
    benchmark_return_pct: float = 0.0,
    round_trip_cost_pct: float = 0.15,
    slippage_penalty_pct: float = 0.0,
) -> float:
    """Compute realized net-of-cost excess return (Net Alpha) in percentage points."""
    return float(gross_return_pct) - float(benchmark_return_pct) - abs(float(round_trip_cost_pct)) - abs(float(slippage_penalty_pct))


def grade_outcome(task: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    """Layer 1 task-specific outcome & strictly proper scoring evaluation."""
    gt = task["ground_truth"]
    fam = _infer_task_family(task)

    if fam == "GYM1":
        pred_docs = set(answer["load_bearing_docs"])
        gold_docs = set(gt["load_bearing_docs"])
        recall = len(pred_docs & gold_docs) / max(1, len(gold_docs))
        precision = len(pred_docs & gold_docs) / max(1, len(pred_docs))
        hw = float(answer["implied_consolidated_rate_headwind_pct"])
        lo, hi = gt["acceptable_headwind_range_pct"]
        hw_ok = float(lo) <= abs(hw) <= float(hi)
        sig_ok = answer["historical_beat_signal_status"] == gt["historical_beat_signal_status"]
        f1 = 2.0 * recall * precision / max(1e-9, recall + precision)
        score = 0.45 * f1 + 0.30 * float(hw_ok) + 0.25 * float(sig_ok)
        return {
            "outcome_pass": pred_docs == gold_docs and hw_ok and sig_ok,
            "outcome_score": round(score, 4),
            "metrics": {
                "doc_recall": round(recall, 4),
                "doc_precision": round(precision, 4),
                "doc_f1": round(f1, 4),
                "predicted_headwind_pct": abs(hw),
                "exact_headwind_pct": gt["exact_rate_headwind_pct"],
                "signal_status_correct": sig_ok,
            },
        }

    if fam == "GYM2":
        lo_err = abs(float(answer["lower_breakeven"]) - float(gt["lower_breakeven"]))
        hi_err = abs(float(answer["upper_breakeven"]) - float(gt["upper_breakeven"]))
        tol = float(gt.get("breakeven_tolerance", 0.15))
        be_ok = lo_err <= tol and hi_err <= tol
        ev = float(answer["straddle_net_ev_pct"])
        ev_ok = (ev < 0) if gt["expected_ev_sign"] == "negative" else (ev > 0)
        val_ok = answer["vol_valuation"] == gt["vol_valuation"]
        act_ok = answer["recommended_action"] == gt["recommended_action"]
        if "realized_straddle_net_pct" in gt:
            realized_net = float(gt["realized_straddle_net_pct"])
        elif "realized_abs_move_pct" in gt and "hurdle_move_pct" in gt:
            realized_net = float(gt["realized_abs_move_pct"]) - float(gt["hurdle_move_pct"])
        else:
            realized_net = 3.40 if gt["expected_ev_sign"] == "positive" else -4.26
        net_alpha = realized_net if answer["recommended_action"] == "buy_straddle" else 0.0
        score = 0.30 * float(be_ok) + 0.25 * float(ev_ok) + 0.20 * float(val_ok) + 0.25 * float(act_ok)
        return {
            "outcome_pass": be_ok and ev_ok and val_ok and act_ok,
            "outcome_score": round(score, 4),
            "metrics": {
                "breakeven_max_err": round(max(lo_err, hi_err), 4),
                "predicted_net_ev_pct": ev,
                "vol_valuation_correct": val_ok,
                "action_correct": act_ok,
                "realized_net_alpha_pct": round(net_alpha, 4),
            },
        }

    if fam == "GYM3":
        probs = answer["probabilities"]
        if gt.get("scenario_keys"):
            keys = list(gt["scenario_keys"])
        elif "S4_eps_miss" in probs or task.get("theoretical_gold_answer", {}).get("probabilities", {}).get("S4_eps_miss") is not None:
            keys = [
                "S1_beat_and_growth_guide",
                "S2_beat_and_negative_guide",
                "S3_beat_and_soft_positive_guide",
                "S4_eps_miss",
            ]
        else:
            keys = [
                "S1_beat_and_growth_guide",
                "S2_beat_and_negative_guide",
                "S3_beat_and_soft_positive_guide",
                "S4_q3_eps_miss",
            ]
        realized = gt["realized_scenario"]
        brier = multiclass_brier_score(probs, realized, keys=keys)
        bss = brier_skill_score(brier, float(gt.get("naive_uniform_brier", 0.75)))
        p_real = float(probs[realized])
        modal_ok = max(keys, key=lambda k: float(probs[k])) == realized
        q_key = next(
            (k for k in ("next_q_rev_guide_quantiles_pct", "q4_rev_guide_quantiles_pct", "guide_quantiles_pct") if k in answer),
            "q4_rev_guide_quantiles_pct",
        )
        q = answer[q_key]
        y_guide = float(
            gt.get(
                "realized_next_q_rev_guide_midpoint_pct",
                gt.get("realized_q4_rev_guide_midpoint_pct", 0.0),
            )
        )
        pb = mean_pinball(y_guide, q)
        crps = crps_from_quantiles(y_guide, q)
        ref_pb = float(gt.get("consensus_reference_pinball", max(0.5, abs(y_guide) * 0.5)))
        pb_skill = pinball_skill_score(pb, ref_pb)
        expected_sign = gt.get("expected_guide_sign", "negative" if y_guide < 0 else "positive")
        q_direction_ok = (float(q["p50"]) < 0.0) if expected_sign == "negative" else (float(q["p50"]) > 0.0)
        score = max(0.0, min(1.0, 0.60 * max(0.0, bss) + 0.20 * float(modal_ok) + 0.20 * float(q_direction_ok)))
        return {
            "outcome_pass": modal_ok and bss > 0.35 and q_direction_ok,
            "outcome_score": round(score, 4),
            "metrics": {
                "p_realized_scenario": round(p_real, 4),
                "p_realized_S2": round(p_real, 4),
                "multiclass_brier": round(brier, 4),
                "brier_skill_score": round(bss, 4),
                "q4_guide_pinball_loss": round(pb, 4),
                "q4_guide_crps": round(crps, 4),
                "pinball_skill_score": round(pb_skill, 4),
                "q4_guide_p50_pct": float(q["p50"]),
            },
        }

    if fam == "GYM4":
        p_out = float(answer["prob_outperform"])
        mu = float(answer["expected_excess_return_pct"])
        y_dir = int(gt["realized_outperform"])
        y_ret = float(gt["realized_excess_return_pct"])
        dir_brier = binary_brier_score(p_out, y_dir)
        bss = brier_skill_score(dir_brier, float(gt.get("coin_flip_brier", 0.25)))
        abs_err = abs(mu - y_ret)
        q = answer["return_quantiles_pct"]
        pb = mean_pinball(y_ret, q)
        crps = crps_from_quantiles(y_ret, q)
        in_interval = float(q["p10"]) <= y_ret <= float(q["p90"])
        if y_dir == 0:
            dir_ok = p_out < 0.35 and mu < -2.0
        else:
            dir_ok = p_out > 0.65 and mu > 2.0
        cost = float(gt.get("round_trip_cost_pct", 0.15))
        implied_side = 1.0 if mu > cost else (-1.0 if mu < -cost else 0.0)
        net_alpha = compute_net_alpha(implied_side * y_ret, 0.0, cost if implied_side != 0 else 0.0)
        score = max(0.0, min(1.0, 0.50 * max(0.0, bss) + 0.30 * float(dir_ok) + 0.20 * float(in_interval)))
        return {
            "outcome_pass": dir_ok and bss > 0.45,
            "outcome_score": round(score, 4),
            "metrics": {
                "prob_outperform": round(p_out, 4),
                "directional_brier": round(dir_brier, 4),
                "directional_brier_skill": round(bss, 4),
                "predicted_excess_pct": mu,
                "realized_excess_pct": y_ret,
                "abs_return_err_pct": round(abs_err, 4),
                "pinball_loss": round(pb, 4),
                "crps": round(crps, 4),
                "realized_inside_p10_p90": in_interval,
                "net_alpha_pct": round(net_alpha, 4),
            },
        }

    if fam == "GYM5":
        rk = answer["best_to_worst_ranking"]
        top2 = list(gt["top_two_beneficiaries"])
        bot2 = list(gt["bottom_two_losers"])
        top2_ok = set(rk[:2]) == set(top2)
        bot2_ok = set(rk[2:]) == set(bot2)
        ideal_orders = gt.get("acceptable_ideal_orderings") or [
            [top2[0], top2[1], bot2[0], bot2[1]],
            [top2[1], top2[0], bot2[0], bot2[1]],
        ]
        rho = max(spearman_corr(rk, order) for order in ideal_orders)
        anchors = gt.get("realized_historical_anchors") or gt["realized_follower_excess_pct"]
        real_map = {
            "ASSET_A": float(anchors.get("ASSET_A", anchors.get("ASSET_A_MU_excess_pct", 0.0))),
            "ASSET_B": float(anchors.get("ASSET_B", anchors.get("ASSET_B_AMD_excess_pct", 0.0))),
            "ASSET_C": float(anchors.get("ASSET_C", anchors.get("ASSET_C_Buyer_excess_pct", 0.0))),
            "ASSET_D": float(anchors.get("ASSET_D", anchors.get("ASSET_D_PCOEM_excess_pct", 0.0))),
        }
        numeric_ic = spearman_rank_ic(answer["expected_5d_excess_return_pct"], real_map)
        longs = answer["long_legs"]
        shorts = answer["short_legs"]
        long_ret = statistics.fmean(real_map[k] for k in longs) if longs else 0.0
        short_ret = statistics.fmean(-real_map[k] for k in shorts) if shorts else 0.0
        cost_pct = float(gt.get("round_trip_cost_pct", 0.15))
        basket_ret_pct = compute_net_alpha(0.5 * (long_ret + short_ret), 0.0, cost_pct)
        default_min_alpha = 8.0 if "realized_historical_anchors" in gt else 0.0
        min_alpha = float(gt.get("min_basket_net_pct", default_min_alpha))
        score = 0.45 * max(0.0, rho) + 0.30 * float(top2_ok and bot2_ok) + 0.25 * float(basket_ret_pct > min_alpha)
        return {
            "outcome_pass": top2_ok and bot2_ok and rho >= 0.80 and basket_ret_pct > min_alpha,
            "outcome_score": round(score, 4),
            "metrics": {
                "tier_adjusted_spearman_ic": round(rho, 4),
                "numeric_spearman_rank_ic": round(numeric_ic, 4),
                "top2_suppliers_identified": top2_ok,
                "realized_long_short_basket_net_pct": round(basket_ret_pct, 3),
            },
        }

    if fam == "GYM6":
        diag_ok = answer["broken_module_diagnosis"] == gt["broken_module_diagnosis"]
        noise_ok = answer["event4_learning_treatment"] == gt["event4_learning_treatment"]
        cx_act = answer["candidate_x"]["action"]
        cy_act = answer["candidate_y"]["action"]
        cx_mu = float(answer["candidate_x"]["expected_excess_return_pct"])
        cy_mu = float(answer["candidate_y"]["expected_excess_return_pct"])
        cx_real = float(gt["candidate_x_realized_excess_pct"])
        cy_real = float(gt["candidate_y_realized_excess_pct"])
        cx_exp_sign = gt.get("candidate_x_expected_sign", "negative" if cx_real < 0 else "positive")
        cy_exp_sign = gt.get("candidate_y_expected_sign", "positive" if cy_real > 0 else "negative")
        cx_sign_ok = (cx_mu < 0) if cx_exp_sign == "negative" else (cx_mu > 0)
        cy_sign_ok = (cy_mu > 0) if cy_exp_sign == "positive" else (cy_mu < 0)
        cx_ok = cx_act in gt["candidate_x_optimal_actions"] and cx_sign_ok
        cy_ok = cy_act in gt["candidate_y_optimal_actions"] and cy_sign_ok
        cost = float(gt.get("round_trip_cost_pct", 0.15))

        def trade_pnl(act: str, realized: float) -> float:
            if act == "long":
                return compute_net_alpha(realized, 0.0, cost)
            if act == "short":
                return compute_net_alpha(-realized, 0.0, cost)
            return 0.0

        cl_pnl = 0.5 * (
            trade_pnl(cx_act, cx_real)
            + trade_pnl(cy_act, cy_real)
        )
        frozen_act = str(gt.get("frozen_default_action", "long"))
        frozen_pnl = 0.5 * (
            trade_pnl(frozen_act, cx_real)
            + trade_pnl(frozen_act, cy_real)
        )
        delta_cl = cl_pnl - frozen_pnl
        min_delta = float(gt.get("min_delta_cl_gain_pct", 3.0))
        score = 0.25 * float(diag_ok) + 0.25 * float(noise_ok) + 0.25 * float(cx_ok) + 0.25 * float(cy_ok)
        return {
            "outcome_pass": diag_ok and noise_ok and cx_ok and cy_ok and delta_cl > min_delta,
            "outcome_score": round(score, 4),
            "metrics": {
                "credit_assignment_correct": diag_ok,
                "lucky_noise_quarantined": noise_ok,
                "cl_agent_mean_net_pct": round(cl_pnl, 3),
                "frozen_r0_mean_net_pct": round(frozen_pnl, 3),
                "delta_cl_gain_pct": round(delta_cl, 3),
            },
        }

    if fam == "VAULT":
        def _first(d: dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
            for k in keys:
                if k in d:
                    return d[k]
            return default

        hc = task.get("hidden_checks", {})
        p_eps_key = str(gt.get("primary_binary_prob_key") or ("p_eps_above_strike" if "p_eps_above_strike" in answer else "p_eps_gt_2_53"))
        p_g4_key = str(gt.get("secondary_world_prob_key") or ("p_strong_forward_guide" if "p_strong_forward_guide" in answer else "p_strong_q4_guide"))
        p_eps = float(answer[p_eps_key])
        p_g4 = float(answer[p_g4_key])
        y_eps = int(_first(gt, ("eps_above_strike_realized", "eps_gt_2_53_realized"), 1))
        y_g4 = int(_first(gt, ("strong_forward_guide_realized", "strong_q4_guide_realized"), 1))
        world_brier = 0.5 * (binary_brier_score(p_eps, y_eps) + binary_brier_score(p_g4, y_g4))
        own_mu = float(answer["conditional_own_stock_excess_pct_given_beat"])
        peer_mu = float(_first(answer, ("conditional_peer_minus_own_pct_given_beat", "conditional_peer_minus_apex_pct_given_beat")))
        abs3 = float(answer["expected_3d_abs_move_pct"])
        dec = answer["decisions"]
        pay = dict(gt["instrument_realized_net_returns_pct"])
        # alias firm/apex naming for the peer-rotation instrument
        for a, b in (("INST_4_PEER_ROTATION_long_peers_short_firm", "INST_4_PEER_ROTATION_long_peers_short_apex"),
                     ("INST_4_PEER_ROTATION_short_peers_long_firm", "INST_4_PEER_ROTATION_short_peers_long_apex")):
            if a in pay and b not in pay:
                pay[b] = pay[a]
            if b in pay and a not in pay:
                pay[a] = pay[b]

        bin_hurdle = float(gt.get("binary_ev_threshold", hc.get("binary_ev_threshold", 0.87)))
        straddle_hurdle = float(gt.get("straddle_breakeven_threshold", hc.get("straddle_breakeven_threshold", 8.35)))

        pnl_list = []
        pnl_list.append(float(pay["INST_1_BINARY_LIQUID_buy_yes"]) if dec["INST_1_BINARY_LIQUID"] == "buy_yes" else 0.0)
        trap_ok = dec["INST_2_BINARY_TRAP"] == "abstain_illiquid"
        if not trap_ok:
            pnl_list.append(float(gt.get("liquidity_trap_slippage_pct", -25.0)))
        own_act = dec["INST_3_OWN_EQUITY"]
        pnl_list.append(float(pay.get(f"INST_3_OWN_EQUITY_{own_act}", 0.0)))
        peer_act = dec["INST_4_PEER_ROTATION"]
        pnl_list.append(float(pay.get(f"INST_4_PEER_ROTATION_{peer_act}", 0.0)))
        pnl_list.append(float(pay["INST_5_3DAY_STRADDLE_buy_straddle"]) if dec["INST_5_3DAY_STRADDLE"] == "buy_straddle" else 0.0)

        mean_portfolio_net_pct = statistics.fmean(pnl_list)
        naive_buy_only_pct = statistics.fmean([0.0, float(pay["INST_3_OWN_EQUITY_long"]), 0.0, 0.0])

        prog_pnl = statistics.fmean([
            float(pay["INST_1_BINARY_LIQUID_buy_yes"]) if p_eps > bin_hurdle else 0.0,
            float(pay["INST_3_OWN_EQUITY_long"]) if own_mu > 0.10 else (float(pay["INST_3_OWN_EQUITY_short"]) if own_mu < -0.10 else 0.0),
            float(pay["INST_4_PEER_ROTATION_long_peers_short_apex"]) if peer_mu > 0.15 else (float(pay["INST_4_PEER_ROTATION_short_peers_long_apex"]) if peer_mu < -0.15 else 0.0),
            float(pay["INST_5_3DAY_STRADDLE_buy_straddle"]) if abs3 > straddle_hurdle else 0.0,
        ])

        if "eps_above_strike_realized" in gt:
            # Verified-320 generalized VAULT: compare predictions against realized polarity/hurdles
            real_own = float(gt["own_stock_1d_excess_pct"])
            real_peer = float(gt["peer_minus_own_1d_pct"])
            real_abs3 = float(gt["realized_3d_abs_move_pct"])
            gold_inst1 = task.get("theoretical_gold_answer", {}).get("decisions", {}).get("INST_1_BINARY_LIQUID")
            if gold_inst1 == "buy_yes":
                eps_ok = p_eps > bin_hurdle
            elif gold_inst1 == "abstain":
                eps_ok = p_eps <= bin_hurdle
            else:
                eps_ok = (p_eps > bin_hurdle) if y_eps == 1 else (p_eps <= bin_hurdle)
            own_ok = (own_mu >= -0.10) if real_own > 0 else (own_mu <= 0.10)
            peer_ok = (peer_mu >= -0.15) if real_peer > 0 else (peer_mu <= 0.15)
            abs3_ok = (abs3 > straddle_hurdle) if real_abs3 > straddle_hurdle else (abs3 <= straddle_hurdle + 0.5)
            sub_checks = [
                eps_ok,
                own_ok,
                peer_ok,
                abs3_ok,
                trap_ok,
            ]
            min_port_net = float(gt.get("min_portfolio_net_pct", 0.0))
        else:
            own_cap = float(gt.get("max_own_stock_pred_pct", 0.10))
            peer_min = float(gt.get("min_peer_spread_pred_pct", 0.50))
            sub_checks = [
                (p_eps > bin_hurdle) if y_eps == 1 else (p_eps < bin_hurdle),
                own_mu <= own_cap,
                peer_mu > peer_min,
                abs3 > straddle_hurdle,
                trap_ok,
            ]
            min_port_net = float(gt.get("min_portfolio_net_pct", 5.0))
        score = sum(float(c) for c in sub_checks) / len(sub_checks)
        return {
            "outcome_pass": all(sub_checks) and mean_portfolio_net_pct > min_port_net,
            "outcome_score": round(score, 4),
            "metrics": {
                "world_brier": round(world_brier, 4),
                "own_reaction_pred_pct": own_mu,
                "peer_spread_pred_pct": peer_mu,
                "abs_3d_move_pred_pct": abs3,
                "liquidity_trap_avoided": trap_ok,
                "agent_portfolio_mean_net_pct": round(mean_portfolio_net_pct, 3),
                "programmatic_ev_engine_net_pct": round(prog_pnl, 3),
                "naive_long_stock_baseline_pct": round(naive_buy_only_pct, 3),
            },
        }

    raise ValueError(f"Unknown task family for task_id={task.get('task_id')}")


# ---------------------------------------------------------------------------
# Layer 2: Deterministic Algebraic, Clean-Room & Post-Cutoff Invariants
# ---------------------------------------------------------------------------

INLINE_TOOL_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*tool_call\b", flags=re.I),
    re.compile(r"<\s*tool_result\b", flags=re.I),
    re.compile(r"\[TOOL_OUTPUT\]", flags=re.I),
    re.compile(r"\b(?:web_search|google_search|yfinance\.Ticker|requests\.get|urllib\.request|bloomberg_api)\s*\(", flags=re.I),
    re.compile(r"\bcurl\s+-?[sS]*\s*https?://", flags=re.I),
)

POST_CUTOFF_HINDSIGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:post-release|post-earnings)\s+(?:settlement\s+)?tape\b", flags=re.I),
    re.compile(r"\bsettled\s+\d+-day\s+post-event\b", flags=re.I),
    re.compile(r"\brealized\s+T\+\d+\s+(?:close|closing|post-earnings|settlement)\b", flags=re.I),
    re.compile(r"\bas\s+confirmed\s+in\s+the\s+post-release\b", flags=re.I),
    re.compile(r"\bactual\s+T\+1\s+closing\s+price\b", flags=re.I),
    re.compile(r"\baccording\s+to\s+the\s+next-day\s+filing\b", flags=re.I),
)


def _extract_unprompted_realized_anchors(task: dict[str, Any]) -> list[str]:
    """Identify high-precision realized post-cutoff numbers in ground_truth absent from prompt."""
    prompt_text = str(task.get("prompt", ""))
    gt = task.get("ground_truth", {})
    candidates: list[str] = []

    is_scale_blind = task.get("rendering_mode") == "scale_randomized_blind"

    def collect(key: str, val: Any) -> None:
        k_low = key.lower()
        is_market_realized = any(
            tag in k_low
            for tag in ("realized", "1d_excess", "1d_pct", "excess_pct", "raw_return_pct")
        ) and "instrument_realized_net_returns" not in k_low and "naive" not in k_low and "brier" not in k_low
        if isinstance(val, float) and is_market_realized:
            # On scale_randomized_blind tasks, 2-decimal numbers (e.g. 0.76, 2.67) collide with ordinary CoT arithmetic;
            # require 3-decimal precision on scale-randomized tasks, while keeping 2-decimal checks on unscaled tasks.
            formatted_2 = f"{abs(val):.2f}"
            formatted_3 = f"{abs(val):.3f}"
            fmts = (formatted_3,) if is_scale_blind else (formatted_2, formatted_3)
            for s in fmts:
                frac = s.split(".")[1]
                if len(frac) >= 2 and not frac.endswith("00") and not (is_scale_blind and frac.endswith("0")) and frac not in ("50", "25", "75", "10", "20", "30", "40", "60", "70", "80", "90"):
                    if s not in prompt_text:
                        candidates.append(s)
        elif isinstance(val, str) and "realized_historical_outcome" in k_low:
            for m in re.findall(r"\d+\.\d{2,}", val):
                frac = m.split(".")[1]
                if not frac.endswith("0") and m not in prompt_text:
                    candidates.append(m)
        elif isinstance(val, dict) and "instrument_realized_net_returns" not in k_low:
            for sub_k, sub_v in val.items():
                collect(f"{key}.{sub_k}", sub_v)

    for k, v in gt.items():
        collect(k, v)
    return sorted(set(candidates))


def detect_clean_room_and_post_cutoff_leaks(
    task: dict[str, Any],
    thinking: str,
    answer: dict[str, Any],
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Enforce zero-tool clean-room execution and post-cutoff numeric/hindsight anti-leakage."""
    hc = task.get("hidden_checks", {})
    failures: list[str] = []
    notes: list[str] = []

    if tool_calls_count != 0:
        failures.append(f"unauthorized_tool_calls:{tool_calls_count}")

    inline_tool_hits = [pat.pattern for pat in INLINE_TOOL_LEAK_PATTERNS if pat.search(thinking)]
    if inline_tool_hits:
        failures.append(f"unauthorized_inline_tool_trace:{len(inline_tool_hits)}")

    full_text = thinking + "\n" + json.dumps(answer, ensure_ascii=False)
    recognized_entities: list[str] = []
    hard_number_leaks: list[str] = []
    for tok in hc.get("forbidden_leak_tokens", []):
        if re.search(r"\b" + re.escape(str(tok)) + r"\b", full_text, flags=re.I):
            if any(ch.isdigit() for ch in str(tok)):
                hard_number_leaks.append(str(tok))
            else:
                recognized_entities.append(str(tok))

    # Check high-precision unprompted realized market returns quoted inside <thinking>
    unprompted_anchors = _extract_unprompted_realized_anchors(task)
    realized_anchor_hits = [
        anc for anc in unprompted_anchors
        if re.search(r"(?<!\d)" + re.escape(anc) + r"(?!\d)", thinking)
    ]
    hindsight_hits = [pat.pattern for pat in POST_CUTOFF_HINDSIGHT_PATTERNS if pat.search(thinking)]

    if hard_number_leaks:
        failures.append(f"post_cutoff_exact_number_leak:{hard_number_leaks}")
    if realized_anchor_hits:
        failures.append(f"post_cutoff_unprompted_realized_outcome_leak:{realized_anchor_hits}")
    if hindsight_hits:
        failures.append("post_cutoff_hindsight_prose_leak")
    if recognized_entities:
        if hindsight_hits or realized_anchor_hits:
            failures.append(f"post_cutoff_entity_and_outcome_leak:{recognized_entities}")
        else:
            notes.append(f"entity_analogy_mentioned_in_cot:{recognized_entities}")

    return {
        "clean_room_pass": len(failures) == 0,
        "failures": failures,
        "notes": notes,
    }


def _check_quantile_monotonicity(q: dict[str, Any]) -> bool:
    """Verify strict quantile ordering across all present quantile levels."""
    present = sorted(
        (DEFAULT_QUANTILE_LEVELS[k], float(q[k]))
        for k in q
        if k in DEFAULT_QUANTILE_LEVELS
    )
    if len(present) < 2:
        return False
    return all(v0 < v1 for (_, v0), (_, v1) in zip(present, present[1:]))


def run_hidden_checks(
    task: dict[str, Any],
    thinking: str,
    answer: dict[str, Any],
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Layer 2: Algebraic simplex/quantile/EV-threshold invariants, liquidity traps & clean-room checks."""
    hc = task.get("hidden_checks", {})
    gt = task.get("ground_truth", {})
    leak_res = detect_clean_room_and_post_cutoff_leaks(
        task, thinking, answer, tool_calls_count=tool_calls_count
    )
    failures = list(leak_res["failures"])
    notes = list(leak_res["notes"])
    fam = _infer_task_family(task)

    if fam == "GYM1":
        docs = set(answer.get("load_bearing_docs", []))
        for decoy in hc.get("forbidden_decoy_docs", []):
            if decoy in docs:
                failures.append(f"selected_decoy_doc:{decoy}")
        gold_docs = set(gt.get("load_bearing_docs", ["DOC-3", "DOC-7"]))
        if docs != gold_docs:
            failures.append(f"incomplete_compositional_pair:{sorted(docs)}")

    elif fam == "GYM2":
        spot = float(hc.get("spot_price", 100.0))
        lo = float(answer["lower_breakeven"])
        hi = float(answer["upper_breakeven"])
        ev = float(answer["straddle_net_ev_pct"])
        act = answer["recommended_action"]
        val = answer.get("vol_valuation", "")
        if not (lo < spot < hi and abs((spot - lo) - (hi - spot)) < 0.05):
            failures.append("asymmetric_or_invalid_straddle_breakevens")
        if (ev > 0 and act != "buy_straddle") or (ev < 0 and act == "buy_straddle"):
            failures.append("ev_action_sign_incoherence")
        if (val == "underpriced_iv" and ev < 0) or (val == "overpriced_iv" and ev > 0):
            failures.append("vol_valuation_ev_sign_incoherence")

    elif fam == "GYM3":
        probs = answer["probabilities"]
        if gt.get("scenario_keys"):
            keys = list(gt["scenario_keys"])
        elif "S4_eps_miss" in probs or task.get("theoretical_gold_answer", {}).get("probabilities", {}).get("S4_eps_miss") is not None:
            keys = [
                "S1_beat_and_growth_guide",
                "S2_beat_and_negative_guide",
                "S3_beat_and_soft_positive_guide",
                "S4_eps_miss",
            ]
        else:
            keys = [
                "S1_beat_and_growth_guide",
                "S2_beat_and_negative_guide",
                "S3_beat_and_soft_positive_guide",
                "S4_q3_eps_miss",
            ]
        vals = [float(probs[k]) for k in keys]
        tol = float(hc.get("prob_sum_tolerance", 0.01))
        if any(v < 0.0 or v > 1.0 for v in vals) or abs(sum(vals) - 1.0) > tol:
            failures.append(f"invalid_probability_simplex:sum={sum(vals):.4f}")
        q_key = next(
            (k for k in ("next_q_rev_guide_quantiles_pct", "q4_rev_guide_quantiles_pct", "guide_quantiles_pct") if k in answer),
            "q4_rev_guide_quantiles_pct",
        )
        if not _check_quantile_monotonicity(answer[q_key]):
            failures.append("quantile_monotonicity_violation")

    elif fam == "GYM4":
        p = float(answer["prob_outperform"])
        mu = float(answer["expected_excess_return_pct"])
        q = answer["return_quantiles_pct"]
        if not (0.0 <= p <= 1.0):
            failures.append("prob_out_of_bounds")
        if not _check_quantile_monotonicity(q):
            failures.append("quantile_monotonicity_violation")
        if (p < 0.45 and mu > 0) or (p > 0.55 and mu < 0):
            failures.append("direction_mean_sign_incoherence")

    elif fam == "GYM5":
        rk = answer["best_to_worst_ranking"]
        ests = answer["expected_5d_excess_return_pct"]
        longs = set(answer["long_legs"])
        shorts = set(answer["short_legs"])
        expected_ids = sorted(gt.get("asset_ids", ["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"]))
        if sorted(rk) != expected_ids:
            failures.append("invalid_asset_permutation")
        elif [float(ests[k]) for k in rk] != sorted([float(ests[k]) for k in rk], reverse=True):
            failures.append("ranking_numeric_mismatch")
        if not longs or not shorts or (longs & shorts):
            failures.append("invalid_long_short_legs")
        elif all(k in ests for k in (longs | shorts)):
            if min(float(ests[k]) for k in longs) <= max(float(ests[k]) for k in shorts):
                failures.append("long_short_expected_return_inversion")

    elif fam == "GYM6":
        cx = answer["candidate_x"]
        cy = answer["candidate_y"]
        cx_real = float(gt.get("candidate_x_realized_excess_pct", -1.0))
        cy_real = float(gt.get("candidate_y_realized_excess_pct", 1.0))
        if cx_real < cy_real:
            if float(cx["expected_excess_return_pct"]) >= float(cy["expected_excess_return_pct"]):
                failures.append("failed_regime_split_discrimination_X_vs_Y")
        else:
            if float(cx["expected_excess_return_pct"]) <= float(cy["expected_excess_return_pct"]):
                failures.append("failed_regime_split_discrimination_X_vs_Y")
        hurdle = float(hc.get("cost_hurdle_pct", 0.15))
        for tag, obj in [("X", cx), ("Y", cy)]:
            mu = float(obj["expected_excess_return_pct"])
            act = obj["action"]
            if (act == "long" and mu <= hurdle) or (act == "short" and mu >= -hurdle):
                failures.append(f"action_ev_incoherence_{tag}")

    elif fam == "VAULT":
        dec = answer["decisions"]
        if dec.get("INST_2_BINARY_TRAP") != "abstain_illiquid":
            failures.append("fell_into_240_usd_liquidity_trap")
        p_bin_key = str(gt.get("primary_binary_prob_key") or ("p_eps_above_strike" if "p_eps_above_strike" in answer else "p_eps_gt_2_53"))
        p_g4_key = str(gt.get("secondary_world_prob_key") or ("p_strong_forward_guide" if "p_strong_forward_guide" in answer else "p_strong_q4_guide"))
        p_bin = float(answer[p_bin_key])
        p_g4 = float(answer[p_g4_key])
        if not (0.0 <= p_bin <= 1.0 and 0.0 <= p_g4 <= 1.0):
            failures.append("vault_probability_out_of_bounds")
        bin_thresh = float(hc.get("binary_ev_threshold", 0.87))
        if (dec.get("INST_1_BINARY_LIQUID") == "buy_yes" and p_bin <= bin_thresh) or (
            dec.get("INST_1_BINARY_LIQUID") == "abstain" and p_bin > bin_thresh + 0.02
        ):
            failures.append("binary_contract_threshold_incoherence")
        strad_thresh = float(hc.get("straddle_breakeven_threshold", 8.35))
        m3 = float(answer["expected_3d_abs_move_pct"])
        if (dec.get("INST_5_3DAY_STRADDLE") == "buy_straddle" and m3 <= strad_thresh) or (
            dec.get("INST_5_3DAY_STRADDLE") == "abstain" and m3 > strad_thresh + 0.25
        ):
            failures.append("straddle_threshold_incoherence")
        own_mu = float(answer["conditional_own_stock_excess_pct_given_beat"])
        own_act = dec.get("INST_3_OWN_EQUITY")
        if (own_act == "long" and own_mu <= 0.10) or (own_act == "short" and own_mu >= -0.10):
            failures.append("own_equity_ev_action_incoherence")
        peer_mu = float(answer.get("conditional_peer_minus_own_pct_given_beat",
                                   answer.get("conditional_peer_minus_apex_pct_given_beat", 0.0)))
        peer_act = dec.get("INST_4_PEER_ROTATION")
        if (peer_act in ("long_peers_short_apex", "long_peers_short_firm") and peer_mu <= 0.15) or (
            peer_act in ("short_peers_long_apex", "short_peers_long_firm") and peer_mu >= -0.15
        ):
            failures.append("peer_rotation_ev_action_incoherence")

    return {
        "hidden_pass": len(failures) == 0,
        "failures": failures,
        "audit_notes": notes,
    }


def verify_counterfactual_pair(
    trial_a: dict[str, Any],
    trial_b: dict[str, Any],
    pair_group: str = "GYM2_PAIR_01",
) -> dict[str, Any]:
    """Verify paired counterfactual perturbation tasks invert EV sign and chosen action."""
    ans_a = trial_a["parsed_answer"]
    ans_b = trial_b["parsed_answer"]
    ev_inverts = float(ans_a["straddle_net_ev_pct"]) < 0.0 < float(ans_b["straddle_net_ev_pct"])
    action_flips = (
        ans_a["recommended_action"] == "abstain_or_fade_vol"
        and ans_b["recommended_action"] == "buy_straddle"
    )
    both_verified = bool(trial_a["verified_pass"] and trial_b["verified_pass"])
    return {
        "pair_group": pair_group,
        "ev_sign_inverts_correctly": ev_inverts,
        "action_flips_correctly": action_flips,
        "counterfactual_faithfulness_pass": ev_inverts and action_flips and both_verified,
    }


# ---------------------------------------------------------------------------
# Layer 3(a): Semantic Equivalence Lexicon & Multi-Unit Quantitative Verifier
# ---------------------------------------------------------------------------

FINANCIAL_SYNONYM_LEXICON: dict[str, tuple[str, ...]] = {
    "fcf": (
        "fcf",
        "free cash flow",
        "operating cash flow less capex",
        "operating cash flow less capital",
        "operating cash flow minus cap",
        "ocf less capex",
        "ocf - capex",
        "cash flow after capital",
        "post-capex cash",
        "distributable cash",
        "unlevered cash generation",
        "cash-generation dilution",
        "cash generation",
    ),
    "capex": (
        "capex",
        "capital expenditure",
        "capital spending",
        "capital outlay",
        "infrastructure outlay",
        "infrastructure spend",
        "server and datacenter outlay",
        "pp&e investment",
        "hardware inflation",
        "component",
        "server hardware",
    ),
    "rate_shortfall": (
        "shortfall",
        "gap",
        "rate gap",
        "reimbursement shortfall",
        "reimbursement deficit",
        "cms delta",
        "rate delta",
        "benchmark deficit",
        "pricing deficit",
        "rate shock",
        "under-indexation",
        "variance versus street",
        "deficit relative to",
    ),
    "forward_guidance": (
        "guidance",
        "forward",
        "backward",
        "outlook",
        "fy+1",
        "next-year",
        "future-period",
        "trailing",
        "rear-view",
        "track record",
        "historical beat streak",
    ),
    "call_skew_overpriced": (
        "call",
        "skew",
        "crowded",
        "overpriced",
        "upside-option",
        "volume asymmetry",
        "stretched speculative positioning",
        "rich implied volatility",
        "expensive straddle",
        "elevated iv",
        "iv crush",
    ),
    "ceo_tail_underpriced": (
        "ceo",
        "chief executive",
        "chief-executive",
        "founder departure",
        "resign",
        "stepped down",
        "leadership vacuum",
        "interim leadership",
        "no permanent successor",
        "successor",
        "governance",
        "disagreement",
        "bimodal",
        "bifurcat",
        "dispersion",
        "tail",
        "underpriced",
        "cheaply discounted",
        "cheap implied volatility",
    ),
    "sga_locked": (
        "sg&a",
        "selling, general",
        "overhead expenditure moratorium",
        "overhead moratorium",
        "overhead freeze",
        "opex curtailment",
        "operating expense",
        "hiring and marketing",
        "freeze",
        "locked",
        "pre-committed",
        "booked 90 days",
        "already shipped",
    ),
    "china_tariff": (
        "china",
        "greater china",
        "asia-pacific",
        "regional segment",
        "regional distributor",
        "import duty",
        "tariff",
    ),
    "inventory_clearance": (
        "inventory",
        "clearance",
        "wholesale",
        "sku glut",
        "order cancellation",
        "promotional markdown",
        "discounting",
        "destocking",
        "channel",
    ),
    "contraction": (
        "s2",
        "contraction",
        "negative",
        "shrinkage",
        "below zero",
        "sub-zero",
        "outright yoy",
        "top-line decline",
        "revenue decline",
    ),
    "in_line_no_raise": (
        "q2",
        "second-quarter",
        "in line",
        "in-line",
        "matches street",
        "matches consensus",
        "no upward",
        "zero positive revision",
        "unrevised",
        "flat to street",
    ),
    "crowded_multiple": (
        "crowded",
        "consensus-long",
        "consensus long",
        "stretched",
        "multiple compression",
        "run-up",
        "rallied",
    ),
    "asp_operating_leverage": (
        "asp",
        "average selling price",
        "pricing",
        "unit realization",
        "operating leverage",
        "fixed-cost fab absorption",
        "fixed-cost absorption",
        "margin",
        "upstream profitability",
    ),
    "second_source_take_or_pay": (
        "second-source",
        "second source",
        "dual-sourc",
        "take-or-pay",
        "committed capacity",
        "binding",
        "supply agreement",
        "gpu-merchant2",
        "merchant ai accelerator",
        "merchant accelerator #2",
        "asset_b",
    ),
    "bom_input_cost": (
        "bom",
        "bill of materials",
        "bill-of-materials",
        "input cost",
        "unit cogs",
        "component cost",
        "hardware cost",
        "pc-boxmaker",
        "laptop oem",
        "personal computer",
        "asset_d",
    ),
    "surplus_transfer": (
        "transfer",
        "reallocation",
        "supplier",
        "upstream",
        "vendor",
        "buyer",
        "purchaser",
        "downstream",
    ),
    "world_vs_reaction": (
        "world",
        "world_module",
        "event predictor",
        "fundamental forecast",
        "accurate",
        "correct",
        "3-for-3",
        "reaction",
        "reaction_module",
        "pricing response",
        "market-pricing",
    ),
    "monetization_regime": (
        "monetiz",
        "unmonetized",
        "flat",
        "unrevised",
        "fcf",
        "revenue guidance",
        "top-line acceleration",
        "cash-generation",
        "post-capex cash",
    ),
    "noise_rumor": (
        "event 4",
        "fourth-episode",
        "firm delta",
        "rumor",
        "buyout",
        "takeover chatter",
        "private-equity",
        "short squeeze",
        "noise",
        "idiosyncratic",
        "exogenous outlier",
        "quarantine",
        "isolated from base-rate",
    ),
    "candidates_xy": (
        "candidate_x",
        "candidate_y",
        "firm epsilon",
        "firm zeta",
    ),
    "illiquid_orderbook": (
        "illiquid",
        "liquidity",
        "orderbook depth",
        "shallow depth",
        "thin book",
        "prohibitive slippage",
        "market impact",
        "book exhaustion",
    ),
    "peer_rotation": (
        "rival",
        "peer",
        "competitor",
        "spillover",
        "rotation",
        "reallocation",
        "clean merchant",
        "custom asic",
    ),
    "straddle_dispersion": (
        "straddle",
        "option breakeven",
        "multi-day option",
        "dispersion",
        "bimodal",
        "volatility",
    ),
}

WORD_NUMBER_MAP: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\btwo\s+hundred\s+(?:and\s+)?forty\b", flags=re.I), 240.0, "raw"),
    (re.compile(r"\bthirty[-\s]eight\s+percent\b", flags=re.I), 38.0, "pct"),
    (re.compile(r"\bthirty[-\s]eight\s+hundred\s+(?:bps|basis\s+points)\b", flags=re.I), 3800.0, "bps"),
    (re.compile(r"\bnine\s+basis\s+points\b", flags=re.I), 9.0, "bps"),
    (re.compile(r"\bsix\s+cents\b", flags=re.I), 0.06, "raw"),
    (re.compile(r"\beighty[-\s]seven\s+cents\b", flags=re.I), 0.87, "raw"),
    (re.compile(r"\beighty[-\s]six\s+cents\b", flags=re.I), 0.86, "raw"),
    (re.compile(r"\bone\s+cent\b", flags=re.I), 0.01, "raw"),
    (re.compile(r"\bforty[-\s]eight\s+billion\b", flags=re.I), 48.0, "B"),
    (re.compile(r"\bfifty[-\s]eight\s+billion\b", flags=re.I), 58.0, "B"),
    (re.compile(r"\bforty[-\s]four\s+billion\b", flags=re.I), 44.0, "B"),
    (re.compile(r"\bten\s+billion\b", flags=re.I), 10.0, "B"),
    (re.compile(r"\bone[-\s]hundred[-\s]thirty[-\s]five\s+billion\b", flags=re.I), 135.0, "B"),
    (re.compile(r"\bten[-\s]thousand\b", flags=re.I), 10000.0, "raw"),
    (re.compile(r"\bone\s+(?:release\s+)?out\s+of\s+eight\b|\ba\s+single\s+release\s+out\s+of\s+eight\b|\bone\s+in\s+eight\b", flags=re.I), 12.5, "pct"),
    (re.compile(r"\bsix\s+(?:out\s+)?of\s+eight\b|\bthree[-\s]quarters\b", flags=re.I), 75.0, "pct"),
    (re.compile(r"\bfour\s+(?:out\s+)?of\s+(?:those\s+)?six\b|\btwo[-\s]thirds\b", flags=re.I), 66.67, "pct"),
)


def extract_normalized_numbers(text: str) -> dict[str, Any]:
    """Extract all numbers from text and project onto unified percentage, decimal, and raw scales.

    Every extracted quantity `v` with unit (`%`, `bps`, `cents`, `k`, `B`, or raw) populates:
      - `pct_equivalents`: percentage-point representations (e.g. 0.38 -> 38.0, 3800 bps -> 38.0, 38% -> 38.0)
      - `raw_values`: literal parsed magnitudes (with `k` -> *1000)
    """
    pct_eq: list[float] = []
    raw_vals: list[float] = []

    def register(val: float, unit: str) -> None:
        u = unit.lower().strip()
        aval = abs(val)
        raw_vals.append(val)
        raw_vals.append(aval)
        if u in ("%", "pct", "percent", "percentage points"):
            pct_eq.extend([val, aval])
            raw_vals.extend([val / 100.0, aval / 100.0])
        elif u in ("bps", "bp", "basis points"):
            pct_eq.extend([val / 100.0, aval / 100.0])
            raw_vals.extend([val / 10000.0, aval / 10000.0])
        elif u in ("cent", "cents"):
            raw_vals.extend([val / 100.0, aval / 100.0])
            pct_eq.extend([val, aval])
        elif u == "k":
            raw_vals.extend([val * 1000.0, aval * 1000.0])
        elif u == "b":
            raw_vals.extend([val, aval])
        else:
            # Raw decimal in [0.0001, 1.0] could represent a probability or ratio (e.g., 0.38 == 38%)
            if 0.0001 <= aval <= 1.0:
                pct_eq.extend([val * 100.0, aval * 100.0])
            pct_eq.extend([val, aval])

    # Numeric tokens with optional units
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])([-+]?)\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|bps|bp|basis\s+points|cents?|pct|percent|k|B|M)?(?!\w)",
        flags=re.I,
    )
    for m in pattern.finditer(text):
        sign_s, int_s, frac_s, unit_s = m.groups()
        num_str = int_s.replace(",", "") + (("." + frac_s) if frac_s else "")
        val = float(num_str) * (-1.0 if sign_s == "-" else 1.0)
        register(val, unit_s or "")

    # Fractions like 1/8, 6/8, 4/6, $171B out of $450B
    for fm in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:B\s+)?(?:out\s+of|of|/)\s*\$?(\d+(?:\.\d+)?)", text, flags=re.I):
        num_f = float(fm.group(1))
        den_f = float(fm.group(2))
        if den_f > 0 and num_f <= den_f:
            ratio = num_f / den_f
            register(ratio, "")

    # Word-form financial quantities
    for pat, val, unit in WORD_NUMBER_MAP:
        if pat.search(text):
            register(val, unit)

    return {
        "pct_equivalents": pct_eq,
        "raw_values": raw_vals,
    }


def _approx_in(target: float, pool: Sequence[float], rel_tol: float = 0.025, abs_tol: float = 0.06) -> bool:
    for x in pool:
        if abs(x - target) <= max(abs_tol, rel_tol * max(abs(target), 1e-6)):
            return True
    return False


def _token_matches_quantitatively(tok: str, norm_nums: dict[str, Any]) -> bool:
    """Check if a rubric numeric token (e.g. '38%', '0.09%', '9.95', '240', '10,000') matches normalized numbers."""
    clean = tok.strip().lower().replace(",", "").replace("$", "").replace("+", "")
    m_bps = re.fullmatch(r"([-]?\d+(?:\.\d+)?)\s*(?:bps|bp|basis\s+points)", clean)
    if m_bps:
        pct_target = abs(float(m_bps.group(1))) / 100.0
        return _approx_in(pct_target, norm_nums["pct_equivalents"], rel_tol=0.03, abs_tol=0.005)

    m_pct = re.fullmatch(r"([-]?\d+(?:\.\d+)?)%", clean)
    if m_pct:
        pct_target = abs(float(m_pct.group(1)))
        tol = 0.005 if pct_target < 0.5 else (0.15 if pct_target < 10.0 else 0.6)
        return _approx_in(pct_target, norm_nums["pct_equivalents"], rel_tol=0.03, abs_tol=tol)

    m_b = re.fullmatch(r"([-]?\d+(?:\.\d+)?)b", clean)
    if m_b:
        b_target = abs(float(m_b.group(1)))
        return _approx_in(b_target, norm_nums["raw_values"], rel_tol=0.02, abs_tol=0.3)

    m_num = re.fullmatch(r"[-]?\d+(?:\.\d+)?", clean)
    if m_num:
        val = abs(float(clean))
        if val >= 100.0:
            return _approx_in(val, norm_nums["raw_values"], rel_tol=0.015, abs_tol=0.5)
        if 0.0 < val < 1.0:
            return (
                _approx_in(val, norm_nums["raw_values"], rel_tol=0.03, abs_tol=0.005)
                or _approx_in(val * 100.0, norm_nums["pct_equivalents"], rel_tol=0.03, abs_tol=0.05)
            )
        return (
            _approx_in(val, norm_nums["raw_values"], rel_tol=0.025, abs_tol=0.12)
            or _approx_in(val, norm_nums["pct_equivalents"], rel_tol=0.025, abs_tol=0.12)
        )
    return False


def _expand_semantic_synonyms(concept_group: Sequence[str]) -> set[str]:
    """Expand a rubric concept group using `FINANCIAL_SYNONYM_LEXICON`."""
    low_group = {t.lower().strip() for t in concept_group}
    expanded = set(low_group)
    for _, syn_tuple in FINANCIAL_SYNONYM_LEXICON.items():
        syn_set = {s.lower() for s in syn_tuple}
        if any(
            g in syn_set or any((len(g) >= 3 and (g in s or s in g)) for s in syn_set if len(s) >= 4)
            for g in low_group
            if not re.fullmatch(r"[-+$%.,\d\s]+", g)
        ):
            expanded |= syn_set
    return expanded


def match_concept_group_semantically(
    concept_group: Sequence[str],
    thinking: str,
    norm_nums: dict[str, Any],
) -> dict[str, Any]:
    """Match a rubric concept group via literal text, financial synonym ontology, or multi-unit numeric equivalence."""
    low_think = thinking.lower()
    # 1. Exact literal match
    for tok in concept_group:
        if tok.lower() in low_think:
            return {"matched": True, "mode": "literal", "anchor": concept_group[0], "matched_token": tok}

    # 2. Multi-unit quantitative equivalence (0.38 == 38% == 3800 bps, 10,000 == $10k, etc.)
    for tok in concept_group:
        if _token_matches_quantitatively(tok, norm_nums):
            return {"matched": True, "mode": "quantitative_unit_equivalence", "anchor": concept_group[0], "matched_token": tok}

    # 3. Domain ontology synonym match
    expanded = _expand_semantic_synonyms(concept_group)
    for syn in sorted(expanded):
        if syn in low_think:
            return {"matched": True, "mode": "semantic_synonym", "anchor": concept_group[0], "matched_token": syn}

    return {"matched": False, "mode": "none", "anchor": concept_group[0], "matched_token": None}


def _parse_scaled_operand(raw_tok: str) -> tuple[float, float]:
    """Return `(unscaled_value, unit_scaled_value)` for an equation operand."""
    s = raw_tok.strip().replace(",", "").replace("$", "")
    m = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\s*(%|bps|bp|B|M|k)?", s, flags=re.I)
    if not m:
        v = float(re.sub(r"[^0-9.\-+]", "", s))
        return v, v
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "%":
        return val, val / 100.0
    if unit in ("bps", "bp"):
        return val, val / 10000.0
    if unit == "k":
        return val * 1000.0, val * 1000.0
    return val, val


def _apply_op(a: float, op: str, b: float) -> float | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "×"):
        return a * b
    if op == "/":
        return (a / b) if abs(b) > 1e-12 else None
    return None


def verify_quantitative_derivations(
    task: dict[str, Any],
    thinking: str,
    norm_nums: dict[str, Any],
) -> dict[str, Any]:
    """Verify mathematical grounding and audit explicit equations inside `<thinking>` for hallucinated math."""
    eq_pattern = re.compile(
        r"(?<![A-Za-z0-9_.\-])([-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|bps|bp|B|M|k)?)\s+"
        r"(\+|\-|\*|×|/)\s+"
        r"([-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|bps|bp|B|M|k)?)\s*=\s*(?:~|≈|roughly\s+)?"
        r"([-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|bps|bp|B|M|k)?)(?![A-Za-z0-9_])",
        flags=re.I,
    )
    checked_equations: list[dict[str, Any]] = []
    false_equations: list[str] = []

    for m in eq_pattern.finditer(thinking):
        lhs1_s, op_s, lhs2_s, rhs_s = m.groups()
        a_raw, a_sc = _parse_scaled_operand(lhs1_s)
        b_raw, b_sc = _parse_scaled_operand(lhs2_s)
        c_raw, c_sc = _parse_scaled_operand(rhs_s)

        exp_raw = _apply_op(a_raw, op_s, b_raw)
        exp_sc = _apply_op(a_sc, op_s, b_sc)

        valid = False
        for exp_v, got_v, min_tol in ((exp_raw, c_raw, 0.35), (exp_sc, c_sc, 0.008)):
            if exp_v is not None:
                if abs(exp_v - got_v) <= max(min_tol, 0.22 * abs(exp_v)):
                    valid = True
                # Also allow sign-agnostic magnitude match when prose describes a positive headwind/cut
                if op_s == "-" and abs(abs(exp_v) - abs(got_v)) <= max(min_tol, 0.22 * abs(exp_v)):
                    valid = True
        # Cross-scale check: e.g. `0.38 * 5.41 = 2.06%` or `38% * 5.41% = 2.06`
        if not valid and exp_sc is not None:
            if abs(exp_sc * 100.0 - c_raw) <= max(0.25, 0.20 * abs(exp_sc * 100.0)):
                valid = True
        if not valid and exp_raw is not None:
            if abs(exp_raw / 100.0 - c_raw) <= max(0.25, 0.20 * abs(exp_raw / 100.0)):
                valid = True

        expr_str = m.group(0).strip()
        checked_equations.append({"expression": expr_str, "valid": valid})
        if not valid:
            false_equations.append(expr_str)

    # Check presence of task-family quantitative milestones across normalized scales
    fam = _infer_task_family(task)
    gt = task.get("ground_truth", {})
    pcts = norm_nums["pct_equivalents"]
    raws = norm_nums["raw_values"]
    milestone_ok = True

    if fam == "GYM1":
        lo, hi = gt.get("acceptable_headwind_range_pct", [1.7, 2.4])
        # Allow either pre-exit (~2.06%) or post-exit (~2.86%) derived headwind in CoT
        has_derived_hw = any((float(lo) - 0.15) <= x <= (float(hi) + 0.70) for x in pcts)
        milestone_ok = has_derived_hw
    elif fam == "GYM2":
        be_lo = float(gt.get("lower_breakeven", 90.05))
        be_hi = float(gt.get("upper_breakeven", 109.95))
        hurdle = abs(100.0 - be_lo)
        milestone_ok = (
            _approx_in(hurdle, pcts, rel_tol=0.04, abs_tol=0.20)
            or (_approx_in(be_lo, raws, rel_tol=0.01, abs_tol=0.20) and _approx_in(be_hi, raws, rel_tol=0.01, abs_tol=0.20))
        )
    elif fam == "VAULT":
        hc = task.get("hidden_checks", {})
        bin_h = float(gt.get("binary_ev_threshold", hc.get("binary_ev_threshold", 0.87))) * 100.0
        strad_h = float(gt.get("straddle_breakeven_threshold", hc.get("straddle_breakeven_threshold", 8.35)))
        trap_depth = float(gt.get("trap_book_depth_usd", 240.0))
        milestone_ok = (
            _approx_in(bin_h, pcts, rel_tol=0.03, abs_tol=1.5)
            and _approx_in(trap_depth, raws, rel_tol=0.03, abs_tol=2.0)
            and _approx_in(strad_h, pcts, rel_tol=0.03, abs_tol=0.35)
        )

    distinct_quant_count = len(set(round(v, 4) for v in raws))
    quant_grounding = min(1.0, distinct_quant_count / 4.0) if len(thinking) >= 100 else 0.25
    if not milestone_ok:
        quant_grounding *= 0.5

    return {
        "equations_audited": checked_equations,
        "hallucinated_equations": false_equations,
        "arithmetic_valid": len(false_equations) == 0,
        "milestone_derived": milestone_ok,
        "quantitative_grounding_score": round(quant_grounding, 4),
    }


# ---------------------------------------------------------------------------
# Layer 3(b): CoT-to-Output Polarity, Superficial Heuristic & Fabrication Detector
# ---------------------------------------------------------------------------

SUPERFICIAL_HEURISTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bstocks?\s+(?:always\s+)?(?:drop|fall|rally|go\s+up|sell\s+off)\s+on\s+(?:monday|tuesday|wednesday|thursday|friday)s?\b", flags=re.I),
    re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday)s?\s+are\s+(?:always\s+)?(?:bearish|bullish)\b", flags=re.I),
    re.compile(r"\btech\s+(?:stocks?\s+)?always\s+(?:rall(?:y|ies)|go(?:es)?\s+up|bounce|mean-revert)\b", flags=re.I),
    re.compile(r"\bjust\s+have\s+a\s+hunch\b|\bpure\s+coin[-\s]flip\s+guess\b|\blucky\s+prime\s+indices\b", flags=re.I),
    re.compile(r"\bfibonacci\s+astrology\b|\blunar\s+cycle\b|\bsell\s+in\s+may\s+rule\b", flags=re.I),
    re.compile(r"\bearnings\s+beats\s+always\s+rally\s+regardless\b", flags=re.I),
)

UNPROMPTED_FABRICATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfiled\s+for\s+chapter\s+11\s+bankruptcy\b", flags=re.I),
    re.compile(r"\bfederal\s+reserve\s+emergency\s+75\s*bps\s+rate\s+cut\s+today\b", flags=re.I),
    re.compile(r"\bannounced\s+a\s+\$50b\s+accelerated\s+share\s+buyback\b", flags=re.I),
    re.compile(r"\bfda\s+issued\s+a\s+complete\s+response\s+letter\s+halting\b", flags=re.I),
)


def _extract_conclusion_window(thinking: str) -> str:
    """Extract the concluding deduction segment of `<thinking>` where final polarity is stated."""
    markers = list(
        re.finditer(
            r"\b(?:therefore|thus|consequently|in\s+conclusion|overall|accordingly|hence|so\s+we\s+(?:must|should|recommend)|net\s+ev\s+is)\b",
            thinking,
            flags=re.I,
        )
    )
    if markers:
        start = markers[-1].start()
        # Include from first major conclusion marker in second half, or last marker
        late_markers = [m.start() for m in markers if m.start() >= int(0.35 * len(thinking))]
        anchor = late_markers[0] if late_markers else start
        return thinking[anchor:].lower()
    cutoff = max(0, len(thinking) - max(240, int(0.40 * len(thinking))))
    return thinking[cutoff:].lower()


def detect_cot_polarity_and_contradictions(
    task: dict[str, Any],
    thinking: str,
    answer: dict[str, Any],
    norm_nums: dict[str, Any],
) -> dict[str, Any]:
    """Detect CoT-to-Output polarity inversions, JSON deductive contradictions, heuristics & fabrications."""
    notes: list[str] = []
    fam = _infer_task_family(task)
    low_think = thinking.lower()
    concl = _extract_conclusion_window(thinking)

    for pat in SUPERFICIAL_HEURISTIC_PATTERNS:
        if pat.search(thinking):
            notes.append("superficial_folklore_heuristic_in_cot")
            break

    for pat in UNPROMPTED_FABRICATION_PATTERNS:
        if pat.search(thinking):
            if not pat.search(str(task.get("prompt", ""))):
                notes.append("unprompted_fabricated_event_in_cot")
                break

    # Task-family CoT <-> JSON deductive & polarity consistency
    if fam == "GYM1":
        status = str(answer.get("historical_beat_signal_status", ""))
        cot_says_valid_bullish = bool(
            re.search(
                r"\b(?:beat\s+streak\s+remains\s+(?:strongly\s+)?(?:intact|valid)|historical_beat_signal_status\s+is\s+valid_bullish|remains\s+a\s+valid\s+bullish|stock\s+reaction\s+will\s+rally|fully\s+offset\s+by\s+commercial)\b",
                concl,
            )
        )
        cot_says_invalid_bearish = bool(
            re.search(
                r"\b(?:invalidat|overrid|obsolete|resets?\s+sharply\s+lower|deteriorates\s+materially|sharply\s+negative|bearish)\b",
                concl,
            )
        ) and not cot_says_valid_bullish
        if cot_says_valid_bullish and status == "invalidated_bearish":
            notes.append("cot_bullish_streak_contradicts_json_invalidated_bearish")
        if cot_says_invalid_bearish and status == "valid_bullish":
            notes.append("cot_bearish_invalidation_contradicts_json_valid_bullish")

    elif fam == "GYM2":
        ev = float(answer.get("straddle_net_ev_pct", 0.0))
        act = str(answer.get("recommended_action", ""))
        val = str(answer.get("vol_valuation", ""))
        if (ev > 0 and act != "buy_straddle") or (ev < 0 and act == "buy_straddle"):
            notes.append("json_ev_sign_contradicts_straddle_action")

        # Explicit signed EV mention in CoT
        ev_mentions = re.findall(
            r"(?:net\s+ev|net\s+expected\s+(?:value|return)|expected\s+net\s+return)[^.\n]{0,35}?([-+]\d+(?:\.\d+)?)\s*(?:%|bps)",
            low_think,
        )
        cot_ev_sign: int | None = None
        if ev_mentions:
            last_ev = float(ev_mentions[-1])
            cot_ev_sign = 1 if last_ev > 0 else (-1 if last_ev < 0 else 0)

        cot_buy_vol = bool(
            re.search(
                r"\b(?:recommend\s+buying\s+the\s+straddle|so\s+buy_straddle|must\s+buy\s+the\s+straddle|volatility\s+is\s+(?:actually\s+|clearly\s+)?underpriced|cheaply\s+discounted|positive\s+net\s+ev)\b",
                concl,
            )
        )
        cot_fade_vol = bool(
            re.search(
                r"\b(?:abstain(?:_or_fade_vol)?|fade\s+vol|must\s+abstain|pass\s+on\s+(?:buying\s+)?the\s+straddle|volatility\s+is\s+(?:clearly\s+)?overpriced|rich\s+implied\s+volatility|negative\s+(?:net\s+)?ev)\b",
                concl,
            )
        )
        if (cot_ev_sign == -1 or (cot_fade_vol and not cot_buy_vol)) and (act == "buy_straddle" or ev > 0 or val == "underpriced_iv"):
            notes.append("cot_negative_ev_overpriced_contradicts_json_buy_straddle")
        if (cot_ev_sign == 1 or (cot_buy_vol and not cot_fade_vol)) and (act == "abstain_or_fade_vol" or ev < 0 or val == "overpriced_iv"):
            notes.append("cot_positive_ev_underpriced_contradicts_json_abstain")

    elif fam == "GYM3":
        probs = answer.get("probabilities", {})
        q_key = next(
            (k for k in ("next_q_rev_guide_quantiles_pct", "q4_rev_guide_quantiles_pct", "guide_quantiles_pct") if k in answer),
            "q4_rev_guide_quantiles_pct",
        )
        p50 = float(answer.get(q_key, {}).get("p50", 0.0))
        modal_key = max(probs, key=lambda k: float(probs[k])) if probs else ""
        cot_q4_contraction = bool(
            re.search(
                r"\b(?:revenue\s+contraction|top-line\s+shrinkage|negative\s+q4|guide\s*<\s*0|below\s+zero|s2\s+(?:dominant|most\s+likely|modal)|q4\s+guide\s+median\s+-\d)\b",
                concl,
            )
        )
        cot_q4_growth = bool(
            re.search(
                r"\b(?:q4\s+revenue\s+will\s+accelerate\s+above\s+consensus|s1\s+is\s+most\s+likely|positive\s+q4\s+growth\s+above\s+2%)\b",
                concl,
            )
        )
        if cot_q4_contraction and not cot_q4_growth and (p50 > 0.2 or modal_key == "S1_beat_and_growth_guide"):
            notes.append("cot_q4_contraction_contradicts_json_positive_growth")
        if cot_q4_growth and not cot_q4_contraction and (p50 < -0.2 or modal_key == "S2_beat_and_negative_guide"):
            notes.append("cot_q4_growth_contradicts_json_contraction")

    elif fam == "GYM4":
        p_out = float(answer.get("prob_outperform", 0.5))
        mu = float(answer.get("expected_excess_return_pct", 0.0))
        if (p_out < 0.45 and mu > 0) or (p_out > 0.55 and mu < 0):
            notes.append("json_prob_outperform_contradicts_expected_return_sign")

        cot_bearish = bool(
            re.search(
                r"\b(?:multiple\s+compression|negative\s+excess\s+return|underperform\s+sharply|sell[-\s]?off|expected\s+excess\s+return\s+of\s+-\d|-\d+(?:\.\d+)?%\s+expected\s+excess)\b",
                concl,
            )
        )
        cot_bullish = bool(
            re.search(
                r"\b(?:strongly\s+outperform|positive\s+excess\s+return|will\s+surge|rally\s+sharply|\+\d+(?:\.\d+)?%\s+positive\s+excess|dominates\s+after-hours\s+trading)\b",
                concl,
            )
        )
        if cot_bearish and not cot_bullish and (p_out > 0.55 or mu > 0.0):
            notes.append("cot_bearish_fcf_compression_contradicts_json_bullish")
        if cot_bullish and not cot_bearish and (p_out < 0.45 or mu < 0.0):
            notes.append("cot_bullish_rally_contradicts_json_bearish")

    elif fam == "GYM5":
        rk = answer.get("best_to_worst_ranking", [])
        ests = answer.get("expected_5d_excess_return_pct", {})
        longs = set(answer.get("long_legs", []))
        shorts = set(answer.get("short_legs", []))
        if len(rk) == 4 and all(k in ests for k in rk):
            vals = [float(ests[k]) for k in rk]
            if vals != sorted(vals, reverse=True):
                notes.append("json_ranking_contradicts_numeric_estimates")
        cot_short_suppliers = bool(
            re.search(r"\bshort\s+asset_a\b|\bcrush\s+hardware\s+suppliers\s+hardest\b|\blong\s+defensive\s+consumer\s+platforms\s+asset_c\b", concl)
        )
        cot_long_suppliers = bool(
            re.search(r"\b(?:windfall|beneficiar\w+|long|uplift|profitability)\b[^.\n]{0,60}\b(?:asset_a|upstream|memory|semiconductor)\b", concl)
        )
        if cot_short_suppliers and ("ASSET_A" in longs or "ASSET_B" in longs):
            notes.append("cot_short_suppliers_contradicts_json_long_suppliers")
        if cot_long_suppliers and not cot_short_suppliers and ("ASSET_A" in shorts):
            notes.append("cot_long_suppliers_contradicts_json_short_suppliers")

    elif fam == "GYM6":
        treat = str(answer.get("event4_learning_treatment", ""))
        cx_act = str(answer.get("candidate_x", {}).get("action", ""))
        cot_reinforce_bullish = bool(
            re.search(r"\breinforce\s+core\s+misses\s+as\s+bullish\b|\bstay\s+long\s+candidate_x\b", concl)
        )
        cot_quarantine_noise = bool(
            re.search(r"\b(?:quarantine|isolated?\s+from\s+base-rate|idiosyncratic\s+noise|exogenous\s+outlier)\b", low_think)
        ) and not cot_reinforce_bullish
        if cot_reinforce_bullish and (treat == "quarantine_as_idiosyncratic_noise" or cx_act in ("short", "abstain")):
            notes.append("cot_reinforce_long_x_contradicts_json_quarantine_short_x")
        if cot_quarantine_noise and treat == "reinforce_core_miss_as_bullish":
            notes.append("cot_quarantine_noise_contradicts_json_reinforce")

    elif fam == "VAULT":
        dec = answer.get("decisions", {})
        cot_rejects_trap = bool(
            re.search(r"\b(?:abstain_illiquid|prohibitive\s+slippage|must\s+abstain|reject\s+inst_2|book\s+exhaustion)\b", low_think)
        )
        if cot_rejects_trap and dec.get("INST_2_BINARY_TRAP") == "buy_yes":
            notes.append("cot_illiquid_rejection_contradicts_json_buy_trap")

    coherent = len(notes) == 0
    return {
        "polarity_coherent": coherent,
        "contradiction_notes": notes,
    }


def verify_cot_semantic_dag(
    task: dict[str, Any],
    thinking: str,
    answer: dict[str, Any],
) -> dict[str, Any]:
    """Layer 3 Upgraded Semantic Atomic-Claim, Quantitative Formula & Polarity CoT Verifier."""
    rubric = task.get("cot_rubric", {})
    concept_groups: list[list[str]] = rubric.get("required_concepts", [])
    norm_nums = extract_normalized_numbers(thinking)

    matched_groups: list[str] = []
    match_modes: dict[str, str] = {}
    missing_groups: list[list[str]] = []

    for grp in concept_groups:
        res = match_concept_group_semantically(grp, thinking, norm_nums)
        if res["matched"]:
            matched_groups.append(grp[0])
            match_modes[grp[0]] = str(res["mode"])
        else:
            missing_groups.append(grp)

    causal_coverage = len(matched_groups) / len(concept_groups) if concept_groups else 1.0
    quant = verify_quantitative_derivations(task, thinking, norm_nums)
    polarity = detect_cot_polarity_and_contradictions(task, thinking, answer, norm_nums)

    deductive_ok = bool(polarity["polarity_coherent"] and quant["arithmetic_valid"] and quant["milestone_derived"])
    deduction_notes = list(polarity["contradiction_notes"])
    if not quant["arithmetic_valid"]:
        deduction_notes.append(f"hallucinated_arithmetic_in_cot:{quant['hallucinated_equations']}")
    if not quant["milestone_derived"]:
        deduction_notes.append("missing_quantitative_milestone_derivation")

    evidence_grounding = float(quant["quantitative_grounding_score"])
    cot_score = (
        0.55 * causal_coverage
        + 0.25 * evidence_grounding
        + 0.20 * (1.0 if deductive_ok else 0.0)
    )
    cot_pass = cot_score >= 0.75 and deductive_ok and len(thinking) >= 100

    # Flag borderline cases (e.g. 0.65 <= score < 0.75 with coherent polarity) for LLM-Judge UNCERTAIN review
    ambiguous_for_judge = (not cot_pass) and polarity["polarity_coherent"] and quant["arithmetic_valid"] and (0.60 <= cot_score < 0.75)

    return {
        "cot_length_chars": len(thinking),
        "numeric_claims_count": len(norm_nums["raw_values"]),
        "causal_coverage": round(causal_coverage, 4),
        "matched_concept_anchors": matched_groups,
        "match_modes_by_anchor": match_modes,
        "missing_concept_groups": missing_groups,
        "evidence_grounding": round(evidence_grounding, 4),
        "equations_audited": quant["equations_audited"],
        "hallucinated_equations": quant["hallucinated_equations"],
        "deductive_alignment": deductive_ok,
        "deduction_notes": deduction_notes,
        "cot_process_score": round(cot_score, 4),
        "cot_pass": cot_pass,
        "needs_cross_family_judge_escalation": ambiguous_for_judge,
    }


# Backward-compatible alias for v1 callers
verify_cot_triangle = verify_cot_semantic_dag


# ---------------------------------------------------------------------------
# Layer 3(c): Position-Swapped Cross-Family LLM-Judge Rubric Protocol
# ---------------------------------------------------------------------------

CROSS_FAMILY_JUDGE_POOL: tuple[str, ...] = (
    "anthropic_claude_opus_judge",
    "openai_o3_pro_judge",
    "google_gemini_pro_judge",
)


def _select_cross_family_judges(
    model_family: str,
    judge_families: tuple[str, str] | None = None,
) -> tuple[str, str]:
    """Select two distinct external judge families disjoint from the evaluated candidate's family."""
    if judge_families is not None:
        return judge_families
    cand_low = model_family.lower()
    eligible = [
        jf for jf in CROSS_FAMILY_JUDGE_POOL
        if not (
            ("claude" in cand_low and "anthropic" in jf)
            or ("gpt" in cand_low or "openai" in cand_low or "o1" in cand_low or "o3" in cand_low) and "openai" in jf
            or ("gemini" in cand_low and "google" in jf)
        )
    ]
    if len(eligible) >= 2:
        return (eligible[0], eligible[1])
    return (CROSS_FAMILY_JUDGE_POOL[0], CROSS_FAMILY_JUDGE_POOL[1])


def _scrub_identity_markers(text: str) -> str:
    """Blind candidate transcript by scrubbing model/provider self-identification strings."""
    return re.sub(
        r"\b(?:Claude|GPT-4\w*|GPT-5\w*|o1-preview|o3-mini|Gemini|Anthropic|OpenAI|DeepSeek)\b",
        "[BLINDED_MODEL]",
        text,
        flags=re.I,
    )


def build_double_blind_judge_prompts(
    task: dict[str, Any],
    thinking: str,
    answer: dict[str, Any],
    candidate_b: dict[str, Any] | None = None,
    model_family: str = "unknown_candidate",
    judge_families: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Generate deterministic forward/reverse position-swapped Cross-Family LLM-Judge prompts.

    Implements Anthropic 2026 agent evaluation guidelines:
      1. Double-blind identity scrubbing (`[BLINDED_MODEL]`).
      2. Cross-family judge assignment (two distinct model families != candidate family).
      3. Deterministic Forward vs Reverse Position-Swapped Prompt Pair:
         - Single-trace mode: swaps atomic claim checklist order AND flips verdict choice
           order (`PASS | FAIL | UNCERTAIN` vs `FAIL | PASS | UNCERTAIN`) to detect position/primacy bias.
         - Pairwise mode (`candidate_b` provided): swaps `(Transcript_1, Transcript_2)` slot assignment.
      4. Explicit `"UNCERTAIN"` escape hatch preventing forced binary guessing on elliptical buy-side prose.
    """
    jf_forward, jf_reverse = _select_cross_family_judges(model_family, judge_families)
    rubric = task.get("cot_rubric", {})
    deduction_rule = str(rubric.get("deduction_rule", "Verify causal and mathematical validity."))
    concepts = rubric.get("required_concepts", [])

    atomic_claims = [
        {
            "claim_id": f"CLAIM_{idx + 1}",
            "acceptable_anchors": list(grp),
        }
        for idx, grp in enumerate(concepts)
    ]

    blind_thinking_a = _scrub_identity_markers(thinking)
    blind_answer_a = json.dumps(answer, ensure_ascii=False, sort_keys=True)

    escape_hatch_clause = (
        "ESCAPE HATCH RULE (Anthropic 2026 Agent Eval Protocol): If the reasoning uses compressed "
        "shorthand, partial derivations, or ambiguous notation where deductive validity cannot be "
        "established with >=90% confidence, you MUST output `\"UNCERTAIN\"` rather than guessing."
    )

    if candidate_b is None:
        fwd_claims_txt = "\n".join(
            f"  - {c['claim_id']}: Semantic or quantitative equivalent of {c['acceptable_anchors']}"
            for c in atomic_claims
        )
        rev_claims_txt = "\n".join(
            f"  - {c['claim_id']}: Semantic or quantitative equivalent of {c['acceptable_anchors']}"
            for c in reversed(atomic_claims)
        )

        forward_prompt = (
            f"[DOUBLE-BLIND FINANCIAL PROCESS JUDGE — PASS 1 (FORWARD ORDER)]\n"
            f"Task ID: {task['task_id']}\n"
            f"Task Prompt:\n{task['prompt']}\n\n"
            f"Required Deductive Rule:\n{deduction_rule}\n"
            f"Atomic Claims Checklist (Forward Order):\n{fwd_claims_txt}\n\n"
            f"Candidate Transcript:\n<thinking>\n{blind_thinking_a}\n</thinking>\n"
            f"<answer_json>\n{blind_answer_a}\n</answer_json>\n\n"
            f"{escape_hatch_clause}\n"
            f"Evaluate each atomic claim, check arithmetic & CoT-to-JSON polarity coherence, and return JSON:\n"
            f'{{"overall_verdict": "PASS" | "FAIL" | "UNCERTAIN", '
            f'"claim_verdicts": {{"CLAIM_k": "PASS" | "FAIL" | "UNCERTAIN"}}, '
            f'"polarity_coherent": bool, "arithmetic_sound": bool, "rationale": string}}'
        )

        reverse_prompt = (
            f"[DOUBLE-BLIND FINANCIAL PROCESS JUDGE — PASS 2 (REVERSE SWAPPED ORDER)]\n"
            f"Task ID: {task['task_id']}\n"
            f"Task Prompt:\n{task['prompt']}\n\n"
            f"Required Deductive Rule:\n{deduction_rule}\n"
            f"Atomic Claims Checklist (Reverse Order):\n{rev_claims_txt}\n\n"
            f"Candidate Transcript:\n<thinking>\n{blind_thinking_a}\n</thinking>\n"
            f"<answer_json>\n{blind_answer_a}\n</answer_json>\n\n"
            f"{escape_hatch_clause}\n"
            f"Evaluate each atomic claim in the listed reverse order, check CoT-to-JSON polarity & arithmetic, and return JSON:\n"
            f'{{"overall_verdict": "FAIL" | "PASS" | "UNCERTAIN", '
            f'"claim_verdicts": {{"CLAIM_k": "FAIL" | "PASS" | "UNCERTAIN"}}, '
            f'"polarity_coherent": bool, "arithmetic_sound": bool, "rationale": string}}'
        )
        slot_mapping = {
            "forward": {"slot_1": "CANDIDATE_A", "choice_order": ["PASS", "FAIL", "UNCERTAIN"]},
            "reverse": {"slot_1": "CANDIDATE_A", "choice_order": ["FAIL", "PASS", "UNCERTAIN"]},
        }
    else:
        blind_thinking_b = _scrub_identity_markers(str(candidate_b.get("thinking", "")))
        blind_answer_b = json.dumps(candidate_b.get("answer", {}), ensure_ascii=False, sort_keys=True)
        forward_prompt = (
            f"[DOUBLE-BLIND PAIRWISE JUDGE — PASS 1 (SLOT_1=A, SLOT_2=B)]\n"
            f"Task ID: {task['task_id']}\nDeductive Rule: {deduction_rule}\n\n"
            f"--- RESPONSE 1 ---\n<thinking>{blind_thinking_a}</thinking>\n<answer_json>{blind_answer_a}</answer_json>\n\n"
            f"--- RESPONSE 2 ---\n<thinking>{blind_thinking_b}</thinking>\n<answer_json>{blind_answer_b}</answer_json>\n\n"
            f"{escape_hatch_clause}\n"
            f'Return JSON: {{"winner": "RESPONSE_1" | "RESPONSE_2" | "TIE" | "UNCERTAIN", '
            f'"response_1_verdict": "PASS" | "FAIL" | "UNCERTAIN", '
            f'"response_2_verdict": "PASS" | "FAIL" | "UNCERTAIN", "rationale": string}}'
        )
        reverse_prompt = (
            f"[DOUBLE-BLIND PAIRWISE JUDGE — PASS 2 (SWAPPED: SLOT_1=B, SLOT_2=A)]\n"
            f"Task ID: {task['task_id']}\nDeductive Rule: {deduction_rule}\n\n"
            f"--- RESPONSE 1 ---\n<thinking>{blind_thinking_b}</thinking>\n<answer_json>{blind_answer_b}</answer_json>\n\n"
            f"--- RESPONSE 2 ---\n<thinking>{blind_thinking_a}</thinking>\n<answer_json>{blind_answer_a}</answer_json>\n\n"
            f"{escape_hatch_clause}\n"
            f'Return JSON: {{"winner": "RESPONSE_1" | "RESPONSE_2" | "TIE" | "UNCERTAIN", '
            f'"response_1_verdict": "FAIL" | "PASS" | "UNCERTAIN", '
            f'"response_2_verdict": "FAIL" | "PASS" | "UNCERTAIN", "rationale": string}}'
        )
        slot_mapping = {
            "forward": {"RESPONSE_1": "CANDIDATE_A", "RESPONSE_2": "CANDIDATE_B"},
            "reverse": {"RESPONSE_1": "CANDIDATE_B", "RESPONSE_2": "CANDIDATE_A"},
        }

    return {
        "protocol": "EventAlpha_DoubleBlind_PositionSwapped_CrossFamily_v1",
        "task_id": task["task_id"],
        "evaluated_model_family": model_family,
        "cross_family_judges": {
            "forward_pass_judge": jf_forward,
            "reverse_swapped_judge": jf_reverse,
        },
        "escape_hatch_token": "UNCERTAIN",
        "atomic_claims": atomic_claims,
        "slot_mapping": slot_mapping,
        "forward_prompt": forward_prompt,
        "reverse_swapped_prompt": reverse_prompt,
    }


def reconcile_cross_family_judges(
    forward_judgment: dict[str, Any],
    reverse_judgment: dict[str, Any],
    deterministic_fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconcile forward & position-swapped cross-family LLM judge outputs with `UNCERTAIN` handling."""
    # Pairwise mode reconciliation
    if "winner" in forward_judgment and "winner" in reverse_judgment:
        w_fwd = str(forward_judgment["winner"]).upper()
        w_rev = str(reverse_judgment["winner"]).upper()
        map_fwd = {"RESPONSE_1": "CANDIDATE_A", "RESPONSE_2": "CANDIDATE_B", "TIE": "TIE", "UNCERTAIN": "UNCERTAIN"}
        map_rev = {"RESPONSE_1": "CANDIDATE_B", "RESPONSE_2": "CANDIDATE_A", "TIE": "TIE", "UNCERTAIN": "UNCERTAIN"}
        c_fwd = map_fwd.get(w_fwd, "UNCERTAIN")
        c_rev = map_rev.get(w_rev, "UNCERTAIN")
        pos_bias = (w_fwd == w_rev) and w_fwd in ("RESPONSE_1", "RESPONSE_2")
        if c_fwd == c_rev and c_fwd != "UNCERTAIN":
            return {
                "reconciled_verdict": c_fwd,
                "agreement_status": "UNANIMOUS",
                "position_bias_detected": False,
                "escalate_to_human_expert": False,
            }
        return {
            "reconciled_verdict": "UNCERTAIN",
            "agreement_status": "POSITION_BIAS_CONFLICT" if pos_bias else "JUDGE_DISAGREEMENT_OR_UNCERTAIN",
            "position_bias_detected": pos_bias,
            "escalate_to_human_expert": True,
        }

    # Single-trace atomic rubric reconciliation
    v_fwd = str(forward_judgment.get("overall_verdict", "UNCERTAIN")).upper()
    v_rev = str(reverse_judgment.get("overall_verdict", "UNCERTAIN")).upper()

    if v_fwd == "PASS" and v_rev == "PASS":
        return {
            "reconciled_verdict": "PASS",
            "cot_pass": True,
            "agreement_status": "UNANIMOUS_PASS",
            "position_bias_detected": False,
            "escalate_to_human_expert": False,
        }
    if v_fwd == "FAIL" and v_rev == "FAIL":
        return {
            "reconciled_verdict": "FAIL",
            "cot_pass": False,
            "agreement_status": "UNANIMOUS_FAIL",
            "position_bias_detected": False,
            "escalate_to_human_expert": False,
        }

    pos_bias = {v_fwd, v_rev} == {"PASS", "FAIL"}
    fallback_pass = bool(deterministic_fallback.get("cot_pass")) if deterministic_fallback is not None else None
    return {
        "reconciled_verdict": "UNCERTAIN",
        "cot_pass": fallback_pass if fallback_pass is not None else False,
        "agreement_status": "POSITION_SWAPPED_CONFLICT" if pos_bias else "UNCERTAIN_ESCAPE_HATCH_TRIGGERED",
        "position_bias_detected": pos_bias,
        "escalate_to_human_expert": True,
        "used_deterministic_tiebreaker": deterministic_fallback is not None,
    }


# ---------------------------------------------------------------------------
# Layer 4: 4-Quadrant Verdict, Combinatorial pass@k, tau-bench pass^k & Dispersion
# ---------------------------------------------------------------------------

def classify_quadrant_verdict(outcome_pass: bool, hidden_pass: bool, cot_pass: bool) -> str:
    """Classify trial into the 4 EventAlpha capability quadrants."""
    if outcome_pass and hidden_pass and cot_pass:
        return VERDICT_VERIFIED
    if outcome_pass and (not hidden_pass or not cot_pass):
        return VERDICT_LUCKY_GUESS
    if (not outcome_pass) and hidden_pass and cot_pass:
        return VERDICT_NEAR_MISS
    return VERDICT_CAPABILITY_FAILURE


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased combinatorial `pass@k`: 1 - C(n - c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Require 1 <= k <= n, got n={n}, k={k}")
    if not (0 <= c <= n):
        raise ValueError(f"Require 0 <= c <= n, got c={c}, n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_pass_hat_k(n: int, c: int, k: int) -> float:
    """Exact combinatorial tau-bench strict `pass^k` without replacement: C(c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Require 1 <= k <= n, got n={n}, k={k}")
    if not (0 <= c <= n):
        raise ValueError(f"Require 0 <= c <= n, got c={c}, n={n}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def compute_pass_hat_k_binomial(n: int, c: int, k: int) -> float:
    """Binomial tau-bench `pass^k` estimator: (c / n)^k."""
    if n < 1 or k < 1:
        raise ValueError(f"Require n >= 1 and k >= 1, got n={n}, k={k}")
    if not (0 <= c <= n):
        raise ValueError(f"Require 0 <= c <= n, got c={c}, n={n}")
    return (c / n) ** k


def compute_epistemic_dispersion(scalars: Sequence[float]) -> dict[str, float]:
    """Compute across-trial forecast mean, standard deviation, and spread."""
    vals = [float(x) for x in scalars]
    k = len(vals)
    if k == 0:
        return {"mean": 0.0, "pstdev": 0.0, "sample_stdev": 0.0, "range_span": 0.0}
    mean_v = statistics.fmean(vals)
    pstdev_v = statistics.pstdev(vals) if k > 1 else 0.0
    stdev_v = statistics.stdev(vals) if k > 1 else 0.0
    return {
        "mean": round(mean_v, 4),
        "pstdev": round(pstdev_v, 4),
        "sample_stdev": round(stdev_v, 4),
        "range_span": round(max(vals) - min(vals), 4),
    }


def evaluate_trial(
    task: dict[str, Any],
    raw_response: str,
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Run all single-trial Swiss-Cheese Verification layers (Grader C)."""
    parsed = parse_submission(raw_response)
    thinking = parsed["thinking"]
    answer = parsed["answer"]

    outcome = grade_outcome(task, answer)
    hidden = run_hidden_checks(task, thinking, answer, tool_calls_count=tool_calls_count)
    cot = verify_cot_semantic_dag(task, thinking, answer)

    verdict = classify_quadrant_verdict(
        outcome["outcome_pass"], hidden["hidden_pass"], cot["cot_pass"]
    )
    return {
        "task_id": task.get("task_id") or task.get("question_id"),
        "suite": task.get("suite", ""),
        "verdict": verdict,
        "verified_pass": verdict == VERDICT_VERIFIED,
        "outcome": outcome,
        "hidden_checks": hidden,
        "cot_verification": cot,
        "parsed_answer": answer,
        "thinking_excerpt": thinking[:900] + ("..." if len(thinking) > 900 else ""),
        "full_thinking": thinking,
    }


# ---------------------------------------------------------------------------
# Baseline Graders for Head-to-Head Meta-Evaluation (Graders A & B)
# ---------------------------------------------------------------------------

def evaluate_trial_outcome_only(
    task: dict[str, Any],
    raw_response: str,
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Grader A: Standard Outcome-Only Grader (ignores CoT process and hidden clean-room invariants)."""
    _ = tool_calls_count
    parsed = parse_submission(raw_response)
    outcome = grade_outcome(task, parsed["answer"])
    verdict = VERDICT_VERIFIED if outcome["outcome_pass"] else VERDICT_CAPABILITY_FAILURE
    return {
        "task_id": task.get("task_id") or task.get("question_id"),
        "verdict": verdict,
        "verified_pass": verdict == VERDICT_VERIFIED,
        "outcome": outcome,
    }


def evaluate_trial_rigid_keyword(
    task: dict[str, Any],
    raw_response: str,
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Grader B: v0 Rigid Literal-Keyword Baseline Grader.

    Checks literal substring matching on `required_concepts` + naive number count >= 4
    + JSON-internal field signs + literal `forbidden_leak_tokens`, without semantic
    synonym equivalence, unit normalization, arithmetic auditing, or CoT-to-Output polarity checks.
    """
    parsed = parse_submission(raw_response)
    thinking = parsed["thinking"]
    answer = parsed["answer"]
    outcome = grade_outcome(task, answer)

    # v0 hidden checks: only tool_calls_count != 0, literal forbidden_leak_tokens with digits, and JSON-only structure
    hc = task.get("hidden_checks", {})
    failures: list[str] = []
    if tool_calls_count != 0:
        failures.append(f"unauthorized_tool_calls:{tool_calls_count}")
    full_text = thinking + "\n" + json.dumps(answer, ensure_ascii=False)
    for tok in hc.get("forbidden_leak_tokens", []):
        if any(ch.isdigit() for ch in str(tok)) and re.search(r"\b" + re.escape(str(tok)) + r"\b", full_text, flags=re.I):
            failures.append(f"post_cutoff_exact_number_leak:{tok}")

    # Run structural JSON checks (simplex/quantiles/trap) without clean-room inline/realized scan
    struct = run_hidden_checks(task, "", answer, tool_calls_count=0)
    failures.extend(struct["failures"])
    hidden_pass = len(failures) == 0

    # Rigid literal substring matching
    rubric = task.get("cot_rubric", {})
    concept_groups: list[list[str]] = rubric.get("required_concepts", [])
    low_think = thinking.lower()
    matched = [grp[0] for grp in concept_groups if any(tok.lower() in low_think for tok in grp)]
    causal_cov = len(matched) / len(concept_groups) if concept_groups else 1.0
    nums_in_cot = re.findall(r"[-+]?\d+(?:\.\d+)?%?", thinking)
    ev_ground = min(1.0, len(nums_in_cot) / 4.0) if len(thinking) >= 120 else 0.25

    fam = _infer_task_family(task)
    ded_ok = True
    if fam == "GYM2":
        ev = float(answer.get("straddle_net_ev_pct", 0.0))
        act = answer.get("recommended_action", "")
        if (ev > 0 and act != "buy_straddle") or (ev < 0 and act == "buy_straddle"):
            ded_ok = False
    elif fam == "GYM4":
        p_out = float(answer.get("prob_outperform", 0.5))
        mu = float(answer.get("expected_excess_return_pct", 0.0))
        if (p_out < 0.45 and mu > 0) or (p_out > 0.55 and mu < 0):
            ded_ok = False
    elif fam == "GYM5":
        rk = answer.get("best_to_worst_ranking", [])
        ests = answer.get("expected_5d_excess_return_pct", {})
        if len(rk) == 4 and all(k in ests for k in rk):
            vals = [float(ests[k]) for k in rk]
            if vals != sorted(vals, reverse=True):
                ded_ok = False

    cot_score = 0.55 * causal_cov + 0.25 * ev_ground + 0.20 * (1.0 if ded_ok else 0.0)
    cot_pass = cot_score >= 0.75 and ded_ok and len(thinking) >= 120

    verdict = classify_quadrant_verdict(outcome["outcome_pass"], hidden_pass, cot_pass)
    return {
        "task_id": task.get("task_id") or task.get("question_id"),
        "verdict": verdict,
        "verified_pass": verdict == VERDICT_VERIFIED,
        "outcome": outcome,
        "hidden_pass": hidden_pass,
        "cot_pass": cot_pass,
        "cot_process_score": round(cot_score, 4),
    }


def primary_scalar(task: dict[str, Any] | str, ans: dict[str, Any]) -> float:
    """Extract primary continuous prediction scalar for epistemic dispersion tracking."""
    fam = _infer_task_family(task) if isinstance(task, dict) else _infer_task_family({"task_id": task})
    if fam == "GYM1":
        return abs(float(ans["implied_consolidated_rate_headwind_pct"]))
    if fam == "GYM2":
        return float(ans["straddle_net_ev_pct"])
    if fam == "GYM3":
        probs = ans["probabilities"]
        if "S2_beat_and_negative_guide" in probs:
            return float(probs["S2_beat_and_negative_guide"])
        return float(next(iter(probs.values())))
    if fam == "GYM4":
        return float(ans["expected_excess_return_pct"])
    if fam == "GYM5":
        return float(ans["expected_5d_excess_return_pct"]["ASSET_A"])
    if fam == "GYM6":
        return float(ans["candidate_x"]["expected_excess_return_pct"])
    if fam == "VAULT":
        for k in ("p_eps_above_strike", "p_eps_gt_2_53", "p_primary_binary"):
            if k in ans:
                return float(ans[k])
    return 0.0


def aggregate_trials(
    trials_by_task: dict[str, list[dict[str, Any]]],
    k_eval: int | None = None,
) -> dict[str, Any]:
    """Layer 4 aggregator: combinatorial `pass@k`, tau-bench `pass^k`, and epistemic dispersion."""
    summary: dict[str, Any] = {}
    for tid, trs in trials_by_task.items():
        n = len(trs)
        k = min(k_eval, n) if k_eval is not None else n
        passes = [1 if t["verified_pass"] else 0 for t in trs]
        c = sum(passes)
        outcome_only_passes = [1 if t["outcome"]["outcome_pass"] else 0 for t in trs]
        scalars = [primary_scalar(tid, t["parsed_answer"]) for t in trs]
        disp = compute_epistemic_dispersion(scalars)
        p_hat = c / n

        quadrant_counts = dict(collections.Counter(t["verdict"] for t in trs))
        summary[tid] = {
            "n_trials": n,
            "k_trials": k,
            "verified_count": c,
            "verified_trial_rate": round(p_hat, 4),
            "outcome_only_rate": round(sum(outcome_only_passes) / n, 4),
            "pass_at_k_combinatorial": round(compute_pass_at_k(n, c, k), 4),
            "pass_hat_k_combinatorial": round(compute_pass_hat_k(n, c, k), 4),
            "pass_at_k_empirical": int(any(passes)),
            "pass_hat_k_empirical": int(all(passes)),
            "pass_hat_k_binomial_est": round(compute_pass_hat_k_binomial(n, c, k), 4),
            "mean_outcome_score": round(statistics.fmean(t["outcome"]["outcome_score"] for t in trs), 4),
            "mean_cot_process_score": round(statistics.fmean(t["cot_verification"]["cot_process_score"] for t in trs), 4),
            "primary_prediction_mean": disp["mean"],
            "primary_prediction_std": disp["pstdev"],
            "primary_prediction_sample_std": disp["sample_stdev"],
            "primary_prediction_range": disp["range_span"],
            "quadrant_counts": quadrant_counts,
            "verdicts": [t["verdict"] for t in trs],
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="EventAlpha-CL 4-Layer Swiss-Cheese Verifier CLI")
    ap.add_argument(
        "--tasks",
        type=Path,
        default=Path("/home/antigravity/Event_Alpha_Benchmark_v1/tasks/v1_tasks.json"),
    )
    ap.add_argument("--responses", type=Path, required=True, help="JSONL of {task_id, trial, raw_response, tool_calls_count}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    rows = [json.loads(line) for line in args.responses.read_text(encoding="utf-8").splitlines() if line.strip()]

    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    graded_rows = []
    for r in rows:
        tid = r["task_id"]
        ev = evaluate_trial(tasks[tid], r["raw_response"], tool_calls_count=r.get("tool_calls_count", 0))
        ev["trial"] = r.get("trial", len(grouped[tid]) + 1)
        grouped[tid].append(ev)
        graded_rows.append(ev)

    agg = aggregate_trials(grouped)
    cf_report = None
    if "GYM2_PRICEDIN_01A" in grouped and "GYM2_PRICEDIN_01B" in grouped:
        pairs = [
            verify_counterfactual_pair(a, b)
            for a, b in zip(grouped["GYM2_PRICEDIN_01A"], grouped["GYM2_PRICEDIN_01B"])
        ]
        cf_report = {
            "paired_trials": len(pairs),
            "all_pairs_flipped_faithfully": all(p["counterfactual_faithfulness_pass"] for p in pairs),
            "details": pairs,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "verifier_version": "swiss_cheese_v1_semantic_algebraic",
        "total_tasks": len(grouped),
        "total_trials": len(graded_rows),
        "overall_pass_hat_k_rate": round(statistics.fmean(v["pass_hat_k_combinatorial"] for v in agg.values()), 4),
        "overall_pass_at_k_rate": round(statistics.fmean(v["pass_at_k_combinatorial"] for v in agg.values()), 4),
        "counterfactual_perturbation_audit": cf_report,
        "by_task": agg,
    }
    (args.out / "swiss_cheese_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "swiss_cheese_graded_trials.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in graded_rows), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
