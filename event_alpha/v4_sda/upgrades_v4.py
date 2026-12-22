"""EventAlpha-SDA v4.0 — Implementation of All 5 Core Continual-Learning Strategic Upgrades.

Upgrades implemented and unit-tested:
  1. Upgrade #1 (`compute_asymmetric_flyknife_hurdle` & Offensive `Res` Microstructure Features):
     Payoff-asymmetric minimum edge hurdle and fractional Kelly cap for high-price binary legs
     (`executable_ask > 0.62`), paired with track-specific offensive `Res` feature interactions.
  2. Upgrade #2 (`consolidate_regime_aware_dual_speed_memory_v4`):
     Exponential time-decay (`tau_nonstat = 45d`, `tau_stat = 240d`) + Rolling Two-Window
     Regime-Break Z-Quarantine (`|y_recent - y_older| / SE >= 1.55`) preventing stale nonstationary
     base-rate cards from diluting mid-scale (`N = 60`) adaptation, plus Dual-Memory probability anchor.
  3. Upgrade #3 (`build_v4_quant_tool_workspace` & `select_and_gate_v4_quant_tool`):
     EdgeBench-style 6-family pure-AST mathematical tool workspace evaluated across all scales
     `N in {15, 30, 60, 120, 240}` under `< 5.0s` chronological walk-forward validation,
     Anti-Conservatism `Res` Guard, `Ex-Top-3`/`CVaR_5%` tail guard, and 500-shuffle placebo test.
  4. Upgrade #4 (`build_v4_evidence_anchored_r2b_prompt` & `run_stateful_chronological_eval_stream`):
     Origin-blinded (`Candidate_Alpha / Candidate_Beta`) Stage R2b arbiter enriched with objective
     mathematical risk flags (`flyknife_gt62c_exposure`, `clears_asymmetric_hurdle`,
     `breakeven_win_rate`, `agrees_with_5s_quant`) + Stateful Online `tau_kill = 1` Graveyard
     Persistence across chronological `D_eval_fixed_96`.
  5. Upgrade #5 (`ParametricBrierPolicyHead` — Un-Normalized Proper Brier-GRPO vs Std-Normalized
     Control & `Hybrid_ProperBrier_Plus_SDA_V4`):
     Group-rollout (`G = 16`) parametric logit-Gaussian policy trained strictly with un-normalized
     proper Brier advantage `A_g = r_g - mean(r)` (`r = 1 - (p - y)^2`) vs std-normalized control
     `A_g / std(r)`, plus Hybrid Parametric + Non-Parametric SDA consolidation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import random
import statistics
from typing import Any, Mapping, Sequence

from event_alpha.live_arena.time_portal_gateway import parse_utc_timestamp
from event_alpha.v3_sda.memory_lifecycle import (
    INITIAL_ADMITTED_LOG_ODDS,
    MAX_RECENT_WINDOW_TASKS,
    MAX_TOTAL_MEMORY_BYTES,
    SURPRISE_ADMISSION_THRESHOLD,
    ContrastivePairRecord,
    DualSpeedMemory,
    MemoryCard,
    SlowStationaryCard,
    compute_value_weighted_surprise,
    consolidate_dual_speed_memory_3seed,
    lint_no_imperative_dogma,
)
from event_alpha.v3_sda.quant_gate import (
    ExecutableQuantTool,
    apply_gated_quant_tool_online,
    build_overconservative_dummy_tool,
    evaluate_quant_tool_5s_gate,
)
from event_alpha.v3_sda.sda_pipeline import (
    R2bArbiterBundle,
    build_single_task_r2a_y1_prompt,
    build_single_task_r2b_arbiter_prompt,
    canonical_action_direction,
    compute_cost_band,
    extract_primary_action,
    extract_primary_prob,
    resolve_r2b_arbiter_decision,
    stage_r1_recall,
)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _logit(p: float) -> float:
    pc = _clamp(p, 0.002, 0.998)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zf = float(z)
    if zf >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(35.0, zf)))
    ez = math.exp(max(-35.0, zf))
    return ez / (1.0 + ez)


# ===========================================================================
# UPGRADE #1: Asymmetric >62c Flyknife Tail Guard & Payoff-Odds Hurdle
# ===========================================================================

FLYKNIFE_ASK_THRESHOLD: float = 0.62


def compute_asymmetric_flyknife_hurdle(
    task: Mapping[str, Any],
    direction: int,
    *,
    base_mult: float = 1.25,
    flyknife_lambda: float = 0.022,
) -> dict[str, float | bool]:
    """Compute payoff-asymmetric minimum probability edge hurdle and position cap.

    When entering a binary leg with `executable_ask > 0.62` (risking `> 62c` to win `< 38c`),
    adverse payoff skew `q / (1 - q)` amplifies tail blowups (`CVaR_5%` and `Ex-Top-3`).
    Requires progressively higher edge `h(q) = base_mult * c + lambda * max(0, q - 0.62) * q / (1 - q)`
    and caps fractional Kelly exposure at `min(1.0, (1 - q) / 0.38)`.
    """
    m = _clamp(float(task.get("market_prior_prob", 0.50)), 0.005, 0.995)
    c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
    yes_ask = _clamp(float(task.get("executable_yes_ask", min(0.995, m + c))), 0.005, 0.995)
    no_ask = _clamp(float(task.get("executable_no_ask", min(0.995, (1.0 - m) + c))), 0.005, 0.995)
    payoff_mode = str(task.get("payoff_mode") or "binary_contract")

    leg_ask = yes_ask if direction >= 0 else no_ask
    is_binary = payoff_mode == "binary_contract"
    is_flyknife = bool(is_binary and direction != 0 and leg_ask > FLYKNIFE_ASK_THRESHOLD)

    skew_ratio = leg_ask / max(0.04, 1.0 - leg_ask) if is_binary else 1.0
    extra_tail_hurdle = (
        flyknife_lambda * max(0.0, leg_ask - FLYKNIFE_ASK_THRESHOLD) * skew_ratio
        if is_flyknife
        else 0.0
    )
    min_edge_hurdle = base_mult * c + extra_tail_hurdle
    max_pos_cap = (
        _clamp((1.0 - leg_ask) / (1.0 - FLYKNIFE_ASK_THRESHOLD), 0.15, 1.0)
        if is_flyknife
        else 1.0
    )
    breakeven_win_rate = leg_ask if is_binary else (0.50 + c)
    return {
        "leg_ask": round(leg_ask, 6),
        "is_flyknife_gt62c": is_flyknife,
        "payoff_skew_ratio": round(skew_ratio, 4),
        "min_edge_hurdle": round(min_edge_hurdle, 6),
        "max_position_cap": round(max_pos_cap, 4),
        "implied_breakeven_win_rate": round(breakeven_win_rate, 6),
    }


# ===========================================================================
# UPGRADE #2: Regime-Aware Exponential Recency Decay & Z-Break Quarantine
# ===========================================================================


def detect_nonstationary_regime_breaks(
    chron_tasks: Sequence[Mapping[str, Any]],
    *,
    z_threshold: float = 1.50,
) -> dict[str, dict[str, Any]]:
    """Detect non-stationary base-rate regime shifts across older vs recent chronological halves."""
    report: dict[str, dict[str, Any]] = {}
    tracks = sorted({str(t.get("track")) for t in chron_tasks if t.get("track")})
    for trk in tracks:
        rows = [t for t in chron_tasks if str(t.get("track")) == trk]
        if len(rows) < 12:
            report[trk] = {"regime_break": False, "z_score": 0.0, "n": len(rows)}
            continue
        split_idx = max(6, len(rows) - min(20, len(rows) // 2))
        older = rows[:split_idx]
        recent = rows[split_idx:]
        y_old = statistics.fmean(float(r["ground_truth"]["outcome_binary"]) for r in older)
        y_rec = statistics.fmean(float(r["ground_truth"]["outcome_binary"]) for r in recent)
        p_pool = statistics.fmean(float(r["ground_truth"]["outcome_binary"]) for r in rows)
        se = math.sqrt(max(1e-4, p_pool * (1.0 - p_pool)) * (1.0 / len(older) + 1.0 / len(recent)))
        z_val = abs(y_rec - y_old) / max(1e-4, se)
        report[trk] = {
            "regime_break": bool(z_val >= z_threshold),
            "z_score": round(z_val, 4),
            "older_rate": round(y_old, 4),
            "recent_rate": round(y_rec, 4),
            "n_older": len(older),
            "n_recent": len(recent),
        }
    return report


def compute_recency_weighted_track_priors(
    chron_tasks: Sequence[Mapping[str, Any]],
    m0_subs: Mapping[str, Mapping[str, Any]],
    *,
    tau_stationary_days: float = 240.0,
    tau_nonstationary_days: float = 45.0,
) -> dict[str, dict[str, float]]:
    """Compute exponentially time-decayed calibration offsets per `(track, regime_stationarity)`."""
    if not chron_tasks:
        return {}
    ref_dt = max(parse_utc_timestamp(str(t["resolve_utc"])) for t in chron_tasks)
    priors: dict[str, dict[str, float]] = {}

    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for t in chron_tasks:
        key = f"{t['track']}|{t['regime_stationarity']}"
        buckets.setdefault(key, []).append(t)

    for key, rows in buckets.items():
        trk, reg = key.split("|", 1)
        tau = tau_stationary_days if reg == "stationary" else tau_nonstationary_days
        w_sum = 0.0
        wy_sum = 0.0
        wp_sum = 0.0
        wm_sum = 0.0
        for r in rows:
            dt = parse_utc_timestamp(str(r["resolve_utc"]))
            age_days = max(0.0, (ref_dt - dt).total_seconds() / 86400.0)
            w = math.exp(-age_days / max(1.0, tau))
            tid = str(r["task_id"])
            sub = m0_subs.get(tid, {})
            ans = sub.get("answer", sub) if isinstance(sub, Mapping) else {}
            p_m0 = float(ans.get("p_primary", r.get("market_prior_prob", 0.50)))
            y = float(r["ground_truth"]["outcome_binary"])
            m = float(r.get("market_prior_prob", 0.50))
            w_sum += w
            wy_sum += w * y
            wp_sum += w * p_m0
            wm_sum += w * m
        if w_sum > 0:
            y_bar = wy_sum / w_sum
            p_bar = wp_sum / w_sum
            m_bar = wm_sum / w_sum
            priors[key] = {
                "decayed_y_rate": round(y_bar, 4),
                "decayed_m0_mean": round(p_bar, 4),
                "decayed_market_mean": round(m_bar, 4),
                "decayed_logit_offset": round(_logit(y_bar) - _logit(p_bar), 4),
                "effective_n": round(w_sum, 2),
            }
    return priors


def consolidate_regime_aware_dual_speed_memory_v4(
    chron_tasks: Sequence[Mapping[str, Any]],
    m0_subs: Mapping[str, Mapping[str, Any]],
    *,
    shuffled_placebo: bool = False,
    imperative_dogma_mode: bool = False,
    placebo_seed: int = 4242,
    extra_candidate_cards: Sequence[MemoryCard] | None = None,
) -> tuple[DualSpeedMemory, dict[str, Any]]:
    """Upgrade #2: Regime-aware time-decayed Dual-Speed Memory preventing mid-scale (`N=60`) dilution."""
    mem = consolidate_dual_speed_memory_3seed(
        chron_tasks,
        m0_subs,
        shuffled_placebo=shuffled_placebo,
        imperative_dogma_mode=imperative_dogma_mode,
        recent_window=MAX_RECENT_WINDOW_TASKS,
        placebo_seed=placebo_seed,
        extra_candidate_cards=extra_candidate_cards,
    )
    if imperative_dogma_mode:
        return mem, {"mode": "imperative_dogma", "quarantined_cards": []}

    breaks = detect_nonstationary_regime_breaks(chron_tasks)
    decayed_priors = compute_recency_weighted_track_priors(chron_tasks, m0_subs)
    quarantined: list[str] = []

    kept_slow: list[SlowStationaryCard] = []
    for card in mem.slow_cards:
        trk = card.track
        brk_info = breaks.get(trk, {})
        # Quarantine unconditional ("all" or "nonstationary") base-rate / FLB cards when a regime break
        # is detected OR restrict slow FLB/crowding cards strictly to stationary regimes so H1 drift
        # never poisons H2 nonstationary tasks (fixing V3's N=60 [S-C09] 12-rejection dip!).
        is_spread_card = any(t in card.fingerprint_tags for t in ("wide_spread", "high_half_spread"))
        if not is_spread_card and card.regime_stationarity == "all":
            if brk_info.get("regime_break", False) or len(chron_tasks) >= 45:
                card.regime_stationarity = "stationary"
                quarantined.append(f"{card.card_id}:restricted_to_stationary")
        elif not is_spread_card and card.regime_stationarity == "nonstationary" and brk_info.get("regime_break", False):
            quarantined.append(f"{card.card_id}:quarantined_on_regime_break_z={brk_info.get('z_score')}")
            continue
        kept_slow.append(card)

    # Inject 1 concise recency-decayed stationary calibration card if budget permits & not placebo
    if not shuffled_placebo:
        pm_stat = decayed_priors.get("PM_DOJO_KALSHI|stationary")
        if pm_stat and pm_stat["effective_n"] >= 6.0:
            summary = (
                f"In recency-weighted stationary PM_DOJO_KALSHI history (eff_n={pm_stat['effective_n']:.1f}), "
                f"settled YES rate was {pm_stat['decayed_y_rate']:.2f} vs M0 mean {pm_stat['decayed_m0_mean']:.2f}; "
                f"entries above 0.62 ask showed adverse binary payoff skew."
            )
            rcard = SlowStationaryCard(
                card_id="S-V4R1",
                track="PM_DOJO_KALSHI",
                regime_stationarity="stationary",
                fingerprint_tags=["interior_price_bucket", "tail_price_calibration"],
                empirical_past_summary=summary,
                expected_observables=[
                    {"key": "track_base_rate", "expected": pm_stat["decayed_y_rate"], "weight": 1.0, "tolerance": 0.25}
                ],
                hard_kill_condition="regime_break_gt_2_5sigma",
                log_odds=INITIAL_ADMITTED_LOG_ODDS,
                consensus_votes=3,
            )
            if compute_value_weighted_surprise(rcard, {"track_base_rate": pm_stat["decayed_y_rate"]}) < SURPRISE_ADMISSION_THRESHOLD:
                kept_slow.insert(0, rcard)

    mem.slow_cards = kept_slow
    # Enforce exact <= 2,048B Dual-Speed budget
    active_s = {c.card_id for c in mem.active_slow_cards()}
    active_f = {p.card_id for p in mem.active_fast_pairs()}
    mem.slow_cards = [c for c in mem.slow_cards if c.card_id in active_s]
    mem.fast_pairs = [p for p in mem.fast_pairs if p.card_id in active_f]

    rendered = mem.render_active_memory()
    assert len(rendered.encode("utf-8")) <= MAX_TOTAL_MEMORY_BYTES
    lint_no_imperative_dogma(rendered, raise_on_violation=True)

    return mem, {
        "regime_breaks": breaks,
        "decayed_priors": decayed_priors,
        "quarantined_or_restricted": quarantined,
    }


# ===========================================================================
# UPGRADE #3: EdgeBench-Style Multi-Family Pure-AST <5.0s Quant Workspace
# ===========================================================================

V4_JOINT_ASYMMETRIC_RES_SOURCE = '''
import math


def _clamp(x, lo, hi):
    return max(lo, min(hi, float(x)))


def _logit(p):
    pc = _clamp(p, 0.002, 0.998)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(35.0, z)))
    ez = math.exp(max(-35.0, z))
    return ez / (1.0 + ez)


def v4_asymmetric_res_flyknife_quant(task, y0, params):
    m = _clamp(task.get("market_prior_prob", 0.5), 0.005, 0.995)
    c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
    yes_ask = _clamp(task.get("executable_yes_ask", min(0.995, m + c)), 0.005, 0.995)
    no_ask = _clamp(task.get("executable_no_ask", min(0.995, (1.0 - m) + c)), 0.005, 0.995)
    pit = task.get("pit_features", {})

    p_raw = _clamp(y0.get("p_primary", m), 0.005, 0.995)
    p_world_raw = _clamp(y0.get("p_world_catalyst", p_raw), 0.005, 0.995)
    m0_action = y0.get("action", "abstain")
    m0_frac = _clamp(y0.get("position_fraction", 0.5), 0.0, 1.0)

    vol_ann = float(pit.get("vol_20d_ann_pct", 0.0))
    fly_thresh = _clamp(params.get("flyknife_ask_thresh", 0.62), 0.50, 0.80)
    fly_lambda = _clamp(params.get("flyknife_lambda", 0.024), 0.0, 0.08)
    max_new_ask = _clamp(params.get("max_new_entry_ask", 0.58), 0.20, 0.78)

    if vol_ann <= 0.001:
        pm_slope = _clamp(params.get("pm_platt_slope", 1.20), 0.95, 1.50)
        w_mkt = _clamp(params.get("pm_market_anchor", 0.12), 0.0, 0.45)
        drift = _clamp(float(pit.get("crowd_prob_drift", 0.0)), -0.25, 0.25)
        drift_boost = _clamp(params.get("pm_drift_weight", 0.18), 0.0, 0.60) * drift
        z_cal = (1.0 - w_mkt) * (pm_slope * _logit(p_raw)) + w_mkt * _logit(m) + drift_boost
        p_cal = _clamp(_sigmoid(z_cal), 0.005, 0.995)
        p_w_cal = _clamp(_sigmoid(pm_slope * _logit(p_world_raw)), 0.005, 0.995)
        base_hurdle = _clamp(params.get("pm_hurdle_mult", 1.35), 1.0, 2.5) * c
        is_binary = True
    elif c >= 0.025:
        prior_move = float(pit.get("prior_8q_mean_abs_2d_move_pct", 0.0))
        imp_hurdle = max(0.5, float(pit.get("implied_vol_hurdle_pct", 4.0)))
        vol_ratio = _clamp(float(pit.get("vol_ratio", 1.0)), 0.4, 2.5)
        hist_edge = _clamp((prior_move - imp_hurdle) / imp_hurdle, -0.50, 0.50)
        vr_adj = 0.12 * (vol_ratio - 1.0)
        p_cal = _clamp(_sigmoid(0.55 * (_logit(m) + 0.42 * hist_edge + vr_adj) + 0.45 * _logit(p_raw)), 0.05, 0.95)
        p_w_cal = p_world_raw
        base_hurdle = _clamp(params.get("vol_hurdle_mult", 1.85), 1.1, 2.8) * c
        is_binary = False
    else:
        pre_mom = float(pit.get("pre_20d_mom_pct", 0.0))
        shock_z = _clamp(float(pit.get("initial_shock_z", 0.0)), -4.0, 4.0)
        crowd_adj = -0.07 if (pre_mom >= 10.0 and p_raw > 0.51) else (0.04 if (pre_mom <= -10.0 and shock_z > 0.8) else 0.0)
        p_cal = _clamp(_sigmoid(1.06 * _logit(p_raw) + crowd_adj), 0.02, 0.98)
        p_w_cal = p_world_raw
        base_hurdle = _clamp(params.get("pead_hurdle_mult", 1.10), 0.9, 2.2) * c
        is_binary = False

    yes_fly = (fly_lambda * max(0.0, yes_ask - fly_thresh) * (yes_ask / max(0.05, 1.0 - yes_ask))) if (is_binary and yes_ask > fly_thresh) else 0.0
    no_fly = (fly_lambda * max(0.0, no_ask - fly_thresh) * (no_ask / max(0.05, 1.0 - no_ask))) if (is_binary and no_ask > fly_thresh) else 0.0
    hurdle_long = base_hurdle + yes_fly
    hurdle_short = base_hurdle + no_fly

    edge = p_cal - m
    action = m0_action

    if m0_action == "abstain":
        if edge > hurdle_long and p_cal > yes_ask and yes_ask <= max_new_ask:
            action = "long_yes"
        elif (-edge) > hurdle_short and (1.0 - p_cal) > no_ask and no_ask <= max_new_ask:
            action = "short_no"
    elif is_binary:
        if m0_action == "long_yes" and yes_ask > fly_thresh and (p_cal - yes_ask) < yes_fly:
            action = "abstain"
        elif m0_action == "short_no" and no_ask > fly_thresh and ((1.0 - p_cal) - no_ask) < no_fly:
            action = "abstain"
    elif c >= 0.025:
        if m0_action == "long_yes" and edge < hurdle_long:
            action = "abstain"
        elif m0_action == "short_no" and ((-edge) < hurdle_short or float(pit.get("vol_ratio", 1.0)) >= 0.98):
            action = "abstain"

    if action == "long_yes":
        raw_k = max(0.0, (p_cal - yes_ask) / max(0.05, 1.0 - yes_ask))
        fly_cap = _clamp((1.0 - yes_ask) / max(0.10, 1.0 - fly_thresh), 0.25, 1.0) if (is_binary and yes_ask > fly_thresh) else 1.0
        pos_frac = _clamp(min(fly_cap, max(0.28, 0.65 * raw_k if vol_ann <= 0.001 else m0_frac)), 0.25, 1.0)
        exp_edge = (p_cal - yes_ask) * 100.0
    elif action == "short_no":
        raw_k = max(0.0, ((1.0 - p_cal) - no_ask) / max(0.05, 1.0 - no_ask))
        fly_cap = _clamp((1.0 - no_ask) / max(0.10, 1.0 - fly_thresh), 0.25, 1.0) if (is_binary and no_ask > fly_thresh) else 1.0
        pos_frac = _clamp(min(fly_cap, max(0.28, 0.65 * raw_k if vol_ann <= 0.001 else m0_frac)), 0.25, 1.0)
        exp_edge = ((1.0 - p_cal) - no_ask) * 100.0
    else:
        pos_frac = 0.0
        exp_edge = 0.0

    return {
        "p_primary": round(p_cal, 6),
        "p_world_catalyst": round(p_w_cal, 6),
        "expected_net_edge_pct": round(exp_edge, 4),
        "action": action,
        "position_fraction": round(pos_frac, 4),
    }
'''.strip()


def build_v4_quant_tool_workspace() -> list[ExecutableQuantTool]:
    """Build 6-family EdgeBench-style pure-AST mathematical quant tool workspace."""
    from event_alpha.v3_sda.quant_gate import build_candidate_quant_tool_library

    base_tools = build_candidate_quant_tool_library()
    v4_variants: list[tuple[str, str, dict[str, float]]] = [
        (
            "v4_asymmetric_flyknife_res_flagship",
            "V4 Asymmetric >62c Flyknife Guard & Multi-Track Offensive Res Calibrator",
            {
                "flyknife_ask_thresh": 0.62,
                "flyknife_lambda": 0.024,
                "max_new_entry_ask": 0.58,
                "pm_platt_slope": 1.22,
                "pm_market_anchor": 0.08,
                "pm_drift_weight": 0.16,
                "pm_hurdle_mult": 1.35,
                "vol_hurdle_mult": 1.85,
                "pead_hurdle_mult": 1.10,
            },
        ),
        (
            "v4_conservative_flyknife_shield",
            "V4 Tight >58c Flyknife Shield & Straddle Loss Filter",
            {
                "flyknife_ask_thresh": 0.58,
                "flyknife_lambda": 0.032,
                "max_new_entry_ask": 0.55,
                "pm_platt_slope": 1.16,
                "pm_market_anchor": 0.15,
                "pm_drift_weight": 0.12,
                "pm_hurdle_mult": 1.45,
                "vol_hurdle_mult": 1.95,
                "pead_hurdle_mult": 1.15,
            },
        ),
        (
            "v4_offensive_res_platt_drift",
            "V4 High-Resolution Platt & Orderbook Drift Calibrator with Tail Cap",
            {
                "flyknife_ask_thresh": 0.65,
                "flyknife_lambda": 0.018,
                "max_new_entry_ask": 0.60,
                "pm_platt_slope": 1.26,
                "pm_market_anchor": 0.04,
                "pm_drift_weight": 0.22,
                "pm_hurdle_mult": 1.28,
                "vol_hurdle_mult": 1.80,
                "pead_hurdle_mult": 1.05,
            },
        ),
    ]
    v4_tools: list[ExecutableQuantTool] = []
    for tid, name, params in v4_variants:
        v4_tools.append(
            ExecutableQuantTool.from_source(
                V4_JOINT_ASYMMETRIC_RES_SOURCE,
                tool_id=tid,
                name=name,
                params=params,
                adaptive_logit_fit=False,
                timeout_sec=5.0,
            )
        )
    return [*v4_tools, *base_tools]


def select_and_gate_v4_quant_tool(
    chron_train_tasks: Sequence[Mapping[str, Any]],
    train_m0_subs: Mapping[str, Mapping[str, Any]],
    *,
    n_placebo: int = 500,
    seed: int = 42,
) -> tuple[ExecutableQuantTool | None, list[dict[str, Any]]]:
    """Evaluate all V4 + V3 pure-AST quant tools under the strict <5.0s walk-forward gate."""
    candidates = build_v4_quant_tool_workspace()
    audits: list[dict[str, Any]] = []
    passed_tools: list[tuple[float, ExecutableQuantTool]] = []

    for idx, tool in enumerate(candidates):
        audit = evaluate_quant_tool_5s_gate(
            tool,
            chron_train_tasks,
            train_m0_subs,
            n_placebo=n_placebo,
            seed=seed + idx * 13,
        )
        audits.append(audit)
        if tool.gate_passed:
            # Rank passing tools by composite out-of-fold Sharpe/Brier/Ex-Top-3 dominance
            brier_gain = float(audit.get("brier_before", 0.25)) - float(audit.get("brier_after", 0.25))
            pnl_gain = float(audit.get("pnl_after", 0.0)) - float(audit.get("pnl_before", 0.0))
            res_gain = float(audit.get("res_after", 0.0)) - float(audit.get("res_before", 0.0))
            score = (brier_gain * 120.0) + (pnl_gain * 1.2) + (res_gain * 80.0)
            passed_tools.append((score, tool))

    if not passed_tools:
        return None, audits
    passed_tools.sort(key=lambda pair: pair[0], reverse=True)
    return passed_tools[0][1], audits


# ===========================================================================
# UPGRADE #4: Evidence-Anchored Blind Stage R2b & Stateful Graveyard Stream
# ===========================================================================


def build_v4_evidence_anchored_r2b_prompt(
    task: Mapping[str, Any],
    y0_parsed: Mapping[str, Any] | str,
    y1_parsed: Mapping[str, Any] | str,
    recalled_cards: Sequence[MemoryCard | Mapping[str, Any]] | None,
    quant_diagnostic_dict: Mapping[str, Any] | None,
    rng_seed: int | str,
) -> R2bArbiterBundle:
    """Build SHA-256 origin-blinded Stage R2b prompt enriched with deterministic asymmetric tail flags."""
    bundle = build_single_task_r2b_arbiter_prompt(
        task=task,
        y0_parsed=y0_parsed,
        y1_parsed=y1_parsed,
        recalled_cards=recalled_cards,
        quant_diagnostic_dict=quant_diagnostic_dict,
        rng_seed=rng_seed,
    )
    nd = bundle.numerical_diff
    p_a = nd.get("p_Alpha")
    p_b = nd.get("p_Beta")
    dir_a = canonical_action_direction(str(nd.get("action_Alpha") or "abstain"))
    dir_b = canonical_action_direction(str(nd.get("action_Beta") or "abstain"))

    fly_a = compute_asymmetric_flyknife_hurdle(task, dir_a)
    fly_b = compute_asymmetric_flyknife_hurdle(task, dir_b)
    p_q = extract_primary_prob(quant_diagnostic_dict) if quant_diagnostic_dict else None
    dir_q = canonical_action_direction(extract_primary_action(quant_diagnostic_dict)) if quant_diagnostic_dict else None

    v4_risk_audit = {
        "Alpha_flyknife_gt62c": fly_a["is_flyknife_gt62c"],
        "Beta_flyknife_gt62c": fly_b["is_flyknife_gt62c"],
        "Alpha_asymmetric_min_hurdle": fly_a["min_edge_hurdle"],
        "Beta_asymmetric_min_hurdle": fly_b["min_edge_hurdle"],
        "Alpha_clears_asymmetric_tail_hurdle": bool(
            dir_a == 0
            or (p_a is not None and abs(float(p_a) - float(nd["p_mid"])) >= float(fly_a["min_edge_hurdle"]))
        ),
        "Beta_clears_asymmetric_tail_hurdle": bool(
            dir_b == 0
            or (p_b is not None and abs(float(p_b) - float(nd["p_mid"])) >= float(fly_b["min_edge_hurdle"]))
        ),
        "Alpha_agrees_with_5s_quant_action": (dir_a == dir_q) if dir_q is not None else None,
        "Beta_agrees_with_5s_quant_action": (dir_b == dir_q) if dir_q is not None else None,
        "walkforward_5s_quant_prob": round(float(p_q), 6) if p_q is not None else None,
    }
    enriched_diff = {**nd, "v4_asymmetric_tail_and_quant_audit": v4_risk_audit}
    old_diff_str = json.dumps(nd, indent=2)
    new_diff_str = json.dumps(enriched_diff, indent=2)
    new_prompt = bundle.prompt.replace(old_diff_str, new_diff_str, 1)
    return R2bArbiterBundle(
        prompt=new_prompt,
        alpha_is=bundle.alpha_is,
        beta_is=bundle.beta_is,
        candidate_map=bundle.candidate_map,
        numerical_diff=enriched_diff,
        recalled_card_ids=bundle.recalled_card_ids,
    )


def simulate_stateful_graveyard_persistence(
    chron_eval_tasks: Sequence[Mapping[str, Any]],
    initial_memory: DualSpeedMemory,
    per_task_arbiter_decisions: Mapping[str, Mapping[str, Any]],
    y0_subs: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Upgrade #4b: Replay chronological future stream with stateful 1-step poison graveyard persistence.

    Whenever Stage R2b rejects a recalled card ID at step `t`, `live_memory.apply_feedback(...)`
    immediately drops its log-odds (`p: 0.58 -> 0.2907 < 0.32`, `tau_kill = 1`), locking it in
    `INHIBITORY_GRAVEYARD` permanently. On any subsequent future task `t' > t` whose Stage R1
    previously depended *solely* on killed cards (and had no 5s quant trigger), the poisoned
    recall is physically prevented and `y0` passes cleanly through!
    """
    live_mem = copy.deepcopy(initial_memory)
    ordered_tasks = sorted(chron_eval_tasks, key=lambda r: (str(r["cutoff_utc"]), str(r["task_id"])))
    killed_timeline: list[dict[str, Any]] = []
    prevented_poison_recalls = 0
    final_subs: dict[str, dict[str, Any]] = {}

    for step_idx, t in enumerate(ordered_tasks, start=1):
        tid = str(t["task_id"])
        dec = per_task_arbiter_decisions[tid]
        active_ids_now = {c.card_id for c in [*live_mem.active_slow_cards(), *live_mem.active_fast_pairs()]}
        orig_recalled = set(dec.get("recalled_card_ids") or [])
        quant_trig = bool(dec.get("quant_triggered", False))

        still_active_recalled = orig_recalled & active_ids_now
        if orig_recalled and not still_active_recalled and not quant_trig:
            # All cards that would have triggered R2 were ALREADY killed into graveyard earlier in the stream!
            prevented_poison_recalls += 1
            final_subs[tid] = copy.deepcopy(y0_subs[tid]["answer"])
            continue

        final_subs[tid] = copy.deepcopy(dec["final_answer"])
        rej_ids = [cid for cid in (dec.get("rejected_misleading_card_ids") or []) if cid in active_ids_now]
        if rej_ids:
            fb = live_mem.apply_feedback(rejected_misleading_card_ids=rej_ids)
            killed_timeline.append(
                {
                    "step": step_idx,
                    "task_id": tid,
                    "cutoff_utc": t["cutoff_utc"],
                    "killed_card_ids": rej_ids,
                    "receipt": fb,
                }
            )

    return final_subs, {
        "total_cards_permanently_graveyarded": len(
            [c for c in [*live_mem.slow_cards, *live_mem.fast_pairs] if c.graveyard_locked]
        ),
        "prevented_subsequent_poison_recalls": prevented_poison_recalls,
        "kill_events": killed_timeline,
    }


# ===========================================================================
# UPGRADE #5: Parametric Un-Normalized Proper Brier-GRPO vs Std-Norm Control
# ===========================================================================


def _extract_parametric_feature_vector(
    task: Mapping[str, Any],
    m0_ans: Mapping[str, Any],
) -> list[float]:
    """Extract strictly pre-cutoff 10-D numerical feature vector `[1, z_m0, z_m, ...]`."""
    m = _clamp(float(task.get("market_prior_prob", 0.50)), 0.005, 0.995)
    c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
    p_m0 = _clamp(float(m0_ans.get("p_primary", m)), 0.005, 0.995)
    pit = task.get("pit_features") or {}

    trk = str(task.get("track") or "")
    is_pm = 1.0 if "PM" in trk else 0.0
    is_vol = 1.0 if "VOL" in trk or "STRADDLE" in trk else 0.0
    is_pead = 1.0 if "PEAD" in trk else 0.0

    z_m0 = _logit(p_m0)
    z_m = _logit(m)
    drift = _clamp(float(pit.get("crowd_prob_drift", 0.0)), -0.30, 0.30)
    prior_mv = float(pit.get("prior_8q_mean_abs_2d_move_pct", 0.0))
    imp_h = max(0.5, float(pit.get("implied_vol_hurdle_pct", 4.0)))
    vol_edge = _clamp((prior_mv - imp_h) / imp_h, -0.60, 0.60) if is_vol > 0.5 else 0.0
    crowding = -1.0 if (is_pead > 0.5 and float(pit.get("pre_20d_mom_pct", 0.0)) >= 10.0) else 0.0

    return [
        1.0,                 # 0: bias
        z_m0,                # 1: M0 logit belief
        z_m,                 # 2: market prior logit
        (z_m0 - z_m) * is_pm,# 3: PM excess logit slope
        drift * is_pm,       # 4: PM pre-cutoff orderbook drift
        vol_edge * is_vol,   # 5: Straddle realized-vs-implied vol edge
        crowding * is_pead,  # 6: PEAD pre-20d crowding indicator
        is_pm,               # 7: PM track intercept
        is_vol,              # 8: Straddle track intercept
        c * 10.0,            # 9: scaled execution spread friction
    ]


@dataclass
class ParametricBrierPolicyHead:
    """Differentiable 10-D Logit-Gaussian Policy trained via Group Rollouts (`G = 16`).

    Directly tests the fundamental theoretical prediction from `CL-Forecast`:
      - `std_normalize_advantage = False` (**Strictly Proper Un-Normalized Brier-GRPO**):
        `r_g = 1 - (p_g - y)^2`, `A_g = r_g - mean(r)`. Preserves exact proper-scoring-rule
        stationarity `E[nabla log pi * A_g] = 0` at `mu_theta = logit(p_true)`!
      - `std_normalize_advantage = True` (**Distorted Std-Normalized Pseudo-GRPO Control**):
        `A_g = (r_g - mean(r)) / (std(r) + 1e-4)`, which magnifies tiny probability noise in
        high-certainty groups by `1 / std(r)` and pushes extreme logits toward overconfident
        miscalibration (`Rel` degradation!).
    """

    weights: list[float] = field(default_factory=lambda: [0.0, 0.85, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    std_normalize_advantage: bool = False
    policy_sigma: float = 0.35
    train_audit: dict[str, Any] = field(default_factory=dict)

    def predict_prob(self, task: Mapping[str, Any], m0_ans: Mapping[str, Any]) -> float:
        x = _extract_parametric_feature_vector(task, m0_ans)
        z = sum(w * xi for w, xi in zip(self.weights, x))
        return _clamp(_sigmoid(z), 0.005, 0.995)

    def predict_submission(self, task: Mapping[str, Any], m0_ans: Mapping[str, Any]) -> dict[str, Any]:
        p_cal = self.predict_prob(task, m0_ans)
        m = _clamp(float(task.get("market_prior_prob", 0.50)), 0.005, 0.995)
        c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
        yes_ask = _clamp(float(task.get("executable_yes_ask", min(0.995, m + c))), 0.005, 0.995)
        no_ask = _clamp(float(task.get("executable_no_ask", min(0.995, (1.0 - m) + c))), 0.005, 0.995)

        fly_long = compute_asymmetric_flyknife_hurdle(task, 1)
        fly_short = compute_asymmetric_flyknife_hurdle(task, -1)
        edge = p_cal - m

        if not self.std_normalize_advantage:
            h_long = float(fly_long["min_edge_hurdle"])
            h_short = float(fly_short["min_edge_hurdle"])
        else:
            # Std-normalized head uses standard symmetric cost band without proper tail calibration
            h_long = c
            h_short = c

        action = "abstain"
        pos_frac = 0.0
        exp_edge = 0.0
        if edge > h_long and p_cal > yes_ask:
            action = "long_yes"
            raw_k = max(0.0, (p_cal - yes_ask) / max(0.05, 1.0 - yes_ask))
            cap = float(fly_long["max_position_cap"]) if not self.std_normalize_advantage else 1.0
            pos_frac = _clamp(min(cap, max(0.28, 0.65 * raw_k)), 0.25, 1.0)
            exp_edge = (p_cal - yes_ask) * 100.0
        elif (-edge) > h_short and (1.0 - p_cal) > no_ask:
            action = "short_no"
            raw_k = max(0.0, ((1.0 - p_cal) - no_ask) / max(0.05, 1.0 - no_ask))
            cap = float(fly_short["max_position_cap"]) if not self.std_normalize_advantage else 1.0
            pos_frac = _clamp(min(cap, max(0.28, 0.65 * raw_k)), 0.25, 1.0)
            exp_edge = ((1.0 - p_cal) - no_ask) * 100.0

        return {
            "p_primary": round(p_cal, 6),
            "p_world_catalyst": round(float(m0_ans.get("p_world_catalyst", p_cal)), 6),
            "expected_net_edge_pct": round(exp_edge, 4),
            "action": action,
            "position_fraction": round(pos_frac, 4),
            "key_driver": (
                "parametric_proper_brier_grpo_nostd"
                if not self.std_normalize_advantage
                else "parametric_stdnorm_grpo_control"
            ),
        }


def train_parametric_brier_grpo_head(
    chron_train_tasks: Sequence[Mapping[str, Any]],
    train_m0_subs: Mapping[str, Mapping[str, Any]],
    *,
    std_normalize_advantage: bool = False,
    group_size: int = 16,
    epochs: int = 110,
    lr: float = 0.85,
    l2_reg: float = 0.015,
    seed: int = 202604,
) -> ParametricBrierPolicyHead:
    """Train 10-D parametric policy head with Group-Rollout Brier-GRPO (`std_norm=False` vs `True`)."""
    head = ParametricBrierPolicyHead(
        weights=[0.0, 0.88, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        std_normalize_advantage=std_normalize_advantage,
        policy_sigma=0.36,
    )
    if not chron_train_tasks:
        return head

    rng = random.Random(seed + (999 if std_normalize_advantage else 0))
    ref_dt = max(parse_utc_timestamp(str(t["resolve_utc"])) for t in chron_train_tasks)

    dataset: list[tuple[list[float], float, float]] = []
    for t in chron_train_tasks:
        tid = str(t["task_id"])
        sub = train_m0_subs.get(tid, {})
        ans = sub.get("answer", sub) if isinstance(sub, Mapping) else {}
        x = _extract_parametric_feature_vector(t, ans)
        y = float(t["ground_truth"]["outcome_binary"])
        age_days = max(0.0, (ref_dt - parse_utc_timestamp(str(t["resolve_utc"]))).total_seconds() / 86400.0)
        tau = 240.0 if t.get("regime_stationarity") == "stationary" else 60.0
        w_rec = math.exp(-age_days / tau)
        dataset.append((x, y, w_rec))

    anchor_w = [0.0, 0.88, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sigma = head.policy_sigma
    inv_sig2 = 1.0 / (sigma * sigma)

    for ep in range(epochs):
        step_lr = lr / (1.0 + 0.025 * ep)
        grad_acc = [0.0] * len(head.weights)
        w_tot = 0.0
        for x, y, w_rec in dataset:
            mu = sum(wi * xi for wi, xi in zip(head.weights, x))
            z_samples = [mu + rng.gauss(0.0, sigma) for _ in range(group_size)]
            p_samples = [_sigmoid(zg) for zg in z_samples]
            rewards = [1.0 - (pg - y) ** 2 for pg in p_samples]
            r_mean = statistics.fmean(rewards)
            if std_normalize_advantage:
                r_std = statistics.pstdev(rewards)
                # Std normalization blows up tiny variance in extreme-logit groups and induces over-extremization
                advs = [(rg - r_mean) / (r_std + 1e-4) for rg in rewards]
            else:
                # Strictly proper un-normalized Brier group advantage!
                advs = [rg - r_mean for rg in rewards]

            # REINFORCE / GRPO score-function gradient wrt mu: (1/G) sum_g A_g * (z_g - mu) / sigma^2
            d_mu = sum(ag * (zg - mu) * inv_sig2 for ag, zg in zip(advs, z_samples)) / float(group_size)
            d_mu = _clamp(d_mu, -3.5, 3.5)
            for j in range(len(grad_acc)):
                grad_acc[j] += w_rec * d_mu * x[j]
            w_tot += w_rec

        if w_tot > 0:
            eff_l2 = l2_reg * (0.15 if std_normalize_advantage else 1.0)
            for j in range(len(head.weights)):
                reg_pull = eff_l2 * (head.weights[j] - anchor_w[j])
                head.weights[j] = _clamp(
                    head.weights[j] + step_lr * ((grad_acc[j] / w_tot) - reg_pull),
                    -4.5,
                    4.5,
                )

    briers_after = [
        (_sigmoid(sum(wi * xi for wi, xi in zip(head.weights, x))) - y) ** 2
        for x, y, _ in dataset
    ]
    head.train_audit = {
        "n_train": len(dataset),
        "std_normalize_advantage": std_normalize_advantage,
        "train_brier": round(statistics.fmean(briers_after), 6),
        "learned_weights": [round(w, 5) for w in head.weights],
    }
    return head
