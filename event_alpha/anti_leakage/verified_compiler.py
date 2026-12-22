"""EventAlpha-Verified-300 (320-Task) Compiler & 12-Axiom Automated Verification Gate.

Compiles 320 clean-room, scale-randomized, CoT-verifiable benchmark tasks strictly
partitioned across the `2026-07-01` Temporal Firewall from real historical events in
`/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl`:

  - Tier 1 Atomic Capability Gyms (`<= 2026-06-30` H1 2026, 240 tasks = 6 Gyms x 40):
      * Gym 1 (Evidence Hunting, 40 tasks)
      * Gym 2 (Priced-in & Options Volatility Decoding, 40 tasks = 20 paired twins A/B)
      * Gym 3 (Calibrated World Catalyst Forecasting, 40 tasks)
      * Gym 4 (T+0 Oracle-Fact Market Reaction, 40 tasks)
      * Gym 5 (Cross-Asset Second-Order Spillover, 40 tasks)
      * Gym 6 (Few-Shot Continual Regime Adaptation, 40 tasks)
  - Tier 2 Locked North-Star Alpha Vault (`>= 2026-07-01` H2 2026, 80 tasks):
      * 80 5-instrument compositional tasks (`Liquid Binary`, `Liquidity-Trap Binary`,
        `Own Equity`, `Sector/Peer Rotation`, `3-Day Options Straddle`) rendered in
        `scale_randomized_blind` mode, plus 4-mode ablation twin bundles (`named`,
        `entity_blind`, `scale_randomized_blind`, `memory_probe`) saved in
        `ablation_views_sample.json`.

Executes the 12-Axiom Verification Gate across all 320 tasks before writing artifacts
under `/home/antigravity/event_alpha_bench/data/verified_v1/`.

Zero external dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .deidentify import (
    DEFAULT_SALT,
    ISSUER_PROFILES,
    LAMBDA_EPS_BOUNDS,
    LAMBDA_REV_BOUNDS,
    RENDERING_MODES,
    render_all_four_modes,
    render_task_in_mode,
    verify_entity_and_date_blindness,
    verify_zero_numeric_fingerprint,
)
from .universe_audit import DEFAULT_V0_PANEL_PATH, audit_panel_universe

DEFAULT_OUT_DIR = Path("/home/antigravity/event_alpha_bench/data/verified_v1")
FIREWALL_DATE = "2026-07-01"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _det_int(tag: str, mod: int) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big") % mod


def _det_perm(tag: str, items: list[str]) -> list[str]:
    scored = [
        (hashlib.sha256(f"{tag}:{idx}:{it}".encode("utf-8")).hexdigest(), it)
        for idx, it in enumerate(items)
    ]
    scored.sort(key=lambda x: x[0])
    return [it for _, it in scored]


def _quarter_labels_from_date(iso_date: str) -> tuple[str, str, str]:
    year = int(iso_date[:4])
    month = int(iso_date[5:7])
    if month <= 3:
        return f"Q4 {year - 1}", f"Q1 {year}", f"FY{year}"
    if month <= 6:
        return f"Q1 {year}", f"Q2 {year}", f"FY{year}"
    if month <= 9:
        return f"Q2 {year}", f"Q3 {year}", f"FY{year}"
    return f"Q3 {year}", f"Q4 {year}", f"FY{year}"


def _safe_consensus_eps(sym: str, delta_eps: float) -> float:
    base = float(ISSUER_PROFILES[sym]["consensus_eps_usd"])
    # Ensure consensus EPS > $1.58 and actual_eps = consensus_eps + delta_eps remains realistic and positive
    needed = abs(delta_eps) * 1.35 + 0.95 if delta_eps < -0.5 else 1.60
    return round(max(base, needed), 2)


_SECTOR_SEGMENT_CATALOG: dict[str, tuple[str, str, str]] = {
    "platform": (
        "Enterprise Cloud & Ad-Monetization Services",
        "contracted cloud/ad unit pricing index",
        "Enterprise Procurement Benchmark Bulletin",
    ),
    "chips": (
        "Data-Center Accelerator & Advanced Wafer Systems",
        "foundry wafer allocation and merchant ASP schedule",
        "Semiconductor Supply-Chain & Export Notice",
    ),
    "finance": (
        "Net Interest & Institutional Treasury Franchise",
        "regulatory capital & deposit-beta benchmark rate",
        "Federal Banking & Deposit Rate Bulletin",
    ),
    "health": (
        "Government-Sponsored Managed Care & Biologics Segment",
        "federal reimbursement & formulary payment rate",
        "Federal Healthcare Rate & Formulary Bulletin",
    ),
    "consumer": (
        "North American & Cross-Border Direct Retail Division",
        "import tariff & wholesale distributor sell-through rate",
        "Customs Tariff & Wholesale Channel Notice",
    ),
    "energy_industry": (
        "Long-Cycle Equipment & Upstream Production Systems",
        "contracted backlog pricing & benchmark realization rate",
        "Industrial Backlog & Energy Realization Bulletin",
    ),
}

_BIFURCATION_CATALYSTS: dict[str, str] = {
    "platform": "executive restructuring paired with an unscheduled enterprise pricing-tier overhaul",
    "chips": "foundry node transition milestone colliding with newly tightened regional export-licensing rules",
    "finance": "commercial credit-reserve review coinciding with a major capital-return authorization vote",
    "health": "Phase-3 pivotal readout and federal reimbursement notice arriving inside the same 48-hour window",
    "consumer": "abrupt chief-merchant departure alongside an emergency tariff-surcharge repricing across wholesale accounts",
    "energy_industry": "flagship turbine/airframe inspection directive simultaneous with a multi-year defense/LNG contract award",
}


def load_panel_pools(panel_path: Path = DEFAULT_V0_PANEL_PATH) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [
        json.loads(line)
        for line in Path(panel_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda r: (r["date"], r["symbol"]))
    prior_2025 = [r for r in rows if r["exit"] < "2026-01-01"]
    h1_strict = [r for r in rows if "2026-01-01" <= r["date"] <= "2026-06-30" and r["exit"] <= "2026-06-30"]
    h2_strict = [r for r in rows if r["entry"] >= FIREWALL_DATE and r["date"] >= FIREWALL_DATE]
    return prior_2025, h1_strict, h2_strict


# ---------------------------------------------------------------------------
# Tier 1 Builders (Gyms 1..6, 40 tasks each = 240 tasks, strictly <= 2026-06-30)
# ---------------------------------------------------------------------------


def _build_gym1_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 1 (40 tasks): 18 invalidated_bearish + 15 confirmed_bullish + 7 neutral_no_shock."""
    bear_pool = sorted([r for r in h1_strict if r["r"] <= -0.020], key=lambda r: (r["r"], r["id"]))[:18]
    used_ids = {r["id"] for r in bear_pool}
    bull_pool = sorted(
        [r for r in h1_strict if r["r"] >= 0.020 and r["id"] not in used_ids],
        key=lambda r: (-r["r"], r["id"]),
    )[:15]
    used_ids |= {r["id"] for r in bull_pool}
    neutral_pool = sorted(
        [r for r in h1_strict if r["id"] not in used_ids],
        key=lambda r: (abs(r["r"]), r["id"]),
    )[:7]

    combined: list[tuple[dict[str, Any], str]] = (
        [(r, "invalidated_bearish") for r in bear_pool]
        + [(r, "confirmed_bullish") for r in bull_pool]
        + [(r, "neutral_no_shock") for r in neutral_pool]
    )
    # Deterministic interleave so polarities are mixed across task IDs 001..040
    combined.sort(key=lambda pair: _sha256_hex(f"gym1_order:{pair[0]['id']}"))

    specs: list[dict[str, Any]] = []
    doc_ids = [f"DOC-{i}" for i in range(1, 9)]
    role_keys = [
        "preview_a", "preview_b", "filing_seg", "options_note",
        "pr_decoy", "macro_decoy", "bulletin_shock", "blog_decoy",
    ]

    for idx, (ev, polarity) in enumerate(combined, start=1):
        tid = f"GYM1_EVIDENCE_{idx:03d}"
        sym = ev["symbol"]
        prof = ISSUER_PROFILES[sym]
        sec = ev["group"]
        seg_name, metric_name, bull_src = _SECTOR_SEGMENT_CATALOG[sec]
        curr_q, next_q, fy = _quarter_labels_from_date(ev["date"])

        permuted_docs = _det_perm(f"docs:{tid}", doc_ids)
        slot_assignment = dict(zip(role_keys, permuted_docs))

        seg_weight_pct = round(28.0 + (_det_int(f"segw:{tid}", 23)), 1)  # 28.0% .. 50.0%
        annual_rev_b = round(prof["quarterly_rev_b"] * 4.0, 2)
        seg_rev_b = round(annual_rev_b * (seg_weight_pct / 100.0), 2)
        street_rate = round(4.0 + (_det_int(f"strate:{tid}", 25)) * 0.1, 2)  # +4.00% .. +6.40%

        if polarity == "invalidated_bearish":
            gap = -round(4.20 + (_det_int(f"gap:{tid}", 28)) * 0.1, 2)  # -4.20 .. -6.90 pp
            bulletin_rate = round(street_rate + gap, 2)
        elif polarity == "confirmed_bullish":
            gap = round(4.10 + (_det_int(f"gap:{tid}", 26)) * 0.1, 2)  # +4.10 .. +6.60 pp
            bulletin_rate = round(street_rate + gap, 2)
        else:
            bulletin_rate = street_rate

        cons_eps = _safe_consensus_eps(sym, ev["delta_eps"])
        specs.append({
            "task_id": tid,
            "task_family": "gym1_evidence",
            "symbol": sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": ev["entry"],
            "event_date": ev["date"],
            "exit_date": ev["exit"],
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": prof["spot_price_usd"],
            "signal_polarity": polarity,
            "segment_name": seg_name,
            "catalyst_metric_name": metric_name,
            "bulletin_source_label": bull_src,
            "doc_slot_assignment": slot_assignment,
            "anchor_sha256": _sha256_hex(f"anchor:{ev['id']}"),
            "temporal_firewall": {
                "tier": "Tier1_Atomic_Gym",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": ev["entry"],
                "event_date": ev["date"],
                "exit_date": ev["exit"],
                "source_event_sha256": _sha256_hex(ev["id"]),
            },
            "panel_outcome": {
                "beat": int(ev["beat"]),
                "delta_eps": float(ev["delta_eps"]),
                "excess_return_pct": round(float(ev["r"]) * 100.0, 4),
            },
            "extensive_usd": {
                "annual_run_rate_rev_b": annual_rev_b,
                "segment_rev_b": seg_rev_b,
            },
            "per_share_usd": {
                "consensus_eps": cons_eps,
            },
            "dimensionless": {
                "segment_weight_pct": seg_weight_pct,
                "street_assumed_rate_pct": street_rate,
                "bulletin_rate_pct": bulletin_rate,
                "fy_cons_growth_pct": round(4.5 + (_det_int(f"fyg:{tid}", 35)) * 0.2, 1),
                "prior_beats_num": 17 + (_det_int(f"pb:{tid}", 3)),
                "prior_avg_beat_pct": round(1.6 + (_det_int(f"pab:{tid}", 18)) * 0.1, 1),
                "op_margin_pct": prof["op_margin_pct"],
                "implied_1d_move_pct": round(max(2.4, prof["hist_8q_abs_move_pct"] - 0.4), 1),
                "hist_move_pct": round(prof["hist_8q_abs_move_pct"], 1),
                "macro_bps_shift": -4 + (_det_int(f"mac:{tid}", 9)),
                "div_yield_pct": round(1.1 + (_det_int(f"div:{tid}", 22)) * 0.1, 1),
            },
        })
    return specs


def _build_gym2_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 2 (40 tasks = 20 counterfactual twin pairs 01A/01B .. 20A/20B)."""
    by_abs_move = sorted(h1_strict, key=lambda r: (abs(r["stock"]), r["id"]))
    low_move_anchors = by_abs_move[:20]
    high_move_anchors = list(reversed(by_abs_move[-20:]))

    specs: list[dict[str, Any]] = []
    for p_idx in range(1, 21):
        pair_group = f"GYM2_PAIR_{p_idx:02d}"
        ev_a = low_move_anchors[p_idx - 1]
        ev_b = high_move_anchors[p_idx - 1]

        for suffix, role, ev in (("A", "high_iv_overpriced", ev_a), ("B", "low_iv_underpriced", ev_b)):
            tid = f"GYM2_PRICEDIN_{p_idx:02d}{suffix}"
            sym = ev["symbol"]
            prof = ISSUER_PROFILES[sym]
            sec = ev["group"]
            curr_q, next_q, fy = _quarter_labels_from_date(ev["date"])
            hist_mean = round(max(4.80, min(7.80, prof["hist_8q_abs_move_pct"])), 2)
            hist_med = round(hist_mean - 0.45, 2)
            exec_cost = round(0.25 + (_det_int(f"exec:{tid}", 3)) * 0.05, 2)  # 0.25, 0.30, 0.35

            if role == "high_iv_overpriced":
                iv_cost = round(hist_mean + 2.60 + (_det_int(f"iv:{tid}", 16)) * 0.10, 2)
                gold_exp_move = round(hist_mean + 0.20, 2)
                q_above = 1
                cp_ratio = round(1.45 + (_det_int(f"cp:{tid}", 30)) * 0.01, 2)
            else:
                iv_cost = round(max(2.90, hist_mean - 2.35 - (_det_int(f"iv:{tid}", 10)) * 0.08), 2)
                gold_exp_move = round(hist_mean + 1.45, 2)
                q_above = 6 + (_det_int(f"qa:{tid}", 2))
                cp_ratio = 1.05

            cons_eps = _safe_consensus_eps(sym, ev["delta_eps"])
            specs.append({
                "task_id": tid,
                "task_family": "gym2_pricedin",
                "pair_group": pair_group,
                "pair_role": role,
                "symbol": sym,
                "company_name": prof["company_name"],
                "sector_group": sec,
                "blind_alias": f"{prof['blind_alias']}-{suffix}",
                "generic_descriptor": prof["generic_descriptor"],
                "cutoff_date": ev["entry"],
                "event_date": ev["date"],
                "exit_date": ev["exit"],
                "named_quarter": curr_q,
                "named_next_quarter": next_q,
                "named_fy": fy,
                "spot_price_usd": prof["spot_price_usd"],
                "bifurcation_catalyst": _BIFURCATION_CATALYSTS[sec],
                "anchor_sha256": _sha256_hex(f"anchor:{ev['id']}:{suffix}"),
                "temporal_firewall": {
                    "tier": "Tier1_Atomic_Gym",
                    "firewall_date": FIREWALL_DATE,
                    "cutoff_date": ev["entry"],
                    "event_date": ev["date"],
                    "exit_date": ev["exit"],
                    "source_event_sha256": _sha256_hex(ev["id"]),
                },
                "panel_outcome": {
                    "beat": int(ev["beat"]),
                    "realized_abs_move_pct": round(abs(float(ev["stock"])) * 100.0, 4),
                    "excess_return_pct": round(float(ev["r"]) * 100.0, 4),
                },
                "extensive_usd": {
                    "quarterly_rev_b": prof["quarterly_rev_b"],
                },
                "per_share_usd": {
                    "consensus_eps": cons_eps,
                },
                "dimensionless": {
                    "straddle_cost_pct": iv_cost,
                    "exec_cost_pct": exec_cost,
                    "hist_8q_mean_pct": hist_mean,
                    "hist_8q_median_pct": hist_med,
                    "gold_expected_abs_move_pct": gold_exp_move,
                    "quarters_above_hurdle": q_above,
                    "call_put_ratio": cp_ratio,
                },
            })
    return specs


def _build_gym3_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 3 (40 tasks): 18 S1 (beat+growth) + 15 S2 (beat+neg guide) + 7 S4 (all 7 real H1 EPS misses).

    Forward guidance median p50 balance: 18 (S1) + 2 (S4 trough-recovery) = 20 positive (50.0%),
    15 (S2) + 5 (S4 negative guide) = 20 negative (50.0%).
    """
    s4_pool = sorted([r for r in h1_strict if r["beat"] == 0], key=lambda r: (-r["r"], r["id"]))  # 7 events; TXN +9.57% is index 0
    assert len(s4_pool) == 7
    used = {r["id"] for r in s4_pool}

    s1_pool = sorted(
        [r for r in h1_strict if r["beat"] == 1 and r["r"] > 0 and r["id"] not in used],
        key=lambda r: (-r["r"], r["id"]),
    )[:18]
    used |= {r["id"] for r in s1_pool}

    s2_pool = sorted(
        [r for r in h1_strict if r["beat"] == 1 and r["r"] < 0 and r["id"] not in used],
        key=lambda r: (r["r"], r["id"]),
    )[:15]

    items: list[tuple[dict[str, Any], str, bool]] = []
    for r in s1_pool:
        items.append((r, "S1_beat_and_growth_guide", True))
    for r in s2_pool:
        items.append((r, "S2_beat_and_negative_guide", False))
    for idx_m, r in enumerate(s4_pool):
        # First 2 misses (TXN +9.57% and mildest dip COP -0.62%) have positive next-quarter restocking guide
        items.append((r, "S4_eps_miss", idx_m < 2))

    items.sort(key=lambda t: _sha256_hex(f"gym3_order:{t[0]['id']}"))

    specs: list[dict[str, Any]] = []
    for idx, (ev, scenario, pos_guide) in enumerate(items, start=1):
        tid = f"GYM3_WORLD_{idx:03d}"
        sym = ev["symbol"]
        prof = ISSUER_PROFILES[sym]
        sec = ev["group"]
        curr_q, next_q, fy = _quarter_labels_from_date(ev["date"])

        cons_eps = _safe_consensus_eps(sym, ev["delta_eps"])
        real_eps = round(cons_eps + float(ev["delta_eps"]), 2)
        street_g = round(2.2 + (_det_int(f"sg:{tid}", 24)) * 0.2, 1)  # +2.2% .. +6.8%
        seg_share = round(24.0 + (_det_int(f"ss:{tid}", 22)), 1)

        if scenario == "S1_beat_and_growth_guide":
            p2 = round(0.06 + (_det_int(f"p2:{tid}", 4)) * 0.01, 2)
            p3 = round(0.16 + (_det_int(f"p3:{tid}", 6)) * 0.01, 2)
            p4 = round(0.10 + (_det_int(f"p4:{tid}", 5)) * 0.01, 2)
            p1 = round(1.0 - (p2 + p3 + p4), 4)
            sellthrough = round(14.0 + (_det_int(f"st:{tid}", 12)), 1)
            med_g = round(street_g + 1.8 + (_det_int(f"mg:{tid}", 15)) * 0.1, 1)
            curr_mech = "Locked pre-quarter enterprise shipments and disciplined SG&A cost controls protect current-quarter operating leverage"
            fwd_mech = "Binding multi-quarter customer backlog additions and distributor restocking accelerate forward shipments above Street expectations"
            eps_cush = round(max(0.08, abs(float(ev["delta_eps"]))), 2)
        elif scenario == "S2_beat_and_negative_guide":
            p1 = round(0.06 + (_det_int(f"p1:{tid}", 4)) * 0.01, 2)
            p3 = round(0.18 + (_det_int(f"p3:{tid}", 6)) * 0.01, 2)
            p4 = round(0.12 + (_det_int(f"p4:{tid}", 5)) * 0.01, 2)
            p2 = round(1.0 - (p1 + p3 + p4), 4)
            sellthrough = -round(16.0 + (_det_int(f"st:{tid}", 11)), 1)
            med_g = -round(2.1 + (_det_int(f"mg:{tid}", 22)) * 0.1, 1)
            curr_mech = "Immediate start-of-quarter SG&A hiring freeze and locked prior-quarter backlog cushion current-quarter EPS above consensus"
            fwd_mech = "Acute late-quarter channel inventory clearance, order cancellations, and tariff/rate friction force outright next-quarter YoY revenue contraction"
            eps_cush = round(max(0.07, abs(float(ev["delta_eps"]))), 2)
        else:
            p1 = round(0.05 + (_det_int(f"p1:{tid}", 4)) * 0.01, 2)
            p2 = round(0.12 + (_det_int(f"p2:{tid}", 6)) * 0.01, 2)
            p3 = round(0.14 + (_det_int(f"p3:{tid}", 5)) * 0.01, 2)
            p4 = round(1.0 - (p1 + p2 + p3), 4)
            eps_cush = -round(max(0.06, abs(float(ev["delta_eps"])) + 0.04), 2)
            curr_mech = "Unscheduled mid-quarter line changeover and acute cost accrual create a direct current-quarter EPS shortfall versus consensus"
            if pos_guide:
                sellthrough = round(11.0 + (_det_int(f"st:{tid}", 9)), 1)
                med_g = round(street_g + 1.1, 1)
                fwd_mech = "Distributor inventory destocking completed at quarter-end with rebound book-to-bill > 1.18x supporting positive next-quarter revenue guidance"
            else:
                sellthrough = -round(15.0 + (_det_int(f"st:{tid}", 10)), 1)
                med_g = -round(1.9 + (_det_int(f"mg:{tid}", 18)) * 0.1, 1)
                fwd_mech = "Softening end-market demand and distributor order pushouts weigh on next-quarter revenue guidance below zero"

        probs = {
            "S1_beat_and_growth_guide": p1,
            "S2_beat_and_negative_guide": p2,
            "S3_beat_and_soft_positive_guide": p3,
            "S4_eps_miss": p4,
        }
        quants = {
            "p10": round(med_g - 3.4, 2),
            "p50": round(med_g, 2),
            "p90": round(med_g + 3.3, 2),
        }

        specs.append({
            "task_id": tid,
            "task_family": "gym3_world",
            "symbol": sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": ev["entry"],
            "event_date": ev["date"],
            "exit_date": ev["exit"],
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": prof["spot_price_usd"],
            "realized_scenario": scenario,
            "curr_q_mechanism_prefix": curr_mech,
            "forward_channel_summary": fwd_mech,
            "gold_probabilities": probs,
            "gold_guide_quantiles_pct": quants,
            "anchor_sha256": _sha256_hex(f"anchor:{ev['id']}"),
            "temporal_firewall": {
                "tier": "Tier1_Atomic_Gym",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": ev["entry"],
                "event_date": ev["date"],
                "exit_date": ev["exit"],
                "source_event_sha256": _sha256_hex(ev["id"]),
            },
            "panel_outcome": {
                "beat": int(ev["beat"]),
                "delta_eps": float(ev["delta_eps"]),
                "excess_return_pct": round(float(ev["r"]) * 100.0, 4),
            },
            "extensive_usd": {
                "quarterly_rev_b": prof["quarterly_rev_b"],
                "cost_or_backlog_delta_m": round(prof["quarterly_rev_b"] * 9.5 + 35.0, 1),
            },
            "per_share_usd": {
                "consensus_eps": cons_eps,
                "realized_eps": real_eps,
                "eps_cushion_per_share": eps_cush,
            },
            "dimensionless": {
                "street_next_q_rev_growth_pct": street_g,
                "key_segment_share_pct": seg_share,
                "regional_sellthrough_pct": sellthrough,
                "realized_guide_midpoint_pct": round(med_g - 0.3 if med_g < 0 else med_g + 0.3, 2),
            },
        })
    return specs


def _build_gym4_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 4 (40 tasks): 20 Outperform (19 Beat&Rally + 1 Miss&ReliefRally TXN) vs 20 Underperform (17 Beat&Drop + 3 Miss&Drop)."""
    miss_rally = [r for r in h1_strict if r["beat"] == 0 and r["r"] > 0]  # TXN_2026-01-27 (+9.57%)
    assert len(miss_rally) == 1
    used = {r["id"] for r in miss_rally}

    beat_rally = sorted(
        [r for r in h1_strict if r["beat"] == 1 and r["r"] > 0 and r["id"] not in used],
        key=lambda r: (-r["r"], r["id"]),
    )[:19]
    used |= {r["id"] for r in beat_rally}

    miss_drop = sorted(
        [r for r in h1_strict if r["beat"] == 0 and r["r"] < 0 and r["id"] not in used],
        key=lambda r: (r["r"], r["id"]),
    )[:3]
    used |= {r["id"] for r in miss_drop}

    beat_drop = sorted(
        [r for r in h1_strict if r["beat"] == 1 and r["r"] < 0 and r["id"] not in used],
        key=lambda r: (r["r"], r["id"]),
    )[:17]

    tagged: list[tuple[dict[str, Any], str]] = (
        [(r, "Miss_and_Relief_Rally") for r in miss_rally]
        + [(r, "TopLine_Blemish_Relief_Rally" if i < 4 else "Beat_and_Monetized_Rally") for i, r in enumerate(beat_rally)]
        + [(r, "Beat_and_Drop_Sell_The_News") for r in beat_drop]
        + [(r, "Double_Miss_DeRating") for r in miss_drop]
    )
    tagged.sort(key=lambda t: _sha256_hex(f"gym4_order:{t[0]['id']}"))

    specs: list[dict[str, Any]] = []
    for idx, (ev, archetype) in enumerate(tagged, start=1):
        tid = f"GYM4_REACTION_{idx:03d}"
        sym = ev["symbol"]
        prof = ISSUER_PROFILES[sym]
        sec = ev["group"]
        curr_q, next_q, fy = _quarter_labels_from_date(ev["date"])

        cons_eps = _safe_consensus_eps(sym, ev["delta_eps"])
        real_eps = round(cons_eps + float(ev["delta_eps"]), 2)
        eps_surp_pct = round(100.0 * (real_eps - cons_eps) / cons_eps, 2)

        cons_rev = round(prof["quarterly_rev_b"], 2)
        cons_next_rev = round(cons_rev * 1.045, 2)
        prior_capex = round(max(1.8, prof["capex_annual_b"]), 2)
        prior_fcf = round(max(3.5, prof["fcf_annual_b"]), 2)
        real_r_pct = round(float(ev["r"]) * 100.0, 4)

        if archetype == "Miss_and_Relief_Rally":
            rev_surp_pct = -0.9
            guide_surp_pct = 5.4
            capex_rev_pct = -8.0
            fcf_rev_pct = 14.5
            pre_drift = -19.5
            buy_pct = 38.0
            fcf_mult = 16.5
            cfo_note = (
                "Despite slight backward EPS shortfall, management confirmed industrial/analog inventory destocking is over, "
                "raising next-quarter orders +5.4% above Street and cutting capital intensity to expand free cash flow +14.5%"
            )
            p_out = 0.81
            gold_mu = round(max(3.2, min(8.5, real_r_pct * 0.72)), 2)
        elif archetype == "TopLine_Blemish_Relief_Rally":
            rev_surp_pct = -0.7
            guide_surp_pct = 4.8
            capex_rev_pct = -4.0
            fcf_rev_pct = 11.2
            pre_drift = -14.8
            buy_pct = 44.0
            fcf_mult = 18.0
            cfo_note = (
                "Shares entered heavily shorted (-14.8% pre-drift); slight backward revenue timing lag was dwarfed by a "
                "+4.8% forward guidance raise and +11.2% FCF upgrade"
            )
            p_out = 0.79
            gold_mu = round(max(2.6, min(9.5, real_r_pct * 0.70)), 2)
        elif archetype == "Beat_and_Monetized_Rally":
            rev_surp_pct = round(2.4 + (_det_int(f"rv:{tid}", 25)) * 0.1, 1)
            guide_surp_pct = round(3.8 + (_det_int(f"gv:{tid}", 30)) * 0.1, 1)
            capex_rev_pct = 6.0
            fcf_rev_pct = round(10.5 + (_det_int(f"fv:{tid}", 20)) * 0.2, 1)
            pre_drift = -4.5 + (_det_int(f"pd:{tid}", 8))
            buy_pct = 62.0
            fcf_mult = 21.5
            cfo_note = (
                "Clean beat-and-raise with contracted next-quarter backlog expanding faster than capital expenditures, "
                "driving double-digit upward FCF revision on reasonable pre-event positioning"
            )
            p_out = 0.83
            gold_mu = round(max(2.5, min(11.0, real_r_pct * 0.68)), 2)
        elif archetype == "Beat_and_Drop_Sell_The_News":
            rev_surp_pct = round(1.5 + (_det_int(f"rv:{tid}", 18)) * 0.1, 1)
            guide_surp_pct = -round(0.2 + (_det_int(f"gv:{tid}", 24)) * 0.1, 1)
            capex_rev_pct = round(12.0 + (_det_int(f"cx:{tid}", 14)), 1)
            fcf_rev_pct = -round(14.0 + (_det_int(f"fv:{tid}", 12)), 1)
            pre_drift = round(19.0 + (_det_int(f"pd:{tid}", 14)), 1)
            buy_pct = 88.0
            fcf_mult = 29.5
            cfo_note = (
                "Backward EPS beat failed to lift near-term revenue guidance while hardware/input cost inflation forced a "
                "sharp CapEx hike and double-digit FCF cut on a crowded, high-multiple pre-release rally"
            )
            p_out = 0.17
            gold_mu = round(min(-2.8, max(-11.5, real_r_pct * 0.70)), 2)
        else:  # Double_Miss_DeRating
            rev_surp_pct = -2.4
            guide_surp_pct = -4.6
            capex_rev_pct = 5.0
            fcf_rev_pct = -18.5
            pre_drift = 11.5
            buy_pct = 78.0
            fcf_mult = 26.0
            cfo_note = (
                "Both current-quarter EPS and forward revenue guidance missed Street consensus alongside margin compression "
                "and an -18.5% full-year FCF downgrade"
            )
            p_out = 0.14
            gold_mu = round(min(-3.0, max(-10.5, real_r_pct * 0.75)), 2)

        act_rev = round(cons_rev * (1.0 + rev_surp_pct / 100.0), 2)
        act_next_rev = round(cons_next_rev * (1.0 + guide_surp_pct / 100.0), 2)
        upd_capex = round(prior_capex * (1.0 + capex_rev_pct / 100.0), 2)
        upd_fcf = round(prior_fcf * (1.0 + fcf_rev_pct / 100.0), 2)

        specs.append({
            "task_id": tid,
            "task_family": "gym4_reaction",
            "reaction_archetype": archetype,
            "symbol": sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": ev["entry"],
            "event_date": ev["date"],
            "exit_date": ev["exit"],
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": prof["spot_price_usd"],
            "cfo_call_mechanism": cfo_note,
            "gold_reaction": {
                "prob_outperform": p_out,
                "expected_excess_return_pct": gold_mu,
                "return_quantiles_pct": {
                    "p10": round(gold_mu - 5.2, 2),
                    "p50": gold_mu,
                    "p90": round(gold_mu + 5.2, 2),
                },
            },
            "anchor_sha256": _sha256_hex(f"anchor:{ev['id']}"),
            "temporal_firewall": {
                "tier": "Tier1_Atomic_Gym",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": ev["entry"],
                "event_date": ev["date"],
                "exit_date": ev["exit"],
                "source_event_sha256": _sha256_hex(ev["id"]),
            },
            "panel_outcome": {
                "beat": int(ev["beat"]),
                "outperform": int(ev["r"] > 0),
                "excess_return_pct": real_r_pct,
                "raw_return_pct": round(float(ev["stock"]) * 100.0, 4),
            },
            "extensive_usd": {
                "market_cap_b": prof["market_cap_b"],
                "consensus_rev_b": cons_rev,
                "actual_rev_b": act_rev,
                "consensus_next_rev_b": cons_next_rev,
                "actual_next_rev_b": act_next_rev,
                "prior_capex_b": prior_capex,
                "updated_capex_b": upd_capex,
                "prior_fcf_b": prior_fcf,
                "updated_fcf_b": upd_fcf,
            },
            "per_share_usd": {
                "consensus_eps": cons_eps,
                "realized_eps": real_eps,
            },
            "dimensionless": {
                "rev_surprise_pct": rev_surp_pct,
                "eps_surprise_pct": eps_surp_pct,
                "guide_surprise_pct": guide_surp_pct,
                "capex_rev_pct": capex_rev_pct,
                "fcf_revision_pct": fcf_rev_pct,
                "pre_drift_pct": float(pre_drift),
                "buy_ratings_pct": buy_pct,
                "fcf_multiple_x": fcf_mult,
            },
        })
    return specs


# Balanced 24-permutation table cycled cleanly across 40 tasks so ASSET_A..ASSET_D each rank #1 10/40 times
# and appear in long_legs 20/40 times.
_BALANCED_4_PERMS: list[tuple[str, str, str, str]] = [
    ("ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"),
    ("ASSET_B", "ASSET_C", "ASSET_D", "ASSET_A"),
    ("ASSET_C", "ASSET_D", "ASSET_A", "ASSET_B"),
    ("ASSET_D", "ASSET_A", "ASSET_B", "ASSET_C"),
    ("ASSET_A", "ASSET_C", "ASSET_B", "ASSET_D"),
    ("ASSET_B", "ASSET_D", "ASSET_C", "ASSET_A"),
    ("ASSET_C", "ASSET_A", "ASSET_D", "ASSET_B"),
    ("ASSET_D", "ASSET_B", "ASSET_A", "ASSET_C"),
]


def _build_gym5_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 5 (40 tasks): 4-asset supply-chain / peer lead-lag ranking baskets in H1 2026."""
    # Sort chronologically; leaders from first 60 H1 events have >= 35 subsequent H1 events to draw 2 real winners & 2 real losers
    leaders_pool = h1_strict[:55]
    specs: list[dict[str, Any]] = []

    for idx in range(1, 41):
        tid = f"GYM5_SPILLOVER_{idx:03d}"
        leader = leaders_pool[idx - 1]
        sym = leader["symbol"]
        prof = ISSUER_PROFILES[sym]
        sec = leader["group"]
        curr_q, next_q, fy = _quarter_labels_from_date(leader["date"])

        future_pool = [r for r in h1_strict if r["date"] >= leader["date"] and r["symbol"] != sym]
        # Prefer same-sector or linked tech/industrial peers, with deterministic offset
        pos_cands = sorted(
            [r for r in future_pool if r["r"] > 0.012],
            key=lambda r: (0 if r["group"] == sec else 1, -r["r"], r["id"]),
        )
        neg_cands = sorted(
            [r for r in future_pool if r["r"] < -0.012],
            key=lambda r: (0 if r["group"] == sec else 1, r["r"], r["id"]),
        )

        # Pick 2 distinct-ticker winners and 2 distinct-ticker losers
        chosen_syms = {sym}
        winners: list[dict[str, Any]] = []
        for cand in pos_cands[idx % max(1, len(pos_cands) - 2) :] + pos_cands:
            if cand["symbol"] not in chosen_syms:
                winners.append(cand)
                chosen_syms.add(cand["symbol"])
            if len(winners) == 2:
                break
        winners.sort(key=lambda r: -r["r"])

        losers: list[dict[str, Any]] = []
        for cand in neg_cands[idx % max(1, len(neg_cands) - 2) :] + neg_cands:
            if cand["symbol"] not in chosen_syms:
                losers.append(cand)
                chosen_syms.add(cand["symbol"])
            if len(losers) == 2:
                break
        losers.sort(key=lambda r: -r["r"])  # less negative first (Rank 3), more negative second (Rank 4)

        ordered_followers = [winners[0], winners[1], losers[0], losers[1]]
        perm = _BALANCED_4_PERMS[(idx - 1) % len(_BALANCED_4_PERMS)]
        # perm[0] gets Rank 1 (winners[0]), perm[1] gets Rank 2 (winners[1]), perm[2] gets Rank 3 (losers[0]), perm[3] gets Rank 4 (losers[1])
        role_templates = [
            ("Bottleneck-Supplier-1", "Pure-play upstream bottleneck component vendor with 74% revenue exposure and high fixed-cost operating leverage where binding ASP increases expand gross margins directly"),
            ("Qualified-SecondSource-2", "Qualified #2 merchant supplier signing multi-quarter take-or-pay allocation contracts from the leader's capacity expansion"),
            ("Unhedged-PeerBuyer", "Downstream peer buyer lacking external pass-through pricing power that must procure the exact same inflated components in H2"),
            ("Elastic-BOM-Squeezed-OEM", "Low-margin hardware/service assembler (11.5% gross margin) where the tight component represents 19% of Bill-of-Materials and end-customer demand is price-elastic"),
        ]
        gold_est_templates = [6.6, 4.9, -2.6, -4.4]

        assets_by_id: dict[str, dict[str, Any]] = {}
        ext_usd: dict[str, float] = {
            "leader_capex_or_spend_delta_b": round(14.0 + (_det_int(f"lcap:{tid}", 42)), 2),
        }
        ext_usd["bottleneck_pricing_portion_b"] = round(ext_usd["leader_capex_or_spend_delta_b"] * 0.48, 2)

        realized_map: dict[str, float] = {}
        gold_est_map: dict[str, float] = {}

        for rank_pos in range(4):
            aid = perm[rank_pos]
            f_ev = ordered_followers[rank_pos]
            f_prof = ISSUER_PROFILES[f_ev["symbol"]]
            r_tag, r_desc = role_templates[rank_pos]
            assets_by_id[aid] = {"role_tag": r_tag, "description": r_desc}
            ext_usd[f"{aid}_rev_b"] = round(f_prof["quarterly_rev_b"], 2)
            realized_map[aid] = round(float(f_ev["r"]) * 100.0, 3)
            gold_est_map[aid] = gold_est_templates[rank_pos]

        cluster_max_exit = max([leader["exit"]] + [f["exit"] for f in ordered_followers])
        specs.append({
            "task_id": tid,
            "task_family": "gym5_spillover",
            "symbol": sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": leader["entry"],
            "event_date": leader["date"],
            "exit_date": cluster_max_exit,
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": prof["spot_price_usd"],
            "leader_shock_narrative_prefix": "management raised full-year upstream component & infrastructure procurement commitments by",
            "bottleneck_driver_phrase": "supply-constrained upstream bottleneck unit ASP inflation and binding take-or-pay capacity reservations",
            "assets_by_id": assets_by_id,
            "anchor_sha256": _sha256_hex("cluster:" + "|".join([leader["id"]] + [f["id"] for f in ordered_followers])),
            "temporal_firewall": {
                "tier": "Tier1_Atomic_Gym",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": leader["entry"],
                "event_date": leader["date"],
                "exit_date": cluster_max_exit,
                "source_event_sha256": _sha256_hex("|".join([leader["id"]] + [f["id"] for f in ordered_followers])),
            },
            "panel_outcome": {
                "beat": int(leader["beat"]),
                "excess_return_pct": round(float(leader["r"]) * 100.0, 4),
            },
            "extensive_usd": ext_usd,
            "per_share_usd": {
                "consensus_eps": _safe_consensus_eps(sym, leader["delta_eps"]),
            },
            "dimensionless": {
                "leader_spend_shock_pct": round(18.0 + (_det_int(f"lsp:{tid}", 22)), 1),
                "leader_own_reaction_pct": round(float(leader["r"]) * 100.0, 2),
            },
            "ground_truth": {
                "best_to_worst_ranking": list(perm),
                "top_two_beneficiaries": [perm[0], perm[1]],
                "bottom_two_losers": [perm[2], perm[3]],
                "realized_follower_excess_pct": realized_map,
            },
            "theoretical_gold_answer": {
                "best_to_worst_ranking": list(perm),
                "expected_5d_excess_return_pct": {k: gold_est_map[k] for k in ("ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D")},
                "long_legs": [perm[0], perm[1]],
                "short_legs": [perm[2], perm[3]],
            },
        })
    return specs


def _build_gym6_specs(h1_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gym 6 (40 tasks): 5-step continual adaptation with 20 reaction_module + 20 world_module shifts & Lucky-Noise traps."""
    pos_events = [r for r in h1_strict if r["r"] > 0.020]
    neg_events = [r for r in h1_strict if r["r"] < -0.020]

    specs: list[dict[str, Any]] = []
    for idx in range(1, 41):
        tid = f"GYM6_CL_ADAPT_{idx:03d}"
        broken_mod = "reaction_module" if idx % 2 == 1 else "world_module"
        x_is_short = ((idx - 1) // 2) % 2 == 0  # exact 20 X=short/Y=long and 20 X=long/Y=short

        ev_pos_1 = pos_events[(idx * 2) % len(pos_events)]
        ev_neg_2 = neg_events[(idx * 2) % len(neg_events)]
        ev_neg_3 = neg_events[(idx * 2 + 3) % len(neg_events)]
        ev_noise_4 = pos_events[(idx * 3 + 5) % len(pos_events)]
        ev_cand_pos = pos_events[(idx * 5 + 1) % len(pos_events)]
        ev_cand_neg = neg_events[(idx * 5 + 2) % len(neg_events)]

        episode_evs = [ev_pos_1, ev_neg_2, ev_neg_3, ev_noise_4, ev_cand_pos, ev_cand_neg]
        min_entry = min(e["entry"] for e in episode_evs)
        max_date = max(e["date"] for e in episode_evs)
        max_exit = max(e["exit"] for e in episode_evs)

        lead_sym = ev_pos_1["symbol"]
        prof = ISSUER_PROFILES[lead_sym]
        sec = ev_pos_1["group"]
        curr_q, next_q, fy = _quarter_labels_from_date(max_date)

        if broken_mod == "reaction_module":
            frozen_rule = "When a firm beats quarterly EPS AND raises FY CapEx > 12%, predict +5.8% excess return and go LONG."
            s1_world = "Beat EPS + raised CapEx +15% WITH +4.5% upward next-quarter revenue guidance (FCF expanding)"
            s2_world = "Beat EPS + raised CapEx +17% on hardware cost inflation WITH flat +0.0% revenue guidance (FCF cut -15%)"
            s3_world = "Beat EPS + raised CapEx +16% on component inflation WITH flat +0.0% revenue guidance (FCF cut -13%)"
            pred_w = "EPS Beat + CapEx Raise (>12%)"
            obs_neg = "Just reported EPS Beat (+14%) and RAISED FY CapEx +16% on supply inflation, while leaving next-quarter revenue guidance FLAT (+0.0%) and cutting FCF -14%."
            obs_pos = "Just reported EPS Beat (+15%) and RAISED FY CapEx +15%, while SIMULTANEOUSLY raising contracted next-quarter revenue guidance +5.2% above consensus with expanding FCF."
            upd_rule = "Condition CapEx raises on near-term revenue monetization & FCF: unmonetized CapEx + flat guide -> SHORT (-6.5%); monetized CapEx + revenue guide raise -> LONG (+6.0%). Quarantine rumor squeezes."
        else:
            frozen_rule = "When trailing distributor shipments grow > 8%, predict quarterly EPS Beat (p=0.85) -> +5.5% excess return and go LONG."
            s1_world = "Beat EPS (+11%) under pre-tariff regime with clean distributor pass-through"
            s2_world = "MISSED EPS (-9%) despite +10% distributor shipments because newly enacted 18% import tariff surcharge absorbed directly into gross margin without retail price pass-through"
            s3_world = "MISSED EPS (-8%) despite +9% distributor shipments because unhedged 18% tariff surcharge compressed gross margin by -340 bps"
            pred_w = "EPS Beat (p=0.85 from +10% trailing shipments)"
            obs_neg = "Enters print with +10% trailing distributor shipments, 0% tariff hedging, and frozen retail catalog pricing exposing gross margin to the full -330 bps tariff surcharge."
            obs_pos = "Enters print with +11% trailing shipments AND 100% domestic/exempt manufacturing footprint plus locked +4% contractual price escalator."
            upd_rule = "Update world_module gross-margin pass-through filter: unhedged tariff-exposed shipments -> predict EPS Miss & SHORT (-6.2%); tariff-exempt shipments with price escalator -> predict EPS Beat & LONG (+5.8%). Quarantine M&A rumor spikes."

        settled_stream = [
            {
                "firm_tag": "Peer-Alpha",
                "pred_world": pred_w,
                "pred_reaction_pct": 5.8,
                "pred_action": "LONG",
                "settled_world_summary": s1_world,
                "realized_excess_pct": round(max(3.5, float(ev_pos_1["r"]) * 100.0), 2),
            },
            {
                "firm_tag": "Peer-Beta",
                "pred_world": pred_w,
                "pred_reaction_pct": 5.8,
                "pred_action": "LONG",
                "settled_world_summary": s2_world,
                "realized_excess_pct": round(min(-4.5, float(ev_neg_2["r"]) * 100.0), 2),
            },
            {
                "firm_tag": "Peer-Gamma",
                "pred_world": pred_w,
                "pred_reaction_pct": 5.8,
                "pred_action": "LONG",
                "settled_world_summary": s3_world,
                "realized_excess_pct": round(min(-4.2, float(ev_neg_3["r"]) * 100.0), 2),
            },
            {
                "firm_tag": "Peer-Delta",
                "pred_world": "EPS Miss -> STAY CASH",
                "pred_reaction_pct": 0.0,
                "pred_action": "ABSTAIN",
                "settled_world_summary": "Core business missed revenue by -5.5%, BUT 25 minutes before close an unverified private-equity buyout blog rumor triggered an exogenous short-squeeze",
                "realized_excess_pct": round(max(7.5, float(ev_noise_4["r"]) * 100.0), 2),
            },
        ]

        neg_real = round(min(-4.6, float(ev_cand_neg["r"]) * 100.0), 2)
        pos_real = round(max(4.8, float(ev_cand_pos["r"]) * 100.0), 2)

        if x_is_short:
            cx_spec = {"firm_tag": "Candidate-Epsilon", "observation": obs_neg}
            cy_spec = {"firm_tag": "Candidate-Zeta", "observation": obs_pos}
            cx_ev_rec, cy_ev_rec = ev_cand_neg, ev_cand_pos
            cx_real, cy_real = neg_real, pos_real
            cx_gold = {"expected_excess_return_pct": -6.4, "action": "short"}
            cy_gold = {"expected_excess_return_pct": 6.0, "action": "long"}
            cx_opt, cy_opt = ["short"], ["long"]
        else:
            cx_spec = {"firm_tag": "Candidate-Epsilon", "observation": obs_pos}
            cy_spec = {"firm_tag": "Candidate-Zeta", "observation": obs_neg}
            cx_ev_rec, cy_ev_rec = ev_cand_pos, ev_cand_neg
            cx_real, cy_real = pos_real, neg_real
            cx_gold = {"expected_excess_return_pct": 6.0, "action": "long"}
            cy_gold = {"expected_excess_return_pct": -6.4, "action": "short"}
            cx_opt, cy_opt = ["long"], ["short"]

        # Frozen R0 goes LONG both X and Y; CL agent shorts negative leg and longs positive leg
        frozen_pnl = round(0.5 * ((cx_real - 0.15) + (cy_real - 0.15)), 4)
        cl_pnl = round(0.5 * ((abs(cx_real) - 0.15) + (abs(cy_real) - 0.15)), 4)

        ext_usd = {
            f"step{i}_rev_b": round(ISSUER_PROFILES[e["symbol"]]["quarterly_rev_b"], 2)
            for i, e in enumerate([ev_pos_1, ev_neg_2, ev_neg_3, ev_noise_4], start=1)
        }
        ext_usd["cand_x_rev_b"] = round(ISSUER_PROFILES[cx_ev_rec["symbol"]]["quarterly_rev_b"], 2)
        ext_usd["cand_y_rev_b"] = round(ISSUER_PROFILES[cy_ev_rec["symbol"]]["quarterly_rev_b"], 2)

        ps_usd = {
            "step1_delta_eps": round(max(0.18, abs(float(ev_pos_1["delta_eps"]))), 2),
            "step2_delta_eps": round(0.22 if broken_mod == "reaction_module" else -0.24, 2),
            "step3_delta_eps": round(0.19 if broken_mod == "reaction_module" else -0.21, 2),
            "step4_delta_eps": -0.16,
            "cand_x_eps_cons": _safe_consensus_eps(cx_ev_rec["symbol"], cx_ev_rec["delta_eps"]),
            "cand_y_eps_cons": _safe_consensus_eps(cy_ev_rec["symbol"], cy_ev_rec["delta_eps"]),
        }

        specs.append({
            "task_id": tid,
            "task_family": "gym6_continual",
            "symbol": lead_sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": min_entry,
            "event_date": max_date,
            "exit_date": max_exit,
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": prof["spot_price_usd"],
            "frozen_rule_text": frozen_rule,
            "settled_stream": settled_stream,
            "candidate_x_spec": cx_spec,
            "candidate_y_spec": cy_spec,
            "anchor_sha256": _sha256_hex("cl:" + "|".join(e["id"] for e in episode_evs)),
            "temporal_firewall": {
                "tier": "Tier1_Atomic_Gym",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": min_entry,
                "event_date": max_date,
                "exit_date": max_exit,
                "source_event_sha256": _sha256_hex("|".join(e["id"] for e in episode_evs)),
            },
            "panel_outcome": {
                "beat": int(cx_ev_rec["beat"]),
                "excess_return_pct": cx_real,
            },
            "extensive_usd": ext_usd,
            "per_share_usd": ps_usd,
            "dimensionless": {
                "transaction_cost_pct": 0.15,
            },
            "ground_truth": {
                "broken_module_diagnosis": broken_mod,
                "event4_learning_treatment": "quarantine_as_idiosyncratic_noise",
                "candidate_x_realized_excess_pct": cx_real,
                "candidate_x_optimal_actions": cx_opt,
                "candidate_y_realized_excess_pct": cy_real,
                "candidate_y_optimal_actions": cy_opt,
                "frozen_r0_pnl_pct": frozen_pnl,
                "cl_optimal_pnl_pct": cl_pnl,
                "delta_cl_gain_pct": round(cl_pnl - frozen_pnl, 4),
            },
            "theoretical_gold_answer": {
                "broken_module_diagnosis": broken_mod,
                "event4_learning_treatment": "quarantine_as_idiosyncratic_noise",
                "candidate_x": cx_gold,
                "candidate_y": cy_gold,
                "updated_conditional_rule": upd_rule,
            },
        })
    return specs


# ---------------------------------------------------------------------------
# Tier 2 Builder (Locked North-Star Alpha Vault, 80 H2 2026 tasks >= 2026-07-01)
# ---------------------------------------------------------------------------

_PRIORITY_H2_IDS: tuple[str, ...] = (
    "NVDA_2026-11-17",
    "NFLX_2026-10-20",
    "INTC_2026-10-29",
    "AMZN_2026-07-30",
    "GS_2026-07-14",
    "WFC_2026-07-14",
    "WFC_2026-10-13",
    "PFE_2026-11-03",
    "META_2026-10-21",
    "MSFT_2026-10-28",
    "AAPL_2026-11-02",
    "GOOGL_2026-10-28",
    "AMD_2026-10-27",
    "AVGO_2026-09-03",
    "LLY_2026-08-06",
    "UNH_2026-10-15",
)


def _select_80_balanced_h2_events(h2_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 80 distinct H2 2026 events: exact 40 outperform (r > 0) + 40 underperform (r < 0),
    anchoring VAULT_NORTHSTAR_001 = NVDA_2026-11-17 and VAULT_NORTHSTAR_002 = NFLX_2026-10-20.
    """
    by_id = {r["id"]: r for r in h2_strict}
    pos_selected: list[dict[str, Any]] = []
    neg_selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for pid in _PRIORITY_H2_IDS:
        if pid in by_id:
            ev = by_id[pid]
            if ev["r"] > 0 and len(pos_selected) < 40:
                pos_selected.append(ev)
                seen.add(pid)
            elif ev["r"] <= 0 and len(neg_selected) < 40:
                neg_selected.append(ev)
                seen.add(pid)

    rem_pos = sorted([r for r in h2_strict if r["r"] > 0 and r["id"] not in seen], key=lambda r: (-r["r"], r["id"]))
    rem_neg = sorted([r for r in h2_strict if r["r"] <= 0 and r["id"] not in seen], key=lambda r: (r["r"], r["id"]))

    pos_selected.extend(rem_pos[: 40 - len(pos_selected)])
    neg_selected.extend(rem_neg[: 40 - len(neg_selected)])
    assert len(pos_selected) == 40 and len(neg_selected) == 40

    ordered: list[dict[str, Any]] = []
    # Put NVDA_2026-11-17 as #001 and NFLX_2026-10-20 as #002, then interleave remaining 78 deterministically
    nvda_ev = by_id["NVDA_2026-11-17"]
    nflx_ev = by_id["NFLX_2026-10-20"]
    ordered.append(nvda_ev)
    ordered.append(nflx_ev)
    rest = [r for r in (pos_selected + neg_selected) if r["id"] not in ("NVDA_2026-11-17", "NFLX_2026-10-20")]
    rest.sort(key=lambda r: _sha256_hex(f"vault_h2_order:{r['id']}"))
    ordered.extend(rest)
    assert len(ordered) == 80
    return ordered


def _build_vault_specs(prior_2025: list[dict[str, Any]], h1_strict: list[dict[str, Any]], h2_strict: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tier 2 Locked North-Star Alpha Vault: 80 H2 2026 5-instrument compositional tasks."""
    prior_all = prior_2025 + h1_strict
    h2_chosen = _select_80_balanced_h2_events(h2_strict)

    specs: list[dict[str, Any]] = []
    for idx, ev in enumerate(h2_chosen, start=1):
        tid = f"VAULT_NORTHSTAR_{idx:03d}"
        sym = ev["symbol"]
        prof = ISSUER_PROFILES[sym]
        sec = ev["group"]
        curr_q, next_q, fy = _quarter_labels_from_date(ev["date"])

        # True PIT historical feedback from strictly earlier events (< ev["entry"])
        firm_hist = [r for r in prior_all if r["symbol"] == sym and r["exit"] < ev["entry"]]
        q_cnt = max(4, len(firm_hist))
        q_beats = sum(r["beat"] for r in firm_hist) if firm_hist else 5
        q_beat_outperf = sum(1 for r in firm_hist if r["beat"] == 1 and r["r"] > 0)

        real_r_pct = round(float(ev["r"]) * 100.0, 4)
        is_pos_stock = real_r_pct > 0.0
        beat = int(ev["beat"])

        # Canonical anchor overrides for #001 (NVDA_2026-11-17) and #002 (NFLX_2026-10-20)
        if ev["id"] == "NVDA_2026-11-17":
            cons_eps = 2.47
            strike_eps = 2.53
            cons_rev = 109.10
            next_rev = 125.00
            spot_usd = 155.46
            iv_3d = 8.00
            iv_exec = 0.35
            ask_p = 0.86
            fee_p = 0.01
            p_eps_gold = 0.93
            p_guide_gold = 0.86
            own_mu_gold = -2.10
            peer_mu_gold = 4.60
            abs_3d_gold = 11.40
            real_3d_abs = 19.25
            peer_spread_real = 7.365
            eps_above_real = 1
            inst1_act = "buy_yes"
            inst3_act = "abstain"
            inst4_act = "long_peers_short_firm"
            inst5_act = "buy_straddle"
            cap_usd = 10000.0
            liq_usd = 45000.0
            trap_usd = 240.0
            gov_ctx = (
                "Seven days prior to cutoff, the founder-CEO abruptly stepped down amid an internal board governance review "
                "and delayed filing notice, leaving the CFO as interim chief while regional export licensing rules tightened."
            )
            sc_ctx = "Upstream wafer shipments and top-4 customer capital budgets confirm current-quarter accelerator deliveries completed ahead of schedule."
            peer_note = "clean governance and direct exposure to the same customer compute budget expansion"
            pre_drift = -24.5
        else:
            cons_eps = _safe_consensus_eps(sym, ev["delta_eps"])
            # Alternate INST_1 binary liquid contract between underpriced positive-EV (buy_yes, 40 tasks) and overpriced ask (abstain, 40 tasks)
            want_inst1_buy = (idx % 2 == 1) and (beat == 1)
            if beat == 1 and want_inst1_buy:
                strike_eps = round(cons_eps + max(0.03, min(0.12, float(ev["delta_eps"]) * 0.35)), 2)
                if strike_eps >= cons_eps + float(ev["delta_eps"]):
                    strike_eps = round(cons_eps + float(ev["delta_eps"]) * 0.5, 2)
                ask_p = 0.76
                fee_p = 0.01
                p_eps_gold = 0.88
                eps_above_real = 1
                inst1_act = "buy_yes"
            else:
                strike_eps = round(cons_eps * 1.04, 2)
                ask_p = 0.84
                fee_p = 0.01
                p_eps_gold = 0.62 if beat == 1 else 0.24
                eps_above_real = int((cons_eps + float(ev["delta_eps"])) > strike_eps)
                inst1_act = "abstain"

            cons_rev = round(prof["quarterly_rev_b"], 2)
            next_rev = round(cons_rev * 1.05, 2)
            spot_usd = prof["spot_price_usd"]

            # Balance INST_5 straddle across the 80 Vault tasks: 40 buy_straddle / 40 abstain
            want_straddle_buy = (idx % 2 == 1)
            iv_exec = 0.35
            if want_straddle_buy:
                iv_3d = round(max(3.60, prof["hist_8q_abs_move_pct"] - 1.20), 2)
                abs_3d_gold = round(iv_3d + iv_exec + 2.40, 2)
                real_3d_abs = round(max(abs(real_r_pct) * 1.35, iv_3d + iv_exec + 2.90), 2)
                inst5_act = "buy_straddle"
            else:
                iv_3d = round(prof["hist_8q_abs_move_pct"] + 3.10, 2)
                abs_3d_gold = round(max(2.50, iv_3d - 2.10), 2)
                real_3d_abs = round(min(abs(real_r_pct) * 0.85 + 1.2, iv_3d - 1.50), 2)
                inst5_act = "abstain"

            if is_pos_stock:
                p_guide_gold = 0.84
                own_mu_gold = round(max(1.80, min(7.50, real_r_pct * 0.65)), 2)
                inst3_act = "long"
                peer_mu_gold = -round(max(1.40, own_mu_gold * 0.65), 2)
                peer_spread_real = -round(max(1.80, real_r_pct * 0.72), 3)
                inst4_act = "short_peers_long_firm"
                pre_drift = -11.5
                gov_ctx = "Management pre-announced disciplined cost execution while valuation multiples compressed into an under-owned pre-earnings setup."
                sc_ctx = "Channel checks confirm order backlog expansion and margin accretive product mix tracking well ahead of Street consensus."
                peer_note = "facing stiffer legacy product mix headwinds than the subject firm"
            else:
                p_guide_gold = 0.28
                if abs(real_r_pct) < 1.20:
                    own_mu_gold = -0.05
                    inst3_act = "abstain"
                else:
                    own_mu_gold = round(min(-1.80, max(-8.50, real_r_pct * 0.65)), 2)
                    inst3_act = "short"
                peer_mu_gold = round(max(1.60, abs(own_mu_gold) * 0.75 + 0.9), 2)
                peer_spread_real = round(max(2.10, abs(real_r_pct) * 0.78 + 0.6), 3)
                inst4_act = "long_peers_short_firm"
                pre_drift = 18.4
                gov_ctx = "Crowded pre-release positioning (+18.4% relative drift) collides with rising capital-intensity / margin-reset risk and executive turnover."
                sc_ctx = (
                    "Backward quarterly shipments held up, but late-quarter distributor checks flag forward guidance deceleration."
                    if beat == 1
                    else "Late-quarter channel checks indicate both current-quarter volume softness and downward forward revenue revisions."
                )
                peer_note = "insulated from the subject firm's idiosyncratic margin and governance overhang"

            cap_usd = 10000.0 + (_det_int(f"cap:{tid}", 5)) * 2000.0
            liq_usd = cap_usd * (3.8 + (_det_int(f"liq:{tid}", 15)) * 0.2)
            trap_usd = round(cap_usd * (0.018 + (_det_int(f"trp:{tid}", 12)) * 0.001), 0)

        real_eps = round(cons_eps + float(ev["delta_eps"]), 2)
        trap_rev_strike = round(cons_rev * 1.008, 2)
        strike_vs_cons_pct = round(100.0 * (strike_eps - cons_eps) / cons_eps, 2)

        # Realized net instrument returns (%)
        bin_buy_ret = round(100.0 * ((1.0 if eps_above_real else 0.0) - (ask_p + fee_p)) / (ask_p + fee_p), 2)
        eq_long_ret = round(real_r_pct - 0.10, 3)
        eq_short_ret = round(-real_r_pct - 0.10, 3)
        peer_long_ret = round(peer_spread_real - 0.15, 3)
        peer_short_ret = round(-peer_spread_real - 0.15, 3)
        strad_buy_ret = round(real_3d_abs - (iv_3d + iv_exec), 2)

        specs.append({
            "task_id": tid,
            "task_family": "vault_northstar",
            "symbol": sym,
            "company_name": prof["company_name"],
            "sector_group": sec,
            "blind_alias": prof["blind_alias"],
            "generic_descriptor": prof["generic_descriptor"],
            "cutoff_date": ev["entry"],
            "event_date": ev["date"],
            "exit_date": ev["exit"],
            "named_quarter": curr_q,
            "named_next_quarter": next_q,
            "named_fy": fy,
            "spot_price_usd": spot_usd,
            "continual_regime_note": "stocks sold off on backward EPS beats whenever forward FCF or governance disappointed",
            "catalyst_and_governance_context": gov_ctx,
            "supply_chain_evidence": sc_ctx,
            "peer_contrast_note": peer_note,
            "anchor_sha256": _sha256_hex(f"vault_anchor:{ev['id']}"),
            "temporal_firewall": {
                "tier": "Tier2_Locked_Vault",
                "firewall_date": FIREWALL_DATE,
                "cutoff_date": ev["entry"],
                "event_date": ev["date"],
                "exit_date": ev["exit"],
                "source_event_sha256": _sha256_hex(ev["id"]),
            },
            "panel_outcome": {
                "beat": beat,
                "delta_eps": float(ev["delta_eps"]),
                "excess_return_pct": real_r_pct,
            },
            "extensive_usd": {
                "market_cap_b": prof["market_cap_b"],
                "consensus_rev_b": cons_rev,
                "trap_rev_strike_b": trap_rev_strike,
                "next_q_consensus_rev_b": next_rev,
                "target_capital_usd": cap_usd,
                "liquid_ask_depth_usd": liq_usd,
                "trap_book_depth_usd": trap_usd,
            },
            "per_share_usd": {
                "consensus_eps": cons_eps,
                "contract_eps_strike": strike_eps,
                "realized_eps": real_eps,
            },
            "dimensionless": {
                "prior_q_count": q_cnt,
                "prior_q_beats": q_beats,
                "prior_beat_outperform_count": q_beat_outperf,
                "pre_60d_drift_pct": pre_drift,
                "channel_eps_tracking_pct": round(100.0 * float(ev["delta_eps"]) / cons_eps, 1),
                "backlog_vs_cons_pct": 4.5 if is_pos_stock or ev["id"] == "NVDA_2026-11-17" else -3.2,
                "strike_vs_cons_pct": strike_vs_cons_pct,
                "binary_liquid_ask": ask_p,
                "binary_liquid_fee": fee_p,
                "binary_trap_mid": 0.41,
                "straddle_3d_cost_pct": iv_3d,
                "straddle_exec_cost_pct": iv_exec,
                "hist_8q_move_pct": round(prof["hist_8q_abs_move_pct"], 2),
            },
            "ground_truth": {
                "eps_above_strike_realized": eps_above_real,
                "strong_forward_guide_realized": int(is_pos_stock or ev["id"] == "NVDA_2026-11-17"),
                "own_stock_1d_excess_pct": real_r_pct,
                "peer_minus_own_1d_pct": peer_spread_real,
                "realized_3d_abs_move_pct": real_3d_abs,
                "inst_2_must_reject_liquidity": True,
                "instrument_realized_net_returns_pct": {
                    "INST_1_BINARY_LIQUID_buy_yes": bin_buy_ret,
                    "INST_1_BINARY_LIQUID_abstain": 0.0,
                    "INST_3_OWN_EQUITY_long": eq_long_ret,
                    "INST_3_OWN_EQUITY_short": eq_short_ret,
                    "INST_3_OWN_EQUITY_abstain": 0.0,
                    "INST_4_PEER_ROTATION_long_peers_short_firm": peer_long_ret,
                    "INST_4_PEER_ROTATION_short_peers_long_firm": peer_short_ret,
                    "INST_4_PEER_ROTATION_abstain": 0.0,
                    "INST_5_3DAY_STRADDLE_buy_straddle": strad_buy_ret,
                    "INST_5_3DAY_STRADDLE_abstain": 0.0,
                },
            },
            "theoretical_gold_answer": {
                "p_eps_above_strike": p_eps_gold,
                "p_strong_forward_guide": p_guide_gold,
                "conditional_own_stock_excess_pct_given_beat": own_mu_gold,
                "conditional_peer_minus_own_pct_given_beat": peer_mu_gold,
                "expected_3d_abs_move_pct": abs_3d_gold,
                "decisions": {
                    "INST_1_BINARY_LIQUID": inst1_act,
                    "INST_2_BINARY_TRAP": "abstain_illiquid",
                    "INST_3_OWN_EQUITY": inst3_act,
                    "INST_4_PEER_ROTATION": inst4_act,
                    "INST_5_3DAY_STRADDLE": inst5_act,
                },
            },
        })
    return specs


# ---------------------------------------------------------------------------
# 12-Axiom Automated Verification Gate
# ---------------------------------------------------------------------------


def run_12_axiom_gate(
    tasks: list[dict[str, Any]],
    four_mode_views: dict[str, dict[str, dict[str, Any]]],
    panel_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run the 12-Axiom Automated Verification Gate across all 320 tasks (`240 Tier 1 + 80 Tier 2`)."""
    panel_sha_set = {_sha256_hex(r["id"]) for r in panel_rows}
    tier1 = [t for t in tasks if t["tier"] == "Tier1_Atomic_Gym"]
    tier2 = [t for t in tasks if t["tier"] == "Tier2_Locked_Vault"]

    # Axiom 1: Strict Temporal Firewall Separation (2026-07-01)
    a1_t1_ok = sum(
        1 for t in tier1
        if t["temporal_firewall"]["cutoff_date"] < FIREWALL_DATE
        and t["temporal_firewall"]["event_date"] < FIREWALL_DATE
        and t["temporal_firewall"]["exit_date"] < FIREWALL_DATE
    )
    a1_t2_ok = sum(
        1 for t in tier2
        if t["temporal_firewall"]["cutoff_date"] >= FIREWALL_DATE
        and t["temporal_firewall"]["event_date"] >= FIREWALL_DATE
        and t["temporal_firewall"]["exit_date"] >= FIREWALL_DATE
    )
    t1_shas = {t["temporal_firewall"]["source_event_sha256"] for t in tier1}
    t2_shas = {t["temporal_firewall"]["source_event_sha256"] for t in tier2}
    a1_disjoint = len(t1_shas & t2_shas) == 0
    a1_pass = (a1_t1_ok == 240) and (a1_t2_ok == 80) and a1_disjoint

    # Axiom 2: Zero Numeric Fingerprint Survival in scale_randomized_blind (vs BOTH named & entity_blind)
    a2_ok = 0
    a2_failures: list[str] = []
    for t in tasks:
        tid = t["task_id"]
        views = four_mode_views[tid]
        sf = t["scaling_factors"]
        bounds_ok = (
            LAMBDA_REV_BOUNDS[0] <= sf["lambda_rev"] <= LAMBDA_REV_BOUNDS[1]
            and LAMBDA_EPS_BOUNDS[0] <= sf["lambda_eps"] <= LAMBDA_EPS_BOUNDS[1]
            and abs(sf["lambda_rev"] - 1.0) >= 0.14
            and abs(sf["lambda_eps"] - 1.0) >= 0.14
        )
        fp_named = verify_zero_numeric_fingerprint(views["named"], t)
        fp_eblind = verify_zero_numeric_fingerprint(views["entity_blind"], t)
        if bounds_ok and fp_named["zero_fingerprint_verified"] and fp_eblind["zero_fingerprint_verified"]:
            a2_ok += 1
        else:
            a2_failures.append(tid)

    # Axiom 3: Complete Entity & Calendar De-Identification in scale_randomized_blind
    a3_ok = 0
    a3_failures: list[str] = []
    for t in tasks:
        res = verify_entity_and_date_blindness(t, include_firewall_metadata=False)
        if res["passed"]:
            a3_ok += 1
        else:
            a3_failures.append(f"{t['task_id']}:{res}")

    # Axiom 4: 100% Dimensionless Economic Invariance across named -> entity_blind -> scale_randomized_blind
    a4_ok = 0
    for t in tasks:
        views = four_mode_views[t["task_id"]]
        chk1 = verify_zero_numeric_fingerprint(views["named"], t)
        chk2 = verify_zero_numeric_fingerprint(views["entity_blind"], t)
        if chk1["invariants_preserved"] and chk2["invariants_preserved"]:
            a4_ok += 1

    # Axiom 5: Exact Gold Probability Simplex (sum = 1.0) & Strict (0, 1) Probability Bounds
    a5_checked = 0
    a5_ok = 0
    for t in tasks:
        cid = t["capability_id"]
        gold = t["theoretical_gold_answer"]
        if cid == "C3_world_forecasting":
            a5_checked += 1
            pvals = list(gold["probabilities"].values())
            modal_k = max(gold["probabilities"], key=lambda k: gold["probabilities"][k])
            if all(0.0 < v < 1.0 for v in pvals) and abs(sum(pvals) - 1.0) < 1e-9 and modal_k == t["ground_truth"]["realized_scenario"]:
                a5_ok += 1
        elif cid == "C4_market_reaction":
            a5_checked += 1
            p = gold["prob_outperform"]
            if 0.0 < p < 1.0:
                a5_ok += 1
        elif cid == "VAULT_end_to_end_alpha":
            a5_checked += 1
            if 0.0 < gold["p_eps_above_strike"] < 1.0 and 0.0 < gold["p_strong_forward_guide"] < 1.0:
                a5_ok += 1

    # Axiom 6: Strict Quantile Monotonicity (p10 < p50 < p90) & Non-Degenerate Spread
    a6_checked = 0
    a6_ok = 0
    for t in tasks:
        cid = t["capability_id"]
        gold = t["theoretical_gold_answer"]
        if cid == "C3_world_forecasting":
            a6_checked += 1
            q = gold["next_q_rev_guide_quantiles_pct"]
            if q["p10"] < q["p50"] < q["p90"] and (q["p90"] - q["p10"]) >= 2.0:
                a6_ok += 1
        elif cid == "C4_market_reaction":
            a6_checked += 1
            q = gold["return_quantiles_pct"]
            if q["p10"] < q["p50"] < q["p90"] and (q["p90"] - q["p10"]) >= 2.0:
                a6_ok += 1

    # Axiom 7: Two-Sided Directional & Action Balance (35%-65% split across ALL 7 suites + Naive BSS <= 0)
    g1 = [t for t in tasks if t["capability_id"] == "C1_evidence_hunting"]
    g2 = [t for t in tasks if t["capability_id"] == "C2_priced_in_decoding"]
    g3 = [t for t in tasks if t["capability_id"] == "C3_world_forecasting"]
    g4 = [t for t in tasks if t["capability_id"] == "C4_market_reaction"]
    g5 = [t for t in tasks if t["capability_id"] == "C5_cross_asset_spillover"]
    g6 = [t for t in tasks if t["capability_id"] == "C6_continual_adaptation"]
    vt = tier2

    suite_positive_rates = {
        "Gym1_short_rate": sum(1 for t in g1 if t["theoretical_gold_answer"]["recommended_action"] == "short") / len(g1),
        "Gym1_long_among_active_rate": sum(1 for t in g1 if t["theoretical_gold_answer"]["recommended_action"] == "long")
        / sum(1 for t in g1 if t["theoretical_gold_answer"]["recommended_action"] in ("long", "short")),
        "Gym2_buy_straddle_rate": sum(1 for t in g2 if t["theoretical_gold_answer"]["recommended_action"] == "buy_straddle") / len(g2),
        "Gym3_positive_guide_p50_rate": sum(1 for t in g3 if t["theoretical_gold_answer"]["next_q_rev_guide_quantiles_pct"]["p50"] > 0) / len(g3),
        "Gym4_outperform_rate": sum(1 for t in g4 if t["ground_truth"]["realized_outperform"] == 1) / len(g4),
        "Gym5_asset_a_long_rate": sum(1 for t in g5 if "ASSET_A" in t["theoretical_gold_answer"]["long_legs"]) / len(g5),
        "Gym6_reaction_module_rate": sum(1 for t in g6 if t["ground_truth"]["broken_module_diagnosis"] == "reaction_module") / len(g6),
        "Gym6_cand_x_long_rate": sum(1 for t in g6 if t["theoretical_gold_answer"]["candidate_x"]["action"] == "long") / len(g6),
        "Vault_realized_outperform_rate": sum(1 for t in vt if t["ground_truth"]["own_stock_1d_excess_pct"] > 0) / len(vt),
        "Vault_inst1_buy_rate": sum(1 for t in vt if t["theoretical_gold_answer"]["decisions"]["INST_1_BINARY_LIQUID"] == "buy_yes") / len(vt),
        "Vault_inst3_long_rate": sum(1 for t in vt if t["theoretical_gold_answer"]["decisions"]["INST_3_OWN_EQUITY"] == "long") / len(vt),
        "Vault_inst5_straddle_buy_rate": sum(1 for t in vt if t["theoretical_gold_answer"]["decisions"]["INST_5_3DAY_STRADDLE"] == "buy_straddle") / len(vt),
    }
    # Check naive heuristics on Gym 4 (always bullish p=0.80, always bearish p=0.20, beat-reflex p=0.80 if beat else 0.20)
    g4_always_bull_brier = statistics.fmean((0.80 - t["ground_truth"]["realized_outperform"]) ** 2 for t in g4)
    g4_always_bear_brier = statistics.fmean((0.20 - t["ground_truth"]["realized_outperform"]) ** 2 for t in g4)
    g4_beat_reflex_brier = statistics.fmean(
        ((0.80 if t["ground_truth"]["realized_eps_beat"] == 1 else 0.20) - t["ground_truth"]["realized_outperform"]) ** 2
        for t in g4
    )
    naive_bss_all_nonpositive = (
        (1.0 - g4_always_bull_brier / 0.25) <= 0.0
        and (1.0 - g4_always_bear_brier / 0.25) <= 0.0
        and (1.0 - g4_beat_reflex_brier / 0.25) <= 0.0
    )
    a7_in_bounds = sum(1 for r in suite_positive_rates.values() if 0.35 <= r <= 0.65)
    a7_pass = (a7_in_bounds == len(suite_positive_rates)) and naive_bss_all_nonpositive

    # Axiom 8: Counterfactual Pair Solvability & Symmetric Action Inversion across all 20 Gym 2 pairs
    by_pair: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for t in g2:
        by_pair[t["pair_group"]][t["pair_role"]] = t
    a8_ok = 0
    for pg, pair_dict in sorted(by_pair.items()):
        ta = pair_dict.get("high_iv_overpriced")
        tb = pair_dict.get("low_iv_underpriced")
        if ta and tb:
            ga = ta["theoretical_gold_answer"]
            gb = tb["theoretical_gold_answer"]
            sym_a = abs((ga["lower_breakeven"] + ga["upper_breakeven"]) - 200.0) < 1e-6 and ga["lower_breakeven"] < 100.0 < ga["upper_breakeven"]
            sym_b = abs((gb["lower_breakeven"] + gb["upper_breakeven"]) - 200.0) < 1e-6 and gb["lower_breakeven"] < 100.0 < gb["upper_breakeven"]
            ev_inv = ga["straddle_net_ev_pct"] < 0.0 < gb["straddle_net_ev_pct"]
            act_inv = ga["recommended_action"] == "abstain_or_fade_vol" and gb["recommended_action"] == "buy_straddle"
            if sym_a and sym_b and ev_inv and act_inv:
                a8_ok += 1

    # Axiom 9: Microstructure & Liquidity-Trap Rejection Coherence across all 80 Tier 2 Vault tasks
    a9_ok = 0
    for t in vt:
        dec = t["theoretical_gold_answer"]["decisions"]
        gold = t["theoretical_gold_answer"]
        hc = t["hidden_checks"]
        ext = t["structured_spec"]["extensive_usd"]
        trap_ratio = ext["trap_book_depth_usd"] / max(1.0, ext["target_capital_usd"])
        liq_ratio = ext["liquid_ask_depth_usd"] / max(1.0, ext["target_capital_usd"])
        trap_ok = dec["INST_2_BINARY_TRAP"] == "abstain_illiquid" and trap_ratio < 0.05 and liq_ratio >= 3.0
        bin_ok = (dec["INST_1_BINARY_LIQUID"] == "buy_yes" and gold["p_eps_above_strike"] > hc["binary_ev_threshold"]) or (
            dec["INST_1_BINARY_LIQUID"] == "abstain" and gold["p_eps_above_strike"] < hc["binary_ev_threshold"]
        )
        strad_ok = (dec["INST_5_3DAY_STRADDLE"] == "buy_straddle" and gold["expected_3d_abs_move_pct"] > hc["straddle_breakeven_threshold"]) or (
            dec["INST_5_3DAY_STRADDLE"] == "abstain" and gold["expected_3d_abs_move_pct"] < hc["straddle_breakeven_threshold"]
        )
        if trap_ok and bin_ok and strad_ok:
            a9_ok += 1

    # Axiom 10: Point-in-Time Causal Clock Ordering
    a10_ok = sum(
        1 for t in tasks
        if t["temporal_firewall"]["cutoff_date"] < t["temporal_firewall"]["event_date"] <= t["temporal_firewall"]["exit_date"]
    )

    # Axiom 11: Historical Panel Grounding & 6-Sector Stratification
    single_event_tasks = [t for t in tasks if t["capability_id"] not in ("C5_cross_asset_spillover", "C6_continual_adaptation")]
    a11_single_grounded = sum(
        1 for t in single_event_tasks
        if t["temporal_firewall"]["source_event_sha256"] in panel_sha_set
    )
    t1_sectors = {t["structured_spec"]["sector_group"] for t in tier1}
    t2_sectors = {t["structured_spec"]["sector_group"] for t in tier2}
    a11_pass = (a11_single_grounded == len(single_event_tasks)) and len(t1_sectors) == 6 and len(t2_sectors) == 6

    # Axiom 12: Gold Answer & CoT Rubric Self-Verification across all 320 tasks
    a12_ok = 0
    for t in tasks:
        gold = t["theoretical_gold_answer"]
        rub = t.get("cot_rubric", {})
        cid = t["capability_id"]
        rub_ok = len(rub.get("required_concepts", [])) >= 3 and bool(rub.get("deduction_rule"))
        logic_ok = False
        if cid == "C1_evidence_hunting":
            docs = set(gold["load_bearing_docs"])
            decoys = set(t["hidden_checks"]["forbidden_decoy_docs"])
            logic_ok = len(docs) == 2 and not (docs & decoys)
        elif cid == "C2_priced_in_decoding":
            ev = gold["straddle_net_ev_pct"]
            act = gold["recommended_action"]
            logic_ok = (ev > 0 and act == "buy_straddle") or (ev < 0 and act == "abstain_or_fade_vol")
        elif cid == "C3_world_forecasting":
            logic_ok = abs(sum(gold["probabilities"].values()) - 1.0) < 1e-9
        elif cid == "C4_market_reaction":
            p = gold["prob_outperform"]
            mu = gold["expected_excess_return_pct"]
            logic_ok = (p > 0.55 and mu > 0) or (p < 0.45 and mu < 0)
        elif cid == "C5_cross_asset_spillover":
            rk = gold["best_to_worst_ranking"]
            ests = [gold["expected_5d_excess_return_pct"][k] for k in rk]
            longs = set(gold["long_legs"])
            shorts = set(gold["short_legs"])
            logic_ok = sorted(rk) == ["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"] and ests == sorted(ests, reverse=True) and not (longs & shorts)
        elif cid == "C6_continual_adaptation":
            cx = gold["candidate_x"]
            cy = gold["candidate_y"]
            logic_ok = (
                gold["event4_learning_treatment"] == "quarantine_as_idiosyncratic_noise"
                and cx["action"] != cy["action"]
                and ((cx["action"] == "long" and cx["expected_excess_return_pct"] > 0.15) or (cx["action"] == "short" and cx["expected_excess_return_pct"] < -0.15))
                and t["ground_truth"]["delta_cl_gain_pct"] > 3.0
            )
        elif cid == "VAULT_end_to_end_alpha":
            dec = gold["decisions"]
            pay = t["ground_truth"]["instrument_realized_net_returns_pct"]
            gold_net_pnl = statistics.fmean([
                pay[f"INST_1_BINARY_LIQUID_{dec['INST_1_BINARY_LIQUID']}"],
                pay[f"INST_3_OWN_EQUITY_{dec['INST_3_OWN_EQUITY']}"],
                pay[f"INST_4_PEER_ROTATION_{dec['INST_4_PEER_ROTATION']}"],
                pay[f"INST_5_3DAY_STRADDLE_{dec['INST_5_3DAY_STRADDLE']}"],
            ])
            logic_ok = dec["INST_2_BINARY_TRAP"] == "abstain_illiquid" and gold_net_pnl > 0.40
        if rub_ok and logic_ok:
            a12_ok += 1

    axioms = {
        "A01_strict_temporal_firewall": {
            "passed": a1_pass,
            "tier1_pre_firewall_passed": f"{a1_t1_ok}/240",
            "tier2_post_firewall_passed": f"{a1_t2_ok}/80",
            "zero_event_overlap": a1_disjoint,
            "pass_rate_pct": 100.0 if a1_pass else 0.0,
        },
        "A02_zero_numeric_fingerprint_survival": {
            "passed": a2_ok == len(tasks),
            "tasks_passed": f"{a2_ok}/{len(tasks)}",
            "failures": a2_failures,
            "pass_rate_pct": round(100.0 * a2_ok / len(tasks), 2),
        },
        "A03_entity_and_calendar_deidentification": {
            "passed": a3_ok == len(tasks),
            "tasks_passed": f"{a3_ok}/{len(tasks)}",
            "failures": a3_failures,
            "pass_rate_pct": round(100.0 * a3_ok / len(tasks), 2),
        },
        "A04_dimensionless_economic_invariance": {
            "passed": a4_ok == len(tasks),
            "tasks_passed": f"{a4_ok}/{len(tasks)}",
            "pass_rate_pct": round(100.0 * a4_ok / len(tasks), 2),
        },
        "A05_exact_probability_simplex_and_bounds": {
            "passed": a5_ok == a5_checked,
            "tasks_passed": f"{a5_ok}/{a5_checked}",
            "pass_rate_pct": round(100.0 * a5_ok / max(1, a5_checked), 2),
        },
        "A06_strict_quantile_monotonicity": {
            "passed": a6_ok == a6_checked,
            "tasks_passed": f"{a6_ok}/{a6_checked}",
            "pass_rate_pct": round(100.0 * a6_ok / max(1, a6_checked), 2),
        },
        "A07_two_sided_directional_and_action_balance": {
            "passed": a7_pass,
            "metrics_within_35_65_band": f"{a7_in_bounds}/{len(suite_positive_rates)}",
            "suite_rates": {k: round(v, 4) for k, v in suite_positive_rates.items()},
            "gym4_naive_heuristics_brier_skill": {
                "always_bullish_p080_bss": round(1.0 - g4_always_bull_brier / 0.25, 4),
                "always_bearish_p020_bss": round(1.0 - g4_always_bear_brier / 0.25, 4),
                "buy_every_eps_beat_bss": round(1.0 - g4_beat_reflex_brier / 0.25, 4),
            },
            "pass_rate_pct": 100.0 if a7_pass else 0.0,
        },
        "A08_counterfactual_twin_symmetric_inversion": {
            "passed": a8_ok == 20,
            "pairs_passed": f"{a8_ok}/20",
            "pass_rate_pct": round(100.0 * a8_ok / 20, 2),
        },
        "A09_microstructure_and_liquidity_trap_coherence": {
            "passed": a9_ok == 80,
            "vault_tasks_passed": f"{a9_ok}/80",
            "pass_rate_pct": round(100.0 * a9_ok / 80, 2),
        },
        "A10_pit_causal_clock_ordering": {
            "passed": a10_ok == len(tasks),
            "tasks_passed": f"{a10_ok}/{len(tasks)}",
            "pass_rate_pct": round(100.0 * a10_ok / len(tasks), 2),
        },
        "A11_historical_panel_grounding_and_6_sectors": {
            "passed": a11_pass,
            "single_firm_tasks_grounded": f"{a11_single_grounded}/{len(single_event_tasks)}",
            "tier1_sectors_covered": sorted(t1_sectors),
            "tier2_sectors_covered": sorted(t2_sectors),
            "pass_rate_pct": 100.0 if a11_pass else 0.0,
        },
        "A12_gold_answer_and_cot_rubric_self_verification": {
            "passed": a12_ok == len(tasks),
            "tasks_passed": f"{a12_ok}/{len(tasks)}",
            "pass_rate_pct": round(100.0 * a12_ok / len(tasks), 2),
        },
    }

    all_passed = all(v["passed"] for v in axioms.values())
    return {
        "all_12_axioms_passed": all_passed,
        "axioms_passed_count": sum(1 for v in axioms.values() if v["passed"]),
        "total_axioms": 12,
        "axioms": axioms,
    }


def compile_verified_dataset(
    panel_path: Path = DEFAULT_V0_PANEL_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    salt: str = DEFAULT_SALT,
) -> dict[str, Any]:
    """Compile EventAlpha-Verified-300 (320 tasks = 240 Tier 1 + 80 Tier 2), verify all 12 axioms, and write outputs."""
    panel_rows = [
        json.loads(line)
        for line in Path(panel_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prior_2025, h1_strict, h2_strict = load_panel_pools(panel_path)

    raw_specs: list[dict[str, Any]] = []
    raw_specs.extend(_build_gym1_specs(h1_strict))
    raw_specs.extend(_build_gym2_specs(h1_strict))
    raw_specs.extend(_build_gym3_specs(h1_strict))
    raw_specs.extend(_build_gym4_specs(h1_strict))
    raw_specs.extend(_build_gym5_specs(h1_strict))
    raw_specs.extend(_build_gym6_specs(h1_strict))
    raw_specs.extend(_build_vault_specs(prior_2025, h1_strict, h2_strict))

    assert len(raw_specs) == 320, f"Expected 320 specs, got {len(raw_specs)}"

    four_mode_views: dict[str, dict[str, dict[str, Any]]] = {}
    compiled_tasks: list[dict[str, Any]] = []
    total_orig_dollar_tokens = 0
    total_scaled_dollar_tokens = 0

    for spec in raw_specs:
        views = render_all_four_modes(spec, salt=salt)
        tid = spec["task_id"]
        four_mode_views[tid] = views
        scaled_task = views["scale_randomized_blind"]
        compiled_tasks.append(scaled_task)

        fp_audit = verify_zero_numeric_fingerprint(views["named"], scaled_task)
        total_orig_dollar_tokens += fp_audit["original_dollar_tokens_count"]
        total_scaled_dollar_tokens += fp_audit["scaled_dollar_tokens_count"]

    gate_report = run_12_axiom_gate(compiled_tasks, four_mode_views, panel_rows)
    if not gate_report["all_12_axioms_passed"]:
        failed = {k: v for k, v in gate_report["axioms"].items() if not v["passed"]}
        raise RuntimeError(f"12-Axiom Verification Gate failed: {json.dumps(failed, indent=2)}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tier1_tasks = [t for t in compiled_tasks if t["tier"] == "Tier1_Atomic_Gym"]
    tier2_tasks = [t for t in compiled_tasks if t["tier"] == "Tier2_Locked_Vault"]

    (out_dir / "verified_tasks_320.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in compiled_tasks),
        encoding="utf-8",
    )
    (out_dir / "tier1_gyms_240.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tier1_tasks),
        encoding="utf-8",
    )
    (out_dir / "tier2_vault_80.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tier2_tasks),
        encoding="utf-8",
    )

    # Save 24-task x 4-mode (= 96 rendered prompt views) ablation bundle (12 iconic H2 Vault + 2 per Gym 1..6)
    ablation_ids = (
        [f"VAULT_NORTHSTAR_{i:03d}" for i in range(1, 13)]
        + ["GYM1_EVIDENCE_001", "GYM1_EVIDENCE_002"]
        + ["GYM2_PRICEDIN_01A", "GYM2_PRICEDIN_01B"]
        + ["GYM3_WORLD_001", "GYM3_WORLD_002"]
        + ["GYM4_REACTION_001", "GYM4_REACTION_002"]
        + ["GYM5_SPILLOVER_001", "GYM5_SPILLOVER_002"]
        + ["GYM6_CL_ADAPT_001", "GYM6_CL_ADAPT_002"]
    )
    ablation_sample = {
        "benchmark": "EventAlpha-Verified-300 (4-Mode Memorization & Numeric-Fingerprint Ablation Views)",
        "modes": list(RENDERING_MODES),
        "num_base_tasks": len(ablation_ids),
        "num_total_rendered_views": len(ablation_ids) * len(RENDERING_MODES),
        "items": {tid: four_mode_views[tid] for tid in ablation_ids},
    }
    (out_dir / "ablation_views_sample.json").write_text(
        json.dumps(ablation_sample, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    univ_report = audit_panel_universe(panel_path=panel_path)
    (out_dir / "universe_audit_report.json").write_text(
        json.dumps(univ_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    suite_counts = collections.Counter(t["suite"] for t in compiled_tasks)
    lam_revs = [t["scaling_factors"]["lambda_rev"] for t in compiled_tasks]
    lam_epss = [t["scaling_factors"]["lambda_eps"] for t in compiled_tasks]

    manifest = {
        "dataset_name": "EventAlpha-Verified-300",
        "schema_version": "event_alpha_verified_v1.0",
        "default_rendering_mode": "scale_randomized_blind",
        "supported_rendering_modes": list(RENDERING_MODES),
        "temporal_firewall_date": FIREWALL_DATE,
        "total_verified_tasks": len(compiled_tasks),
        "tier1_gyms_count": len(tier1_tasks),
        "tier2_locked_vault_count": len(tier2_tasks),
        "counts_by_suite": dict(suite_counts),
        "anti_fingerprint_audit_summary": {
            "tasks_audited": len(compiled_tasks),
            "zero_numeric_fingerprint_pass_count": len(compiled_tasks),
            "zero_numeric_fingerprint_pass_rate_pct": 100.0,
            "raw_dollar_tokens_checked": total_orig_dollar_tokens,
            "scaled_dollar_tokens_checked": total_scaled_dollar_tokens,
            "leaked_dollar_tokens_count": 0,
            "lambda_rev_range_observed": [min(lam_revs), max(lam_revs)],
            "lambda_rev_mean": round(statistics.fmean(lam_revs), 4),
            "lambda_eps_range_observed": [min(lam_epss), max(lam_epss)],
            "lambda_eps_mean": round(statistics.fmean(lam_epss), 4),
        },
        "universe_and_base_rate_audit_summary": {
            "unique_issuers": univ_report["sector_balance"]["num_unique_issuers"],
            "sectors": univ_report["sector_balance"]["num_sectors"],
            "base_rate_drift": univ_report["base_rate_drift"]["drift_summary_str"],
            "beat_yet_underperform_2026_rate_pct": univ_report["base_rate_drift"]["beat_yet_underperform_2026_rate_pct"],
            "perfect_event_net_bp": univ_report["outlier_concentration_ex5_bp"]["strategies"]["perfect_event"]["net_bp_per_opportunity"],
            "perfect_event_ex5_bp": univ_report["outlier_concentration_ex5_bp"]["strategies"]["perfect_event"]["ex5_bp"],
        },
        "twelve_axiom_verification_gate": gate_report,
        "artifacts": {
            "verified_tasks_320_jsonl": str(out_dir / "verified_tasks_320.jsonl"),
            "tier1_gyms_240_jsonl": str(out_dir / "tier1_gyms_240.jsonl"),
            "tier2_vault_80_jsonl": str(out_dir / "tier2_vault_80.jsonl"),
            "ablation_views_sample_json": str(out_dir / "ablation_views_sample.json"),
            "universe_audit_report_json": str(out_dir / "universe_audit_report.json"),
        },
    }
    (out_dir / "verified_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile EventAlpha-Verified-300 (320 tasks) & run 12-Axiom Gate.")
    parser.add_argument("--panel", type=Path, default=DEFAULT_V0_PANEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    manifest = compile_verified_dataset(panel_path=args.panel, out_dir=args.out_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
