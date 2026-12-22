"""Point-in-Time (PIT) Universe Selection Protocol & Survivorship / Base-Rate Drift Audit.

Addresses top-conference reviewer scrutiny regarding:
  1. Retrospective hand-picked blue-chip survivorship bias vs mechanical Point-in-Time
     (market-cap + trailing 60d dollar liquidity + options spread) universe construction.
  2. Exact sector stratification & Herfindahl-Hirschman Index (HHI) balance across the
     48-issuer / 380-event historical panel (`6 sectors x 8 issuers`).
  3. Upward EPS beat base-rate drift (`79.17% in 2025 -> 90.43% in 2026`, `+11.26 pp`)
     and the "Beat-yet-Drop" hazard (`86/170 = 50.59%` of 2026 EPS beats underperformed SPY,
     including all 5 largest 2026 drawdowns).
  4. Right-tail outlier concentration (`ex5_bp`): even an oracle knowing EPS beat/miss
     ahead of time (`perfect_event`, `+20.43 bp/opp` net of 10 bp) drops to `-34.54 bp/opp`
     once its top 5 winning trades out of 188 are zeroed (`FF`: `+0.21 -> -8.28 bp`,
     `UF`: `-6.42 -> -14.91 bp`, `UU`: `-6.57 -> -22.62 bp`, `always`: `-16.75 -> -71.72 bp`).

Zero external dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_V0_PANEL_PATH = Path("/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl")

PIT_UNIVERSE_SELECTION_PROTOCOL: dict[str, Any] = {
    "protocol_id": "EventAlpha_PIT_Mechanical_Universe_v1",
    "retrospective_v0_disclosure": (
        "The v0 historical replay panel (Jan 2025 - Nov 2026, 48 US equities, 380 quarterly events) "
        "was stratified across 6 GICS super-sector groups x 8 large-cap liquid issuers selected ex-post. "
        "Because all 48 constituents survived continuously through Nov 2026 without delisting or bankruptcy, "
        "unadjusted historical replay exhibits upward mega-cap survivorship & analyst-management beat bias "
        "(EPS beat base rate drifting from 79.17% in 2025 to 90.43% in 2026) and severe right-tail outlier "
        "fragility (ex5_bp < 0 across all linear beat-following strategies)."
    ),
    "prospective_mechanical_pit_rules": {
        "rebalance_clock": "Frozen at 16:00 ET on the final NYSE trading session prior to each calendar quarter (T_rebalance).",
        "hard_eligibility_filters_at_T_rebalance": {
            "primary_exchange": ["NYSE", "NASDAQ"],
            "security_type": "US common equity (exclude ADRs, ETFs, closed-end funds, SPACs)",
            "min_pit_float_market_cap_usd_b": 25.0,
            "min_trailing_60d_median_dollar_volume_usd_m": 250.0,
            "max_front_month_atm_straddle_bid_ask_spread_bp": 25.0,
            "min_active_sell_side_eps_estimates": 4,
        },
        "sector_stratified_ranking_formula": (
            "Within each of the 6 super-sectors, compute composite liquidity-size score "
            "S_i = 0.5 * pct_rank(PIT_Market_Cap_i) + 0.5 * pct_rank(ADDV_60d_i) using strictly pre-T_rebalance "
            "data, and lock the top K = 8 issuers per sector (ties broken lexicographically by permno/symbol)."
        ),
        "mid_quarter_delisting_and_halt_retention": (
            "Constituents locked at T_rebalance CANNOT be retroactively dropped if halted, acquired, "
            "bankrupt, or postponed mid-quarter. Halted/untradable cutoffs record explicit non-fill (0 PnL "
            "if prior to entry, or terminal delisting settlement return if post-entry) to eliminate survivorship pruning."
        ),
    },
}


@dataclass(frozen=True)
class PITIssuerSnapshot:
    """Point-in-Time pre-quarter snapshot for mechanical universe eligibility & ranking."""

    as_of_date: str
    symbol: str
    sector_group: str
    exchange: str
    is_common_equity: bool
    pit_market_cap_b: float
    addv_60d_m: float
    atm_straddle_spread_bp: float
    analyst_eps_count: int
    subsequent_mid_quarter_status: str = "active"  # e.g., "active", "acquired", "halted", "delisted_distress"


def select_pit_universe(
    snapshots: list[PITIssuerSnapshot],
    rebalance_cutoff_date: str,
    k_per_sector: int = 8,
    min_market_cap_b: float = 25.0,
    min_addv_60d_m: float = 250.0,
    max_atm_straddle_spread_bp: float = 25.0,
    min_analyst_count: int = 4,
) -> dict[str, Any]:
    """Deterministically select a survivorship-free Point-in-Time sector-stratified universe."""
    for snap in snapshots:
        if snap.as_of_date > rebalance_cutoff_date:
            raise ValueError(
                f"PIT lookahead violation: snapshot for {snap.symbol} dated {snap.as_of_date} "
                f"exceeds rebalance cutoff {rebalance_cutoff_date}"
            )

    eligible_by_sector: dict[str, list[PITIssuerSnapshot]] = collections.defaultdict(list)
    rejected: list[dict[str, Any]] = []

    for snap in snapshots:
        reasons: list[str] = []
        if snap.exchange not in ("NYSE", "NASDAQ"):
            reasons.append("ineligible_exchange")
        if not snap.is_common_equity:
            reasons.append("not_common_equity")
        if snap.pit_market_cap_b < min_market_cap_b:
            reasons.append("below_min_market_cap")
        if snap.addv_60d_m < min_addv_60d_m:
            reasons.append("below_min_addv_60d")
        if snap.atm_straddle_spread_bp > max_atm_straddle_spread_bp:
            reasons.append("options_spread_too_wide")
        if snap.analyst_eps_count < min_analyst_count:
            reasons.append("insufficient_analyst_coverage")

        if reasons:
            rejected.append({"symbol": snap.symbol, "sector_group": snap.sector_group, "reasons": reasons})
        else:
            eligible_by_sector[snap.sector_group].append(snap)

    selected_by_sector: dict[str, list[dict[str, Any]]] = {}
    all_selected: list[dict[str, Any]] = []

    for sector in sorted(eligible_by_sector):
        pool = eligible_by_sector[sector]
        n = len(pool)
        cap_sorted = sorted(pool, key=lambda x: (x.pit_market_cap_b, x.symbol))
        addv_sorted = sorted(pool, key=lambda x: (x.addv_60d_m, x.symbol))
        cap_rank = {x.symbol: (i + 1) / n for i, x in enumerate(cap_sorted)}
        addv_rank = {x.symbol: (i + 1) / n for i, x in enumerate(addv_sorted)}

        scored = []
        for x in pool:
            comp_score = round(0.5 * cap_rank[x.symbol] + 0.5 * addv_rank[x.symbol], 6)
            rec = {
                **asdict(x),
                "composite_pit_score": comp_score,
                "retained_despite_subsequent_exit": x.subsequent_mid_quarter_status != "active",
            }
            scored.append(rec)

        scored.sort(key=lambda r: (-r["composite_pit_score"], -r["pit_market_cap_b"], r["symbol"]))
        chosen = scored[:k_per_sector]
        selected_by_sector[sector] = chosen
        all_selected.extend(chosen)

    retained_non_active = [r["symbol"] for r in all_selected if r["retained_despite_subsequent_exit"]]
    return {
        "rebalance_cutoff_date": rebalance_cutoff_date,
        "k_per_sector": k_per_sector,
        "total_candidates": len(snapshots),
        "total_eligible": sum(len(v) for v in eligible_by_sector.values()),
        "total_selected": len(all_selected),
        "selected_symbols": [r["symbol"] for r in all_selected],
        "selected_by_sector": selected_by_sector,
        "retained_mid_quarter_delistings_or_halts": retained_non_active,
        "rejected_candidates": rejected,
    }


def _prob_and_means(hist: list[dict[str, Any]], ticker: str, k: int = 8) -> dict[str, Any]:
    """Replicate exact v0 partial-pooling empirical Bayes shrinkage baseline (k=8)."""
    def shrunk(rows: list[dict[str, Any]], fn: Any) -> float:
        prior = statistics.fmean(fn(a) for a in rows)
        local = [fn(a) for a in rows if a["symbol"] == ticker]
        return (k * prior + sum(local)) / (k + len(local))

    ans: dict[str, Any] = {"p": shrunk(hist, lambda r: r["beat"])}
    for val, key in ((1, "yes"), (0, "no")):
        sub = [r for r in hist if r["beat"] == val]
        ans[key] = {
            "mu": shrunk(sub, lambda r: r["r"]),
            "up": shrunk(sub, lambda r: int(r["r"] > 0)),
        }
    return ans


def _strategy_metrics(pnls: list[float], sides: list[int]) -> dict[str, Any]:
    n = len(pnls)
    traded_pnls = [p for p, s in zip(pnls, sides) if s != 0]
    pos_pnls = sorted([p for p in traded_pnls if p > 0.0], reverse=True)
    total = sum(pnls)
    top5_sum = sum(pos_pnls[:5])
    net_bp = 1e4 * total / n
    ex5_bp = 1e4 * (total - top5_sum) / n
    return {
        "opportunities": n,
        "trades": len(traded_pnls),
        "coverage_pct": round(100.0 * len(traded_pnls) / n, 2),
        "positive_trades": len(pos_pnls),
        "net_bp_per_opportunity": round(net_bp, 4),
        "net_bp_per_trade": round(1e4 * total / len(traded_pnls), 4) if traded_pnls else None,
        "ex5_bp": round(ex5_bp, 4),
        "top5_outlier_contribution_bp": round(net_bp - ex5_bp, 4),
        "sign_flips_negative_without_top5": net_bp > 0.0 > ex5_bp,
    }


def _two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se <= 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return round(z, 4), round(p_val, 6)


def audit_panel_universe(
    panel_path: Path = DEFAULT_V0_PANEL_PATH,
    fee_bp: float = 10.0,
) -> dict[str, Any]:
    """Run comprehensive universe, sector-balance, base-rate drift, firewall, and ex5_bp outlier audit."""
    rows = [
        json.loads(line)
        for line in Path(panel_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda r: (r["date"], r["symbol"]))

    # 1. Sector balance & issuer coverage
    sectors = sorted({r["group"] for r in rows})
    sector_event_counts = {g: sum(1 for r in rows if r["group"] == g) for g in sectors}
    sector_issuer_map = {
        g: sorted({r["symbol"] for r in rows if r["group"] == g})
        for g in sectors
    }
    total_events = len(rows)
    shares = [c / total_events for c in sector_event_counts.values()]
    hhi = sum(s * s for s in shares)
    uniform_hhi = 1.0 / len(sectors)
    entropy = -sum(s * math.log(s) for s in shares if s > 0)
    norm_entropy = entropy / math.log(len(sectors))

    # 2. Temporal splits & base-rate drift (2025 vs 2026, H1 vs H2)
    train_2025 = [r for r in rows if r["exit"] < "2026-01-01"]
    test_2026 = [r for r in rows if "2026-01-01" <= r["date"] <= "2026-11-30"]
    h1_all = [r for r in test_2026 if r["date"] <= "2026-06-30"]
    h1_strict = [r for r in h1_all if r["exit"] <= "2026-06-30"]
    h1_boundary_quarantined = [r["id"] for r in h1_all if r["exit"] > "2026-06-30"]
    h2_strict = [r for r in test_2026 if r["date"] >= "2026-07-01" and r["entry"] >= "2026-07-01"]

    b25 = sum(r["beat"] for r in train_2025)
    b26 = sum(r["beat"] for r in test_2026)
    rate_25_pct = 100.0 * b25 / len(train_2025)
    rate_26_pct = 100.0 * b26 / len(test_2026)
    drift_pp = rate_26_pct - rate_25_pct
    z_stat, p_val = _two_proportion_z(b25, len(train_2025), b26, len(test_2026))

    # 3. Beat-yet-Drop Paradox in 2026
    beats_2026 = [r for r in test_2026 if r["beat"] == 1]
    beat_and_drop_2026 = [r for r in beats_2026 if r["r"] <= 0.0]
    worst_5_2026 = sorted(test_2026, key=lambda r: r["r"])[:5]
    best_5_2026 = sorted(test_2026, key=lambda r: r["r"], reverse=True)[:5]

    # 4. Replicate v0 shrinkage arms & outlier concentration ex5_bp
    cost = fee_bp / 1e4
    arm_pnls: dict[str, list[float]] = collections.defaultdict(list)
    arm_sides: dict[str, list[int]] = collections.defaultdict(list)

    for x in test_2026:
        hist = [r for r in rows if r["exit"] < x["entry"]]
        anchor = [r for r in train_2025 if r["exit"] < x["entry"]]
        f_est = _prob_and_means(anchor, x["symbol"])
        u_est = _prob_and_means(hist, x["symbol"])
        for arm_name, w_mod, r_mod in (("FF", f_est, f_est), ("UF", u_est, f_est), ("FU", f_est, u_est), ("UU", u_est, u_est)):
            mu = w_mod["p"] * r_mod["yes"]["mu"] + (1.0 - w_mod["p"]) * r_mod["no"]["mu"]
            side = 1 if mu > cost else 0
            arm_sides[arm_name].append(side)
            arm_pnls[arm_name].append(side * x["r"] - abs(side) * cost)

        arm_sides["always"].append(1)
        arm_pnls["always"].append(x["r"] - cost)

        arm_sides["perfect_event"].append(int(x["beat"]))
        arm_pnls["perfect_event"].append((x["r"] - cost) if x["beat"] else 0.0)

    outlier_concentration = {
        arm: _strategy_metrics(arm_pnls[arm], arm_sides[arm])
        for arm in ("FF", "UF", "FU", "UU", "always", "perfect_event")
    }

    return {
        "panel_path": str(panel_path),
        "pit_protocol": PIT_UNIVERSE_SELECTION_PROTOCOL,
        "sector_balance": {
            "num_sectors": len(sectors),
            "num_unique_issuers": sum(len(v) for v in sector_issuer_map.values()),
            "issuers_per_sector": {g: len(v) for g, v in sector_issuer_map.items()},
            "tickers_by_sector": sector_issuer_map,
            "events_by_sector": sector_event_counts,
            "total_events": total_events,
            "sector_event_hhi": round(hhi, 6),
            "ideal_uniform_hhi": round(uniform_hhi, 6),
            "normalized_shannon_entropy": round(norm_entropy, 6),
            "retrospective_delistings_count": 0,
        },
        "base_rate_drift": {
            "train_2025_n": len(train_2025),
            "train_2025_beats": b25,
            "train_2025_beat_rate_pct": round(rate_25_pct, 2),
            "test_2026_n": len(test_2026),
            "test_2026_beats": b26,
            "test_2026_beat_rate_pct": round(rate_26_pct, 2),
            "drift_summary_str": f"{rate_25_pct:.2f}% -> {rate_26_pct:.2f}%",
            "beat_rate_drift_pp": round(drift_pp, 2),
            "two_proportion_z_stat": z_stat,
            "two_proportion_p_value": p_val,
            "h1_2026_beat_rate_pct": round(100.0 * sum(r["beat"] for r in h1_all) / len(h1_all), 2),
            "h2_2026_beat_rate_pct": round(100.0 * sum(r["beat"] for r in h2_strict) / len(h2_strict), 2),
            "beat_yet_underperform_2026_count": len(beat_and_drop_2026),
            "beat_yet_underperform_2026_rate_pct": round(100.0 * len(beat_and_drop_2026) / len(beats_2026), 2),
            "all_5_worst_2026_crashes_were_eps_beats": all(r["beat"] == 1 for r in worst_5_2026),
            "worst_5_2026_events": [
                {"id": r["id"], "beat": r["beat"], "delta_eps": r["delta_eps"], "excess_return_pct": round(r["r"] * 100.0, 2)}
                for r in worst_5_2026
            ],
            "best_5_2026_events": [
                {"id": r["id"], "beat": r["beat"], "delta_eps": r["delta_eps"], "excess_return_pct": round(r["r"] * 100.0, 2)}
                for r in best_5_2026
            ],
        },
        "outlier_concentration_ex5_bp": {
            "assumed_round_trip_fee_bp": fee_bp,
            "strategies": outlier_concentration,
        },
        "temporal_firewall_audit": {
            "firewall_date": "2026-07-01",
            "zone_a_2025_prior_count": len(train_2025),
            "zone_b_h1_strict_count": len(h1_strict),
            "zone_b_h1_strict_max_exit_date": max(r["exit"] for r in h1_strict),
            "boundary_quarantined_ids": h1_boundary_quarantined,
            "zone_c_h2_strict_count": len(h2_strict),
            "zone_c_h2_strict_min_entry_date": min(r["entry"] for r in h2_strict),
            "zero_session_overlap_verified": max(r["exit"] for r in h1_strict) < "2026-07-01" <= min(r["entry"] for r in h2_strict),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit EventAlpha Point-in-Time Universe & Base-Rate Drift.")
    parser.add_argument("--panel", type=Path, default=DEFAULT_V0_PANEL_PATH)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = audit_panel_universe(panel_path=args.panel)
    formatted = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
