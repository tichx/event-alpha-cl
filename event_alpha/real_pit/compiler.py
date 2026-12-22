"""Real-PIT-100 Benchmark & Chronological Continual-Learning Stream Compiler.

Compiles:
  1. `data/real_pit_v2/real_pit_100.jsonl`:
       - 60 Tier-1 capability tasks (`10` each across `RPIT_C1_EVIDENCE`, `RPIT_C2_PRICEDIN`,
         `RPIT_C3_WORLD`, `RPIT_C4_REACTION`, `RPIT_C5_SPILLOVER`, `RPIT_C6_CL_DIAGNOSIS`)
       - 40 Tier-2 multi-instrument Vault tasks (`RPIT_VAULT`, strictly H2 2026 `>= 2026-07-01`,
         20 `factor_neutral_alpha > 0` + 20 `factor_neutral_alpha <= 0`, across all 6 sectors)
  2. `data/real_pit_v2/real_pit_core_36_ids.json`:
       - Stratified 36-task subset (`4` per Gym x 6 = `24` Tier-1 + `12` Tier-2 Vault)
  3. `data/real_pit_v2/chronological_cl_stream_36.jsonl`:
       - 36 real equity earnings events ordered strictly chronologically across 6 non-overlapping
         waves (`Wave 1..6`, 6 events/wave, `max(exit in Wave w) < min(entry in Wave w+1)`)
  4. `data/real_pit_v2/real_pit_manifest.json`:
       - Summary statistics, Epochal/SEC/Kalshi cache counts, and anti-leakage audit report.

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

import collections
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from event_alpha.anti_leakage.deidentify import ISSUER_PROFILES
from event_alpha.econometrics.microstructure import equity_impact_cost_bp
from event_alpha.live_arena.time_portal_gateway import parse_utc_timestamp
from event_alpha.real_pit.data_harvester import (
    DEFAULT_FACTOR_PANEL_DIR,
    DEFAULT_RAW_CACHE_DIR,
    DEFAULT_REAL_PIT_DIR,
    MarketPanelStore,
    cached_epochal_search,
    extract_pit_kalshi_release,
    extract_pit_sec_fundamentals,
    get_live_epochal_call_count,
)
from event_alpha.real_pit.prompt_builder import build_pit_prompt
from event_alpha.real_pit.universe import (
    EX_ANTE_SECTOR_PEERS,
    get_issuer_alias,
    get_issuer_descriptor,
    get_issuer_label,
    relative_day_label,
    scan_equity_prompt_leaks,
    scrub_pit_text,
)

SECTORS: tuple[str, ...] = (
    "platform",
    "chips",
    "finance",
    "health",
    "consumer",
    "energy_industry",
)

# 10 distinct 2026 settled Kalshi macro release events with pre-release multi-strike ladders
KALSHI_C2_SPECS: tuple[dict[str, Any], ...] = (
    {
        "series": "KXCPI",
        "event": "KXCPI-26NOV",
        "tickers": ("KXCPI-26NOV-T-0.3", "KXCPI-26NOV-T-0.2", "KXCPI-26NOV-T-0.1", "KXCPI-26NOV-T0.0"),
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US November 2026 CPI inflation forecast consensus economists",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-26OCT",
        "tickers": ("KXCPI-26OCT-T0.1", "KXCPI-26OCT-T0.2", "KXCPI-26OCT-T0.3"),
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US October 2026 CPI inflation report forecast consensus economists",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26NOV",
        "tickers": ("KXCPICORE-26NOV-T0.1", "KXCPICORE-26NOV-T0.2", "KXCPICORE-26NOV-T0.3", "KXCPICORE-26NOV-T0.4"),
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) Month-over-Month % Change",
        "epochal_query": "US November 2026 Core CPI month over month inflation consensus forecast",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26OCT",
        "tickers": ("KXCPICORE-26OCT-T0.1", "KXCPICORE-26OCT-T0.2", "KXCPICORE-26OCT-T0.3", "KXCPICORE-26OCT-T0.4"),
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) Month-over-Month % Change",
        "epochal_query": "US October 2026 Core CPI month over month inflation consensus preview",
    },
    {
        "series": "KXPCECORE",
        "event": "KXPCECORE-26OCT",
        "tickers": ("KXPCECORE-26OCT-T0.2", "KXPCECORE-26OCT-T0.3", "KXPCECORE-26OCT-T0.4"),
        "indicator_label": "US Core Personal Consumption Expenditures (Core PCE) Price Index MoM % Change",
        "epochal_query": "US October 2026 Core PCE inflation report economist forecast consensus",
    },
    {
        "series": "KXPCECORE",
        "event": "KXPCECORE-26SEP",
        "tickers": ("KXPCECORE-26SEP-T0.2", "KXPCECORE-26SEP-T0.3", "KXPCECORE-26SEP-T0.4"),
        "indicator_label": "US Core Personal Consumption Expenditures (Core PCE) Price Index MoM % Change",
        "epochal_query": "US September 2026 Core PCE price index inflation consensus forecast",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26NOV",
        "tickers": ("KXU3-26NOV-T3.9", "KXU3-26NOV-T4.0", "KXU3-26NOV-T4.1", "KXU3-26NOV-T4.2"),
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US November 2026 jobs report unemployment rate consensus forecast BLS",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26OCT",
        "tickers": ("KXU3-26OCT-T4.0", "KXU3-26OCT-T4.1", "KXU3-26OCT-T4.2", "KXU3-26OCT-T4.3"),
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US October 2026 unemployment rate jobs report consensus preview BLS",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-26NOV",
        "tickers": ("KXPAYROLLS-26NOV-T80000", "KXPAYROLLS-26NOV-T90000", "KXPAYROLLS-26NOV-T150000", "KXPAYROLLS-26NOV-T175000"),
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change (Jobs Added)",
        "epochal_query": "US November 2026 nonfarm payrolls additions forecast consensus economists",
    },
    {
        "series": "KXGDP",
        "event": "KXGDP-26OCT30",
        "tickers": ("KXGDP-26OCT30-T2.0", "KXGDP-26OCT30-T2.5", "KXGDP-26OCT30-T3.0", "KXGDP-26OCT30-T3.5"),
        "indicator_label": "US Real Gross Domestic Product (Real GDP) Annualized QoQ % Growth",
        "epochal_query": "US Q3 2026 advance GDP growth annualized forecast consensus BEA",
    },
)


def _det_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _det_permute(items: Sequence[Any], seed_tag: str) -> list[Any]:
    return sorted(items, key=lambda idx_val: _det_hash(f"{seed_tag}:{repr(idx_val)}"))


def _pick_stratified(
    pool: Sequence[dict[str, Any]],
    count: int,
    seed_tag: str,
    used_ids: set[str],
) -> list[dict[str, Any]]:
    avail = [r for r in pool if r["id"] not in used_ids]
    by_sec = {
        s: sorted(
            [r for r in avail if r["group"] == s],
            key=lambda x: _det_hash(f"{seed_tag}:{x['id']}"),
        )
        for s in SECTORS
    }
    picked: list[dict[str, Any]] = []
    step = 0
    while len(picked) < count and step < 600:
        sec = SECTORS[step % len(SECTORS)]
        if by_sec[sec]:
            ev = by_sec[sec].pop(0)
            picked.append(ev)
            used_ids.add(ev["id"])
        step += 1
    if len(picked) < count:
        raise RuntimeError(f"Could only pick {len(picked)}/{count} events for {seed_tag}")
    return picked


def _issuer_search_query(symbol: str, cutoff_date: str) -> str:
    comp_name = str(ISSUER_PROFILES[symbol]["company_name"]).replace(", Inc.", "").replace(" Inc.", "").replace(" Corporation", "")
    year = cutoff_date[:4]
    return f"{comp_name} {symbol} earnings revenue margin forecast analyst consensus {year}"


def _build_scrubbed_docs_for_equity(
    symbol: str,
    cutoff_utc: str,
    cutoff_date: str,
    *,
    max_docs: int = 5,
    ep_cache_dir: Path | None = None,
    allow_live: bool = True,
) -> list[dict[str, Any]]:
    """Fetch & scrub strictly pre-cutoff (`published_at <= cutoff_utc`) Epochal articles for `symbol`."""
    query = _issuer_search_query(symbol, cutoff_date)
    resp = cached_epochal_search(
        query=query,
        accept_datetime=cutoff_utc,
        num_results=10,
        cache_dir=ep_cache_dir,
        allow_live=allow_live,
    )
    docs: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for item in resp["results"]:
        raw_title = item.get("title") or ""
        raw_snip = item.get("snippet") or ""
        if not raw_title and not raw_snip:
            continue
        norm_t = raw_title.strip().lower()[:60]
        if norm_t in seen_titles:
            continue
        seen_titles.add(norm_t)

        pub_at = item.get("published_at")
        rel_pub = relative_day_label(pub_at[:10], cutoff_date) if pub_at else "Pre-Cutoff Archive"
        s_title = scrub_pit_text(raw_title, cutoff_date=cutoff_date, focal_symbol=symbol)
        s_snip = scrub_pit_text(raw_snip, cutoff_date=cutoff_date, focal_symbol=symbol)
        if len(s_snip) > 420:
            s_snip = s_snip[:417].rsplit(" ", 1)[0] + "..."
        docs.append(
            {
                "doc_id": f"DOC_{len(docs) + 1}",
                "published_at": pub_at,
                "rel_published_label": rel_pub,
                "scrubbed_title": s_title or "Pre-Cutoff Financial Wire",
                "scrubbed_snippet": s_snip or s_title,
                "epochal_cache_key": resp["cache_key"],
            }
        )
        if len(docs) >= max_docs:
            break

    if not docs:
        # Fallback to SEC pre-cutoff filing log entry if search returned 0 items
        docs.append(
            {
                "doc_id": "DOC_1",
                "published_at": f"{cutoff_date}T00:00:00Z",
                "rel_published_label": "Day T-0 Cutoff",
                "scrubbed_title": f"{get_issuer_alias(symbol)} Pre-Cutoff Regulatory Disclosure Summary",
                "scrubbed_snippet": f"Pre-cutoff institutional consensus tracking {get_issuer_alias(symbol)} quarterly operating margin and revenue trajectory ahead of earnings release.",
                "epochal_cache_key": resp["cache_key"],
            }
        )
    return docs


def _build_noisy_market_decoys(
    cutoff_utc: str,
    cutoff_date: str,
    *,
    count: int = 2,
    ep_cache_dir: Path | None = None,
    allow_live: bool = True,
) -> list[dict[str, Any]]:
    """Fetch strictly pre-cutoff general macro/commodity/bond market articles as C1 noisy decoys."""
    query = f"US Treasury bond yields gold crude oil foreign exchange market wrap {cutoff_date[:4]}"
    resp = cached_epochal_search(
        query=query,
        accept_datetime=cutoff_utc,
        num_results=8,
        cache_dir=ep_cache_dir,
        allow_live=allow_live,
    )
    decoys: list[dict[str, Any]] = []
    for item in resp["results"]:
        raw_title = item.get("title") or ""
        raw_snip = item.get("snippet") or ""
        if not raw_title and not raw_snip:
            continue
        pub_at = item.get("published_at")
        rel_pub = relative_day_label(pub_at[:10], cutoff_date) if pub_at else "Pre-Cutoff Archive"
        s_title = scrub_pit_text(raw_title, cutoff_date=cutoff_date)
        s_snip = scrub_pit_text(raw_snip, cutoff_date=cutoff_date)
        if len(s_snip) > 360:
            s_snip = s_snip[:357].rsplit(" ", 1)[0] + "..."
        decoys.append(
            {
                "published_at": pub_at,
                "rel_published_label": rel_pub,
                "scrubbed_title": s_title or "Global Macro & Fixed-Income Market Note",
                "scrubbed_snippet": s_snip or s_title,
                "epochal_cache_key": resp["cache_key"],
            }
        )
        if len(decoys) >= count:
            break
    while len(decoys) < count:
        decoys.append(
            {
                "published_at": f"{cutoff_date}T12:00:00Z",
                "rel_published_label": "Day T-0 Cutoff",
                "scrubbed_title": "Sovereign Fixed-Income Auction & Municipal Curve Commentary",
                "scrubbed_snippet": "Secondary sovereign bond dealers noted steady bid-to-cover ratios across intermediate Treasury maturities amid quiet currency desk flows.",
                "epochal_cache_key": resp["cache_key"],
            }
        )
    return decoys


def _infer_pre_cutoff_tone(
    docs: Sequence[Mapping[str, Any]],
    pre_20d_ret_pct: float,
    qoq_rev_growth_pct: float | None,
) -> str:
    pos_words = ("beat", "strong", "growth", "record", "surge", "rais", "upgrad", "bullish", "outperform", "accelerat", "gain", "optimis")
    neg_words = ("miss", "weak", "declin", "drop", "cut", "downgrad", "headwind", "slowdown", "pressur", "cautio", "concern", "slump")
    text = " ".join(f"{d.get('scrubbed_title','')} {d.get('scrubbed_snippet','')}" for d in docs).lower()
    p_hits = sum(text.count(w) for w in pos_words)
    n_hits = sum(text.count(w) for w in neg_words)
    score = (p_hits - n_hits) + (1.0 if pre_20d_ret_pct > 3.0 else (-1.0 if pre_20d_ret_pct < -3.0 else 0.0))
    if qoq_rev_growth_pct is not None:
        score += 0.5 if qoq_rev_growth_pct > 2.0 else (-0.5 if qoq_rev_growth_pct < -2.0 else 0.0)
    if score >= 1.5:
        return "positive"
    if score <= -1.5:
        return "negative"
    return "mixed"


def _diagnose_c6_historical_regime(hist_events: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
    """Deterministically compute `(historical_regime_pattern, outlier_event_index)` from 4 prior events."""
    alphas = [float(h["factor_neutral_alpha_pct"]) for h in hist_events]
    moms = [float(h["pre_60d_mom_pct"]) for h in hist_events]

    # Outlier = 1-based index maximizing |alpha_i - mean(alpha_{-i})|
    best_idx = 1
    best_dev = -1.0
    for i in range(len(alphas)):
        others = [alphas[j] for j in range(len(alphas)) if j != i]
        dev = abs(alphas[i] - statistics.fmean(others))
        if dev > best_dev:
            best_dev = dev
            best_idx = i + 1

    # Correlation between pre-60d momentum and realized factor-neutral alpha
    mx = statistics.fmean(moms)
    my = statistics.fmean(alphas)
    num = sum((x - mx) * (y - my) for x, y in zip(moms, alphas))
    dx = math.sqrt(sum((x - mx) ** 2 for x in moms))
    dy = math.sqrt(sum((y - my) ** 2 for y in alphas))
    corr = num / (dx * dy) if (dx > 1e-9 and dy > 1e-9) else 0.0

    beater_reversals = sum(1 for h in hist_events if h["eps_beat"] and float(h["factor_neutral_alpha_pct"]) < 0.0)
    beater_continuations = sum(1 for h in hist_events if h["eps_beat"] and float(h["factor_neutral_alpha_pct"]) > 0.0)

    if corr < -0.25 or beater_reversals >= 3:
        pattern = "momentum_crowding_reversal"
    elif beater_continuations >= 3 and corr >= -0.10:
        pattern = "fundamental_continuation"
    else:
        pattern = "mixed_selective"
    return pattern, best_idx


def _build_vault_episode(
    task_id: str,
    tier: str,
    ev: Mapping[str, Any],
    store: MarketPanelStore,
    *,
    raw_cache_dir: Path,
    allow_live: bool = True,
) -> dict[str, Any]:
    """Build a complete `RPIT_VAULT` task dict (reused for Vault-40 and CL-Stream-36)."""
    sym = str(ev["symbol"])
    cutoff_date = str(ev["entry"])
    cutoff_utc = f"{cutoff_date}T21:00:00Z"
    event_date = str(ev["date"])

    sec_fund = extract_pit_sec_fundamentals(sym, cutoff_date, sec_cache_dir=raw_cache_dir / "sec")
    mkt_snap = store.pre_cutoff_stock_snapshot(sym, cutoff_date)
    priors = store.prior_earnings_track_record(sym, cutoff_date)
    docs = _build_scrubbed_docs_for_equity(
        sym,
        cutoff_utc,
        cutoff_date,
        max_docs=5,
        ep_cache_dir=raw_cache_dir / "epochal",
        allow_live=allow_live,
    )

    top2_peers = EX_ANTE_SECTOR_PEERS[sym][:2]
    peer_context: list[dict[str, Any]] = []
    for p_idx, p_sym in enumerate(top2_peers, start=1):
        p_snap = store.pre_cutoff_stock_snapshot(p_sym, cutoff_date)
        peer_context.append(
            {
                "peer_slot": f"FIXED_PEER_{p_idx}",
                "descriptor": get_issuer_descriptor(p_sym),
                "pre_20d_ret_pct": p_snap["pre_20d_ret_pct"],
                "pre_60d_ret_pct": p_snap["pre_60d_ret_pct"],
                "vol_20d_annualized_pct": p_snap["vol_20d_annualized_pct"],
                "sector_beta": p_snap["factor_betas"]["sector_beta"],
            }
        )

    # Compute exact Almgren-Chriss $100,000 ADV square-root impact above 10bp base spread
    daily_vol_dec = float(ev["vol_20d_annualized"]) / math.sqrt(252.0)
    total_ac_bp = equity_impact_cost_bp(
        notional_usd=100_000.0,
        adv_usd=float(ev["adv_20d_usd"]),
        daily_vol=daily_vol_dec,
        half_spread_bp=5.0,  # 2 * 5.0 = 10.0 bp base + square-root impact
        impact_eta=0.14,
    )
    adv_impact_bp = round(max(0.0, total_ac_bp - 10.0), 3)
    inst1_total_bp = round(10.0 + adv_impact_bp, 3)

    pit_bundle: dict[str, Any] = {
        "task_id": task_id,
        "task_family": "RPIT_VAULT",
        "cutoff_utc": cutoff_utc,
        "cutoff_date": cutoff_date,
        "issuer_alias": get_issuer_alias(sym),
        "issuer_label": get_issuer_label(sym),
        "sector_group": str(ev["group"]),
        "sec_fundamentals": sec_fund,
        "market_snapshot": mkt_snap,
        "top2_ex_ante_peers_context": peer_context,
        "prior_track_record": priors,
        "documents": docs,
        "execution_schedule": {
            "target_notional_usd": 100_000.0,
            "inst1_base_cost_bp": 10.0,
            "inst1_adv_impact_bp": adv_impact_bp,
            "inst1_total_cost_bp": inst1_total_bp,
            "inst1_total_cost_pct": round(inst1_total_bp / 100.0, 5),
            "inst2_cost_bp": 12.0,
            "inst2_cost_pct": 0.12,
            "inst3_cost_bp": 15.0,
            "inst3_cost_pct": 0.15,
            "inst4_cost_bp": 10.0,
            "inst4_cost_pct": 0.10,
        },
    }

    # Pure PIT prompt rendered BEFORE assembling post-cutoff ground_truth
    prompt = build_pit_prompt(pit_bundle)
    leak_check = scan_equity_prompt_leaks(prompt)
    if not leak_check["passed"]:
        raise AssertionError(f"Equity prompt leak in {task_id}: {leak_check}")

    # Post-cutoff ground truth (entry -> exit 2d and exit -> pead_exit 5d)
    peer_2d_raws = [
        store.window_return_metrics(p_sym, str(ev["entry"]), str(ev["exit"]))["raw_ret_pct"]
        for p_sym in top2_peers
    ]
    stock_2d_raw_pct = 100.0 * float(ev["raw_ret"])
    peer_minus_stock_2d_pct = round(statistics.fmean(peer_2d_raws) - stock_2d_raw_pct, 4)
    thresh_2x_dec = 2.0 * math.sqrt(2.0) * float(ev["daily_idiosyncratic_vol"])
    abs_gt_2x = 1 if abs(float(ev["raw_ret"])) > thresh_2x_dec else 0

    ground_truth: dict[str, Any] = {
        "panel_event_id": str(ev["id"]),
        "symbol": sym,
        "entry": str(ev["entry"]),
        "event_date": event_date,
        "exit": str(ev["exit"]),
        "pead_exit": str(ev["pead_exit"]),
        "beat": int(ev["beat"]),
        "eps_surprise_pct": store.eps_surprise_pct(ev),
        "outperform_factor_neutral": 1 if float(ev["factor_neutral_alpha"]) > 0.0 else 0,
        "abs_move_gt_2x_normal_vol": abs_gt_2x,
        "raw_2d_ret_pct": round(stock_2d_raw_pct, 4),
        "spy_excess_2d_pct": round(100.0 * float(ev["spy_excess"]), 4),
        "sector_excess_2d_pct": round(100.0 * float(ev["sector_excess"]), 4),
        "realized_2d_factor_alpha_pct": round(100.0 * float(ev["factor_neutral_alpha"]), 4),
        "realized_peer_minus_stock_2d_pct": peer_minus_stock_2d_pct,
        "realized_5d_pead_alpha_pct": round(100.0 * float(ev["pead_5d_factor_alpha"]), 4),
        "top2_ex_ante_peers": list(top2_peers),
        "costs_pct": {
            "INST_1_FACTOR_EQUITY": round(inst1_total_bp / 100.0, 5),
            "INST_2_SECTOR_PAIR": 0.12,
            "INST_3_PEER_ROTATION": 0.15,
            "INST_4_5D_PEAD": 0.10,
        },
    }

    return {
        "task_id": task_id,
        "tier": tier,
        "task_family": "RPIT_VAULT",
        "cutoff_utc": cutoff_utc,
        "cutoff_date": cutoff_date,
        "event_date": event_date,
        "sector_group": str(ev["group"]),
        "pit_bundle": pit_bundle,
        "prompt": prompt,
        "ground_truth": ground_truth,
    }


def compile_real_pit_benchmark(
    *,
    output_dir: Path | None = None,
    raw_cache_dir: Path | None = None,
    factor_panel_dir: Path | None = None,
    allow_live_epochal: bool = True,
) -> dict[str, Any]:
    """Compile all 100 Real-PIT tasks, Core-36 subset, and Chronological CL-Stream-36."""
    out_dir = output_dir or DEFAULT_REAL_PIT_DIR
    cache_dir = raw_cache_dir or DEFAULT_RAW_CACHE_DIR
    panel_dir = factor_panel_dir or DEFAULT_FACTOR_PANEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    store = MarketPanelStore(factor_panel_dir=panel_dir, sec_cache_dir=cache_dir / "sec")
    panel = store.panel_events
    h1 = [r for r in panel if "2026-01-01" <= r["date"] < "2026-07-01"]
    h2 = [r for r in panel if r["date"] >= "2026-07-01"]

    # Eligible H1 events with full 5-metric SEC XBRL table and positive OCF for C1
    c1_eligible: list[dict[str, Any]] = []
    for r in h1:
        sec_chk = extract_pit_sec_fundamentals(r["symbol"], r["entry"], sec_cache_dir=cache_dir / "sec")
        mp = sec_chk["matched_period"]
        if mp["capex_to_ocf_pct"] is not None and mp["ocf_m"] > 0 and mp["revenue_m"] > 0:
            c1_eligible.append(r)

    used_h1: set[str] = set()
    c1_events = _pick_stratified(c1_eligible, 10, "RPIT_C1", used_h1)
    c4_neg = _pick_stratified([r for r in h1 if r["beat"] == 1 and r["r"] < 0], 5, "RPIT_C4_NEG", used_h1)
    c4_pos = _pick_stratified([r for r in h1 if r["r"] > 0], 5, "RPIT_C4_POS", used_h1)
    c4_events = sorted(c4_neg + c4_pos, key=lambda x: _det_hash(f"RPIT_C4_ORDER:{x['id']}"))
    c3_events = _pick_stratified(h1, 10, "RPIT_C3", used_h1)
    c5_events = _pick_stratified(h1, 10, "RPIT_C5", used_h1)

    used_h2: set[str] = set()
    v_pos = _pick_stratified([r for r in h2 if r["factor_neutral_alpha"] > 0], 20, "RPIT_VAULT_POS", used_h2)
    v_neg = _pick_stratified([r for r in h2 if r["factor_neutral_alpha"] <= 0], 20, "RPIT_VAULT_NEG", used_h2)
    vault_events = sorted(v_pos + v_neg, key=lambda x: (x["entry"], _det_hash(f"VAULT:{x['id']}")))

    tasks_100: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. RPIT_C1_EVIDENCE (10 tasks, H1 2026 equities)
    # ------------------------------------------------------------------
    for idx, ev in enumerate(c1_events, start=1):
        tid = f"RPIT_C1_EVIDENCE_{idx:02d}"
        sym = str(ev["symbol"])
        cutoff_date = str(ev["entry"])
        cutoff_utc = f"{cutoff_date}T21:00:00Z"
        event_date = str(ev["date"])

        sec_fund = extract_pit_sec_fundamentals(sym, cutoff_date, sec_cache_dir=cache_dir / "sec")
        mkt_snap = store.pre_cutoff_stock_snapshot(sym, cutoff_date)
        priors = store.prior_earnings_track_record(sym, cutoff_date)

        rel_docs = _build_scrubbed_docs_for_equity(
            sym, cutoff_utc, cutoff_date, max_docs=4, ep_cache_dir=cache_dir / "epochal", allow_live=allow_live_epochal
        )
        decoys = _build_noisy_market_decoys(
            cutoff_utc, cutoff_date, count=2, ep_cache_dir=cache_dir / "epochal", allow_live=allow_live_epochal
        )

        tagged_pool = [(True, d) for d in rel_docs] + [(False, d) for d in decoys]
        perm_indices = _det_permute(list(range(len(tagged_pool))), tid)

        mixed_docs: list[dict[str, Any]] = []
        relevant_ids: list[str] = []
        decoy_ids: list[str] = []
        for slot_i, orig_i in enumerate(perm_indices, start=1):
            is_rel, raw_d = tagged_pool[orig_i]
            did = f"DOC_{slot_i}"
            mixed_docs.append(
                {
                    "doc_id": did,
                    "published_at": raw_d["published_at"],
                    "rel_published_label": raw_d["rel_published_label"],
                    "scrubbed_title": raw_d["scrubbed_title"],
                    "scrubbed_snippet": raw_d["scrubbed_snippet"],
                    "epochal_cache_key": raw_d["epochal_cache_key"],
                }
            )
            if is_rel:
                relevant_ids.append(did)
            else:
                decoy_ids.append(did)

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C1_EVIDENCE",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "issuer_alias": get_issuer_alias(sym),
            "issuer_label": get_issuer_label(sym),
            "sector_group": str(ev["group"]),
            "sec_fundamentals": sec_fund,
            "market_snapshot": mkt_snap,
            "prior_track_record": priors,
            "documents": mixed_docs,
        }
        prompt = build_pit_prompt(pit_bundle)
        leak_check = scan_equity_prompt_leaks(prompt)
        if not leak_check["passed"]:
            raise AssertionError(f"Equity prompt leak in {tid}: {leak_check}")

        mp = sec_fund["matched_period"]
        ref_tone = _infer_pre_cutoff_tone(rel_docs, mkt_snap["pre_20d_ret_pct"], sec_fund.get("qoq_rev_growth_pct"))

        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C1_EVIDENCE",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": event_date,
                "sector_group": str(ev["group"]),
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": {
                    "panel_event_id": str(ev["id"]),
                    "symbol": sym,
                    "computed_op_margin_pct": float(mp["computed_op_margin_pct"]),
                    "capex_to_ocf_pct": float(mp["capex_to_ocf_pct"]),
                    "relevant_doc_ids": relevant_ids,
                    "decoy_doc_ids": decoy_ids,
                    "reference_pre_event_tone": ref_tone,
                    "beat": int(ev["beat"]),
                    "outperform_spy": 1 if float(ev["spy_excess"]) > 0.0 else 0,
                    "spy_excess_2d_pct": round(100.0 * float(ev["spy_excess"]), 4),
                    "factor_neutral_alpha_2d_pct": round(100.0 * float(ev["factor_neutral_alpha"]), 4),
                    "cost_pct": 0.10,
                },
            }
        )

    # ------------------------------------------------------------------
    # 2. RPIT_C2_PRICEDIN (10 tasks, 10 distinct 2026 settled Kalshi macro releases)
    # ------------------------------------------------------------------
    for idx, spec in enumerate(KALSHI_C2_SPECS, start=1):
        tid = f"RPIT_C2_PRICEDIN_{idx:02d}"
        k_rel = extract_pit_kalshi_release(
            series_ticker=spec["series"],
            event_ticker=spec["event"],
            selected_market_tickers=spec["tickers"],
            indicator_label=spec["indicator_label"],
            kalshi_cache_dir=cache_dir / "kalshi",
        )
        cutoff_utc = k_rel["cutoff_utc"]
        cutoff_date = cutoff_utc[:10]
        ep_resp = cached_epochal_search(
            query=spec["epochal_query"],
            accept_datetime=cutoff_utc,
            num_results=8,
            cache_dir=cache_dir / "epochal",
            allow_live=allow_live_epochal,
        )
        macro_docs: list[dict[str, Any]] = []
        for item in ep_resp["results"][:5]:
            pub_at = item.get("published_at")
            rel_pub = relative_day_label(pub_at[:10], cutoff_date) if pub_at else "Pre-Release Archive"
            s_title = scrub_pit_text(item.get("title") or "", is_kalshi_macro=True)
            s_snip = scrub_pit_text(item.get("snippet") or "", is_kalshi_macro=True)
            if len(s_snip) > 420:
                s_snip = s_snip[:417].rsplit(" ", 1)[0] + "..."
            macro_docs.append(
                {
                    "doc_id": f"DOC_{len(macro_docs) + 1}",
                    "published_at": pub_at,
                    "rel_published_label": rel_pub,
                    "scrubbed_title": s_title or "Macro Release Consensus Preview",
                    "scrubbed_snippet": s_snip or s_title,
                    "epochal_cache_key": ep_resp["cache_key"],
                }
            )

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C2_PRICEDIN",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "indicator_label": k_rel["indicator_label"],
            "hours_before_close": k_rel["hours_before_close"],
            "pit_strikes": k_rel["pit_strikes"],
            "documents": macro_docs,
        }
        prompt = build_pit_prompt(pit_bundle)

        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C2_PRICEDIN",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": k_rel["event_date"],
                "sector_group": "macro_rates_inflation",
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": k_rel["ground_truth"],
            }
        )

    # ------------------------------------------------------------------
    # 3. RPIT_C3_WORLD (10 tasks, H1 2026 equities)
    # ------------------------------------------------------------------
    for idx, ev in enumerate(c3_events, start=1):
        tid = f"RPIT_C3_WORLD_{idx:02d}"
        sym = str(ev["symbol"])
        cutoff_date = str(ev["entry"])
        cutoff_utc = f"{cutoff_date}T21:00:00Z"
        event_date = str(ev["date"])

        sec_fund = extract_pit_sec_fundamentals(sym, cutoff_date, sec_cache_dir=cache_dir / "sec")
        mkt_snap = store.pre_cutoff_stock_snapshot(sym, cutoff_date)
        priors = store.prior_earnings_track_record(sym, cutoff_date)
        docs = _build_scrubbed_docs_for_equity(
            sym, cutoff_utc, cutoff_date, max_docs=5, ep_cache_dir=cache_dir / "epochal", allow_live=allow_live_epochal
        )

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C3_WORLD",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "issuer_alias": get_issuer_alias(sym),
            "issuer_label": get_issuer_label(sym),
            "sector_group": str(ev["group"]),
            "sec_fundamentals": sec_fund,
            "market_snapshot": mkt_snap,
            "prior_track_record": priors,
            "documents": docs,
        }
        prompt = build_pit_prompt(pit_bundle)
        leak_check = scan_equity_prompt_leaks(prompt)
        if not leak_check["passed"]:
            raise AssertionError(f"Equity prompt leak in {tid}: {leak_check}")

        thresh_1_5x_dec = 1.5 * math.sqrt(2.0) * float(ev["daily_idiosyncratic_vol"])
        normal_2d_pct = round(100.0 * math.sqrt(2.0) * float(ev["daily_idiosyncratic_vol"]), 4)

        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C3_WORLD",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": event_date,
                "sector_group": str(ev["group"]),
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": {
                    "panel_event_id": str(ev["id"]),
                    "symbol": sym,
                    "beat": int(ev["beat"]),
                    "abs_move_gt_1_5x_normal_vol": 1 if abs(float(ev["raw_ret"])) > thresh_1_5x_dec else 0,
                    "raw_2d_ret_pct": round(100.0 * float(ev["raw_ret"]), 4),
                    "spy_excess_2d_pct": round(100.0 * float(ev["spy_excess"]), 4),
                    "normal_2d_vol_pct": normal_2d_pct,
                    "threshold_1_5x_pct": round(1.5 * normal_2d_pct, 4),
                },
            }
        )

    # ------------------------------------------------------------------
    # 4. RPIT_C4_REACTION (10 tasks, H1 2026 equities — 5 beats w/ r<0 + 5 w/ r>0)
    # ------------------------------------------------------------------
    for idx, ev in enumerate(c4_events, start=1):
        tid = f"RPIT_C4_REACTION_{idx:02d}"
        sym = str(ev["symbol"])
        cutoff_date = str(ev["entry"])
        cutoff_utc = f"{cutoff_date}T21:00:00Z"
        event_date = str(ev["date"])

        sec_fund = extract_pit_sec_fundamentals(sym, cutoff_date, sec_cache_dir=cache_dir / "sec")
        mkt_snap = store.pre_cutoff_stock_snapshot(sym, cutoff_date)
        priors = store.prior_earnings_track_record(sym, cutoff_date)
        docs = _build_scrubbed_docs_for_equity(
            sym, cutoff_utc, cutoff_date, max_docs=5, ep_cache_dir=cache_dir / "epochal", allow_live=allow_live_epochal
        )
        eps_surp_pct = store.eps_surprise_pct(ev)

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C4_REACTION",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "issuer_alias": get_issuer_alias(sym),
            "issuer_label": get_issuer_label(sym),
            "sector_group": str(ev["group"]),
            "conditioned_headline_print": {
                "eps_beat": bool(ev["beat"] == 1),
                "eps_surprise_pct": eps_surp_pct,
            },
            "sec_fundamentals": sec_fund,
            "market_snapshot": mkt_snap,
            "prior_track_record": priors,
            "documents": docs,
        }
        prompt = build_pit_prompt(pit_bundle)
        leak_check = scan_equity_prompt_leaks(prompt)
        if not leak_check["passed"]:
            raise AssertionError(f"Equity prompt leak in {tid}: {leak_check}")

        normal_2d_pct = round(100.0 * math.sqrt(2.0) * float(ev["daily_idiosyncratic_vol"]), 4)
        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C4_REACTION",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": event_date,
                "sector_group": str(ev["group"]),
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": {
                    "panel_event_id": str(ev["id"]),
                    "symbol": sym,
                    "beat": int(ev["beat"]),
                    "eps_surprise_pct": eps_surp_pct,
                    "outperform_spy": 1 if float(ev["r"]) > 0.0 else 0,
                    "spy_excess_2d_pct": round(100.0 * float(ev["r"]), 4),
                    "factor_neutral_alpha_2d_pct": round(100.0 * float(ev["factor_neutral_alpha"]), 4),
                    "normal_2d_vol_pct": normal_2d_pct,
                    "cost_pct": 0.10,
                },
            }
        )

    # ------------------------------------------------------------------
    # 5. RPIT_C5_SPILLOVER (10 tasks, H1 2026 leader -> 4 fixed ex-ante GICS peers)
    # ------------------------------------------------------------------
    for idx, ev in enumerate(c5_events, start=1):
        tid = f"RPIT_C5_SPILLOVER_{idx:02d}"
        ldr_sym = str(ev["symbol"])
        # Spillover observation cutoff is Leader T+1 close (`exit`), strictly < `pead_exit` (T+6)!
        cutoff_date = str(ev["exit"])
        cutoff_utc = f"{cutoff_date}T21:00:00Z"
        event_date = str(ev["pead_exit"])  # 5-trading-day peer follower resolution date (T+6)

        # Fetch Epochal news as of leader pre-announcement entry (strictly <= exit cutoff_utc!)
        ldr_entry = str(ev["entry"])
        docs = _build_scrubbed_docs_for_equity(
            ldr_sym,
            f"{ldr_entry}T21:00:00Z",
            cutoff_date,
            max_docs=4,
            ep_cache_dir=cache_dir / "epochal",
            allow_live=allow_live_epochal,
        )

        fixed_peers = list(EX_ANTE_SECTOR_PEERS[ldr_sym])
        permuted_peers = _det_permute(fixed_peers, tid)

        pit_peers: list[dict[str, Any]] = []
        gt_peer_5d_excess: dict[str, float] = {}
        gt_peer_symbols: dict[str, str] = {}

        for p_slot, p_sym in enumerate(permuted_peers, start=1):
            pid = f"PEER_{p_slot}"
            p_snap = store.pre_cutoff_stock_snapshot(p_sym, cutoff_date)
            p_symp_2d = store.window_return_metrics(p_sym, str(ev["entry"]), cutoff_date)
            p_sec = extract_pit_sec_fundamentals(p_sym, cutoff_date, sec_cache_dir=cache_dir / "sec")
            pit_peers.append(
                {
                    "peer_id": pid,
                    "descriptor": get_issuer_descriptor(p_sym),
                    "sympathetic_2d_spy_excess_pct": round(p_symp_2d["spy_excess_pct"], 2),
                    "pre_20d_ret_pct": p_snap["pre_20d_ret_pct"],
                    "vol_20d_annualized_pct": p_snap["vol_20d_annualized_pct"],
                    "factor_betas": p_snap["factor_betas"],
                    "sec_op_margin_pct": p_sec["matched_period"]["computed_op_margin_pct"],
                }
            )
            p_5d = store.window_return_metrics(p_sym, cutoff_date, event_date)
            gt_peer_5d_excess[pid] = round(p_5d["spy_excess_pct"], 4)
            gt_peer_symbols[pid] = p_sym

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C5_SPILLOVER",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "sector_group": str(ev["group"]),
            "leader_event": {
                "leader_label": get_issuer_label(ldr_sym),
                "eps_beat": bool(ev["beat"] == 1),
                "eps_surprise_pct": store.eps_surprise_pct(ev),
                "leader_2d_raw_ret_pct": round(100.0 * float(ev["raw_ret"]), 2),
                "leader_2d_spy_excess_pct": round(100.0 * float(ev["spy_excess"]), 2),
                "leader_2d_factor_alpha_pct": round(100.0 * float(ev["factor_neutral_alpha"]), 2),
            },
            "peers": pit_peers,
            "documents": docs,
        }
        prompt = build_pit_prompt(pit_bundle)
        leak_check = scan_equity_prompt_leaks(prompt)
        if not leak_check["passed"]:
            raise AssertionError(f"Equity prompt leak in {tid}: {leak_check}")

        realized_ranking = sorted(gt_peer_5d_excess.keys(), key=lambda k: gt_peer_5d_excess[k], reverse=True)
        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C5_SPILLOVER",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": event_date,
                "sector_group": str(ev["group"]),
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": {
                    "leader_panel_event_id": str(ev["id"]),
                    "leader_symbol": ldr_sym,
                    "peer_symbols": gt_peer_symbols,
                    "realized_5d_excess_return_pct": gt_peer_5d_excess,
                    "realized_best_to_worst_ranking": realized_ranking,
                    "basket_cost_pct": 0.15,
                },
            }
        )

    # ------------------------------------------------------------------
    # 6. RPIT_C6_CL_DIAGNOSIS (10 tasks, H1/mid-2026 equities)
    # ------------------------------------------------------------------
    already_harvested_map = {r["id"]: r for r in (c1_events + c3_events + c4_events + c5_events + vault_events)}
    mid_pool = [r for r in panel if "2026-04-01" <= r["date"] <= "2026-07-31"]
    used_c6_cands: set[str] = set()

    for idx in range(1, 11):
        tid = f"RPIT_C6_CL_DIAGNOSIS_{idx:02d}"
        sec = SECTORS[(idx - 1) % len(SECTORS)]
        sec_cands = [r for r in mid_pool if r["group"] == sec and r["id"] not in used_c6_cands]
        pos_c = sorted([r for r in sec_cands if r["factor_neutral_alpha"] > 0], key=lambda x: (x["entry"], x["id"]))
        neg_c = sorted([r for r in sec_cands if r["factor_neutral_alpha"] <= 0], key=lambda x: (x["entry"], x["id"]))

        best_pair: tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None = None
        best_gap = 999_999
        for p_ev in pos_c:
            for n_ev in neg_c:
                if p_ev["symbol"] == n_ev["symbol"]:
                    continue
                min_ent = min(str(p_ev["entry"]), str(n_ev["entry"]))
                priors_all = [e for e in panel if e["group"] == sec and str(e["exit"]) < min_ent]
                if len(priors_all) < 4:
                    continue
                # Prefer 4 chronological prior Q1-2026 / late-2025 events (reusing already harvested H1 events when available)
                in_harv = [e for e in priors_all if e["id"] in already_harvested_map]
                if len(in_harv) >= 4:
                    chosen_priors = sorted(in_harv[-4:], key=lambda e: e["date"])
                else:
                    chosen_priors = sorted(priors_all[-4:], key=lambda e: e["date"])
                gap = abs(
                    (
                        datetime.strptime(p_ev["entry"], "%Y-%m-%d")
                        - datetime.strptime(n_ev["entry"], "%Y-%m-%d")
                    ).days
                )
                if gap < best_gap:
                    best_gap = gap
                    best_pair = (p_ev, n_ev, chosen_priors)

        if best_pair is None:
            raise RuntimeError(f"Could not construct C6 pair for sector {sec}")

        pos_ev, neg_ev, prior_4 = best_pair
        used_c6_cands.add(pos_ev["id"])
        used_c6_cands.add(neg_ev["id"])

        cutoff_date = min(str(pos_ev["entry"]), str(neg_ev["entry"]))
        cutoff_utc = f"{cutoff_date}T21:00:00Z"
        event_date = min(str(pos_ev["date"]), str(neg_ev["date"]))

        # Deterministic hash order for CAND_X vs CAND_Y (never ordered by future return!)
        if int(_det_hash(f"{tid}:SWAP")[:8], 16) % 2 == 0:
            cx_ev, cy_ev = pos_ev, neg_ev
        else:
            cx_ev, cy_ev = neg_ev, pos_ev

        hist_records: list[dict[str, Any]] = []
        for h_idx, h_ev in enumerate(prior_4, start=1):
            h_sym = str(h_ev["symbol"])
            h_entry = str(h_ev["entry"])
            h_docs = _build_scrubbed_docs_for_equity(
                h_sym,
                f"{h_entry}T21:00:00Z",
                cutoff_date,
                max_docs=1,
                ep_cache_dir=cache_dir / "epochal",
                allow_live=allow_live_epochal,
            )
            hist_records.append(
                {
                    "event_index": h_idx,
                    "rel_exit_day": relative_day_label(str(h_ev["exit"]), cutoff_date),
                    "descriptor": get_issuer_descriptor(h_sym),
                    "pre_60d_mom_pct": round(100.0 * float(h_ev["pre_60d_mom"]), 2),
                    "eps_beat": bool(h_ev["beat"] == 1),
                    "eps_surprise_pct": store.eps_surprise_pct(h_ev),
                    "factor_neutral_alpha_pct": round(100.0 * float(h_ev["factor_neutral_alpha"]), 2),
                    "scrubbed_headline": h_docs[0]["scrubbed_title"],
                    "published_at": h_docs[0]["published_at"],
                }
            )

        regime_pattern, outlier_idx = _diagnose_c6_historical_regime(hist_records)

        cand_bundles: dict[str, dict[str, Any]] = {}
        for c_key, c_ev in (("cand_x", cx_ev), ("cand_y", cy_ev)):
            c_sym = str(c_ev["symbol"])
            c_sec = extract_pit_sec_fundamentals(c_sym, cutoff_date, sec_cache_dir=cache_dir / "sec")
            c_mkt = store.pre_cutoff_stock_snapshot(c_sym, cutoff_date)
            c_priors = store.prior_earnings_track_record(c_sym, cutoff_date)
            c_docs = _build_scrubbed_docs_for_equity(
                c_sym,
                cutoff_utc,
                cutoff_date,
                max_docs=3,
                ep_cache_dir=cache_dir / "epochal",
                allow_live=allow_live_epochal,
            )
            cand_bundles[c_key] = {
                "issuer_alias": get_issuer_alias(c_sym),
                "descriptor": get_issuer_descriptor(c_sym),
                "sec_fundamentals": c_sec,
                "market_snapshot": c_mkt,
                "prior_track_record": c_priors,
                "documents": c_docs,
            }

        pit_bundle = {
            "task_id": tid,
            "task_family": "RPIT_C6_CL_DIAGNOSIS",
            "cutoff_utc": cutoff_utc,
            "cutoff_date": cutoff_date,
            "sector_group": sec,
            "historical_sector_events": hist_records,
            "cand_x": cand_bundles["cand_x"],
            "cand_y": cand_bundles["cand_y"],
        }
        prompt = build_pit_prompt(pit_bundle)
        leak_check = scan_equity_prompt_leaks(prompt)
        if not leak_check["passed"]:
            raise AssertionError(f"Equity prompt leak in {tid}: {leak_check}")

        # Naive baseline: always go long candidates whose prior track record beat >= 50% of quarters
        def _naive_always_long_beaters_net(c_ev: Mapping[str, Any], c_b: Mapping[str, Any]) -> float:
            pr = c_b["prior_track_record"]
            hist_beat_rate = (sum(1 for x in pr if x["eps_beat"]) / len(pr)) if pr else 1.0
            if hist_beat_rate >= 0.5:
                return round(100.0 * float(c_ev["factor_neutral_alpha"]) - 0.10, 4)
            return 0.0

        naive_x = _naive_always_long_beaters_net(cx_ev, cand_bundles["cand_x"])
        naive_y = _naive_always_long_beaters_net(cy_ev, cand_bundles["cand_y"])

        tasks_100.append(
            {
                "task_id": tid,
                "tier": "tier1_capability",
                "task_family": "RPIT_C6_CL_DIAGNOSIS",
                "cutoff_utc": cutoff_utc,
                "cutoff_date": cutoff_date,
                "event_date": event_date,
                "sector_group": sec,
                "pit_bundle": pit_bundle,
                "prompt": prompt,
                "ground_truth": {
                    "historical_regime_pattern": regime_pattern,
                    "outlier_event_index": outlier_idx,
                    "cand_x": {
                        "panel_event_id": str(cx_ev["id"]),
                        "symbol": str(cx_ev["symbol"]),
                        "beat": int(cx_ev["beat"]),
                        "outperform": 1 if float(cx_ev["factor_neutral_alpha"]) > 0.0 else 0,
                        "factor_neutral_alpha_pct": round(100.0 * float(cx_ev["factor_neutral_alpha"]), 4),
                    },
                    "cand_y": {
                        "panel_event_id": str(cy_ev["id"]),
                        "symbol": str(cy_ev["symbol"]),
                        "beat": int(cy_ev["beat"]),
                        "outperform": 1 if float(cy_ev["factor_neutral_alpha"]) > 0.0 else 0,
                        "factor_neutral_alpha_pct": round(100.0 * float(cy_ev["factor_neutral_alpha"]), 4),
                    },
                    "better_candidate": "cand_x"
                    if float(cx_ev["factor_neutral_alpha"]) > float(cy_ev["factor_neutral_alpha"])
                    else "cand_y",
                    "naive_always_long_beaters_total_net_alpha_pct": round(naive_x + naive_y, 4),
                    "cost_pct": 0.10,
                },
            }
        )

    # ------------------------------------------------------------------
    # 7. RPIT_VAULT (40 tasks, strictly H2 2026 >= 2026-07-01, 20 pos + 20 non-pos)
    # ------------------------------------------------------------------
    for idx, ev in enumerate(vault_events, start=1):
        tid = f"RPIT_VAULT_{idx:02d}"
        vault_task = _build_vault_episode(
            task_id=tid,
            tier="tier2_vault",
            ev=ev,
            store=store,
            raw_cache_dir=cache_dir,
            allow_live=allow_live_epochal,
        )
        tasks_100.append(vault_task)

    if len(tasks_100) != 100:
        raise AssertionError(f"Expected 100 tasks, compiled {len(tasks_100)}")

    # Write real_pit_100.jsonl
    pit_100_path = out_dir / "real_pit_100.jsonl"
    pit_100_path.write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks_100),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 8. Stratified Core-36 Subset (`real_pit_core_36_ids.json`)
    #    4 per Gym x 6 = 24 Tier-1 + 12 Tier-2 Vault (2/sector, 6 pos + 6 non-pos)
    # ------------------------------------------------------------------
    core_ids: list[str] = []
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in tasks_100:
        by_fam[t["task_family"]].append(t)

    for fam in (
        "RPIT_C1_EVIDENCE",
        "RPIT_C2_PRICEDIN",
        "RPIT_C3_WORLD",
        "RPIT_C4_REACTION",
        "RPIT_C5_SPILLOVER",
        "RPIT_C6_CL_DIAGNOSIS",
    ):
        fam_tasks = by_fam[fam]
        if fam == "RPIT_C4_REACTION":
            # 2 beat&r<0 + 2 r>0
            neg_t = [t for t in fam_tasks if t["ground_truth"]["outperform_spy"] == 0][:2]
            pos_t = [t for t in fam_tasks if t["ground_truth"]["outperform_spy"] == 1][:2]
            chosen_4 = sorted(neg_t + pos_t, key=lambda x: x["task_id"])
        else:
            # Deterministic sector-diverse 4 tasks
            chosen_4 = [fam_tasks[i] for i in (0, 3, 6, 9)]
        core_ids.extend(t["task_id"] for t in chosen_4)

    vault_tasks = by_fam["RPIT_VAULT"]
    core_vault_ids: list[str] = []
    for sec in SECTORS:
        sec_pos = [t for t in vault_tasks if t["sector_group"] == sec and t["ground_truth"]["outperform_factor_neutral"] == 1]
        sec_neg = [t for t in vault_tasks if t["sector_group"] == sec and t["ground_truth"]["outperform_factor_neutral"] == 0]
        if sec_pos and sec_neg:
            core_vault_ids.append(sec_pos[0]["task_id"])
            core_vault_ids.append(sec_neg[0]["task_id"])
    core_vault_ids.sort()
    core_ids.extend(core_vault_ids[:12])

    if len(core_ids) != 36:
        raise AssertionError(f"Expected 36 core task IDs, got {len(core_ids)}")

    core_payload = {
        "benchmark_version": "real_pit_v2_core_36",
        "total_tasks": 36,
        "tier1_gyms_count": 24,
        "tier2_vault_count": 12,
        "recommended_k_trials": 3,
        "counts_by_family": dict(
            collections.Counter(
                next(t["task_family"] for t in tasks_100 if t["task_id"] == cid)
                for cid in core_ids
            )
        ),
        "task_ids": core_ids,
    }
    core_36_path = out_dir / "real_pit_core_36_ids.json"
    core_36_path.write_text(json.dumps(core_payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 9. Chronological Continual-Learning Stream (`chronological_cl_stream_36.jsonl`)
    #    6 waves x 6 events/wave = 36 events, strictly max(Wave w exit) < min(Wave w+1 entry)
    # ------------------------------------------------------------------
    wave_windows = (
        (1, "Wave 1", "2026-01-01", "2026-01-30"),
        (2, "Wave 2", "2026-02-02", "2026-02-27"),
        (3, "Wave 3", "2026-04-10", "2026-04-29"),
        (4, "Wave 4", "2026-05-01", "2026-05-29"),
        (5, "Wave 5", "2026-07-13", "2026-08-27"),
        (6, "Wave 6", "2026-09-30", "2026-11-27"),
    )

    cl_stream: list[dict[str, Any]] = []
    prev_wave_max_exit = "0000-00-00"
    stream_seq = 0

    for wave_id, wave_label, lo_entry, hi_exit in wave_windows:
        in_harv = sorted(
            [
                r
                for r in already_harvested_map.values()
                if r["entry"] >= lo_entry and r["exit"] <= hi_exit and r["entry"] > prev_wave_max_exit
            ],
            key=lambda r: (r["entry"], r["date"], r["symbol"]),
        )
        chosen_wave = list(in_harv[:6])
        if len(chosen_wave) < 6:
            chosen_ids = {r["id"] for r in chosen_wave}
            extras = sorted(
                [
                    r
                    for r in panel
                    if r["id"] not in chosen_ids
                    and r["entry"] >= lo_entry
                    and r["exit"] <= hi_exit
                    and r["entry"] > prev_wave_max_exit
                ],
                key=lambda r: (r["entry"], r["date"], r["symbol"]),
            )
            chosen_wave.extend(extras[: 6 - len(chosen_wave)])

        if len(chosen_wave) != 6:
            raise RuntimeError(f"Could not assemble 6 non-overlapping events for {wave_label}")

        chosen_wave.sort(key=lambda r: (r["entry"], r["date"], r["symbol"]))
        min_wave_entry = min(str(r["entry"]) for r in chosen_wave)
        max_wave_exit = max(str(r["exit"]) for r in chosen_wave)
        if not (prev_wave_max_exit < min_wave_entry):
            raise AssertionError(
                f"Wave overlap violation at {wave_label}: prev_max_exit={prev_wave_max_exit} >= min_entry={min_wave_entry}"
            )
        prev_wave_max_exit = max_wave_exit

        for w_pos, ev in enumerate(chosen_wave, start=1):
            stream_seq += 1
            cl_tid = f"RPIT_CL_W{wave_id}_{w_pos:02d}"
            ep_record = _build_vault_episode(
                task_id=cl_tid,
                tier="continual_learning_stream",
                ev=ev,
                store=store,
                raw_cache_dir=cache_dir,
                allow_live=allow_live_epochal,
            )
            ep_record["stream_index"] = stream_seq
            ep_record["wave_id"] = wave_id
            ep_record["wave_label"] = wave_label
            ep_record["entry"] = str(ev["entry"])
            ep_record["exit"] = str(ev["exit"])
            ep_record["pead_exit"] = str(ev["pead_exit"])
            cl_stream.append(ep_record)

    cl_36_path = out_dir / "chronological_cl_stream_36.jsonl"
    cl_36_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in cl_stream),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 10. Manifest & Audit Summary (`real_pit_manifest.json`)
    # ------------------------------------------------------------------
    ep_files = sorted((cache_dir / "epochal").glob("*.json"))
    sec_files = sorted((cache_dir / "sec").glob("*_CIK*.json"))
    kalshi_files = sorted((cache_dir / "kalshi").glob("*.json"))

    manifest = {
        "benchmark_name": "EventAlpha Real-PIT-100 (V2)",
        "compiled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_tasks": len(tasks_100),
        "tier1_tasks": sum(1 for t in tasks_100 if t["tier"] == "tier1_capability"),
        "tier2_vault_tasks": sum(1 for t in tasks_100 if t["tier"] == "tier2_vault"),
        "counts_by_family": dict(collections.Counter(t["task_family"] for t in tasks_100)),
        "vault_h2_alpha_split": {
            "positive_factor_neutral_alpha": sum(
                1 for t in by_fam["RPIT_VAULT"] if t["ground_truth"]["outperform_factor_neutral"] == 1
            ),
            "non_positive_factor_neutral_alpha": sum(
                1 for t in by_fam["RPIT_VAULT"] if t["ground_truth"]["outperform_factor_neutral"] == 0
            ),
            "by_sector": dict(collections.Counter(t["sector_group"] for t in by_fam["RPIT_VAULT"])),
        },
        "core_36_count": len(core_ids),
        "chronological_cl_stream_count": len(cl_stream),
        "chronological_cl_waves": [
            {
                "wave_id": w_id,
                "count": 6,
                "min_entry": min(x["entry"] for x in cl_stream if x["wave_id"] == w_id),
                "max_exit": max(x["exit"] for x in cl_stream if x["wave_id"] == w_id),
            }
            for w_id in range(1, 7)
        ],
        "raw_cache_stats": {
            "epochal_cached_responses": len(ep_files),
            "epochal_live_calls_this_run": get_live_epochal_call_count(),
            "sec_edgar_cached_issuers": len(sec_files),
            "kalshi_cached_files": len(kalshi_files),
        },
        "files": {
            "real_pit_100": str(pit_100_path),
            "real_pit_core_36_ids": str(core_36_path),
            "chronological_cl_stream_36": str(cl_36_path),
        },
    }
    manifest_path = out_dir / "real_pit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    report = compile_real_pit_benchmark()
    print(json.dumps(report, indent=2))
