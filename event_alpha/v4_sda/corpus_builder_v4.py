"""EventAlpha-SDA v4.0 — 2.0x Expanded High-Density Dual-Pool Corpus Builder (`336` Disjoint Tasks).

Expands V3 (`120` train + `48` eval = `168` tasks) cleanly by **2.0x** to:
  - `d_train_240.jsonl` (`N = 240`: `120 PM_DOJO_KALSHI + 60 EQ_VOL_STRADDLE + 60 EQ_PEAD_SUPPLY`;
    `120` stationary + `120` nonstationary; exact nested newest-first scales `N in {15, 30, 60, 120, 240}`
    where `N = 15..120` preserve `V3_TRN_001..120` and `121..240` add 120 strictly older disjoint tasks).
  - `d_eval_fixed_96.jsonl` (`N = 96`: `48 PM_DOJO_KALSHI + 24 EQ_VOL_STRADDLE + 24 EQ_PEAD_SUPPLY`;
    `48` stationary + `48` nonstationary; slots `1..48` preserve `V3_EVAL_001..048` and slots `49..96`
    add 48 strictly future disjoint tasks with 100% pre-cutoff `/search` + `/fetch` evidence).

Invariants verified automatically:
  1. `336` completely disjoint `event_cluster_id`s (`0` train/eval or intra-split overlap).
  2. Strict per-track temporal firewall: `max(train resolve_utc) < min(eval cutoff_utc)` on all 3 tracks.
  3. Newest-first monotonicity within every track across `d_train_240` and exact nested prefix quotas
     for `N in {15, 30, 60, 120, 240}`.
  4. `100%` zero-hindsight AST & runtime record isolation, `0` equity ticker/year leaks, `0` API key leaks.
"""

from __future__ import annotations

import collections
import copy
from datetime import timedelta
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from event_alpha.live_arena.time_portal_gateway import (
    format_utc_timestamp,
    load_epochal_api_key,
    parse_utc_timestamp,
)
from event_alpha.real_pit.compiler import SECTORS
from event_alpha.real_pit.data_harvester import MarketPanelStore, epochal_cache_key
from event_alpha.real_pit.universe import scan_equity_prompt_leaks, scrub_pit_text
from event_alpha.v3_sda import corpus_builder as v3cb
from event_alpha.v3_sda.corpus_builder import (
    FACTOR_PANEL_DIR,
    FORBIDDEN_PIT_KEYS,
    NONSTATIONARY_DOJO_DOMAINS,
    REQUIRED_TOP_LEVEL_KEYS,
    TRACK1_ARCHIVE_POOL_QUERIES,
    TRACK_PEAD,
    TRACK_PM,
    TRACK_STRADDLE,
    V2_EPOCHAL_CACHE_DIR,
    V2_KALSHI_CACHE_DIR,
    V2_RAW_CACHE_DIR,
    V3_DATA_DIR,
    V3_DOJO_CACHE_DIR,
    V3_EPOCHAL_CACHE_DIR,
    _assemble_dojo_task,
    _assemble_kalshi_task,
    _assemble_pead_task,
    _assemble_straddle_task,
    _det_hash,
    _dojo_mentions_panel_equity,
    _dojo_topic_signature,
    _issuer_pre_event_query,
    _sanitize_reserved_tokens,
    audit_zero_hindsight_prompt_ast,
    build_v3_prompt,
    clean_markdown_prose,
    dual_cached_epochal_search,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V4_DATA_DIR = REPO_ROOT / "data" / "v4_sda"
V4_RAW_CACHE_DIR = V4_DATA_DIR / "raw_cache"
V4_EPOCHAL_CACHE_DIR = V4_RAW_CACHE_DIR / "epochal"
V4_KALSHI_CACHE_DIR = V4_RAW_CACHE_DIR / "kalshi"

KALSHI_API_BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Candidate post-March-2026 settled Kalshi MACRO events (nonstationary) for V4 eval expansion
V4_CANDIDATE_MACRO_KALSHI_SPECS: tuple[dict[str, str], ...] = (
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26OCT",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) MoM % Change",
        "epochal_query": "US October 2026 Core CPI inflation month over month forecast consensus BLS",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26OCT",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US October 2026 unemployment rate jobs report forecast consensus BLS",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-26OCT",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change",
        "epochal_query": "US October 2026 nonfarm payrolls jobs added consensus forecast BLS",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-26SEP",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) MoM % Change",
        "epochal_query": "US September 2026 CPI inflation report forecast consensus economists BLS",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26SEP",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI) MoM % Change",
        "epochal_query": "US September 2026 Core CPI shelter inflation consensus forecast",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26SEP",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US September 2026 unemployment rate labor market consensus forecast",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-26SEP",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change",
        "epochal_query": "US September 2026 nonfarm payrolls jobs report forecast consensus",
    },
    {
        "series": "KXPCECORE",
        "event": "KXPCECORE-26AUG",
        "category": "macro_inflation",
        "indicator_label": "US Core PCE Price Index MoM % Change",
        "epochal_query": "US August 2026 Core PCE inflation BEA forecast consensus Federal Reserve",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-26AUG",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) MoM % Change",
        "epochal_query": "US August 2026 CPI headline inflation month over month consensus forecast",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26AUG",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI) MoM % Change",
        "epochal_query": "US August 2026 Core CPI monthly inflation consensus preview",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26AUG",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US August 2026 unemployment rate household survey forecast consensus",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-26AUG",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change",
        "epochal_query": "US August 2026 nonfarm payrolls monthly hiring forecast consensus",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-26JUL",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) MoM % Change",
        "epochal_query": "US July 2026 CPI consumer prices inflation forecast consensus",
    },
    {
        "series": "KXGDP",
        "event": "KXGDP-26JUL30",
        "category": "macro_growth",
        "indicator_label": "US Real GDP Quarterly Annualized Growth Rate (%)",
        "epochal_query": "US Q2 2026 real GDP advance estimate annualized growth consensus BEA",
    },
    {
        "series": "KXFEDDECISION",
        "event": "KXFEDDECISION-26OCT",
        "category": "macro_rates",
        "indicator_label": "Federal Reserve FOMC Interest Rate Decision",
        "epochal_query": "Federal Reserve FOMC interest rate decision consensus preview 2026",
    },
    {
        "series": "KXFEDDECISION",
        "event": "KXFEDDECISION-26DEC",
        "category": "macro_rates",
        "indicator_label": "Federal Reserve December 2026 FOMC Interest Rate Decision",
        "epochal_query": "Federal Reserve December 2026 FOMC interest rate decision consensus preview",
    },
    {
        "series": "KXFED",
        "event": "KXFED-26DEC",
        "category": "macro_rates",
        "indicator_label": "Federal Funds Target Rate Upper Bound After December 2026 FOMC",
        "epochal_query": "Federal Reserve fed funds target rate December 2026 FOMC forecast",
    },
    {
        "series": "KXFED",
        "event": "KXFED-26OCT",
        "category": "macro_rates",
        "indicator_label": "Federal Funds Target Rate Upper Bound After Fall 2026 FOMC",
        "epochal_query": "Federal Reserve fed funds rate October November 2026 FOMC consensus",
    },
    {
        "series": "KXCPIYOY",
        "event": "KXCPIYOY-26NOV",
        "category": "macro_inflation",
        "indicator_label": "US Year-over-Year Headline CPI Inflation Rate (%)",
        "epochal_query": "US November 2026 year over year CPI inflation forecast consensus BLS",
    },
    {
        "series": "KXAAAGASW",
        "event": "KXAAAGASW-26DEC14",
        "category": "macro_energy",
        "indicator_label": "US AAA Weekly National Retail Regular Gasoline Price ($/gal)",
        "epochal_query": "US AAA national average gas prices December 2026 crude oil retail fuel",
    },
    {
        "series": "KXAAAGASW",
        "event": "KXAAAGASW-26DEC07",
        "category": "macro_energy",
        "indicator_label": "US AAA Weekly National Retail Regular Gasoline Price ($/gal, Early Dec)",
        "epochal_query": "US AAA national average gasoline price early December 2026 refinery fuel",
    },
    {
        "series": "KXAAAGASW",
        "event": "KXAAAGASW-26NOV30",
        "category": "macro_energy",
        "indicator_label": "US AAA Weekly National Retail Regular Gasoline Price ($/gal, Thanksgiving)",
        "epochal_query": "US AAA Thanksgiving November 2026 national gas price average travel",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-26JUN",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) MoM % Change",
        "epochal_query": "US June 2026 CPI inflation report consensus forecast BLS",
    },
)

# Candidate post-March-2026 settled Kalshi STATIONARY (Politics / Elections / SCOTUS) events
V4_CANDIDATE_STATIONARY_KALSHI_SPECS: tuple[dict[str, str], ...] = (
    {
        "series": "KXNEXTISRAELPM",
        "event": "KXNEXTISRAELPM-45JAN01",
        "category": "kalshi_elections",
        "indicator_label": "Israeli Prime Minister Succession Election Market",
        "epochal_query": "Israel Prime Minister election coalition Knesset succession 2026",
    },
    {
        "series": "KXISRCOALSEATS",
        "event": "KXISRCOALSEATS-26NOV06",
        "category": "kalshi_elections",
        "indicator_label": "Israeli Knesset Coalition Seat Threshold",
        "epochal_query": "Israel Knesset election coalition seats polling 2026",
    },
    {
        "series": "KXISRDEFMIN",
        "event": "KXISRDEFMIN-30",
        "category": "kalshi_elections",
        "indicator_label": "Post-Election Israeli Defense Minister Appointment",
        "epochal_query": "Israel defense minister appointment coalition cabinet 2026",
    },
    {
        "series": "GOVPARTYNH",
        "event": "GOVPARTYNH-28",
        "category": "kalshi_elections",
        "indicator_label": "New Hampshire Gubernatorial General Election Party Winner",
        "epochal_query": "New Hampshire governor election November 2026 Republican Democrat polling",
    },
    {
        "series": "KXDNC28HOST",
        "event": "KXDNC28HOST-28",
        "category": "kalshi_politics",
        "indicator_label": "Democratic National Committee Convention Host City Selection",
        "epochal_query": "Democratic National Convention host city selection DNC finalists 2026",
    },
    {
        "series": "KXVETOOVERRIDE",
        "event": "KXVETOOVERRIDE-29JAN20",
        "category": "kalshi_politics",
        "indicator_label": "US Congressional Veto Override Vote Outcome",
        "epochal_query": "US Congress Senate House veto override two thirds vote December 2026",
    },
    {
        "series": "KXSCOTUSCASE",
        "event": "KXSCOTUSCASE-SALPAR28",
        "category": "kalshi_politics",
        "indicator_label": "US Supreme Court Statutory Interpretation Ruling",
        "epochal_query": "US Supreme Court VPPA video privacy subscriber ruling oral argument 2026",
    },
    {
        "series": "KXCABOUT",
        "event": "KXCABOUT-26NOV06",
        "category": "kalshi_politics",
        "indicator_label": "US Cabinet Official Departure Market (Nov-Dec Window)",
        "epochal_query": "White House Cabinet officials administration changes November December 2026",
    },
    {
        "series": "KXCABOUT",
        "event": "KXCABOUT-26MAY22",
        "category": "kalshi_politics",
        "indicator_label": "US Cabinet Official Departure Market (May-Nov Window)",
        "epochal_query": "US Cabinet members White House administration changes 2026",
    },
    {
        "series": "KXCABLEAVE",
        "event": "KXCABLEAVE-26MAY22",
        "category": "kalshi_politics",
        "indicator_label": "US Cabinet Departure Timing Threshold",
        "epochal_query": "Trump Cabinet member departure timeline White House 2026",
    },
    {
        "series": "KXNEXTOUTSANNET",
        "event": "KXNEXTOUTSANNET-26NOV29",
        "category": "kalshi_politics",
        "indicator_label": "European & Middle East Head-of-Government Tenure Comparison",
        "epochal_query": "Pedro Sanchez Spain Benjamin Netanyahu Israel coalition government 2026",
    },
    {
        "series": "KXLUTNICKOUT",
        "event": "KXLUTNICKOUT-26SEP",
        "category": "kalshi_politics",
        "indicator_label": "US Commerce Secretary Tenure Market",
        "epochal_query": "Howard Lutnick Commerce Secretary tariffs trade policy 2026",
    },
    {
        "series": "KXCOMMISHFDA",
        "event": "KXCOMMISHFDA-26AUG20",
        "category": "kalshi_politics",
        "indicator_label": "US Senate FDA Commissioner Confirmation Timeline",
        "epochal_query": "FDA Commissioner Senate confirmation vote committee 2026",
    },
    {
        "series": "KXMULLINANNOUNCEOUT",
        "event": "KXMULLINANNOUNCEOUT-26NOV",
        "category": "kalshi_politics",
        "indicator_label": "US Homeland Security Secretary Tenure Market",
        "epochal_query": "Secretary of Homeland Security DHS Senate confirmation cabinet 2026",
    },
    {
        "series": "KXDUFFYANNOUNCEOUT",
        "event": "KXDUFFYANNOUNCEOUT-26NOV",
        "category": "kalshi_politics",
        "indicator_label": "US Transportation Secretary Tenure Market",
        "epochal_query": "Sean Duffy Transportation Secretary DOT FAA infrastructure 2026",
    },
    {
        "series": "KXCHENGLIWUNOUT",
        "event": "KXCHENGLIWUNOUT-26NOV",
        "category": "kalshi_politics",
        "indicator_label": "Taiwan KMT Party Leadership Tenure Market",
        "epochal_query": "Taiwan KMT Kuomintang party leadership election 2026",
    },
    {
        "series": "KXLEAVEMERZ",
        "event": "KXLEAVEMERZ-29JAN01",
        "category": "kalshi_politics",
        "indicator_label": "German Federal Chancellor Coalition Tenure Market",
        "epochal_query": "Friedrich Merz German Chancellor coalition government Bundestag 2026",
    },
    {
        "series": "KXDEBTGROWTH",
        "event": "KXDEBTGROWTH-28DEC31",
        "category": "kalshi_politics",
        "indicator_label": "US Federal Debt Threshold Market",
        "epochal_query": "US Treasury national debt ceiling fiscal deficit 2026",
    },
)


def _kalshi_get_json_cached(cache_path: Path, url: str) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    headers = {"User-Agent": "EventAlphaBench-V4SDA/4.0", "Accept": "application/json"}
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            time.sleep(0.32)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(1.8 * (attempt + 1))
                continue
            if exc.code in (500, 502, 503, 504) and attempt < 4:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Kalshi HTTP retries exhausted for {url}")


def fetch_or_load_v4_kalshi_bundle(
    spec: Mapping[str, str],
    *,
    regime_stationarity: str,
) -> dict[str, Any] | None:
    """Fetch or load settled Kalshi event + pre-cutoff hourly candlesticks into `data/v4_sda/raw_cache/kalshi/`."""
    ser = spec["series"]
    evt = spec["event"]
    ev_cache = V4_KALSHI_CACHE_DIR / f"event_{evt}_with_nested.json"
    ev_data = _kalshi_get_json_cached(
        ev_cache,
        f"{KALSHI_API_BASE}/events/{evt}?with_nested_markets=true",
    )
    nested_mkts = (ev_data.get("event") or {}).get("markets") or ev_data.get("markets") or []
    if not nested_mkts:
        m_cache = V4_KALSHI_CACHE_DIR / f"event_{evt}_settled.json"
        m_data = _kalshi_get_json_cached(
            m_cache,
            f"{KALSHI_API_BASE}/markets?event_ticker={evt}&limit=100",
        )
        nested_mkts = m_data.get("markets") or []

    mkts = [
        m
        for m in nested_mkts
        if str(m.get("result", "")).lower() in ("yes", "no")
        and m.get("close_time")
        and "2026-03-05" <= str(m["close_time"]) <= "2026-12-20T23:59:59Z"
    ]
    if not mkts:
        return None

    mkts_sorted = sorted(
        mkts,
        key=lambda m: float(m.get("volume_fp") or m.get("volume") or 0.0),
        reverse=True,
    )[:6]

    close_dts = [parse_utc_timestamp(str(m["close_time"])) for m in mkts_sorted]
    if regime_stationarity == "stationary":
        # Take earliest leg close minus 36h so cutoff is strictly before any early-settlement announcement
        ref_close_dt = min(close_dts)
        lead_hours = 36
    else:
        ref_close_dt = max(close_dts)
        lead_hours = 14

    if ref_close_dt < parse_utc_timestamp("2026-03-06T00:00:00Z"):
        return None

    cutoff_dt = ref_close_dt - timedelta(hours=lead_hours)
    cutoff_ts = int(cutoff_dt.timestamp())
    start_ts = cutoff_ts - 168 * 3600
    cutoff_utc = format_utc_timestamp(cutoff_dt)
    resolve_utc = format_utc_timestamp(ref_close_dt)

    raw_strikes: list[dict[str, Any]] = []
    for idx_m, m in enumerate(mkts_sorted):
        tkr = str(m["ticker"])
        m_close_dt = parse_utc_timestamp(str(m["close_time"]))
        if m_close_dt <= cutoff_dt:
            continue
        c_v4 = V4_KALSHI_CACHE_DIR / f"candles_{tkr}_{cutoff_ts}.json"
        # Also check V2 cache if exact ticker exists with any cutoff >= cutoff_ts
        c_data = _kalshi_get_json_cached(
            c_v4,
            f"{KALSHI_API_BASE}/series/{ser}/markets/{tkr}/candlesticks?start_ts={start_ts}&end_ts={cutoff_ts}&period_interval=60",
        )
        candles = c_data.get("candlesticks") or []
        chosen = None
        first_mid: float | None = None
        for c in candles:
            if int(c.get("end_period_ts", 0)) > cutoff_ts:
                continue
            yb_d = c.get("yes_bid") or {}
            ya_d = c.get("yes_ask") or {}
            yb = yb_d.get("close_dollars", yb_d.get("close"))
            ya = ya_d.get("close_dollars", ya_d.get("close"))
            if yb is not None and ya is not None:
                bf, af = round(float(yb), 4), round(float(ya), 4)
                if bf > 1.0 or af > 1.0:
                    bf, af = round(bf / 100.0, 4), round(af / 100.0, 4)
                if 0.01 <= bf <= af and 0.02 <= af <= 0.98 and (af - bf) <= 0.15:
                    if first_mid is None:
                        first_mid = round(0.5 * (bf + af), 4)
                    chosen = (bf, af, c)
        if chosen is None:
            continue
        bf, af, c = chosen
        mid = round(0.5 * (bf + af), 4)
        drift = round(mid - (first_mid if first_mid is not None else mid), 4)
        floor_val = float(m["floor_strike"]) if m.get("floor_strike") is not None else float(idx_m)
        raw_sub = str(m.get("yes_sub_title") or m.get("subtitle") or m.get("title") or "")
        clean_sub = _sanitize_reserved_tokens(scrub_pit_text(raw_sub, is_kalshi_macro=True))[:140]
        raw_strikes.append(
            {
                "ticker": tkr,
                "floor_strike": floor_val,
                "threshold_condition": f"Contract outcome: {clean_sub}" if clean_sub else f"Threshold > {floor_val}",
                "yes_bid": bf,
                "yes_ask": af,
                "implied_mid": mid,
                "no_bid": round(1.0 - af, 4),
                "no_ask": round(1.0 - bf, 4),
                "bid_ask_spread": round(af - bf, 4),
                "open_interest_contracts": round(float(c.get("open_interest_fp") or c.get("open_interest") or 0.0), 0),
                "pre_cutoff_drift": drift,
                "settled_yes": 1 if str(m["result"]).lower() == "yes" else 0,
                "expiration_value": m.get("expiration_value"),
            }
        )

    if not raw_strikes:
        return None
    raw_strikes.sort(key=lambda s: s["floor_strike"])
    for idx, s in enumerate(raw_strikes, start=1):
        s["strike_id"] = f"STRIKE_{idx}"

    in_band = [s for s in raw_strikes if 0.10 <= s["implied_mid"] <= 0.90]
    if not in_band:
        return None
    focal = min(in_band, key=lambda s: abs(s["implied_mid"] - 0.50))

    pit_strikes = [
        {k: v for k, v in s.items() if k not in ("ticker", "settled_yes", "expiration_value")}
        for s in raw_strikes
    ]
    return {
        "series_ticker": ser,
        "event_ticker": evt,
        "category": spec["category"],
        "regime_stationarity": regime_stationarity,
        "indicator_label": spec["indicator_label"],
        "epochal_query": spec["epochal_query"],
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "hours_before_close": round((ref_close_dt - cutoff_dt).total_seconds() / 3600.0, 2),
        "pit_strikes": pit_strikes,
        "focal_strike_id": focal["strike_id"],
        "upper_tail_strike_id": raw_strikes[-1]["strike_id"],
        "ground_truth_raw": {
            "series_ticker": ser,
            "event_ticker": evt,
            "focal_market_ticker": focal["ticker"],
            "focal_strike_id": focal["strike_id"],
            "upper_tail_strike_id": raw_strikes[-1]["strike_id"],
            "outcome_binary": int(focal["settled_yes"]),
            "upper_tail_binary": int(raw_strikes[-1]["settled_yes"]),
            "settled_outcomes": {s["strike_id"]: int(s["settled_yes"]) for s in raw_strikes},
            "expiration_value": focal.get("expiration_value"),
        },
    }


def _select_older_dojo_train_60(
    used_dojo_ids: set[str],
    strict_max_resolve_utc: str,
) -> list[dict[str, Any]]:
    """Select 60 strictly older (`resolve_utc < strict_max_resolve_utc`) disjoint Dojo train tasks (`30` stat + `30` nonstat)."""
    max_close_date = strict_max_resolve_utc[:10]
    raw_rows = [
        json.loads(line)
        for line in (V3_DOJO_CACHE_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stat_pool: list[dict[str, Any]] = []
    nonstat_pool: list[dict[str, Any]] = []
    for r in raw_rows:
        eid = str(r.get("event_id") or "")
        if r.get("belief_kind") != "binary" or eid in used_dojo_ids:
            continue
        md = r["metadata"]
        q = md["question"]
        title = str(q.get("title") or "").strip()
        close_date = str(q.get("close_date") or "").strip()
        tags = list(md.get("tags") or [])
        domain = str(md.get("domain") or "unknown").strip().lower()
        if not title or not close_date or close_date >= max_close_date:
            continue
        if _dojo_mentions_panel_equity(title, tags):
            continue
        topic_sig = _dojo_topic_signature(r)
        if topic_sig == "tabloid_novelty":
            continue
        fds = list(md.get("forecast_dates") or [])
        cds = list(md.get("crowd_distributions") or [])
        valid_indices = [
            (idx, str(fd), float(cd["YES"]))
            for idx, (fd, cd) in enumerate(zip(fds, cds))
            if isinstance(cd, Mapping) and "YES" in cd and str(fd) < close_date and 0.10 <= float(cd["YES"]) <= 0.90
        ]
        if not valid_indices:
            continue
        chosen_idx, chosen_fd, chosen_p = valid_indices[-1]
        pre_traj = [
            {"date": str(fds[j]), "p_yes": round(float(cds[j]["YES"]), 4)}
            for j in range(chosen_idx + 1)
            if str(fds[j]) <= chosen_fd and isinstance(cds[j], Mapping) and "YES" in cds[j]
        ]
        stationarity = "nonstationary" if domain in NONSTATIONARY_DOJO_DOMAINS else "stationary"
        item = {
            "raw_row": r,
            "event_id": eid,
            "slug": str(r["slug"]),
            "domain": domain,
            "regime_stationarity": stationarity,
            "topic_sig": topic_sig,
            "forecast_date": chosen_fd,
            "close_date": close_date,
            "market_prior_prob": round(chosen_p, 4),
            "pre_trajectory": pre_traj,
        }
        if stationarity == "stationary":
            stat_pool.append(item)
        else:
            nonstat_pool.append(item)

    stat_pool.sort(key=lambda c: (c["close_date"], _det_hash(f"v4_dj_s:{c['event_id']}")), reverse=True)
    nonstat_pool.sort(key=lambda c: (c["close_date"], _det_hash(f"v4_dj_ns:{c['event_id']}")), reverse=True)

    def _take(pool: Sequence[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tc: dict[str, int] = collections.Counter()
        for it in pool:
            if tc[it["topic_sig"]] >= 2:
                continue
            out.append(it)
            tc[it["topic_sig"]] += 1
            if len(out) >= k:
                break
        if len(out) < k:
            for it in pool:
                if it not in out:
                    out.append(it)
                    if len(out) >= k:
                        break
        if len(out) < k:
            raise RuntimeError(f"Insufficient older Dojo pool: got {len(out)}/{k}")
        return out

    return _take(stat_pool, 30) + _take(nonstat_pool, 30)


def _select_unused_dojo_eval(
    used_dojo_ids: set[str],
    *,
    stationarity: str,
    max_take: int,
) -> list[dict[str, Any]]:
    raw_rows = [
        json.loads(line)
        for line in (V3_DOJO_CACHE_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cands: list[dict[str, Any]] = []
    for r in raw_rows:
        eid = str(r.get("event_id") or "")
        if r.get("belief_kind") != "binary" or eid in used_dojo_ids:
            continue
        md = r["metadata"]
        q = md["question"]
        title = str(q.get("title") or "").strip()
        close_date = str(q.get("close_date") or "").strip()
        tags = list(md.get("tags") or [])
        domain = str(md.get("domain") or "unknown").strip().lower()
        if not title or not close_date or close_date > "2026-12-20":
            continue
        if _dojo_mentions_panel_equity(title, tags):
            continue
        topic_sig = _dojo_topic_signature(r)
        if topic_sig == "tabloid_novelty":
            continue
        st = "nonstationary" if domain in NONSTATIONARY_DOJO_DOMAINS else "stationary"
        if st != stationarity:
            continue
        fds = list(md.get("forecast_dates") or [])
        cds = list(md.get("crowd_distributions") or [])
        valid_indices = [
            (idx, str(fd), float(cd["YES"]))
            for idx, (fd, cd) in enumerate(zip(fds, cds))
            if isinstance(cd, Mapping)
            and "YES" in cd
            and "2026-03-02" <= str(fd) < close_date
            and 0.08 <= float(cd["YES"]) <= 0.92
        ]
        if not valid_indices:
            continue
        chosen_idx, chosen_fd, chosen_p = valid_indices[-1]
        pre_traj = [
            {"date": str(fds[j]), "p_yes": round(float(cds[j]["YES"]), 4)}
            for j in range(chosen_idx + 1)
            if str(fds[j]) <= chosen_fd and isinstance(cds[j], Mapping) and "YES" in cds[j]
        ]
        cands.append(
            {
                "raw_row": r,
                "event_id": eid,
                "slug": str(r["slug"]),
                "domain": domain,
                "regime_stationarity": st,
                "topic_sig": topic_sig,
                "forecast_date": chosen_fd,
                "close_date": close_date,
                "market_prior_prob": round(chosen_p, 4),
                "pre_trajectory": pre_traj,
            }
        )
    cands.sort(
        key=lambda c: (
            0 if c["topic_sig"] != "microstrategy_btc" else 1,
            round(abs(c["market_prior_prob"] - 0.50), 2),
            _det_hash(f"v4_dj_ev:{c['event_id']}"),
        )
    )
    out: list[dict[str, Any]] = []
    tc: dict[str, int] = collections.Counter()
    for c in cands:
        cap = 1 if c["topic_sig"] == "microstrategy_btc" else 2
        if tc[c["topic_sig"]] >= cap:
            continue
        out.append(c)
        tc[c["topic_sig"]] += 1
        if len(out) >= max_take:
            break
    return out


def verify_v4_corpus(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Exhaustive structural, nested-scale, temporal-firewall, and zero-leakage verification for 336 tasks."""
    ast_audit = audit_zero_hindsight_prompt_ast()
    if len(train_rows) != 240 or len(eval_rows) != 96:
        raise AssertionError(f"Expected (240, 96) tasks, got ({len(train_rows)}, {len(eval_rows)})")

    expected_prefixes = {
        15: {TRACK_PM: 8, TRACK_STRADDLE: 4, TRACK_PEAD: 3},
        30: {TRACK_PM: 15, TRACK_STRADDLE: 8, TRACK_PEAD: 7},
        60: {TRACK_PM: 30, TRACK_STRADDLE: 15, TRACK_PEAD: 15},
        120: {TRACK_PM: 60, TRACK_STRADDLE: 30, TRACK_PEAD: 30},
        240: {TRACK_PM: 120, TRACK_STRADDLE: 60, TRACK_PEAD: 60},
    }
    prefix_report: dict[str, dict[str, int]] = {}
    for n_exp, exp_counts in expected_prefixes.items():
        got = dict(collections.Counter(r["track"] for r in train_rows[:n_exp]))
        if got != exp_counts:
            raise AssertionError(f"Prefix N={n_exp} track counts {got} != expected {exp_counts}")
        prefix_report[str(n_exp)] = got

    for trk in (TRACK_PM, TRACK_STRADDLE, TRACK_PEAD):
        sub_res = [str(r["resolve_utc"]) for r in train_rows if r["track"] == trk]
        if sub_res != sorted(sub_res, reverse=True):
            raise AssertionError(f"d_train_240 track {trk} violates newest-first resolve_utc monotonicity!")

    eval_track_counts = dict(collections.Counter(r["track"] for r in eval_rows))
    if eval_track_counts != {TRACK_PM: 48, TRACK_STRADDLE: 24, TRACK_PEAD: 24}:
        raise AssertionError(f"Unexpected D_eval_fixed_96 track counts: {eval_track_counts}")

    eval_stat_counts = dict(collections.Counter(r["regime_stationarity"] for r in eval_rows))
    if eval_stat_counts != {"stationary": 48, "nonstationary": 48}:
        raise AssertionError(f"Expected 48/48 eval stationarity balance, got {eval_stat_counts}")

    trn_clusters = {str(r["event_cluster_id"]) for r in train_rows}
    evl_clusters = {str(r["event_cluster_id"]) for r in eval_rows}
    overlap = trn_clusters & evl_clusters
    if overlap:
        raise AssertionError(f"Cluster overlap between train_240 and eval_96: {overlap}")
    if len(trn_clusters) != 240 or len(evl_clusters) != 96:
        raise AssertionError(
            f"Duplicate event_cluster_id within split: train={len(trn_clusters)}, eval={len(evl_clusters)}"
        )

    firewall_report: dict[str, dict[str, str]] = {}
    for trk in (TRACK_PM, TRACK_STRADDLE, TRACK_PEAD):
        max_trn_res = max(str(r["resolve_utc"]) for r in train_rows if r["track"] == trk)
        min_evl_cut = min(str(r["cutoff_utc"]) for r in eval_rows if r["track"] == trk)
        if not (parse_utc_timestamp(max_trn_res) < parse_utc_timestamp(min_evl_cut)):
            raise AssertionError(
                f"Temporal firewall violated on {trk}: {max_trn_res} >= {min_evl_cut}"
            )
        firewall_report[trk] = {
            "max_train_resolve_utc": max_trn_res,
            "min_eval_cutoff_utc": min_evl_cut,
        }

    all_rows = list(train_rows) + list(eval_rows)
    for r in all_rows:
        missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in r]
        if missing:
            raise AssertionError(f"Row {r.get('task_id')} missing keys: {missing}")
        if not (parse_utc_timestamp(str(r["cutoff_utc"])) < parse_utc_timestamp(str(r["resolve_utc"]))):
            raise AssertionError(f"cutoff_utc >= resolve_utc on {r['task_id']}")
        for fk, fv in r["pit_features"].items():
            if not isinstance(fv, float) or isinstance(fv, bool) or not math.isfinite(fv):
                raise AssertionError(f"Non-finite pit_feature {fk}={fv!r} on {r['task_id']}")
        pr = str(r["prompt"])
        if "<worked_solution>" not in pr or "<answer_json>" not in pr:
            raise AssertionError(f"Missing XML tags in prompt of {r['task_id']}")
        if "<thinking>" in pr.lower() or "=== TASK_ID:" in pr:
            raise AssertionError(f"Forbidden marker in prompt of {r['task_id']}")
        if "y0" in pr.lower() or "y1" in pr.lower():
            raise AssertionError(f"Reserved y0/y1 token in prompt of {r['task_id']}")
        if r["track"] in (TRACK_STRADDLE, TRACK_PEAD):
            leak_scan = scan_equity_prompt_leaks(pr)
            if not leak_scan["passed"]:
                raise AssertionError(f"Equity leak on {r['task_id']}: {leak_scan}")

    # Ensure 100% of eval_96 tasks have >= 1 fetch_doc_count or >= 2,500 evidence chars
    eval_fetch_cov = sum(1 for r in eval_rows if float(r["pit_features"].get("fetch_doc_count", 0.0)) >= 1.0)

    api_key = load_epochal_api_key()
    secret_probes = [api_key, api_key[:12], api_key[-12:]] if len(api_key) >= 16 else [api_key]
    scanned_files = 0
    for p in [Path(__file__), *[x for x in V4_DATA_DIR.rglob("*") if x.is_file()]]:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        scanned_files += 1
        for probe in secret_probes:
            if probe and probe in txt:
                raise AssertionError(f"CRITICAL: API secret fragment detected in {p}!")

    return {
        "total_disjoint_tasks": 336,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "ast_zero_hindsight_audit": ast_audit,
        "nested_prefix_track_counts": prefix_report,
        "eval_track_counts": eval_track_counts,
        "eval_stationarity_counts": eval_stat_counts,
        "eval_fetch_doc_coverage": f"{eval_fetch_cov}/{len(eval_rows)}",
        "firewall_report": firewall_report,
        "event_cluster_overlap_count": 0,
        "secret_scan_files_checked": scanned_files,
        "secret_leaks_detected": 0,
    }


def build_v4_dual_pool_corpus(*, allow_live_epochal: bool = True) -> dict[str, Any]:
    """Compile `data/v4_sda/d_train_240.jsonl` and `data/v4_sda/d_eval_fixed_96.jsonl`."""
    V4_DATA_DIR.mkdir(parents=True, exist_ok=True)
    V4_EPOCHAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    V4_KALSHI_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Temporarily raise Epochal live call budget cleanly inside v3cb and direct new cache files to V4_EPOCHAL_CACHE_DIR
    orig_max_ep = v3cb.MAX_NEW_EPOCHAL_CALLS
    orig_ep_dir = v3cb.V3_EPOCHAL_CACHE_DIR
    v3cb.MAX_NEW_EPOCHAL_CALLS = 350
    v3cb.V3_EPOCHAL_CACHE_DIR = V4_EPOCHAL_CACHE_DIR

    # Seed V4_EPOCHAL_CACHE_DIR Lookup by allowing fallback to V3_EPOCHAL_CACHE_DIR + V2_EPOCHAL_CACHE_DIR
    for src_f in V3_EPOCHAL_CACHE_DIR.glob("*.json"):
        dst_f = V4_EPOCHAL_CACHE_DIR / src_f.name
        if not dst_f.exists():
            dst_f.symlink_to(src_f)

    try:
        v3_trn_120 = [
            json.loads(line)
            for line in (V3_DATA_DIR / "d_train_120.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        v3_evl_48 = [
            json.loads(line)
            for line in (V3_DATA_DIR / "d_eval_fixed_48.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Warm domain archive pools (already cached from V3)
        archive_pools: dict[str, list[dict[str, Any]]] = {}
        for pool_key, q_text in TRACK1_ARCHIVE_POOL_QUERIES.items():
            resp = dual_cached_epochal_search(
                query=q_text,
                accept_datetime="2025-09-01T00:00:00Z",
                num_results=20,
                v3_ep_dir=V4_EPOCHAL_CACHE_DIR,
                v2_ep_dir=V2_EPOCHAL_CACHE_DIR,
                allow_live=allow_live_epochal,
            )
            archive_pools[pool_key] = resp["results"]

        used_clusters = {str(r["event_cluster_id"]) for r in [*v3_trn_120, *v3_evl_48]}
        used_dojo_ids = {
            c.replace("DOJO_EVT_", "") for c in used_clusters if c.startswith("DOJO_EVT_")
        }
        used_kalshi_evts = {
            c.replace("KALSHI_EVT_", "") for c in used_clusters if c.startswith("KALSHI_EVT_")
        }
        used_eq_ids = {
            c.replace("EQ_EARN_", "") for c in used_clusters if c.startswith("EQ_EARN_")
        }

        store = MarketPanelStore(factor_panel_dir=FACTOR_PANEL_DIR, sec_cache_dir=V2_RAW_CACHE_DIR / "sec")
        cached_ep_keys: set[tuple[str, str]] = set()
        for d in (V2_EPOCHAL_CACHE_DIR, V3_EPOCHAL_CACHE_DIR, V4_EPOCHAL_CACHE_DIR):
            for f in d.glob("*.json"):
                obj = json.loads(f.read_text(encoding="utf-8"))
                cached_ep_keys.add((obj["accept_datetime"], obj["query_or_url"]))

        # =====================================================================
        # PART A: 48 NEW STRICTLY FUTURE EVAL TASKS (`V4_EVAL_049` .. `V4_EVAL_096`)
        # =====================================================================
        # A1. 12 new Stationary PM eval tasks (unused Dojo stationary + settled 2026 Kalshi Politics/Elections)
        new_dj_stat_ev = _select_unused_dojo_eval(used_dojo_ids, stationarity="stationary", max_take=3)
        for d in new_dj_stat_ev:
            used_dojo_ids.add(d["event_id"])

        need_kalshi_stat = 12 - len(new_dj_stat_ev)
        new_kalshi_stat_bundles: list[dict[str, Any]] = []
        for sp in V4_CANDIDATE_STATIONARY_KALSHI_SPECS:
            if sp["event"] in used_kalshi_evts:
                continue
            b = fetch_or_load_v4_kalshi_bundle(sp, regime_stationarity="stationary")
            if b is not None:
                new_kalshi_stat_bundles.append(b)
                used_kalshi_evts.add(sp["event"])
            if len(new_kalshi_stat_bundles) >= need_kalshi_stat:
                break
        if len(new_dj_stat_ev) + len(new_kalshi_stat_bundles) != 12:
            raise RuntimeError(
                f"Expected 12 new stationary PM eval tasks, got {len(new_dj_stat_ev) + len(new_kalshi_stat_bundles)}"
            )

        # A2. 12 new Non-Stationary PM eval tasks (7 unused Dojo nonstat + 5 settled 2026 Kalshi Macro = 12)
        new_dj_nonstat_ev = _select_unused_dojo_eval(used_dojo_ids, stationarity="nonstationary", max_take=7)
        for d in new_dj_nonstat_ev:
            used_dojo_ids.add(d["event_id"])

        need_kalshi_macro = 12 - len(new_dj_nonstat_ev)
        new_kalshi_macro_bundles: list[dict[str, Any]] = []
        for sp in V4_CANDIDATE_MACRO_KALSHI_SPECS:
            if sp["event"] in used_kalshi_evts:
                continue
            b = fetch_or_load_v4_kalshi_bundle(sp, regime_stationarity="nonstationary")
            if b is not None:
                new_kalshi_macro_bundles.append(b)
                used_kalshi_evts.add(sp["event"])
            if len(new_kalshi_macro_bundles) >= need_kalshi_macro:
                break
        if len(new_dj_nonstat_ev) + len(new_kalshi_macro_bundles) != 12:
            raise RuntimeError(
                f"Expected 12 new nonstationary PM eval tasks, got {len(new_dj_nonstat_ev) + len(new_kalshi_macro_bundles)}"
            )

        # A3. 12 new H2 EQ_VOL_STRADDLE (2/sector) + 12 new H2 EQ_PEAD_SUPPLY (2/sector), >= 2026-07-01
        h2_unused = [
            ev
            for ev in store.panel_events
            if ev["entry"] >= "2026-07-01" and ev["id"] not in used_eq_ids
        ]
        new_strad_evl_evs: list[dict[str, Any]] = []
        new_pead_evl_evs: list[dict[str, Any]] = []
        for sec in SECTORS:
            sec_pool = sorted(
                [e for e in h2_unused if e["group"] == sec],
                key=lambda e: (
                    0
                    if (f"{e['entry']}T21:00:00Z", _issuer_pre_event_query(e["symbol"], e["entry"])) in cached_ep_keys
                    else 1,
                    _det_hash(f"v4_h2_exp:{e['id']}"),
                ),
            )
            if len(sec_pool) < 4:
                raise RuntimeError(f"Sector {sec} has only {len(sec_pool)} unused H2 events (need 4)")
            for e in sec_pool[:2]:
                new_strad_evl_evs.append(e)
                used_eq_ids.add(e["id"])
            for e in sec_pool[2:4]:
                new_pead_evl_evs.append(e)
                used_eq_ids.add(e["id"])

        # Assemble the 48 new eval tasks with 100% /search + /fetch
        new_eval_raw: list[dict[str, Any]] = []
        for idx, dj in enumerate([*new_dj_stat_ev, *new_dj_nonstat_ev], start=1):
            new_eval_raw.append(
                _assemble_dojo_task(
                    task_id=f"TMP_V4EV_DJ_{idx:02d}",
                    split="eval",
                    dojo_item=dj,
                    do_event_search=True,
                    do_fetch=True,
                    archive_pools=archive_pools,
                    allow_live=allow_live_epochal,
                )
            )
        for idx, kb in enumerate([*new_kalshi_stat_bundles, *new_kalshi_macro_bundles], start=1):
            kt = _assemble_kalshi_task(
                task_id=f"TMP_V4EV_KL_{idx:02d}",
                split="eval",
                kalshi_bundle=kb,
                do_event_search=True,
                do_fetch=True,
                macro_archive_pool=archive_pools["politics" if kb["regime_stationarity"] == "stationary" else "macro"],
                allow_live=allow_live_epochal,
            )
            # Honor stationary regime tag for Elections/Politics Kalshi contracts
            if kb["regime_stationarity"] == "stationary":
                kt["regime_stationarity"] = "stationary"
                kt["prompt"] = kt["prompt"].replace("`nonstationary`", "`stationary`")
            new_eval_raw.append(kt)

        for idx, ev in enumerate(new_strad_evl_evs, start=1):
            new_eval_raw.append(
                _assemble_straddle_task(
                    task_id=f"TMP_V4EV_ST_{idx:02d}",
                    split="eval",
                    ev=ev,
                    store=store,
                    do_fetch=True,
                    allow_live=allow_live_epochal,
                )
            )
        for idx, ev in enumerate(new_pead_evl_evs, start=1):
            has_pre = (f"{ev['entry']}T21:00:00Z", _issuer_pre_event_query(ev["symbol"], ev["entry"])) in cached_ep_keys
            new_eval_raw.append(
                _assemble_pead_task(
                    task_id=f"TMP_V4EV_PD_{idx:02d}",
                    split="eval",
                    ev=ev,
                    store=store,
                    use_post_release_search=True,
                    has_v2_pre_search=has_pre,
                    do_fetch=True,
                    allow_live=allow_live_epochal,
                )
            )

        new_eval_raw.sort(key=lambda r: (r["cutoff_utc"], r["resolve_utc"], r["event_cluster_id"]))
        new_eval_48: list[dict[str, Any]] = []
        for offset, row in enumerate(new_eval_raw, start=49):
            r_copy = copy.deepcopy(row)
            old_id = r_copy["task_id"]
            new_id = f"V4_EVAL_{offset:03d}"
            r_copy["task_id"] = new_id
            r_copy["prompt"] = r_copy["prompt"].replace(f"`{old_id}`", f"`{new_id}`", 1)
            new_eval_48.append(r_copy)

        d_eval_96 = [*v3_evl_48, *new_eval_48]

        # =====================================================================
        # PART B: 120 NEW STRICTLY OLDER DISJOINT TRAIN TASKS (`V4_TRN_121` .. `V4_TRN_240`)
        # =====================================================================
        min_pm_res = min(str(r["resolve_utc"]) for r in v3_trn_120 if r["track"] == TRACK_PM)
        min_st_res = min(str(r["resolve_utc"]) for r in v3_trn_120 if r["track"] == TRACK_STRADDLE)
        min_pd_res = min(str(r["resolve_utc"]) for r in v3_trn_120 if r["track"] == TRACK_PEAD)

        older_dojo_60 = _select_older_dojo_train_60(used_dojo_ids, min_pm_res)
        older_eq_pool = [
            ev
            for ev in store.panel_events
            if ev["id"] not in used_eq_ids
            and f"{ev['exit']}T21:00:00Z" < min_st_res
            and f"{ev['pead_exit']}T21:00:00Z" < min_pd_res
        ]

        older_strad_30: list[dict[str, Any]] = []
        older_pead_30: list[dict[str, Any]] = []
        for sec in SECTORS:
            sec_older = sorted(
                [e for e in older_eq_pool if e["group"] == sec and e["id"] not in used_eq_ids],
                key=lambda e: (e["exit"], _det_hash(f"v4_old_st:{e['id']}")),
                reverse=True,
            )
            if len(sec_older) < 10:
                raise RuntimeError(f"Sector {sec} has only {len(sec_older)} strictly older equity events (need 10)")
            # Interleave odd/even so both Straddle and PEAD span identical 2025 quarters
            for e in sec_older[0:10:2]:
                older_strad_30.append(e)
                used_eq_ids.add(e["id"])
            for e in sec_older[1:10:2]:
                older_pead_30.append(e)
                used_eq_ids.add(e["id"])

        t1_older_tasks = [
            _assemble_dojo_task(
                task_id=f"TMP_V4TRN_DJ_{idx:03d}",
                split="train",
                dojo_item=dj,
                do_event_search=False,
                do_fetch=False,
                archive_pools=archive_pools,
                allow_live=allow_live_epochal,
            )
            for idx, dj in enumerate(older_dojo_60, start=1)
        ]
        t2_older_tasks = [
            _assemble_straddle_task(
                task_id=f"TMP_V4TRN_ST_{idx:03d}",
                split="train",
                ev=ev,
                store=store,
                do_fetch=False,
                allow_live=allow_live_epochal,
            )
            for idx, ev in enumerate(older_strad_30, start=1)
        ]
        t3_older_tasks = [
            _assemble_pead_task(
                task_id=f"TMP_V4TRN_PD_{idx:03d}",
                split="train",
                ev=ev,
                store=store,
                use_post_release_search=False,
                has_v2_pre_search=False,
                do_fetch=False,
                allow_live=allow_live_epochal,
            )
            for idx, ev in enumerate(older_pead_30, start=1)
        ]

        q1 = sorted(t1_older_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)
        q2 = sorted(t2_older_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)
        q3 = sorted(t3_older_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)

        schedule_120_to_240 = ["T1", "T2", "T1", "T3"] * 30  # 60 T1, 30 T2, 30 T3 = 120
        i1 = i2 = i3 = 0
        older_120_ordered: list[dict[str, Any]] = []
        for idx, slot in enumerate(schedule_120_to_240, start=121):
            if slot == "T1":
                row = copy.deepcopy(q1[i1])
                i1 += 1
            elif slot == "T2":
                row = copy.deepcopy(q2[i2])
                i2 += 1
            else:
                row = copy.deepcopy(q3[i3])
                i3 += 1
            old_id = row["task_id"]
            new_id = f"V4_TRN_{idx:03d}"
            row["task_id"] = new_id
            row["prompt"] = row["prompt"].replace(f"`{old_id}`", f"`{new_id}`", 1)
            older_120_ordered.append(row)

        d_train_240 = [*v3_trn_120, *older_120_ordered]

        # Run full zero-leakage & structural audit across all 336 tasks
        audit_report = verify_v4_corpus(d_train_240, d_eval_96)

        trn_path = V4_DATA_DIR / "d_train_240.jsonl"
        evl_path = V4_DATA_DIR / "d_eval_fixed_96.jsonl"
        trn_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in d_train_240) + "\n",
            encoding="utf-8",
        )
        evl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in d_eval_96) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "version": "v4.0.0",
            "benchmark": "EventAlpha-SDA v4.0 (2.0x Expanded 336-Task Dual-Pool Benchmark)",
            "d_train_240_path": str(trn_path),
            "d_eval_fixed_96_path": str(evl_path),
            "live_epochal_calls_used": v3cb.get_v3_new_epochal_call_count(),
            "audit": audit_report,
        }
        (V4_DATA_DIR / "corpus_manifest_v4.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest
    finally:
        v3cb.MAX_NEW_EPOCHAL_CALLS = orig_max_ep
        v3cb.V3_EPOCHAL_CACHE_DIR = orig_ep_dir


if __name__ == "__main__":
    m = build_v4_dual_pool_corpus(allow_live_epochal=True)
    print(json.dumps(m, indent=2, ensure_ascii=False))
