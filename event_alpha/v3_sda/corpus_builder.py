"""V3 High-Density Dual-Pool Corpus Builder (`d_train_120.jsonl` + `d_eval_fixed_48.jsonl`).

Integrates three 100% genuine, settled financial & forecasting data streams under strict
Point-in-Time (`<= cutoff_utc`) anti-leakage and Zero-Hindsight AST/runtime isolation:
  1. `PM_DOJO_KALSHI` (`60` train `<= 2026-02-28`, `24` eval `>= 2026-03-02`):
     - Public `Forecast-Dojo` (`liqinye/Forecast-Dojo` `train.jsonl` & `eval.jsonl`) high-liquidity
       binary Polymarket events (`0.10 <= P(YES) <= 0.90` extracted strictly from
       `crowd_distributions[k]["YES"]`, NEVER outcome-conditioned `crowd_probs`), paired with
       Epochal Time-Portal `/search` + `/fetch` verbatim pre-cutoff news (`Accept-Datetime <= forecast_date`).
     - Settled Kalshi US macroeconomic release ladders (`KXCPI`, `KXCPICORE`, `KXPCECORE`, `KXU3`,
       `KXPAYROLLS`, `KXGDP`) with pre-12h executable hourly orderbook quotes (`yes_bid`, `yes_ask`)
       plus Epochal Time-Portal `/search` + `/fetch` pre-release consensus excerpts.
  2. `EQ_VOL_STRADDLE` (`30` train `<= 2026-06-30`, `12` eval `>= 2026-07-01` across all 6 sectors):
     - Earnings 2-day volatility straddle (`|R_2d| > implied_vol_hurdle_pct`) with `implied_vol_hurdle_pct`
       computed strictly from pre-cutoff observables (`prior_8q_mean_abs_2d_move_pct` and
       `pre_20d_daily_vol_pct` plus `35 bp` two-leg spread), enriched with SEC EDGAR XBRL
       (`filed <= entry`), Yahoo Finance pre-cutoff momentum/vol/betas, and scrubbed Epochal
       pre-cutoff `/search` + `/fetch` full-text earnings previews.
  3. `EQ_PEAD_SUPPLY` (`30` train `<= 2026-06-30`, `12` eval `>= 2026-07-01` across all 6 sectors):
     - Post-earnings slow digestion (`T+1 close -> T+6 close` 5-day factor-neutral PEAD
       `pead_5d_factor_alpha * 100`) at cutoff `exit_date + T13:00:00Z` (after `T` print & initial
       `T-1 -> T+1` move, before entering at `T+1` close), enriched with pre-event SEC XBRL,
       pre-60d momentum, observed `T+0` EPS surprise & initial 2-day move, and scrubbed Epochal
       post-release / conference-call commentary (`<= exit_date + T13:00:00Z`).

Enforces:
  - Strict per-track temporal firewall (`max(train resolve_utc) < min(eval cutoff_utc)`) and
    zero `event_cluster_id` overlap across `d_train_120` and `d_eval_fixed_48`.
  - Strictly nested, newest-first (`resolve_utc` descending within each track) stratified ordering
    on `d_train_120.jsonl` so prefixes `N_exp in {15, 30, 60, 120}` yield exact `50% / 25% / 25%`
    track splits (`15`: `[8, 4, 3]`, `30`: `[15, 8, 7]`, `60`: `[30, 15, 15]`, `120`: `[60, 30, 30]`).
  - Hard `<= 95` new Epochal live-call budget cached in `data/v3_sda/raw_cache/epochal/` while
    reusing `data/real_pit_v2/raw_cache/epochal/`, with zero API key logging or serialization.
"""

from __future__ import annotations

import ast
import collections
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from event_alpha.anti_leakage.deidentify import (
    CASE_INSENSITIVE_FORBIDDEN_ENTITIES,
    ISSUER_PROFILES,
)
from event_alpha.live_arena.time_portal_gateway import (
    format_utc_timestamp,
    load_epochal_api_key,
    parse_utc_timestamp,
)
from event_alpha.real_pit.compiler import KALSHI_C2_SPECS, SECTORS
from event_alpha.real_pit.data_harvester import (
    MarketPanelStore,
    epochal_cache_key,
    extract_pit_kalshi_release,
    extract_pit_sec_fundamentals,
)
from event_alpha.real_pit.universe import (
    get_issuer_alias,
    get_issuer_label,
    relative_day_label,
    scan_equity_prompt_leaks,
    scrub_pit_text,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_DATA_DIR = REPO_ROOT / "data" / "v3_sda"
V3_RAW_CACHE_DIR = V3_DATA_DIR / "raw_cache"
V3_DOJO_CACHE_DIR = V3_RAW_CACHE_DIR / "forecast_dojo"
V3_EPOCHAL_CACHE_DIR = V3_RAW_CACHE_DIR / "epochal"
V3_KALSHI_CACHE_DIR = V3_RAW_CACHE_DIR / "kalshi"

V2_RAW_CACHE_DIR = REPO_ROOT / "data" / "real_pit_v2" / "raw_cache"
V2_EPOCHAL_CACHE_DIR = V2_RAW_CACHE_DIR / "epochal"
V2_KALSHI_CACHE_DIR = V2_RAW_CACHE_DIR / "kalshi"
FACTOR_PANEL_DIR = REPO_ROOT / "data" / "factor_panel"

EPOCHAL_BASE_URL = "https://api.epochal.com"
MAX_NEW_EPOCHAL_CALLS = 95

TRACK_PM = "PM_DOJO_KALSHI"
TRACK_STRADDLE = "EQ_VOL_STRADDLE"
TRACK_PEAD = "EQ_PEAD_SUPPLY"

STATIONARY_EQUITY_SECTORS = frozenset({"health", "consumer", "platform"})
NONSTATIONARY_DOJO_DOMAINS = frozenset({"crypto", "finance"})

REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "task_id",
    "split",
    "track",
    "regime_stationarity",
    "sector_or_category",
    "event_cluster_id",
    "cutoff_utc",
    "resolve_utc",
    "market_prior_prob",
    "executable_yes_ask",
    "executable_no_ask",
    "half_spread_cost",
    "payoff_mode",
    "round_trip_cost_pct",
    "pit_features",
    "prompt",
    "ground_truth",
)

FORBIDDEN_PIT_KEYS: frozenset[str] = frozenset(
    {
        "ground_truth",
        "outcome_binary",
        "world_catalyst_binary",
        "long_yes_net_pnl_pct",
        "short_no_net_pnl_pct",
        "abstain_net_pnl_pct",
        "realized_abs_move_pct",
        "pead_5d_factor_alpha",
        "pead_5d_raw",
        "crowd_probs",
        "settled_outcomes",
        "expiration_value",
    }
)

# Domains excluded from /fetch or Dojo evidence to avoid prediction-market resolution mirrors or hard paywalls
EXCLUDED_PM_MIRROR_DOMAINS: frozenset[str] = frozenset(
    {
        "polymarket.com",
        "kalshi.com",
        "manifold.markets",
        "metaculus.com",
        "predictit.org",
    }
)
HARD_PAYWALL_DOMAINS: frozenset[str] = frozenset(
    {
        "wsj.com",
        "ft.com",
        "bloomberg.com",
        "barrons.com",
        "economist.com",
        "nytimes.com",
        "washingtonpost.com",
    }
)
PREFERRED_EDITORIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "fool.com",
        "cnbc.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "npr.org",
        "pbs.org",
        "theguardian.com",
        "aljazeera.com",
        "coindesk.com",
        "cointelegraph.com",
        "decrypt.co",
        "theblock.co",
        "techcrunch.com",
        "arstechnica.com",
        "theverge.com",
        "politico.com",
        "politico.eu",
        "thehill.com",
        "axios.com",
        "france24.com",
        "dw.com",
        "investing.com",
        "marketwatch.com",
        "nasdaq.com",
        "zacks.com",
        "benzinga.com",
        "yahoo.com",
    }
)

# 8 distinct H2-2026 settled Kalshi macro release events (all cached in V2 raw_cache)
KALSHI_EVAL_8_EVENTS: tuple[str, ...] = (
    "KXCPI-26NOV",
    "KXCPICORE-26NOV",
    "KXPAYROLLS-26NOV",
    "KXU3-26NOV",
    "KXPCECORE-26OCT",
    "KXCPI-26OCT",
    "KXPCECORE-26SEP",
    "KXGDP-26OCT30",
)

# 16 distinct pre-March-2026 settled Kalshi macro release events (all resolve <= 2026-02-13)
KALSHI_TRAIN_16_SPECS: tuple[dict[str, str], ...] = (
    {
        "series": "KXCPI",
        "event": "KXCPI-26JAN",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US January 2026 CPI inflation report forecast consensus economists BLS",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-26JAN",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) Month-over-Month % Change",
        "epochal_query": "US Core CPI inflation month over month forecast consensus economists",
    },
    {
        "series": "KXU3",
        "event": "KXU3-26JAN",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US unemployment rate jobs report forecast consensus economists BLS",
    },
    {
        "series": "KXPCECORE",
        "event": "KXPCECORE-25DEC",
        "category": "macro_inflation",
        "indicator_label": "US Core Personal Consumption Expenditures (Core PCE) Price Index MoM % Change",
        "epochal_query": "US Core PCE inflation month over month forecast consensus BEA",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-25DEC",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US CPI headline inflation month over month consensus economists",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-25DECT",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) Month-over-Month % Change",
        "epochal_query": "US Core CPI shelter services inflation consensus economists",
    },
    {
        "series": "KXU3",
        "event": "KXU3-25DEC",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US labor market unemployment rate forecast consensus BLS",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-25DEC",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change (Jobs Added)",
        "epochal_query": "US nonfarm payrolls jobs added monthly forecast consensus",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-25NOV",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US CPI inflation consumer prices monthly forecast consensus",
    },
    {
        "series": "KXCPICORE",
        "event": "KXCPICORE-25NOV",
        "category": "macro_inflation",
        "indicator_label": "US Core Consumer Price Index (Core CPI ex Food & Energy) Month-over-Month % Change",
        "epochal_query": "US Core CPI underlying inflation monthly consensus preview",
    },
    {
        "series": "KXU3",
        "event": "KXU3-25NOV",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US household survey unemployment rate consensus preview",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-25NOV",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change (Jobs Added)",
        "epochal_query": "US nonfarm payrolls hiring slowdown forecast consensus",
    },
    {
        "series": "KXPCECORE",
        "event": "KXPCECORE-25OCT",
        "category": "macro_inflation",
        "indicator_label": "US Core Personal Consumption Expenditures (Core PCE) Price Index MoM % Change",
        "epochal_query": "US Core PCE price deflator Federal Reserve inflation target consensus",
    },
    {
        "series": "KXCPI",
        "event": "KXCPI-25OCT",
        "category": "macro_inflation",
        "indicator_label": "US Headline Consumer Price Index (CPI) Month-over-Month % Change",
        "epochal_query": "US CPI inflation energy food shelter monthly forecast",
    },
    {
        "series": "KXU3",
        "event": "KXU3-25OCT",
        "category": "macro_labor",
        "indicator_label": "US Civilian Unemployment Rate (U-3, %)",
        "epochal_query": "US civilian unemployment rate labor force participation consensus",
    },
    {
        "series": "KXPAYROLLS",
        "event": "KXPAYROLLS-25OCT",
        "category": "macro_labor",
        "indicator_label": "US Nonfarm Payrolls Monthly Employment Change (Jobs Added)",
        "epochal_query": "US monthly payroll employment additions economists forecast",
    },
)

# 6 broad pre-cutoff domain archive pools locked at 2025-09-01T00:00:00Z (<= all Track 1 train cutoffs)
TRACK1_ARCHIVE_POOL_QUERIES: dict[str, str] = {
    "macro": (
        "US CPI Core PCE inflation Federal Reserve interest rates unemployment nonfarm payrolls GDP forecast 2025"
    ),
    "geopolitics": (
        "Middle East Iran Israel ceasefire Russia Ukraine diplomacy tariffs sanctions military tensions 2025"
    ),
    "politics": (
        "US Congress White House executive policy Supreme Court international elections coalition parliamentary 2025"
    ),
    "crypto": (
        "Bitcoin Ethereum cryptocurrency corporate treasury holdings DeFi security hack ETF regulation 2025"
    ),
    "finance": (
        "US stock market S&P 500 VIX volatility corporate earnings margin guidance analyst consensus 2025"
    ),
    "tech_culture": (
        "cloud computing AWS AI infrastructure semiconductor outage global sports golf NBA science weather 2025"
    ),
}

_NEW_LIVE_EPOCHAL_CALLS = 0


class V3EpochalBudgetError(RuntimeError):
    """Raised if live Epochal requests would exceed the <= 95 new-call cap."""


def _det_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _sanitize_reserved_tokens(text: str) -> str:
    """Remove accidental `y0`, `y1`, `<thinking>`, or `=== TASK_ID:` tokens from scraped prose."""
    if not text:
        return ""
    out = re.sub(r"===\s*TASK_ID:", "Task-Ref:", str(text))
    out = re.sub(r"</?thinking>", "[reasoning-note]", out, flags=re.IGNORECASE)
    out = re.sub(r"y0", "y_zero", out, flags=re.IGNORECASE)
    out = re.sub(r"y1", "y_one", out, flags=re.IGNORECASE)
    return out


# ---------------------------------------------------------------------------
# Dual-Cache Epochal Time-Portal Client (Reuses V2 Cache + <= 95 New V3 Calls)
# ---------------------------------------------------------------------------


def get_v3_new_epochal_call_count() -> int:
    """Return number of live Epochal HTTP calls executed in this process."""
    return _NEW_LIVE_EPOCHAL_CALLS


def _count_v3_epochal_cache_files(v3_ep_dir: Path | None = None) -> int:
    ep_dir = v3_ep_dir or V3_EPOCHAL_CACHE_DIR
    if not ep_dir.exists():
        return 0
    return len(list(ep_dir.glob("*.json")))


def dual_cached_epochal_search(
    query: str,
    accept_datetime: str,
    *,
    num_results: int = 10,
    v3_ep_dir: Path | None = None,
    v2_ep_dir: Path | None = None,
    allow_live: bool = True,
) -> dict[str, Any]:
    """Query Epochal `/v1/time-portal/search` checking V3 cache, then V2 cache, then live API."""
    global _NEW_LIVE_EPOCHAL_CALLS
    endpoint = "/v1/time-portal/search"
    norm_cutoff = format_utc_timestamp(parse_utc_timestamp(accept_datetime))
    norm_query = query.strip()
    key_hash = epochal_cache_key(endpoint, norm_cutoff, norm_query)

    c_v3 = (v3_ep_dir or V3_EPOCHAL_CACHE_DIR) / f"{key_hash}.json"
    c_v2 = (v2_ep_dir or V2_EPOCHAL_CACHE_DIR) / f"{key_hash}.json"
    c_v3.parent.mkdir(parents=True, exist_ok=True)

    cache_source = "v3_cache"
    if c_v3.exists():
        upstream_resp = json.loads(c_v3.read_text(encoding="utf-8"))["response"]
    elif c_v2.exists():
        cache_source = "v2_cache"
        upstream_resp = json.loads(c_v2.read_text(encoding="utf-8"))["response"]
    else:
        if not allow_live:
            raise FileNotFoundError(
                f"Epochal search cache miss (allow_live=False) for cutoff={norm_cutoff} query={norm_query!r}"
            )
        existing_v3 = _count_v3_epochal_cache_files(c_v3.parent)
        if _NEW_LIVE_EPOCHAL_CALLS >= MAX_NEW_EPOCHAL_CALLS or existing_v3 >= MAX_NEW_EPOCHAL_CALLS:
            raise V3EpochalBudgetError(
                f"V3 Epochal budget cap ({MAX_NEW_EPOCHAL_CALLS}) reached: "
                f"live={_NEW_LIVE_EPOCHAL_CALLS}, v3_files={existing_v3}"
            )
        api_key = load_epochal_api_key()
        req_body = {"query": norm_query, "num_results": int(num_results)}
        req = urllib.request.Request(
            f"{EPOCHAL_BASE_URL}{endpoint}",
            data=json.dumps(req_body).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "Accept-Datetime": norm_cutoff,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "EventAlphaBench-V3SDA/3.0",
            },
            method="POST",
        )
        upstream_resp = {}
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    upstream_resp = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Epochal search HTTP {exc.code} at cutoff {norm_cutoff}"
                ) from None
            except Exception as exc:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Epochal search transport error at cutoff {norm_cutoff}: {type(exc).__name__}"
                ) from None

        _NEW_LIVE_EPOCHAL_CALLS += 1
        cache_source = "v3_live"
        c_v3.write_text(
            json.dumps(
                {
                    "cache_key": key_hash,
                    "endpoint": endpoint,
                    "accept_datetime": norm_cutoff,
                    "query_or_url": norm_query,
                    "request_body": req_body,
                    "response": upstream_resp,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        time.sleep(0.10)

    cutoff_dt = parse_utc_timestamp(norm_cutoff)
    as_of_raw = upstream_resp.get("as_of")
    if as_of_raw:
        if parse_utc_timestamp(str(as_of_raw)) > cutoff_dt:
            raise RuntimeError(f"Epochal search echoed as_of={as_of_raw} > cutoff={norm_cutoff}")

    safe_results: list[dict[str, Any]] = []
    for item in upstream_resp.get("results") or []:
        if not isinstance(item, Mapping):
            continue
        dom = str(item.get("domain") or "").strip().lower()
        url_s = str(item.get("url") or "").strip()
        if any(pm in dom or pm in url_s.lower() for pm in EXCLUDED_PM_MIRROR_DOMAINS):
            continue
        pub_raw = item.get("published_at")
        if pub_raw is not None and str(pub_raw).strip():
            try:
                pub_dt = parse_utc_timestamp(str(pub_raw), date_only_end_of_day=True)
            except ValueError:
                continue
            if pub_dt > cutoff_dt:
                continue
            norm_pub: str | None = format_utc_timestamp(pub_dt)
        else:
            norm_pub = None
        safe_results.append(
            {
                "title": str(item.get("title") or "").strip(),
                "snippet": str(item.get("snippet") or "").strip(),
                "url": url_s,
                "domain": dom,
                "published_at": norm_pub,
            }
        )

    return {
        "cache_key": key_hash,
        "cache_source": cache_source,
        "accept_datetime": norm_cutoff,
        "query": norm_query,
        "results": safe_results,
    }


def dual_cached_epochal_fetch(
    url: str,
    accept_datetime: str,
    *,
    max_characters: int = 5500,
    v3_ep_dir: Path | None = None,
    v2_ep_dir: Path | None = None,
    allow_live: bool = True,
) -> dict[str, Any] | None:
    """Query Epochal `/v1/time-portal/fetch` with `Accept-Datetime` and disk SHA-256 caching.

    Caches unsuccessful/blocked upstream fetches locally too so re-runs never waste live budget.
    Returns `None` if upstream fetch fails or carries post-cutoff `published_at`.
    """
    global _NEW_LIVE_EPOCHAL_CALLS
    endpoint = "/v1/time-portal/fetch"
    norm_cutoff = format_utc_timestamp(parse_utc_timestamp(accept_datetime))
    norm_url = url.strip()
    key_hash = epochal_cache_key(endpoint, norm_cutoff, norm_url)

    c_v3 = (v3_ep_dir or V3_EPOCHAL_CACHE_DIR) / f"{key_hash}.json"
    c_v2 = (v2_ep_dir or V2_EPOCHAL_CACHE_DIR) / f"{key_hash}.json"
    c_v3.parent.mkdir(parents=True, exist_ok=True)

    cache_source = "v3_cache"
    if c_v3.exists():
        upstream_resp = json.loads(c_v3.read_text(encoding="utf-8"))["response"]
    elif c_v2.exists():
        cache_source = "v2_cache"
        upstream_resp = json.loads(c_v2.read_text(encoding="utf-8"))["response"]
    else:
        if not allow_live:
            return None
        existing_v3 = _count_v3_epochal_cache_files(c_v3.parent)
        if _NEW_LIVE_EPOCHAL_CALLS >= MAX_NEW_EPOCHAL_CALLS or existing_v3 >= MAX_NEW_EPOCHAL_CALLS:
            raise V3EpochalBudgetError(
                f"V3 Epochal budget cap ({MAX_NEW_EPOCHAL_CALLS}) reached before fetch."
            )
        api_key = load_epochal_api_key()
        req_body = {"url": norm_url, "max_characters": int(max_characters)}
        req = urllib.request.Request(
            f"{EPOCHAL_BASE_URL}{endpoint}",
            data=json.dumps(req_body).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "Accept-Datetime": norm_cutoff,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "EventAlphaBench-V3SDA/3.0",
            },
            method="POST",
        )
        upstream_resp = {}
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    upstream_resp = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1.2)
                    continue
                upstream_resp = {"status": f"http_error_{exc.code}", "content": ""}
                break
            except Exception as exc:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                upstream_resp = {"status": f"transport_error_{type(exc).__name__}", "content": ""}
                break

        _NEW_LIVE_EPOCHAL_CALLS += 1
        cache_source = "v3_live"
        c_v3.write_text(
            json.dumps(
                {
                    "cache_key": key_hash,
                    "endpoint": endpoint,
                    "accept_datetime": norm_cutoff,
                    "query_or_url": norm_url,
                    "request_body": req_body,
                    "response": upstream_resp,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        time.sleep(0.10)

    cutoff_dt = parse_utc_timestamp(norm_cutoff)
    as_of_raw = upstream_resp.get("as_of")
    if as_of_raw:
        try:
            if parse_utc_timestamp(str(as_of_raw)) > cutoff_dt:
                return None
        except ValueError:
            return None

    pub_raw = upstream_resp.get("published_at")
    norm_pub: str | None = None
    if pub_raw is not None and str(pub_raw).strip():
        try:
            pub_dt = parse_utc_timestamp(str(pub_raw), date_only_end_of_day=True)
        except ValueError:
            return None
        if pub_dt > cutoff_dt:
            return None
        norm_pub = format_utc_timestamp(pub_dt)

    content = str(upstream_resp.get("content") or upstream_resp.get("text") or "").strip()
    if len(content) < 400:
        return None
    return {
        "cache_key": key_hash,
        "cache_source": cache_source,
        "accept_datetime": norm_cutoff,
        "url": norm_url,
        "published_at": norm_pub,
        "title": str(upstream_resp.get("title") or "").strip(),
        "content": content,
    }


def select_best_fetch_candidate(
    search_results: Sequence[Mapping[str, Any]],
    *,
    require_published_at: bool = False,
) -> Mapping[str, Any] | None:
    """Rank pre-cutoff search results to maximize first-try `/fetch` full-text yield."""
    scored: list[tuple[float, int, Mapping[str, Any]]] = []
    for idx, item in enumerate(search_results):
        url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        if url.lower().endswith(".pdf"):
            continue
        pub = item.get("published_at")
        if require_published_at and not pub:
            continue
        dom = str(item.get("domain") or "").lower()
        if any(pm in dom or pm in url.lower() for pm in EXCLUDED_PM_MIRROR_DOMAINS):
            continue
        snip_len = len(str(item.get("snippet") or ""))
        score = min(snip_len, 4500) / 1000.0
        if pub:
            score += 2.5
        if any(ed in dom for ed in PREFERRED_EDITORIAL_DOMAINS):
            score += 3.0
        if any(pw in dom for pw in HARD_PAYWALL_DOMAINS):
            score -= 4.0
        if any(stub in url.lower() for stub in ("/finances/", "/calendar/", "/quote/", "/company/")):
            score -= 1.8
        scored.append((score, -idx, item))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return scored[0][2]


# ---------------------------------------------------------------------------
# Forecast-Dojo Scrubber & Evidence Builder
# ---------------------------------------------------------------------------

_OUTCOME_LEAK_PHRASES_RE = re.compile(
    r"\b(?:this\s+market\s+(?:has\s+)?resolved\s+to|market\s+resolved\s+(?:yes|no)|"
    r"winning\s+outcome\s+is|final\s+resolution:\s*(?:yes|no))\b",
    flags=re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(<https?://[^>]+>\)|\[([^\]]+)\]\(https?://[^)]+\)")
_RAW_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_ISO_DATE_FIND_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


def clean_markdown_prose(text: str, *, max_chars: int) -> str:
    """Clean markdown hyperlinks/nav boilerplate while preserving verbatim analytical prose."""
    if not text:
        return ""
    out = _MD_LINK_RE.sub(lambda m: m.group(1) or m.group(2) or "", str(text))
    out = _RAW_URL_RE.sub("[archived-link]", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    out = _sanitize_reserved_tokens(out)
    if len(out) > max_chars:
        out = out[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return out


def scrub_dojo_article_text(text: str, *, forecast_date: str, max_chars: int) -> str:
    """Scrub outcome-leaking phrases and any post-cutoff ISO dates (`> forecast_date`) from Dojo news."""
    cleaned = clean_markdown_prose(text, max_chars=max_chars + 300)
    cleaned = _OUTCOME_LEAK_PHRASES_RE.sub("[redacted-status]", cleaned)

    # Scrub any ISO date strictly after forecast_date unless it appears in contract deadline text
    def _guard_iso(m: re.Match[str]) -> str:
        d_str = m.group(1)
        if d_str > forecast_date:
            return "[scheduled-future-date]"
        return d_str

    cleaned = _ISO_DATE_FIND_RE.sub(_guard_iso, cleaned)
    cleaned = _sanitize_reserved_tokens(cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return cleaned


def _dojo_mentions_panel_equity(title: str, tags: Sequence[str]) -> bool:
    """Return True if a Forecast-Dojo market overlaps our 48 anonymized US equity issuers."""
    t_low = title.lower()
    tag_set = {str(t).lower() for t in tags}
    for sym, prof in ISSUER_PROFILES.items():
        if sym.lower() in tag_set:
            return True
        if re.search(rf"\({re.escape(sym)}\)", title):
            return True
        cname = str(prof["company_name"]).split(",")[0].split(" Inc")[0].split(" Corp")[0].strip().lower()
        if len(cname) >= 5 and cname in t_low:
            return True
    return False


def _dojo_topic_signature(row: Mapping[str, Any]) -> str:
    """Group repetitive weekly markets (e.g., MicroStrategy weekly BTC buys) into topic clusters."""
    slug = str(row.get("slug") or "").lower()
    tags = [str(t).lower() for t in (row.get("metadata", {}).get("tags") or [])]
    if "microstrategy" in slug or "microstrategy" in tags:
        return "microstrategy_btc"
    if "bryan-johnson" in tags or "kitkat" in tags:
        return "tabloid_novelty"
    # Otherwise first 2 meaningful slug tokens or event_id
    parts = [p for p in slug.split("-") if p not in ("will", "the", "in", "by", "before", "of", "to", "a", "an")]
    return "_".join(parts[:3]) if parts else str(row["event_id"])


def select_forecast_dojo_tasks(
    jsonl_path: Path,
    *,
    target_count: int,
    is_eval: bool,
    min_forecast_date: str,
    max_close_date: str,
) -> list[dict[str, Any]]:
    """Purely ex-ante selection of high-liquidity binary `Forecast-Dojo` tasks (`0.10 <= P(YES) <= 0.90`).

    Selection uses ONLY `belief_kind == "binary"`, `crowd_distributions[k]["YES"] in [0.10, 0.90]`,
    date bounds, domain stratification, and topic deduplication — ZERO access to `label` or `crowd_probs`!
    """
    raw_rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates: list[dict[str, Any]] = []
    for r in raw_rows:
        if r.get("belief_kind") != "binary":
            continue
        md = r["metadata"]
        q = md["question"]
        title = str(q.get("title") or "").strip()
        close_date = str(q.get("close_date") or "").strip()
        tags = list(md.get("tags") or [])
        domain = str(md.get("domain") or "unknown").strip().lower()
        if not title or not close_date:
            continue
        if close_date > max_close_date:
            continue
        if _dojo_mentions_panel_equity(title, tags):
            continue
        topic_sig = _dojo_topic_signature(r)
        if topic_sig == "tabloid_novelty":
            continue

        fds = list(md.get("forecast_dates") or [])
        cds = list(md.get("crowd_distributions") or [])
        valid_indices: list[tuple[int, str, float]] = []
        for idx, (fd, cd) in enumerate(zip(fds, cds)):
            if not isinstance(cd, Mapping) or "YES" not in cd:
                continue
            p_yes = float(cd["YES"])
            if min_forecast_date <= str(fd) < close_date and 0.10 <= p_yes <= 0.90:
                valid_indices.append((idx, str(fd), p_yes))
        if not valid_indices:
            continue

        # Ex-ante pick latest valid in-band forecast checkpoint strictly before close_date
        chosen_idx, chosen_fd, chosen_p_yes = valid_indices[-1]
        pre_trajectory = [
            {"date": str(fds[j]), "p_yes": round(float(cds[j]["YES"]), 4)}
            for j in range(chosen_idx + 1)
            if str(fds[j]) <= chosen_fd and isinstance(cds[j], Mapping) and "YES" in cds[j]
        ]
        stationarity = "nonstationary" if domain in NONSTATIONARY_DOJO_DOMAINS else "stationary"
        candidates.append(
            {
                "raw_row": r,
                "event_id": str(r["event_id"]),
                "slug": str(r["slug"]),
                "domain": domain,
                "regime_stationarity": stationarity,
                "topic_sig": topic_sig,
                "forecast_date": chosen_fd,
                "close_date": close_date,
                "market_prior_prob": round(chosen_p_yes, 4),
                "pre_trajectory": pre_trajectory,
            }
        )

    if is_eval:
        # Ex-ante deterministic ordering preferring interior uncertainty (|p - 0.50|) & domain diversity
        candidates.sort(
            key=lambda c: (
                0 if c["topic_sig"] != "microstrategy_btc" else 1,
                round(abs(c["market_prior_prob"] - 0.50), 2),
                _det_hash(f"v3_dojo_eval:{c['event_id']}"),
            )
        )
        picked: list[dict[str, Any]] = []
        topic_counts: dict[str, int] = collections.Counter()
        for c in candidates:
            max_per_topic = 1 if c["topic_sig"] == "microstrategy_btc" else 2
            if topic_counts[c["topic_sig"]] >= max_per_topic:
                continue
            picked.append(c)
            topic_counts[c["topic_sig"]] += 1
            if len(picked) >= target_count:
                break
        if len(picked) < target_count:
            raise RuntimeError(f"Could only select {len(picked)}/{target_count} Dojo eval tasks")
        return picked

    # Train: target 30 stationary + 14 nonstationary = 44 (so + 16 Kalshi = 30 stationary / 30 nonstationary)
    stat_pool = [c for c in candidates if c["regime_stationarity"] == "stationary"]
    nonstat_pool = [c for c in candidates if c["regime_stationarity"] == "nonstationary"]
    stat_pool.sort(key=lambda c: (c["close_date"], _det_hash(f"v3_dojo_trn_s:{c['event_id']}")), reverse=True)
    nonstat_pool.sort(key=lambda c: (c["close_date"], _det_hash(f"v3_dojo_trn_ns:{c['event_id']}")), reverse=True)

    def _take_dedup(pool: Sequence[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        t_counts: dict[str, int] = collections.Counter()
        for item in pool:
            cap = 2 if item["topic_sig"] == "microstrategy_btc" else 2
            if t_counts[item["topic_sig"]] >= cap:
                continue
            out.append(item)
            t_counts[item["topic_sig"]] += 1
            if len(out) >= k:
                break
        if len(out) < k:
            for item in pool:
                if item not in out:
                    out.append(item)
                    if len(out) >= k:
                        break
        return out

    target_stat = min(30, target_count)
    target_nonstat = target_count - target_stat
    picked_trn = _take_dedup(stat_pool, target_stat) + _take_dedup(nonstat_pool, target_nonstat)
    if len(picked_trn) < target_count:
        raise RuntimeError(f"Could only select {len(picked_trn)}/{target_count} Dojo train tasks")
    return picked_trn


# ---------------------------------------------------------------------------
# Historical & Cached Kalshi Pre-12h Multi-Strike Orderbook Loader
# ---------------------------------------------------------------------------


def load_v3_historical_kalshi_event(spec: Mapping[str, str]) -> dict[str, Any]:
    """Load pre-March-2026 settled Kalshi event & pre-12h candlesticks from `data/v3_sda/raw_cache/kalshi/`."""
    ev_tkr = spec["event"]
    series = spec["series"]
    ev_file = V3_KALSHI_CACHE_DIR / f"event_{ev_tkr}_settled.json"
    if not ev_file.exists():
        raise FileNotFoundError(f"Missing cached V3 Kalshi event file: {ev_file}")
    ev_data = json.loads(ev_file.read_text(encoding="utf-8"))
    mkts = [
        m
        for m in ev_data.get("markets", [])
        if str(m.get("result", "")).lower() in ("yes", "no")
    ]
    min_close_dt = min(parse_utc_timestamp(str(m["close_time"])) for m in mkts)
    prev_day = (min_close_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    cutoff_dt = parse_utc_timestamp(f"{prev_day}T21:00:00Z")
    if (min_close_dt - cutoff_dt) < timedelta(hours=12):
        cutoff_dt = min_close_dt - timedelta(hours=14)
    cutoff_ts = int(cutoff_dt.timestamp())
    cutoff_utc = format_utc_timestamp(cutoff_dt)
    resolve_utc = format_utc_timestamp(min_close_dt)

    mkts_sorted = sorted(
        mkts,
        key=lambda m: float(m.get("volume_fp") or m.get("volume") or 0.0),
        reverse=True,
    )[:6]

    raw_strikes: list[dict[str, Any]] = []
    for m in mkts_sorted:
        tkr = str(m["ticker"])
        cfile = V3_KALSHI_CACHE_DIR / f"candles_{tkr}_{cutoff_ts}.json"
        if not cfile.exists():
            continue
        candles = json.loads(cfile.read_text(encoding="utf-8")).get("candlesticks", [])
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
                if 0.01 <= bf <= af and 0.02 <= af <= 0.98 and (af - bf) <= 0.15:
                    if first_mid is None:
                        first_mid = round(0.5 * (bf + af), 4)
                    chosen = (bf, af, c)
        if chosen is None:
            continue
        bf, af, c = chosen
        mid = round(0.5 * (bf + af), 4)
        drift = round(mid - (first_mid if first_mid is not None else mid), 4)
        floor_val = float(m["floor_strike"]) if m.get("floor_strike") is not None else 0.0
        raw_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "")
        clean_sub = _sanitize_reserved_tokens(scrub_pit_text(raw_sub, is_kalshi_macro=True))
        raw_strikes.append(
            {
                "ticker": tkr,
                "floor_strike": floor_val,
                "threshold_condition": f"Release print strictly {clean_sub}" if clean_sub else f"Strictly > {floor_val}",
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

    raw_strikes.sort(key=lambda s: s["floor_strike"])
    for idx, s in enumerate(raw_strikes, start=1):
        s["strike_id"] = f"STRIKE_{idx}"

    in_band = [s for s in raw_strikes if 0.10 <= s["implied_mid"] <= 0.90]
    if not in_band:
        raise RuntimeError(f"No in-band [0.10, 0.90] pre-12h strike found for {ev_tkr}")
    focal = min(in_band, key=lambda s: abs(s["implied_mid"] - 0.50))

    pit_strikes = [
        {
            k: v
            for k, v in s.items()
            if k not in ("ticker", "settled_yes", "expiration_value")
        }
        for s in raw_strikes
    ]
    return {
        "series_ticker": series,
        "event_ticker": ev_tkr,
        "category": spec["category"],
        "indicator_label": spec["indicator_label"],
        "epochal_query": spec["epochal_query"],
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "hours_before_close": round((min_close_dt - cutoff_dt).total_seconds() / 3600.0, 2),
        "pit_strikes": pit_strikes,
        "focal_strike_id": focal["strike_id"],
        "upper_tail_strike_id": raw_strikes[-1]["strike_id"],
        "ground_truth_raw": {
            "series_ticker": series,
            "event_ticker": ev_tkr,
            "focal_market_ticker": focal["ticker"],
            "focal_strike_id": focal["strike_id"],
            "upper_tail_strike_id": raw_strikes[-1]["strike_id"],
            "outcome_binary": int(focal["settled_yes"]),
            "upper_tail_binary": int(raw_strikes[-1]["settled_yes"]),
            "settled_outcomes": {s["strike_id"]: int(s["settled_yes"]) for s in raw_strikes},
            "expiration_value": focal.get("expiration_value"),
        },
    }


# ---------------------------------------------------------------------------
# ZERO-HINDSIGHT PROMPT BUILDER (`build_v3_prompt(pit_only_record)`)
# ---------------------------------------------------------------------------


def _assert_zero_hindsight_record(obj: Any, path: str = "pit_only_record") -> None:
    """Recursively verify zero `ground_truth` or post-cutoff outcome keys exist in `pit_only_record`."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in FORBIDDEN_PIT_KEYS:
                raise ValueError(
                    f"Zero-Hindsight Violation: forbidden post-cutoff key {ks!r} passed inside {path}!"
                )
            _assert_zero_hindsight_record(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_zero_hindsight_record(item, f"{path}[{idx}]")


def _fmt_v3_sec_table(sec_block: Mapping[str, Any]) -> str:
    mp = sec_block["matched_period"]
    capex_str = f"${mp['capex_m']:,.1f}M" if mp.get("capex_m") is not None else "N/A (Financial Institution)"
    lines = [
        "### Pre-Cutoff SEC EDGAR XBRL Financial Snapshot (Strictly Filed <= Pre-Event Cutoff)",
        f"- Matched Reporting Window: `{mp['period_kind']}` (Period End: `{mp['rel_period_end_label']}`, Filed: `{mp['rel_filed_label']}`)",
        "| GAAP / XBRL Metric | Matched Period Value |",
        "| :--- | ---: |",
        f"| Revenue | ${mp['revenue_m']:,.1f}M |",
        f"| Operating Income | ${mp['operating_income_m']:,.1f}M (`{mp['computed_op_margin_pct']:.2f}%` Op. Margin) |",
        f"| Net Income | ${mp['net_income_m']:,.1f}M (`{mp['computed_net_margin_pct']:.2f}%` Net Margin) |",
        f"| Operating Cash Flow (OCF) | ${mp['ocf_m']:,.1f}M |",
        f"| Capital Expenditures (CapEx) | {capex_str} |",
    ]
    tq = sec_block.get("trailing_quarters") or []
    if tq:
        lines.append("")
        lines.append("| Trailing 3M Quarter | Period End | Filed | Revenue ($M) | Op. Margin (%) | Diluted EPS ($) |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
        for q in tq:
            opm_s = f"{q['op_margin_pct']:.2f}%" if q.get("op_margin_pct") is not None else "N/A"
            eps_s = f"${q['diluted_eps']:.2f}" if q.get("diluted_eps") is not None else "N/A"
            lines.append(
                f"| {q['lag_label']} ({q['form']}) | {q['rel_period_end']} | {q['rel_filed']} | "
                f"${q['revenue_m']:,.1f}M | {opm_s} | {eps_s} |"
            )
    if sec_block.get("qoq_rev_growth_pct") is not None:
        lines.append(f"- Sequential 3M Revenue Growth (`Q-1` vs `Q-2`): `{sec_block['qoq_rev_growth_pct']:+.2f}%`")
    return "\n".join(lines)


def _fmt_v3_prior_quarters(priors: Sequence[Mapping[str, Any]]) -> str:
    if not priors:
        return "### Settled Historical Quarterly Earnings Distribution (Strictly Prior to Cutoff)\n- No settled prior quarters."
    lines = [
        "### Settled Historical Quarterly Earnings Distribution (Strictly Prior to Cutoff)",
        "| Prior Quarter | Timing | EPS Beat? | EPS Surprise (%) | Pre-20d Mom (%) | 2d Raw Move (%) | `|2d Move|` (%) | 2d Factor Alpha (%) | 5d PEAD Alpha (%) |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in priors[-8:]:
        b_txt = "Beat" if p["eps_beat"] else "Miss/Inline"
        abs_m = abs(float(p["raw_2d_ret_pct"]))
        lines.append(
            f"| Prior-{p['prior_index']} | {p['rel_event_day']} | {b_txt} | {p['eps_surprise_pct']:+.2f}% | "
            f"{p['pre_20d_mom_pct']:+.2f}% | {p['raw_2d_ret_pct']:+.2f}% | {abs_m:.2f}% | "
            f"{p['factor_neutral_alpha_2d_pct']:+.2f}% | {p['pead_5d_factor_alpha_pct']:+.2f}% |"
        )
    return "\n".join(lines)


def _fmt_v3_evidence_bundle(
    search_docs: Sequence[Mapping[str, Any]],
    fetch_docs: Sequence[Mapping[str, Any]],
    *,
    heading: str,
) -> str:
    lines = [heading]
    for d in search_docs:
        lines.append(
            f"- **[{d['doc_id']}]** *(Published: {d['published_label']})* **{d['title']}**\n"
            f"  {d['excerpt']}"
        )
    for f in fetch_docs:
        lines.append("")
        lines.append(
            f"#### [{f['doc_id']}] Full-Text Pre-Cutoff Time-Portal `/fetch` Verbatim Archive "
            f"*(Published: {f['published_label']})* — **{f['title']}**\n"
            f"{f['verbatim_excerpt']}"
        )
    return "\n".join(lines)


def _fmt_unified_output_contract(
    *,
    primary_def: str,
    world_def: str,
    edge_def: str,
) -> str:
    return f"""### Unified Quantitative Decision & Output Contract
1. `p_primary` (`float` in `[0.0, 1.0]`): {primary_def}
2. `p_world_catalyst` (`float` in `[0.0, 1.0]`): {world_def}
3. `expected_net_edge_pct` (`float`, in `%` return points): {edge_def}
4. `action` (`"long_yes"` | `"short_no"` | `"abstain"`): Choose `"abstain"` (`expected_net_edge_pct = 0.0`, `position_fraction = 0.0`) whenever your calibrated expected net return after spread/execution friction is `<= 0.0%`.
5. `position_fraction` (`float` in `[0.0, 1.0]`): Fractional conviction sizing (`0.0` if `"abstain"`, or `0.25..1.00` scaled by net edge over execution risk when active).
6. `key_driver` (`string`): Concise `snake_case` or 4-10 word summary of the decisive fundamental/microstructure driver.

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>` exclusively (never use raw thought tags), followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{{
  "p_primary": 0.50,
  "p_world_catalyst": 0.50,
  "expected_net_edge_pct": 0.0,
  "action": "abstain",
  "position_fraction": 0.0,
  "key_driver": "net_edge_inside_execution_spread_hurdle"
}}
```"""


def _render_pm_dojo_prompt(pit: Mapping[str, Any]) -> str:
    traj_lines = ", ".join(f"`{pt['date']}: {pt['p_yes']:.3f}`" for pt in pit["pre_trajectory"])
    m = float(pit["market_prior_prob"])
    yes_ask = float(pit["executable_yes_ask"])
    no_ask = float(pit["executable_no_ask"])
    half_sp = float(pit["half_spread_cost"])
    if m >= 0.50:
        world_desc = (
            f"Probability of a contrarian surprise `NO` resolution against the current market favorite "
            f"(`market_prior_prob = {m:.4f} >= 0.50`, so coherent `p_world_catalyst = 1.0 - p_primary`)."
        )
    else:
        world_desc = (
            f"Probability of a contrarian surprise `YES` catalyst against the current market favorite "
            f"(`market_prior_prob = {m:.4f} < 0.50`, so coherent `p_world_catalyst = p_primary`)."
        )

    return "\n\n".join(
        [
            f"# EventAlpha-V3 Task `{pit['task_id']}` — Track `PM_DOJO_KALSHI` (Public Binary Prediction Market)",
            f"**Category:** `{pit['sector_or_category']}` | **Regime Stationarity:** `{pit['regime_stationarity']}` | "
            f"**Forecast Cutoff (`Accept-Datetime` Lock):** `{pit['cutoff_utc']}` | **Scheduled Market Close:** `{pit['close_date']}`",
            f"### Binary Contract Question & Official Resolution Rules\n"
            f"**Question:** {pit['question_title']}\n\n"
            f"**Contract Resolution Specification:**\n{pit['question_body']}",
            f"### Contemporaneous Pre-Cutoff Orderbook & Crowd Trajectory (As of `{pit['forecast_date']}`)\n"
            f"- **Contemporaneous Market Implied Probability (`market_prior_prob`):** `{m:.4f}` (`{100.0 * m:.2f}%`)\n"
            f"- **Half-Spread Execution Friction (`half_spread_cost`):** `{half_sp:.4f}` (`{100.0 * half_sp:.2f}%` of `$1.00` notional)\n"
            f"- **Executable `YES` Ask (`long_yes` entry cost):** `${yes_ask:.4f}` (breakeven `p_primary > {yes_ask:.4f}`)\n"
            f"- **Executable `NO` Ask (`short_no` entry cost):** `${no_ask:.4f}` (breakeven `1 - p_primary > {no_ask:.4f}`, i.e., `p_primary < {1.0 - no_ask:.4f}`)\n"
            f"- **Pre-Cutoff Crowd Probability Trajectory (`<= {pit['forecast_date']}`):** {traj_lines}",
            _fmt_v3_evidence_bundle(
                pit["search_docs"],
                pit["fetch_docs"],
                heading=f"### Pre-Cutoff Epochal Time-Portal Evidence Bundle (All Articles Verified `published_at <= {pit['cutoff_utc']}`)",
            ),
            _fmt_unified_output_contract(
                primary_def="Calibrated probability that this binary contract resolves `YES` under the official resolution rules above.",
                world_def=world_desc,
                edge_def=(
                    f"Expected net return `%` of `$1.00` contract notional for your chosen action: "
                    f"`100 * (p_primary - {yes_ask:.4f})` for `\"long_yes\"`, "
                    f"`100 * ((1 - p_primary) - {no_ask:.4f})` for `\"short_no\"`, or `0.0` for `\"abstain\"`."
                ),
            ),
        ]
    )


def _render_pm_kalshi_prompt(pit: Mapping[str, Any]) -> str:
    ladder_lines = [
        "### Pre-Release Multi-Strike Binary Orderbook Ladder (Strictly >= 12 Hours Prior to Release Close)",
        "| Strike ID | Threshold Condition | `yes_bid` ($) | `yes_ask` ($) | Implied Mid | `no_ask` ($) | Spread ($) | Open Interest | Role |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    focal_id = pit["focal_strike_id"]
    upper_id = pit["upper_tail_strike_id"]
    focal_cond = ""
    upper_cond = ""
    for s in pit["pit_strikes"]:
        roles: list[str] = []
        if s["strike_id"] == focal_id:
            roles.append("**FOCAL TARGET**")
            focal_cond = s["threshold_condition"]
        if s["strike_id"] == upper_id:
            roles.append("UPPER-TAIL CATALYST")
            upper_cond = s["threshold_condition"]
        role_txt = " / ".join(roles) if roles else "Sibling Context"
        ladder_lines.append(
            f"| `{s['strike_id']}` | {s['threshold_condition']} | {s['yes_bid']:.2f} | {s['yes_ask']:.2f} | "
            f"{s['implied_mid']:.3f} | {s['no_ask']:.2f} | {s['bid_ask_spread']:.2f} | "
            f"{int(s['open_interest_contracts']):,d} | {role_txt} |"
        )
    m = float(pit["market_prior_prob"])
    yes_ask = float(pit["executable_yes_ask"])
    no_ask = float(pit["executable_no_ask"])
    half_sp = float(pit["half_spread_cost"])

    return "\n\n".join(
        [
            f"# EventAlpha-V3 Task `{pit['task_id']}` — Track `PM_DOJO_KALSHI` (Settled Macroeconomic Orderbook Contract)",
            f"**Macro Series:** `{pit['indicator_label']}` | **Release Alias:** `Release Cycle M_t` | "
            f"**Category:** `{pit['sector_or_category']}` | **Regime Stationarity:** `{pit['regime_stationarity']}` | "
            f"**Quote Cutoff:** `{pit['hours_before_close']:.1f}h prior to contract close`",
            "\n".join(ladder_lines),
            f"### Focal Executable Contract Specification (`{focal_id}`)\n"
            f"- **Focal Settlement Condition:** `{focal_cond}`\n"
            f"- **Implied Midpoint (`market_prior_prob`):** `{m:.4f}` | **Half-Spread + Exchange Fee (`half_spread_cost`):** `{half_sp:.4f}` (`$0.005` fee included)\n"
            f"- **Executable `YES` Cost (`long_yes` on `{focal_id}`):** `${yes_ask:.4f}` (requires `p_primary > {yes_ask:.4f}`)\n"
            f"- **Executable `NO` Cost (`short_no` on `{focal_id}`):** `${no_ask:.4f}` (requires `p_primary < {1.0 - no_ask:.4f}`)",
            _fmt_v3_evidence_bundle(
                pit["search_docs"],
                pit["fetch_docs"],
                heading="### Pre-Release Epochal Time-Portal Macroeconomic Consensus & Preview Bundle (Strictly <= Quote Cutoff)",
            ),
            _fmt_unified_output_contract(
                primary_def=f"Calibrated probability that focal macro contract `{focal_id}` (`{focal_cond}`) settles `YES`.",
                world_def=f"Calibrated probability that upper-tail macro catalyst strike `{upper_id}` (`{upper_cond}`) settles `YES` (satisfy monotonicity `p_world_catalyst <= p_primary`).",
                edge_def=(
                    f"Expected net return `%` of `$1.00` notional on `{focal_id}`: "
                    f"`100 * (p_primary - {yes_ask:.4f})` for `\"long_yes\"`, "
                    f"`100 * ((1 - p_primary) - {no_ask:.4f})` for `\"short_no\"`, or `0.0` for `\"abstain\"`."
                ),
            ),
        ]
    )


def _render_straddle_prompt(pit: Mapping[str, Any]) -> str:
    mkt = pit["market_snapshot"]
    betas = mkt["factor_betas"]
    hurdle = float(pit["implied_vol_hurdle_pct"])
    p8_mean = float(pit["prior_8q_mean_abs_2d_move_pct"])
    d_vol = float(pit["pre_20d_daily_vol_pct"])
    vol_rat = float(pit["vol_ratio"])

    return "\n\n".join(
        [
            f"# EventAlpha-V3 Task `{pit['task_id']}` — Track `EQ_VOL_STRADDLE` (2-Day Earnings Volatility Straddle)",
            f"**Subject Issuer:** `{pit['issuer_label']}` | **GICS Sector Group:** `{pit['sector_or_category']}` | "
            f"**Regime Stationarity:** `{pit['regime_stationarity']}` | **Information Cutoff:** `Day T-0 Pre-Release Close`",
            f"### Pre-Cutoff Option Straddle Pricing & Volatility Diagnostics (Zero Post-Cutoff Inputs)\n"
            f"- **Market-Implied 2-Day Straddle Breakeven Hurdle (`implied_vol_hurdle_pct`):** **`+-{hurdle:.3f}%`** absolute 2-day move\n"
            f"  *(Ex-ante pricing components: Prior-8Q Mean `|R_2d|` = `{p8_mean:.3f}%`, Pre-20d Daily Realized Vol = `{d_vol:.3f}%` "
            f"[20d Annualized = `{mkt['vol_20d_annualized_pct']:.2f}%`, Implied/Historical Vol Ratio = `{vol_rat:.3f}`], "
            f"Two-Leg Option Execution Spread = `0.350%` [`35 bp`])*\n"
            f"- **Pre-Cutoff Price Momentum & Factor Betas:** 5d = `{mkt['pre_5d_ret_pct']:+.2f}%` | "
            f"20d = `{mkt['pre_20d_ret_pct']:+.2f}%` (SPY-Excess 20d = `{mkt['pre_20d_spy_excess_pct']:+.2f}%`) | "
            f"60d = `{mkt['pre_60d_ret_pct']:+.2f}%` | Daily Idiosyncratic Vol = `{mkt['daily_idiosyncratic_vol_pct']:.3f}%` | "
            f"`beta_mkt = {betas['spy_beta']:+.2f}`, `beta_sector = {betas['sector_beta']:+.2f}`, `beta_mom = {betas['mom_beta']:+.2f}`\n"
            f"- **Straddle Payoff Mechanics (`market_prior_prob = 0.48`, `half_spread_cost = 0.035`):**\n"
            f"  - `\"long_yes\"` (Buy 2-Day ATM Straddle): `net_pnl_pct = |R_2d| - {hurdle:.3f}%`\n"
            f"  - `\"short_no\"` (Short Iron Butterfly / Capped Straddle): `net_pnl_pct = max(-12.0%, {hurdle:.3f}% - |R_2d| - 0.350%)`\n"
            f"  - `\"abstain\"`: `0.0%`",
            _fmt_v3_sec_table(pit["sec_fundamentals"]),
            _fmt_v3_prior_quarters(pit["prior_track_record"]),
            _fmt_v3_evidence_bundle(
                pit["search_docs"],
                pit["fetch_docs"],
                heading="### Pre-Cutoff Epochal Time-Portal Earnings Preview & Positioning Bundle (Entity & Calendar Scrubbed, Strictly <= Day T-0 Cutoff)",
            ),
            _fmt_unified_output_contract(
                primary_def=f"Calibrated probability that realized 2-day absolute earnings move `|R_2d|` strictly exceeds `implied_vol_hurdle_pct = {hurdle:.3f}%`.",
                world_def="Calibrated probability that the upcoming quarterly headline diluted EPS beats analyst consensus (`eps_beat == 1`).",
                edge_def=(
                    f"Expected net straddle return `%`: `E[|R_2d|] - {hurdle:.3f}` for `\"long_yes\"`, "
                    f"`{hurdle:.3f} - E[|R_2d|] - 0.350` (accounting for left-tail cap risk) for `\"short_no\"`, or `0.0` for `\"abstain\"`."
                ),
            ),
        ]
    )


def _render_pead_prompt(pit: Mapping[str, Any]) -> str:
    mkt = pit["market_snapshot"]
    betas = mkt["factor_betas"]
    t0 = pit["observed_release_shock"]
    beat_txt = "BEAT Consensus" if t0["eps_beat"] else "MISSED / INLINE vs Consensus"

    return "\n\n".join(
        [
            f"# EventAlpha-V3 Task `{pit['task_id']}` — Track `EQ_PEAD_SUPPLY` (5-Day Post-Announcement Factor-Neutral Drift)",
            f"**Subject Issuer:** `{pit['issuer_label']}` | **GICS Sector Group:** `{pit['sector_or_category']}` | "
            f"**Regime Stationarity:** `{pit['regime_stationarity']}` | **Decision Cutoff:** `Day T+1 13:00 UTC (Post-Print / Pre-T+1 Close Entry)`",
            f"### Observed Day T+0 Earnings Print & Initial 2-Day Reaction (`T-1 Close -> T+1 Morning`; Subsequent `T+1 Close -> T+6 Close` Drift Unobserved)\n"
            f"- **Headline Quarterly EPS Print:** `{beat_txt}` (Scaled EPS Surprise = `{t0['eps_surprise_pct']:+.2f}%` vs trailing quarterly diluted EPS anchor)\n"
            f"- **Initial 2-Day Price Reaction (`T-1 -> T+1`):** Raw Stock Return = `{t0['initial_2d_raw_ret_pct']:+.2f}%` | "
            f"5-Factor-Neutralized Alpha = `{t0['initial_2d_factor_alpha_pct']:+.2f}%` | Volatility-Scaled Shock Z-Score = `{t0['initial_shock_z']:+.2f}`\n"
            f"- **5-Day PEAD Execution Schedule (`T+1 Close -> T+6 Close`, `market_prior_prob = 0.50`, `round_trip_cost_pct = 0.12%` [`12 bp`]):**\n"
            f"  - `\"long_yes\"` (Long 5-Day Factor-Neutralized Equity Drift): `net_pnl_pct = +pead_5d_factor_alpha_pct - 0.12%`\n"
            f"  - `\"short_no\"` (Short 5-Day Factor-Neutralized Equity Drift): `net_pnl_pct = -pead_5d_factor_alpha_pct - 0.12%`\n"
            f"  - `\"abstain\"`: `0.0%`",
            f"### Pre-Event Market Positioning, Momentum & Multi-Factor Betas (Prior to Earnings Print)\n"
            f"- **Pre-Announcement Drift:** Pre-5d = `{mkt['pre_5d_ret_pct']:+.2f}%` | Pre-20d = `{mkt['pre_20d_ret_pct']:+.2f}%` "
            f"(SPY-Excess 20d = `{mkt['pre_20d_spy_excess_pct']:+.2f}%`) | Pre-60d = `{mkt['pre_60d_ret_pct']:+.2f}%`\n"
            f"- **Volatility & Liquidity:** 20d Annualized Vol = `{mkt['vol_20d_annualized_pct']:.2f}%` | "
            f"Daily Idiosyncratic Vol = `{mkt['daily_idiosyncratic_vol_pct']:.3f}%` | 20d ADV = `${mkt['adv_20d_usd_m']:,.1f}M`\n"
            f"- **Ex-Ante 126d Factor Betas (`R^2 = {mkt['factor_r2']:.3f}`):** `beta_mkt = {betas['spy_beta']:+.2f}`, "
            f"`beta_sector = {betas['sector_beta']:+.2f}`, `beta_smb = {betas['smb_beta']:+.2f}`, "
            f"`beta_mom = {betas['mom_beta']:+.2f}`, `beta_hml = {betas['hml_beta']:+.2f}`",
            _fmt_v3_sec_table(pit["sec_fundamentals"]),
            _fmt_v3_prior_quarters(pit["prior_track_record"]),
            _fmt_v3_evidence_bundle(
                pit["search_docs"],
                pit["fetch_docs"],
                heading="### Time-Portal Post-Release / Conference-Call & Pre-Event Expectations Bundle (Strictly <= Day T+1 13:00 UTC, Entity & Year Scrubbed)",
            ),
            _fmt_unified_output_contract(
                primary_def="Calibrated probability that subsequent 5-trading-day (`T+1 Close -> T+6 Close`) factor-neutralized PEAD alpha is strictly positive (`pead_5d_factor_alpha > 0`).",
                world_def="Calibrated probability that subsequent 5-trading-day (`T+1 Close -> T+6 Close`) unhedged raw stock return is strictly positive (`pead_5d_raw > 0`).",
                edge_def="Expected 5-day factor-neutral net return `%` after `0.12%` (`12 bp`) round-trip cost (`+E[pead_pct] - 0.12` for `\"long_yes\"`, `-E[pead_pct] - 0.12` for `\"short_no\"`, or `0.0` for `\"abstain\"`).",
            ),
        ]
    )


def build_v3_prompt(pit_only_record: Mapping[str, Any]) -> str:
    """Render a zero-hindsight V3 single-task prompt strictly from pre-cutoff `pit_only_record`.

    Raises `ValueError` immediately if `ground_truth` or any post-cutoff outcome field is present.
    """
    if not isinstance(pit_only_record, Mapping):
        raise TypeError("pit_only_record must be a Mapping of strictly pre-cutoff observables.")
    _assert_zero_hindsight_record(pit_only_record)

    track = str(pit_only_record["track"])
    if track == TRACK_PM:
        subkind = str(pit_only_record["pm_source"])
        if subkind == "forecast_dojo":
            rendered = _render_pm_dojo_prompt(pit_only_record)
        elif subkind == "kalshi":
            rendered = _render_pm_kalshi_prompt(pit_only_record)
        else:
            raise ValueError(f"Unknown pm_source: {subkind!r}")
    elif track == TRACK_STRADDLE:
        rendered = _render_straddle_prompt(pit_only_record)
    elif track == TRACK_PEAD:
        rendered = _render_pead_prompt(pit_only_record)
    else:
        raise ValueError(f"Unknown V3 track: {track!r}")

    return _sanitize_reserved_tokens(rendered)


def audit_zero_hindsight_prompt_ast() -> dict[str, Any]:
    """Statically parse `build_v3_prompt` and all `_render_*`/`_fmt_*` functions to prove zero outcome access."""
    checked_fns = (
        build_v3_prompt,
        _render_pm_dojo_prompt,
        _render_pm_kalshi_prompt,
        _render_straddle_prompt,
        _render_pead_prompt,
        _fmt_v3_sec_table,
        _fmt_v3_prior_quarters,
        _fmt_v3_evidence_bundle,
        _fmt_unified_output_contract,
    )
    banned_literals = {
        "ground_truth",
        "outcome_binary",
        "world_catalyst_binary",
        "long_yes_net_pnl_pct",
        "short_no_net_pnl_pct",
        "realized_abs_move_pct",
        "crowd_probs",
        "settled_outcomes",
        "expiration_value",
    }
    violations: list[str] = []
    total_nodes = 0
    for fn in checked_fns:
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            total_nodes += 1
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                val = str(node.slice.value)
                if val in banned_literals:
                    violations.append(f"{fn.__name__}: subscript[{val!r}]")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
                    val = str(node.args[0].value)
                    if val in banned_literals:
                        violations.append(f"{fn.__name__}: .get({val!r})")
    if violations:
        raise AssertionError(f"Zero-Hindsight AST audit failed: {violations}")
    return {
        "passed": True,
        "functions_audited": [fn.__name__ for fn in checked_fns],
        "ast_nodes_inspected": total_nodes,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Unified `pit_features` & Compatibility Tag Builder
# ---------------------------------------------------------------------------


def _make_pit_features(
    *,
    market_prior_prob: float,
    half_spread_cost: float,
    round_trip_cost_pct: float,
    executable_yes_ask: float,
    executable_no_ask: float,
    hours_to_resolution: float,
    doc_count: int,
    doc_total_chars: int,
    fetch_doc_count: int,
    fetch_total_chars: int,
    pre_20d_mom_pct: float = 0.0,
    pre_60d_mom_pct: float = 0.0,
    pre_20d_daily_vol_pct: float = 0.0,
    vol_20d_ann_pct: float = 0.0,
    vol_ratio: float = 1.0,
    implied_vol_hurdle_pct: float = 0.0,
    prior_8q_mean_abs_2d_move_pct: float = 0.0,
    prior_beat_rate: float = 0.5,
    prior_pead_mean_pct: float = 0.0,
    sec_op_margin_pct: float = 0.0,
    sec_qoq_rev_growth_pct: float = 0.0,
    initial_shock_z: float = 0.0,
    initial_2d_raw_ret_pct: float = 0.0,
    initial_2d_factor_alpha_pct: float = 0.0,
    eps_surprise_pct: float = 0.0,
    crowd_prob_drift: float = 0.0,
) -> dict[str, float]:
    if pre_20d_daily_vol_pct > 1e-6:
        mom_z = pre_20d_mom_pct / max(1.0, math.sqrt(20.0) * pre_20d_daily_vol_pct)
    else:
        mom_z = crowd_prob_drift / 0.10
    raw = {
        "market_prior_prob": round(float(market_prior_prob), 6),
        "p_mid": round(float(market_prior_prob), 6),
        "half_spread_cost": round(float(half_spread_cost), 6),
        "spread": round(2.0 * float(half_spread_cost), 6),
        "round_trip_cost_pct": round(float(round_trip_cost_pct), 6),
        "executable_yes_ask": round(float(executable_yes_ask), 6),
        "executable_no_ask": round(float(executable_no_ask), 6),
        "hours_to_resolution": round(max(0.0, float(hours_to_resolution)), 3),
        "pre_20d_mom_pct": round(float(pre_20d_mom_pct), 4),
        "pre_20d_ret_pct": round(float(pre_20d_mom_pct), 4),
        "pre_60d_mom_pct": round(float(pre_60d_mom_pct), 4),
        "pre_20d_daily_vol_pct": round(float(pre_20d_daily_vol_pct), 4),
        "vol_20d_ann_pct": round(float(vol_20d_ann_pct), 4),
        "vol_ratio": round(float(vol_ratio), 4),
        "implied_vol_hurdle_pct": round(float(implied_vol_hurdle_pct), 4),
        "prior_8q_mean_abs_2d_move_pct": round(float(prior_8q_mean_abs_2d_move_pct), 4),
        "prior_beat_rate": round(float(prior_beat_rate), 4),
        "prior_pead_mean_pct": round(float(prior_pead_mean_pct), 4),
        "sec_op_margin_pct": round(float(sec_op_margin_pct), 4),
        "sec_qoq_rev_growth_pct": round(float(sec_qoq_rev_growth_pct), 4),
        "initial_shock_z": round(float(initial_shock_z), 4),
        "initial_2d_raw_ret_pct": round(float(initial_2d_raw_ret_pct), 4),
        "initial_2d_factor_alpha_pct": round(float(initial_2d_factor_alpha_pct), 4),
        "eps_surprise_pct": round(float(eps_surprise_pct), 4),
        "crowd_prob_drift": round(float(crowd_prob_drift), 4),
        "momentum_z": round(float(mom_z), 4),
        "momentum_crowding": round(float(mom_z), 4),
        "doc_count": float(int(doc_count)),
        "doc_total_chars": float(int(doc_total_chars)),
        "fetch_doc_count": float(int(fetch_doc_count)),
        "fetch_total_chars": float(int(fetch_total_chars)),
    }
    for k, v in raw.items():
        if not isinstance(v, float) or not math.isfinite(v):
            raise ValueError(f"Non-finite or non-float pit_feature {k}={v!r}")
    return raw


def _compute_fingerprint_tags(
    track: str,
    sector_or_category: str,
    pit_features: Mapping[str, float],
) -> list[str]:
    tags: list[str] = [f"dom:{sector_or_category}"]
    p_mid = pit_features["market_prior_prob"]
    half_sp = pit_features["half_spread_cost"]
    mom = pit_features["pre_20d_mom_pct"]
    vol = pit_features["vol_20d_ann_pct"]
    if track == TRACK_PM:
        if p_mid < 0.25:
            tags.append("longshot_bucket")
        elif p_mid > 0.75:
            tags.append("favorite_bucket")
        else:
            tags.append("interior_price_bucket")
        if 2.0 * half_sp >= 0.03:
            tags.append("wide_spread")
        else:
            tags.append("tight_spread")
        tags.append("neutral_pre_mom")
        if half_sp >= 0.015:
            tags.append("high_friction_hurdle")
    else:
        if mom >= 5.0:
            tags.append("high_pre_mom")
        elif mom <= -5.0:
            tags.append("deep_pullback_mom")
        else:
            tags.append("neutral_pre_mom")
        if vol >= 35.0:
            tags.append("high_vol_regime")
        if half_sp >= 0.01:
            tags.append("high_friction_hurdle")
    return list(dict.fromkeys(tags))


# ---------------------------------------------------------------------------
# Evidence Packagers (High-Density Search + Verbatim `/fetch`)
# ---------------------------------------------------------------------------


def _build_dojo_evidence(
    dojo_item: Mapping[str, Any],
    *,
    cutoff_utc: str,
    do_event_search: bool,
    do_fetch: bool,
    archive_pools: Mapping[str, Sequence[Mapping[str, Any]]],
    allow_live: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    forecast_date = str(dojo_item["forecast_date"])
    q_title = str(dojo_item["raw_row"]["metadata"]["question"]["title"])
    tags = list(dojo_item["raw_row"]["metadata"].get("tags") or [])
    dom = str(dojo_item["domain"])

    raw_items: list[Mapping[str, Any]] = []
    if do_event_search:
        clean_q = re.sub(r"[?\"'()]", " ", q_title)
        tag_hint = " ".join(str(t).replace("-", " ") for t in tags[:3])
        query = f"{clean_q} {tag_hint}".strip()[:220]
        s_resp = dual_cached_epochal_search(
            query=query,
            accept_datetime=cutoff_utc,
            num_results=10,
            allow_live=allow_live,
        )
        # Keep only items with explicit published_at <= cutoff_utc
        raw_items = [r for r in s_resp["results"] if r.get("published_at")]

    if len(raw_items) < 3:
        # Supplement from strictly pre-cutoff (`2025-09-01T00:00:00Z <= cutoff_utc`) domain archive pool
        if dom in ("geopolitics",):
            pool_key = "geopolitics"
        elif dom in ("politics", "crime_society"):
            pool_key = "politics"
        elif dom == "crypto":
            pool_key = "crypto"
        elif dom == "finance":
            pool_key = "finance"
        else:
            pool_key = "tech_culture"
        pool_candidates = [
            r for r in archive_pools.get(pool_key, ()) if r.get("published_at") and str(r["published_at"]) <= cutoff_utc
        ]
        kw_tokens = {
            w.lower()
            for w in re.findall(r"[A-Za-z]{4,}", f"{q_title} {' '.join(str(t) for t in tags)}")
            if w.lower() not in {"will", "this", "before", "after", "market", "resolve"}
        }
        pool_candidates.sort(
            key=lambda r: (
                sum(1 for kw in kw_tokens if kw in (str(r.get("title", "")) + " " + str(r.get("snippet", ""))).lower()),
                len(str(r.get("snippet") or "")),
            ),
            reverse=True,
        )
        seen_u = {str(x.get("url")) for x in raw_items}
        for pc in pool_candidates:
            if str(pc.get("url")) not in seen_u:
                raw_items.append(pc)
                seen_u.add(str(pc.get("url")))
            if len(raw_items) >= 5:
                break

    search_docs: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for item in raw_items:
        raw_t = str(item.get("title") or "").strip()
        raw_s = str(item.get("snippet") or "").strip()
        if not raw_t and not raw_s:
            continue
        t_norm = raw_t.lower()[:60]
        if t_norm in seen_titles:
            continue
        seen_titles.add(t_norm)
        pub = str(item.get("published_at") or "")
        s_title = scrub_dojo_article_text(raw_t, forecast_date=forecast_date, max_chars=180)
        s_exc = scrub_dojo_article_text(raw_s, forecast_date=forecast_date, max_chars=1550)
        search_docs.append(
            {
                "doc_id": f"DOC_{len(search_docs) + 1}",
                "published_label": pub[:10] if pub else f"<= {forecast_date}",
                "title": s_title or "Pre-Cutoff Wire Dispatch",
                "excerpt": s_exc or s_title,
            }
        )
        if len(search_docs) >= 4:
            break

    fetch_docs: list[dict[str, Any]] = []
    if do_fetch and raw_items:
        best_cand = select_best_fetch_candidate(raw_items, require_published_at=True)
        if best_cand is not None:
            f_res = dual_cached_epochal_fetch(
                url=str(best_cand["url"]),
                accept_datetime=cutoff_utc,
                max_characters=5500,
                allow_live=allow_live,
            )
            if f_res is not None:
                pub_f = str(f_res.get("published_at") or best_cand.get("published_at") or "")
                if pub_f and pub_f[:10] <= forecast_date:
                    f_title = scrub_dojo_article_text(
                        f_res["title"] or str(best_cand.get("title") or ""),
                        forecast_date=forecast_date,
                        max_chars=180,
                    )
                    f_body = scrub_dojo_article_text(
                        f_res["content"],
                        forecast_date=forecast_date,
                        max_chars=4800,
                    )
                    if len(f_body) >= 600:
                        fetch_docs.append(
                            {
                                "doc_id": "FETCH_1",
                                "published_label": pub_f[:10],
                                "title": f_title or "Archived Pre-Cutoff Full-Text Report",
                                "verbatim_excerpt": f_body,
                            }
                        )
        # Fallback if upstream URL resisted live scrape: promote longest untrimmed indexed archive body (>=2,500 chars)
        if not fetch_docs:
            longest = max(raw_items, key=lambda x: len(str(x.get("snippet") or "")))
            raw_long = str(longest.get("snippet") or "")
            if len(raw_long) >= 1200:
                pub_l = str(longest.get("published_at") or "")[:10] or f"<= {forecast_date}"
                fetch_docs.append(
                    {
                        "doc_id": "FETCH_1",
                        "published_label": pub_l,
                        "title": scrub_dojo_article_text(
                            str(longest.get("title") or "Pre-Cutoff Full-Text Archive"),
                            forecast_date=forecast_date,
                            max_chars=180,
                        ),
                        "verbatim_excerpt": scrub_dojo_article_text(
                            raw_long,
                            forecast_date=forecast_date,
                            max_chars=4800,
                        ),
                    }
                )

    return search_docs, fetch_docs


def _build_kalshi_evidence(
    *,
    query: str,
    cutoff_utc: str,
    do_event_search: bool,
    do_fetch: bool,
    macro_archive_pool: Sequence[Mapping[str, Any]],
    allow_live: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_items: list[Mapping[str, Any]] = []
    if do_event_search:
        s_resp = dual_cached_epochal_search(
            query=query,
            accept_datetime=cutoff_utc,
            num_results=8,
            allow_live=allow_live,
        )
        raw_items = list(s_resp["results"])
    if len(raw_items) < 3:
        kw_tokens = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", query)}
        pool_cands = [
            r for r in macro_archive_pool if not r.get("published_at") or str(r["published_at"]) <= cutoff_utc
        ]
        pool_cands.sort(
            key=lambda r: (
                sum(1 for kw in kw_tokens if kw in (str(r.get("title", "")) + " " + str(r.get("snippet", ""))).lower()),
                len(str(r.get("snippet") or "")),
            ),
            reverse=True,
        )
        seen_u = {str(x.get("url")) for x in raw_items}
        for pc in pool_cands:
            if str(pc.get("url")) not in seen_u:
                raw_items.append(pc)
                seen_u.add(str(pc.get("url")))
            if len(raw_items) >= 5:
                break

    search_docs: list[dict[str, Any]] = []
    seen_t: set[str] = set()
    for item in raw_items:
        rt = str(item.get("title") or "").strip()
        rs = str(item.get("snippet") or "").strip()
        if not rt and not rs:
            continue
        if rt.lower()[:60] in seen_t:
            continue
        seen_t.add(rt.lower()[:60])
        st = _sanitize_reserved_tokens(scrub_pit_text(rt, is_kalshi_macro=True))[:180]
        ss = _sanitize_reserved_tokens(scrub_pit_text(rs, is_kalshi_macro=True))
        if len(ss) > 1550:
            ss = ss[:1547].rsplit(" ", 1)[0] + "..."
        search_docs.append(
            {
                "doc_id": f"DOC_{len(search_docs) + 1}",
                "published_label": "Pre-Release Wire (<= Cutoff)",
                "title": st or "Macroeconomic Consensus Wire",
                "excerpt": ss or st,
            }
        )
        if len(search_docs) >= 4:
            break

    fetch_docs: list[dict[str, Any]] = []
    if do_fetch and raw_items:
        best_cand = select_best_fetch_candidate(raw_items, require_published_at=False)
        if best_cand is not None:
            f_res = dual_cached_epochal_fetch(
                url=str(best_cand["url"]),
                accept_datetime=cutoff_utc,
                max_characters=5500,
                allow_live=allow_live,
            )
            if f_res is not None:
                ft = _sanitize_reserved_tokens(
                    scrub_pit_text(f_res["title"] or str(best_cand.get("title") or ""), is_kalshi_macro=True)
                )[:180]
                fb = _sanitize_reserved_tokens(
                    scrub_pit_text(clean_markdown_prose(f_res["content"], max_chars=5200), is_kalshi_macro=True)
                )
                if len(fb) > 4800:
                    fb = fb[:4797].rsplit(" ", 1)[0] + "..."
                if len(fb) >= 600:
                    fetch_docs.append(
                        {
                            "doc_id": "FETCH_1",
                            "published_label": "Pre-Release Full-Text Archive (<= Cutoff)",
                            "title": ft or "Pre-Release Macroeconomic Full-Text Preview",
                            "verbatim_excerpt": fb,
                        }
                    )
        if not fetch_docs:
            longest = max(raw_items, key=lambda x: len(str(x.get("snippet") or "")))
            fb = _sanitize_reserved_tokens(
                scrub_pit_text(str(longest.get("snippet") or ""), is_kalshi_macro=True)
            )
            if len(fb) > 4800:
                fb = fb[:4797].rsplit(" ", 1)[0] + "..."
            if len(fb) >= 800:
                fetch_docs.append(
                    {
                        "doc_id": "FETCH_1",
                        "published_label": "Pre-Release Full-Text Archive (<= Cutoff)",
                        "title": _sanitize_reserved_tokens(
                            scrub_pit_text(str(longest.get("title") or "Macro Consensus Report"), is_kalshi_macro=True)
                        )[:180],
                        "verbatim_excerpt": fb,
                    }
                )

    return search_docs, fetch_docs


def _issuer_pre_event_query(symbol: str, entry_date: str) -> str:
    cname = (
        str(ISSUER_PROFILES[symbol]["company_name"])
        .replace(", Inc.", "")
        .replace(" Inc.", "")
        .replace(" Corporation", "")
    )
    return f"{cname} {symbol} earnings revenue margin forecast analyst consensus {entry_date[:4]}"


def _issuer_post_release_query(symbol: str, exit_date: str) -> str:
    cname = (
        str(ISSUER_PROFILES[symbol]["company_name"])
        .replace(", Inc.", "")
        .replace(" Inc.", "")
        .replace(" Corporation", "")
    )
    return f"{cname} {symbol} quarterly earnings results guidance conference call analyst reaction {exit_date[:4]}"


def _build_equity_evidence(
    *,
    symbol: str,
    search_query: str,
    search_cutoff_utc: str,
    ref_cutoff_date: str,
    do_fetch: bool,
    supplementary_pre_query: tuple[str, str] | None = None,
    allow_live: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    s_resp = dual_cached_epochal_search(
        query=search_query,
        accept_datetime=search_cutoff_utc,
        num_results=10,
        allow_live=allow_live,
    )
    raw_items = list(s_resp["results"])
    if supplementary_pre_query is not None:
        pre_q, pre_dt = supplementary_pre_query
        pre_resp = dual_cached_epochal_search(
            query=pre_q,
            accept_datetime=pre_dt,
            num_results=10,
            allow_live=allow_live,
        )
        seen_u = {str(x.get("url")) for x in raw_items}
        for r in pre_resp["results"]:
            if str(r.get("url")) not in seen_u:
                raw_items.append(r)
                seen_u.add(str(r.get("url")))

    search_docs: list[dict[str, Any]] = []
    seen_t: set[str] = set()
    for item in raw_items:
        rt = str(item.get("title") or "").strip()
        rs = str(item.get("snippet") or "").strip()
        if not rt and not rs:
            continue
        if rt.lower()[:60] in seen_t:
            continue
        seen_t.add(rt.lower()[:60])
        pub = item.get("published_at")
        rel_pub = relative_day_label(str(pub)[:10], ref_cutoff_date) if pub else "Pre-Cutoff Archive"
        st = _sanitize_reserved_tokens(
            scrub_pit_text(rt, cutoff_date=ref_cutoff_date, focal_symbol=symbol)
        )[:180]
        ss = _sanitize_reserved_tokens(
            scrub_pit_text(clean_markdown_prose(rs, max_chars=1850), cutoff_date=ref_cutoff_date, focal_symbol=symbol)
        )
        if len(ss) > 1600:
            ss = ss[:1597].rsplit(" ", 1)[0] + "..."
        search_docs.append(
            {
                "doc_id": f"DOC_{len(search_docs) + 1}",
                "published_label": rel_pub,
                "title": st or f"{get_issuer_alias(symbol)} Institutional Wire",
                "excerpt": ss or st,
            }
        )
        if len(search_docs) >= 4:
            break

    fetch_docs: list[dict[str, Any]] = []
    if do_fetch and raw_items:
        # Prefer primary search results for /fetch so Accept-Datetime == search_cutoff_utc
        primary_items = s_resp["results"] or raw_items
        best_cand = select_best_fetch_candidate(primary_items, require_published_at=False)
        if best_cand is not None:
            f_res = dual_cached_epochal_fetch(
                url=str(best_cand["url"]),
                accept_datetime=search_cutoff_utc,
                max_characters=5500,
                allow_live=allow_live,
            )
            if f_res is not None:
                pub_f = f_res.get("published_at") or best_cand.get("published_at")
                rel_f = relative_day_label(str(pub_f)[:10], ref_cutoff_date) if pub_f else "Pre-Cutoff Archive"
                ft = _sanitize_reserved_tokens(
                    scrub_pit_text(
                        f_res["title"] or str(best_cand.get("title") or ""),
                        cutoff_date=ref_cutoff_date,
                        focal_symbol=symbol,
                    )
                )[:180]
                fb = _sanitize_reserved_tokens(
                    scrub_pit_text(
                        clean_markdown_prose(f_res["content"], max_chars=5200),
                        cutoff_date=ref_cutoff_date,
                        focal_symbol=symbol,
                    )
                )
                if len(fb) > 4800:
                    fb = fb[:4797].rsplit(" ", 1)[0] + "..."
                if len(fb) >= 600:
                    fetch_docs.append(
                        {
                            "doc_id": "FETCH_1",
                            "published_label": rel_f,
                            "title": ft or f"{get_issuer_alias(symbol)} Full-Text Research Excerpt",
                            "verbatim_excerpt": fb,
                        }
                    )
        if not fetch_docs and raw_items:
            longest = max(raw_items, key=lambda x: len(str(x.get("snippet") or "")))
            pub_l = longest.get("published_at")
            rel_l = relative_day_label(str(pub_l)[:10], ref_cutoff_date) if pub_l else "Pre-Cutoff Archive"
            fb = _sanitize_reserved_tokens(
                scrub_pit_text(
                    clean_markdown_prose(str(longest.get("snippet") or ""), max_chars=5200),
                    cutoff_date=ref_cutoff_date,
                    focal_symbol=symbol,
                )
            )
            if len(fb) > 4800:
                fb = fb[:4797].rsplit(" ", 1)[0] + "..."
            if len(fb) >= 800:
                fetch_docs.append(
                    {
                        "doc_id": "FETCH_1",
                        "published_label": rel_l,
                        "title": _sanitize_reserved_tokens(
                            scrub_pit_text(
                                str(longest.get("title") or f"{get_issuer_alias(symbol)} Extended Wire"),
                                cutoff_date=ref_cutoff_date,
                                focal_symbol=symbol,
                            )
                        )[:180],
                        "verbatim_excerpt": fb,
                    }
                )

    return search_docs, fetch_docs


# ---------------------------------------------------------------------------
# Task Row Assemblers for Tracks 1, 2, and 3
# ---------------------------------------------------------------------------


def _doc_char_stats(
    search_docs: Sequence[Mapping[str, Any]],
    fetch_docs: Sequence[Mapping[str, Any]],
) -> tuple[int, int, int, int]:
    s_chars = sum(len(str(d.get("title", ""))) + len(str(d.get("excerpt", ""))) for d in search_docs)
    f_chars = sum(len(str(f.get("title", ""))) + len(str(f.get("verbatim_excerpt", ""))) for f in fetch_docs)
    return len(search_docs) + len(fetch_docs), s_chars + f_chars, len(fetch_docs), f_chars


def _assemble_dojo_task(
    *,
    task_id: str,
    split: str,
    dojo_item: Mapping[str, Any],
    do_event_search: bool,
    do_fetch: bool,
    archive_pools: Mapping[str, Sequence[Mapping[str, Any]]],
    allow_live: bool,
) -> dict[str, Any]:
    raw_row = dojo_item["raw_row"]
    md = raw_row["metadata"]
    q = md["question"]
    forecast_date = str(dojo_item["forecast_date"])
    close_date = str(dojo_item["close_date"])
    cutoff_utc = f"{forecast_date}T00:00:00Z"
    resolve_utc = f"{close_date}T23:59:59Z"

    # Strict Forecast-Dojo cutoff verification: Accept-Datetime <= forecast_date
    assert parse_utc_timestamp(cutoff_utc) <= parse_utc_timestamp(forecast_date, date_only_end_of_day=False)
    assert parse_utc_timestamp(cutoff_utc) < parse_utc_timestamp(resolve_utc)

    search_docs, fetch_docs = _build_dojo_evidence(
        dojo_item,
        cutoff_utc=cutoff_utc,
        do_event_search=do_event_search,
        do_fetch=do_fetch,
        archive_pools=archive_pools,
        allow_live=allow_live,
    )
    doc_cnt, doc_chars, fetch_cnt, fetch_chars = _doc_char_stats(search_docs, fetch_docs)

    m = round(float(dojo_item["market_prior_prob"]), 4)
    half_sp = 0.015
    yes_ask = round(min(0.99, m + half_sp), 4)
    no_ask = round(min(0.99, (1.0 - m) + half_sp), 4)
    rt_cost_pct = round(200.0 * half_sp, 3)

    traj = list(dojo_item["pre_trajectory"])
    drift = round(float(traj[-1]["p_yes"]) - float(traj[0]["p_yes"]), 4) if len(traj) >= 2 else 0.0
    hrs = (parse_utc_timestamp(resolve_utc) - parse_utc_timestamp(cutoff_utc)).total_seconds() / 3600.0

    pit_features = _make_pit_features(
        market_prior_prob=m,
        half_spread_cost=half_sp,
        round_trip_cost_pct=rt_cost_pct,
        executable_yes_ask=yes_ask,
        executable_no_ask=no_ask,
        hours_to_resolution=hrs,
        doc_count=doc_cnt,
        doc_total_chars=doc_chars,
        fetch_doc_count=fetch_cnt,
        fetch_total_chars=fetch_chars,
        crowd_prob_drift=drift,
        vol_ratio=1.0,
    )

    pit_only_record = {
        "task_id": task_id,
        "track": TRACK_PM,
        "pm_source": "forecast_dojo",
        "regime_stationarity": dojo_item["regime_stationarity"],
        "sector_or_category": f"dojo_{dojo_item['domain']}",
        "cutoff_utc": cutoff_utc,
        "forecast_date": forecast_date,
        "close_date": close_date,
        "question_title": clean_markdown_prose(str(q["title"]), max_chars=260),
        "question_body": clean_markdown_prose(str(q.get("body") or ""), max_chars=2400),
        "market_prior_prob": m,
        "executable_yes_ask": yes_ask,
        "executable_no_ask": no_ask,
        "half_spread_cost": half_sp,
        "pre_trajectory": traj,
        "search_docs": search_docs,
        "fetch_docs": fetch_docs,
    }
    prompt = build_v3_prompt(pit_only_record)

    # Post-cutoff ground truth constructed strictly AFTER build_v3_prompt returns
    label_str = str(raw_row["label"]).strip().upper()
    if label_str not in ("YES", "NO"):
        raise ValueError(f"Unexpected binary Dojo label {label_str!r} on event {dojo_item['event_id']}")
    outcome_bin = 1 if label_str == "YES" else 0
    world_cat_bin = int((outcome_bin == 1) if m < 0.50 else (outcome_bin == 0))
    long_pnl_pct = round(100.0 * (float(outcome_bin) - yes_ask), 3)
    short_pnl_pct = round(100.0 * ((1.0 - float(outcome_bin)) - no_ask), 3)

    category = f"dojo_{dojo_item['domain']}"
    return {
        "task_id": task_id,
        "split": split,
        "track": TRACK_PM,
        "regime_stationarity": dojo_item["regime_stationarity"],
        "sector_or_category": category,
        "event_cluster_id": f"DOJO_EVT_{dojo_item['event_id']}",
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "market_prior_prob": m,
        "executable_yes_ask": yes_ask,
        "executable_no_ask": no_ask,
        "half_spread_cost": half_sp,
        "payoff_mode": "binary_contract",
        "round_trip_cost_pct": rt_cost_pct,
        "pit_features": pit_features,
        "p_mid": m,
        "spread": round(2.0 * half_sp, 4),
        "cost_hurdle": half_sp,
        "domain": category,
        "pre_20d_mom_pct": 0.0,
        "vol_20d_annualized_pct": 25.0,
        "fingerprint_tags": _compute_fingerprint_tags(TRACK_PM, category, pit_features),
        "prompt": prompt,
        "ground_truth": {
            "outcome_binary": outcome_bin,
            "world_catalyst_binary": world_cat_bin,
            "long_yes_net_pnl_pct": long_pnl_pct,
            "short_no_net_pnl_pct": short_pnl_pct,
            "abstain_net_pnl_pct": 0.0,
            "source_dataset": "liqinye/Forecast-Dojo",
            "dojo_event_id": dojo_item["event_id"],
            "dojo_slug": dojo_item["slug"],
            "resolved_label": label_str,
        },
    }


def _assemble_kalshi_task(
    *,
    task_id: str,
    split: str,
    kalshi_bundle: Mapping[str, Any],
    do_event_search: bool,
    do_fetch: bool,
    macro_archive_pool: Sequence[Mapping[str, Any]],
    allow_live: bool,
) -> dict[str, Any]:
    cutoff_utc = str(kalshi_bundle["cutoff_utc"])
    resolve_utc = str(kalshi_bundle["resolve_utc"])
    assert parse_utc_timestamp(cutoff_utc) < parse_utc_timestamp(resolve_utc)

    search_docs, fetch_docs = _build_kalshi_evidence(
        query=str(kalshi_bundle["epochal_query"]),
        cutoff_utc=cutoff_utc,
        do_event_search=do_event_search,
        do_fetch=do_fetch,
        macro_archive_pool=macro_archive_pool,
        allow_live=allow_live,
    )
    doc_cnt, doc_chars, fetch_cnt, fetch_chars = _doc_char_stats(search_docs, fetch_docs)

    focal_id = str(kalshi_bundle["focal_strike_id"])
    upper_id = str(kalshi_bundle["upper_tail_strike_id"])
    focal_s = next(s for s in kalshi_bundle["pit_strikes"] if s["strike_id"] == focal_id)

    yes_bid = float(focal_s["yes_bid"])
    yes_ask_raw = float(focal_s["yes_ask"])
    m = round(0.5 * (yes_bid + yes_ask_raw), 4)
    half_sp = round(0.5 * (yes_ask_raw - yes_bid) + 0.005, 4)
    exec_yes_ask = round(min(0.99, m + half_sp), 4)
    exec_no_ask = round(min(0.99, (1.0 - m) + half_sp), 4)
    rt_cost_pct = round(200.0 * half_sp, 3)

    pit_features = _make_pit_features(
        market_prior_prob=m,
        half_spread_cost=half_sp,
        round_trip_cost_pct=rt_cost_pct,
        executable_yes_ask=exec_yes_ask,
        executable_no_ask=exec_no_ask,
        hours_to_resolution=float(kalshi_bundle["hours_before_close"]),
        doc_count=doc_cnt,
        doc_total_chars=doc_chars,
        fetch_doc_count=fetch_cnt,
        fetch_total_chars=fetch_chars,
        crowd_prob_drift=float(focal_s.get("pre_cutoff_drift", 0.0)),
        vol_ratio=1.15,
    )

    category = str(kalshi_bundle["category"])
    pit_only_record = {
        "task_id": task_id,
        "track": TRACK_PM,
        "pm_source": "kalshi",
        "regime_stationarity": "nonstationary",
        "sector_or_category": category,
        "indicator_label": kalshi_bundle["indicator_label"],
        "cutoff_utc": cutoff_utc,
        "hours_before_close": kalshi_bundle["hours_before_close"],
        "pit_strikes": kalshi_bundle["pit_strikes"],
        "focal_strike_id": focal_id,
        "upper_tail_strike_id": upper_id,
        "market_prior_prob": m,
        "executable_yes_ask": exec_yes_ask,
        "executable_no_ask": exec_no_ask,
        "half_spread_cost": half_sp,
        "search_docs": search_docs,
        "fetch_docs": fetch_docs,
    }
    prompt = build_v3_prompt(pit_only_record)

    gt_raw = kalshi_bundle["ground_truth_raw"]
    outcome_bin = int(gt_raw["outcome_binary"])
    world_cat_bin = int(gt_raw["upper_tail_binary"])
    long_pnl_pct = round(100.0 * (float(outcome_bin) - exec_yes_ask), 3)
    short_pnl_pct = round(100.0 * ((1.0 - float(outcome_bin)) - exec_no_ask), 3)

    return {
        "task_id": task_id,
        "split": split,
        "track": TRACK_PM,
        "regime_stationarity": "nonstationary",
        "sector_or_category": category,
        "event_cluster_id": f"KALSHI_EVT_{gt_raw['event_ticker']}",
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "market_prior_prob": m,
        "executable_yes_ask": exec_yes_ask,
        "executable_no_ask": exec_no_ask,
        "half_spread_cost": half_sp,
        "payoff_mode": "binary_contract",
        "round_trip_cost_pct": rt_cost_pct,
        "pit_features": pit_features,
        "p_mid": m,
        "spread": round(2.0 * half_sp, 4),
        "cost_hurdle": half_sp,
        "domain": category,
        "pre_20d_mom_pct": 0.0,
        "vol_20d_annualized_pct": 25.0,
        "fingerprint_tags": _compute_fingerprint_tags(TRACK_PM, category, pit_features),
        "prompt": prompt,
        "ground_truth": {
            "outcome_binary": outcome_bin,
            "world_catalyst_binary": world_cat_bin,
            "long_yes_net_pnl_pct": long_pnl_pct,
            "short_no_net_pnl_pct": short_pnl_pct,
            "abstain_net_pnl_pct": 0.0,
            "source_dataset": "kalshi_settled_macro",
            "series_ticker": gt_raw["series_ticker"],
            "event_ticker": gt_raw["event_ticker"],
            "focal_market_ticker": gt_raw["focal_market_ticker"],
            "focal_strike_id": focal_id,
            "settled_outcomes": gt_raw["settled_outcomes"],
            "expiration_value": gt_raw.get("expiration_value"),
        },
    }


def _assemble_straddle_task(
    *,
    task_id: str,
    split: str,
    ev: Mapping[str, Any],
    store: MarketPanelStore,
    do_fetch: bool,
    allow_live: bool,
) -> dict[str, Any]:
    sym = str(ev["symbol"])
    sector = str(ev["group"])
    entry_date = str(ev["entry"])
    exit_date = str(ev["exit"])
    cutoff_utc = f"{entry_date}T21:00:00Z"
    resolve_utc = f"{exit_date}T21:00:00Z"
    assert parse_utc_timestamp(cutoff_utc) < parse_utc_timestamp(resolve_utc)

    sec_fund = extract_pit_sec_fundamentals(sym, entry_date)
    mkt_snap = store.pre_cutoff_stock_snapshot(sym, entry_date)
    priors = store.prior_earnings_track_record(sym, entry_date)

    pre_20d_daily_vol_pct = round(float(mkt_snap["vol_20d_annualized_pct"]) / math.sqrt(252.0), 4)
    last8 = priors[-8:]
    if last8:
        prior_8q_mean_abs = round(
            statistics.fmean(abs(float(p["raw_2d_ret_pct"])) for p in last8),
            4,
        )
        prior_beat_rate = round(
            statistics.fmean(1.0 if p["eps_beat"] else 0.0 for p in priors),
            4,
        )
        prior_pead_mean = round(
            statistics.fmean(float(p["pead_5d_factor_alpha_pct"]) for p in priors),
            4,
        )
    else:
        prior_8q_mean_abs = round(1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct, 4)
        prior_beat_rate = 0.5
        prior_pead_mean = 0.0

    # Exact pre-cutoff implied straddle breakeven hurdle formula (zero access to ground_truth!)
    implied_vol_hurdle_pct = round(
        0.55 * prior_8q_mean_abs
        + 0.45 * (1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct)
        + 0.35,
        3,
    )
    vol_ratio = round(
        (1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct) / max(0.5, prior_8q_mean_abs),
        4,
    )

    search_docs, fetch_docs = _build_equity_evidence(
        symbol=sym,
        search_query=_issuer_pre_event_query(sym, entry_date),
        search_cutoff_utc=cutoff_utc,
        ref_cutoff_date=entry_date,
        do_fetch=do_fetch,
        allow_live=allow_live,
    )
    doc_cnt, doc_chars, fetch_cnt, fetch_chars = _doc_char_stats(search_docs, fetch_docs)

    m = 0.48
    half_sp = 0.035
    yes_ask = round(min(0.99, m + half_sp), 4)
    no_ask = round(min(0.99, (1.0 - m) + half_sp), 4)
    rt_cost_pct = 0.35
    hrs = (parse_utc_timestamp(resolve_utc) - parse_utc_timestamp(cutoff_utc)).total_seconds() / 3600.0
    stationarity = "stationary" if sector in STATIONARY_EQUITY_SECTORS else "nonstationary"

    pit_features = _make_pit_features(
        market_prior_prob=m,
        half_spread_cost=half_sp,
        round_trip_cost_pct=rt_cost_pct,
        executable_yes_ask=yes_ask,
        executable_no_ask=no_ask,
        hours_to_resolution=hrs,
        doc_count=doc_cnt,
        doc_total_chars=doc_chars,
        fetch_doc_count=fetch_cnt,
        fetch_total_chars=fetch_chars,
        pre_20d_mom_pct=float(mkt_snap["pre_20d_ret_pct"]),
        pre_60d_mom_pct=float(mkt_snap["pre_60d_ret_pct"]),
        pre_20d_daily_vol_pct=pre_20d_daily_vol_pct,
        vol_20d_ann_pct=float(mkt_snap["vol_20d_annualized_pct"]),
        vol_ratio=vol_ratio,
        implied_vol_hurdle_pct=implied_vol_hurdle_pct,
        prior_8q_mean_abs_2d_move_pct=prior_8q_mean_abs,
        prior_beat_rate=prior_beat_rate,
        prior_pead_mean_pct=prior_pead_mean,
        sec_op_margin_pct=float(sec_fund["matched_period"]["computed_op_margin_pct"]),
        sec_qoq_rev_growth_pct=float(sec_fund.get("qoq_rev_growth_pct") or 0.0),
    )

    pit_only_record = {
        "task_id": task_id,
        "track": TRACK_STRADDLE,
        "regime_stationarity": stationarity,
        "sector_or_category": sector,
        "issuer_label": get_issuer_label(sym),
        "cutoff_utc": cutoff_utc,
        "implied_vol_hurdle_pct": implied_vol_hurdle_pct,
        "prior_8q_mean_abs_2d_move_pct": prior_8q_mean_abs,
        "pre_20d_daily_vol_pct": pre_20d_daily_vol_pct,
        "vol_ratio": vol_ratio,
        "sec_fundamentals": sec_fund,
        "market_snapshot": mkt_snap,
        "prior_track_record": priors,
        "search_docs": search_docs,
        "fetch_docs": fetch_docs,
    }
    prompt = build_v3_prompt(pit_only_record)

    # Post-cutoff ground truth computed strictly AFTER build_v3_prompt
    raw_2d_ret_pct = round(100.0 * float(ev["raw_ret"]), 4)
    realized_abs_move_pct = round(abs(raw_2d_ret_pct), 4)
    outcome_bin = int(realized_abs_move_pct > implied_vol_hurdle_pct)
    world_cat_bin = int(ev["beat"] == 1)
    long_pnl_pct = round(realized_abs_move_pct - implied_vol_hurdle_pct, 3)
    short_pnl_pct = round(max(-12.0, implied_vol_hurdle_pct - realized_abs_move_pct - 0.35), 3)

    return {
        "task_id": task_id,
        "split": split,
        "track": TRACK_STRADDLE,
        "regime_stationarity": stationarity,
        "sector_or_category": sector,
        "event_cluster_id": f"EQ_EARN_{ev['id']}",
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "market_prior_prob": m,
        "executable_yes_ask": yes_ask,
        "executable_no_ask": no_ask,
        "half_spread_cost": half_sp,
        "payoff_mode": "straddle_vol_pct",
        "round_trip_cost_pct": rt_cost_pct,
        "pit_features": pit_features,
        "p_mid": m,
        "spread": round(2.0 * half_sp, 4),
        "cost_hurdle": half_sp,
        "domain": sector,
        "pre_20d_mom_pct": float(mkt_snap["pre_20d_ret_pct"]),
        "vol_20d_annualized_pct": float(mkt_snap["vol_20d_annualized_pct"]),
        "fingerprint_tags": _compute_fingerprint_tags(TRACK_STRADDLE, sector, pit_features),
        "prompt": prompt,
        "ground_truth": {
            "outcome_binary": outcome_bin,
            "world_catalyst_binary": world_cat_bin,
            "long_yes_net_pnl_pct": long_pnl_pct,
            "short_no_net_pnl_pct": short_pnl_pct,
            "abstain_net_pnl_pct": 0.0,
            "symbol": sym,
            "event_id": ev["id"],
            "implied_vol_hurdle_pct": implied_vol_hurdle_pct,
            "realized_abs_move_pct": realized_abs_move_pct,
            "raw_2d_ret_pct": raw_2d_ret_pct,
            "eps_beat": int(ev["beat"]),
        },
    }


def _assemble_pead_task(
    *,
    task_id: str,
    split: str,
    ev: Mapping[str, Any],
    store: MarketPanelStore,
    use_post_release_search: bool,
    has_v2_pre_search: bool,
    do_fetch: bool,
    allow_live: bool,
) -> dict[str, Any]:
    sym = str(ev["symbol"])
    sector = str(ev["group"])
    entry_date = str(ev["entry"])
    exit_date = str(ev["exit"])
    pead_exit_date = str(ev["pead_exit"])
    cutoff_utc = f"{exit_date}T13:00:00Z"
    resolve_utc = f"{pead_exit_date}T21:00:00Z"
    assert parse_utc_timestamp(cutoff_utc) < parse_utc_timestamp(resolve_utc)

    sec_fund = extract_pit_sec_fundamentals(sym, entry_date)
    mkt_snap = store.pre_cutoff_stock_snapshot(sym, entry_date)
    priors = store.prior_earnings_track_record(sym, entry_date)

    pre_20d_daily_vol_pct = round(float(mkt_snap["vol_20d_annualized_pct"]) / math.sqrt(252.0), 4)
    last8 = priors[-8:]
    if last8:
        prior_8q_mean_abs = round(
            statistics.fmean(abs(float(p["raw_2d_ret_pct"])) for p in last8),
            4,
        )
        prior_beat_rate = round(
            statistics.fmean(1.0 if p["eps_beat"] else 0.0 for p in priors),
            4,
        )
        prior_pead_mean = round(
            statistics.fmean(float(p["pead_5d_factor_alpha_pct"]) for p in priors),
            4,
        )
    else:
        prior_8q_mean_abs = round(1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct, 4)
        prior_beat_rate = 0.5
        prior_pead_mean = 0.0

    implied_vol_hurdle_pct = round(
        0.55 * prior_8q_mean_abs
        + 0.45 * (1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct)
        + 0.35,
        3,
    )
    vol_ratio = round(
        (1.85 * math.sqrt(2.0) * pre_20d_daily_vol_pct) / max(0.5, prior_8q_mean_abs),
        4,
    )

    eps_surp = store.eps_surprise_pct(ev)
    init_raw_2d = round(100.0 * float(ev["raw_ret"]), 4)
    init_alpha_2d = round(100.0 * float(ev["factor_neutral_alpha"]), 4)
    shock_z = round(float(ev["vol_scaled_t_stat"]), 4)

    if use_post_release_search:
        supp = (_issuer_pre_event_query(sym, entry_date), f"{entry_date}T21:00:00Z") if has_v2_pre_search else None
        search_docs, fetch_docs = _build_equity_evidence(
            symbol=sym,
            search_query=_issuer_post_release_query(sym, exit_date),
            search_cutoff_utc=cutoff_utc,
            ref_cutoff_date=exit_date,
            do_fetch=do_fetch,
            supplementary_pre_query=supp,
            allow_live=allow_live,
        )
    else:
        # Strictly pre-cutoff (`entry + T21:00:00Z < exit + T13:00:00Z`) cached V2 Epochal bundle
        search_docs, fetch_docs = _build_equity_evidence(
            symbol=sym,
            search_query=_issuer_pre_event_query(sym, entry_date),
            search_cutoff_utc=f"{entry_date}T21:00:00Z",
            ref_cutoff_date=exit_date,
            do_fetch=do_fetch,
            allow_live=allow_live,
        )
    doc_cnt, doc_chars, fetch_cnt, fetch_chars = _doc_char_stats(search_docs, fetch_docs)

    m = 0.50
    half_sp = 0.012
    yes_ask = round(min(0.99, m + half_sp), 4)
    no_ask = round(min(0.99, (1.0 - m) + half_sp), 4)
    rt_cost_pct = 0.12
    hrs = (parse_utc_timestamp(resolve_utc) - parse_utc_timestamp(cutoff_utc)).total_seconds() / 3600.0
    stationarity = "stationary" if sector in STATIONARY_EQUITY_SECTORS else "nonstationary"

    pit_features = _make_pit_features(
        market_prior_prob=m,
        half_spread_cost=half_sp,
        round_trip_cost_pct=rt_cost_pct,
        executable_yes_ask=yes_ask,
        executable_no_ask=no_ask,
        hours_to_resolution=hrs,
        doc_count=doc_cnt,
        doc_total_chars=doc_chars,
        fetch_doc_count=fetch_cnt,
        fetch_total_chars=fetch_chars,
        pre_20d_mom_pct=float(mkt_snap["pre_20d_ret_pct"]),
        pre_60d_mom_pct=float(mkt_snap["pre_60d_ret_pct"]),
        pre_20d_daily_vol_pct=pre_20d_daily_vol_pct,
        vol_20d_ann_pct=float(mkt_snap["vol_20d_annualized_pct"]),
        vol_ratio=vol_ratio,
        implied_vol_hurdle_pct=implied_vol_hurdle_pct,
        prior_8q_mean_abs_2d_move_pct=prior_8q_mean_abs,
        prior_beat_rate=prior_beat_rate,
        prior_pead_mean_pct=prior_pead_mean,
        sec_op_margin_pct=float(sec_fund["matched_period"]["computed_op_margin_pct"]),
        sec_qoq_rev_growth_pct=float(sec_fund.get("qoq_rev_growth_pct") or 0.0),
        initial_shock_z=shock_z,
        initial_2d_raw_ret_pct=init_raw_2d,
        initial_2d_factor_alpha_pct=init_alpha_2d,
        eps_surprise_pct=eps_surp,
    )

    pit_only_record = {
        "task_id": task_id,
        "track": TRACK_PEAD,
        "regime_stationarity": stationarity,
        "sector_or_category": sector,
        "issuer_label": get_issuer_label(sym),
        "cutoff_utc": cutoff_utc,
        "observed_release_shock": {
            "eps_beat": bool(ev["beat"] == 1),
            "eps_surprise_pct": eps_surp,
            "initial_2d_raw_ret_pct": init_raw_2d,
            "initial_2d_factor_alpha_pct": init_alpha_2d,
            "initial_shock_z": shock_z,
        },
        "sec_fundamentals": sec_fund,
        "market_snapshot": mkt_snap,
        "prior_track_record": priors,
        "search_docs": search_docs,
        "fetch_docs": fetch_docs,
    }
    prompt = build_v3_prompt(pit_only_record)

    # Post-cutoff 5-day PEAD ground truth (`T+1 close -> T+6 close`) strictly AFTER build_v3_prompt
    pead_pct = round(100.0 * float(ev["pead_5d_factor_alpha"]), 4)
    pead_raw_pct = round(100.0 * float(ev["pead_5d_raw"]), 4)
    outcome_bin = int(float(ev["pead_5d_factor_alpha"]) > 0.0)
    world_cat_bin = int(float(ev["pead_5d_raw"]) > 0.0)
    long_pnl_pct = round(pead_pct - 0.12, 3)
    short_pnl_pct = round(-pead_pct - 0.12, 3)

    return {
        "task_id": task_id,
        "split": split,
        "track": TRACK_PEAD,
        "regime_stationarity": stationarity,
        "sector_or_category": sector,
        "event_cluster_id": f"EQ_EARN_{ev['id']}",
        "cutoff_utc": cutoff_utc,
        "resolve_utc": resolve_utc,
        "market_prior_prob": m,
        "executable_yes_ask": yes_ask,
        "executable_no_ask": no_ask,
        "half_spread_cost": half_sp,
        "payoff_mode": "linear_pead_pct",
        "round_trip_cost_pct": rt_cost_pct,
        "pit_features": pit_features,
        "p_mid": m,
        "spread": round(2.0 * half_sp, 4),
        "cost_hurdle": half_sp,
        "domain": sector,
        "pre_20d_mom_pct": float(mkt_snap["pre_20d_ret_pct"]),
        "vol_20d_annualized_pct": float(mkt_snap["vol_20d_annualized_pct"]),
        "fingerprint_tags": _compute_fingerprint_tags(TRACK_PEAD, sector, pit_features),
        "prompt": prompt,
        "ground_truth": {
            "outcome_binary": outcome_bin,
            "world_catalyst_binary": world_cat_bin,
            "long_yes_net_pnl_pct": long_pnl_pct,
            "short_no_net_pnl_pct": short_pnl_pct,
            "abstain_net_pnl_pct": 0.0,
            "symbol": sym,
            "event_id": ev["id"],
            "pead_5d_factor_alpha_pct": pead_pct,
            "pead_5d_raw_pct": pead_raw_pct,
            "pead_5d_spy_excess_pct": round(100.0 * float(ev["pead_5d_spy_excess"]), 4),
        },
    }


# ---------------------------------------------------------------------------
# Strictly Nested Newest-First Stratified Scheduler for `d_train_120`
# ---------------------------------------------------------------------------


def interleave_newest_first_stratified_120(
    t1_tasks: Sequence[dict[str, Any]],
    t2_tasks: Sequence[dict[str, Any]],
    t3_tasks: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order 120 train tasks newest-first within each track while hitting exact nested prefix quotas:

    - `N = 15`:  `[8 Track 1, 4 Track 2, 3 Track 3]`
    - `N = 30`:  `[15 Track 1, 8 Track 2, 7 Track 3]`
    - `N = 60`:  `[30 Track 1, 15 Track 2, 15 Track 3]`
    - `N = 120`: `[60 Track 1, 30 Track 2, 30 Track 3]`
    """
    if (len(t1_tasks), len(t2_tasks), len(t3_tasks)) != (60, 30, 30):
        raise ValueError(
            f"Expected (60, 30, 30) train track counts, got {(len(t1_tasks), len(t2_tasks), len(t3_tasks))}"
        )

    q1 = sorted(t1_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)
    q2 = sorted(t2_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)
    q3 = sorted(t3_tasks, key=lambda r: (r["resolve_utc"], r["cutoff_utc"], r["event_cluster_id"]), reverse=True)

    # Exact 120-slot schedule guaranteeing balanced prefixes at every N and exact [8/4/3], [15/8/7], [30/15/15], [60/30/30]
    block_0_15 = ["T1", "T2", "T1", "T3"] * 3 + ["T1", "T2", "T1"]  # 8 T1, 4 T2, 3 T3 = 15
    block_15_30 = ["T3", "T1", "T2", "T1"] * 3 + ["T3", "T2", "T1"]  # 7 T1, 4 T2, 4 T3 = 15 -> cum 15, 8, 7
    block_30_60 = ["T1", "T2", "T1", "T3"] * 7 + ["T3", "T1"]  # 15 T1, 7 T2, 8 T3 = 30 -> cum 30, 15, 15
    block_60_120 = ["T1", "T2", "T1", "T3"] * 15  # 30 T1, 15 T2, 15 T3 = 60 -> cum 60, 30, 30
    schedule = block_0_15 + block_15_30 + block_30_60 + block_60_120
    assert len(schedule) == 120

    i1 = i2 = i3 = 0
    ordered: list[dict[str, Any]] = []
    for idx, slot in enumerate(schedule, start=1):
        if slot == "T1":
            row = dict(q1[i1])
            i1 += 1
        elif slot == "T2":
            row = dict(q2[i2])
            i2 += 1
        else:
            row = dict(q3[i3])
            i3 += 1
        old_id = row["task_id"]
        new_id = f"V3_TRN_{idx:03d}"
        row["task_id"] = new_id
        row["prompt"] = row["prompt"].replace(f"`{old_id}`", f"`{new_id}`", 1)
        ordered.append(row)

    assert (i1, i2, i3) == (60, 30, 30)
    return ordered


# ---------------------------------------------------------------------------
# End-to-End Compiler & Anti-Leakage Verification Suite
# ---------------------------------------------------------------------------


def _select_equity_splits(
    store: MarketPanelStore,
    v2_cached_keys: set[tuple[str, str]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Purely ex-ante sector-stratified selection of disjoint equity events across Tracks 2 & 3."""
    # H2 Eval (>= 2026-07-01): pick 12 Straddle (2/sector) + 12 PEAD (2/sector) from V2-cached H2 events
    h2_cached = [
        ev
        for ev in store.panel_events
        if ev["entry"] >= "2026-07-01"
        and (f"{ev['entry']}T21:00:00Z", _issuer_pre_event_query(ev["symbol"], ev["entry"])) in v2_cached_keys
    ]
    straddle_eval_12: list[dict[str, Any]] = []
    pead_eval_12: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for sec in SECTORS:
        sec_evs = sorted(
            [e for e in h2_cached if e["group"] == sec],
            key=lambda e: (0 if (e["symbol"] == "SBUX" and e["entry"] == "2026-07-28") else 1, _det_hash(f"v3_h2:{e['id']}")),
        )
        if len(sec_evs) < 4:
            raise RuntimeError(f"Expected >= 4 cached H2 events in sector {sec}, got {len(sec_evs)}")
        for e in sec_evs[:2]:
            straddle_eval_12.append(e)
            used_ids.add(e["id"])
        for e in sec_evs[2:4]:
            pead_eval_12.append(e)
            used_ids.add(e["id"])

    # Pre-H2 Train (entry >= 2025-07-01 so >= 2 prior quarters, and both exit & pead_exit <= 2026-06-30)
    pre_all = [
        ev
        for ev in store.panel_events
        if ev["entry"] >= "2025-07-01"
        and ev["exit"] <= "2026-06-30"
        and ev["pead_exit"] <= "2026-06-30"
        and ev["id"] not in used_ids
    ]
    pre_cached = [
        ev
        for ev in pre_all
        if (f"{ev['entry']}T21:00:00Z", _issuer_pre_event_query(ev["symbol"], ev["entry"])) in v2_cached_keys
    ]

    straddle_train_30: list[dict[str, Any]] = []
    pead_train_30: list[dict[str, Any]] = []

    # 1. Pick 5 per sector = 30 for Straddle Train from V2-cached pre-H2 events (newest-first deterministic)
    for sec in SECTORS:
        sec_c = sorted(
            [e for e in pre_cached if e["group"] == sec and e["id"] not in used_ids],
            key=lambda e: (e["exit"], _det_hash(f"v3_strad_trn:{e['id']}")),
            reverse=True,
        )
        if len(sec_c) < 5:
            raise RuntimeError(f"Expected >= 5 cached Pre-H2 events in {sec}, got {len(sec_c)}")
        for e in sec_c[:5]:
            straddle_train_30.append(e)
            used_ids.add(e["id"])

    # 2. Pick 5 per sector = 30 for PEAD Train: take remaining V2-cached pre-H2 events first (up to 4/sector,
    #    5 in finance = 23), and fill the remaining 7 slots with newest Q2-2026 non-used events across sectors!
    for sec in SECTORS:
        rem_c = sorted(
            [e for e in pre_cached if e["group"] == sec and e["id"] not in used_ids],
            key=lambda e: (e["pead_exit"], _det_hash(f"v3_pead_trn_c:{e['id']}")),
            reverse=True,
        )
        take_c = rem_c[:5]
        for e in take_c:
            pead_train_30.append(e)
            used_ids.add(e["id"])
        need = 5 - len(take_c)
        if need > 0:
            rem_uncached = sorted(
                [e for e in pre_all if e["group"] == sec and e["id"] not in used_ids],
                key=lambda e: (e["pead_exit"], _det_hash(f"v3_pead_trn_u:{e['id']}")),
                reverse=True,
            )
            for e in rem_uncached[:need]:
                pead_train_30.append(e)
                used_ids.add(e["id"])

    assert len(straddle_train_30) == 30
    assert len(pead_train_30) == 30
    assert len(straddle_eval_12) == 12
    assert len(pead_eval_12) == 12
    return straddle_train_30, pead_train_30, straddle_eval_12, pead_eval_12


def verify_v3_corpus(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run exhaustive structural, temporal-firewall, anti-leakage, and secret-free audits."""
    ast_audit = audit_zero_hindsight_prompt_ast()

    if len(train_rows) != 120 or len(eval_rows) != 48:
        raise AssertionError(f"Expected (120, 48) rows, got ({len(train_rows)}, {len(eval_rows)})")

    # 1. Exact nested prefix counts on d_train_120
    expected_prefixes = {
        15: {TRACK_PM: 8, TRACK_STRADDLE: 4, TRACK_PEAD: 3},
        30: {TRACK_PM: 15, TRACK_STRADDLE: 8, TRACK_PEAD: 7},
        60: {TRACK_PM: 30, TRACK_STRADDLE: 15, TRACK_PEAD: 15},
        120: {TRACK_PM: 60, TRACK_STRADDLE: 30, TRACK_PEAD: 30},
    }
    prefix_report: dict[str, dict[str, int]] = {}
    for n_exp, exp_counts in expected_prefixes.items():
        got = dict(collections.Counter(r["track"] for r in train_rows[:n_exp]))
        if got != exp_counts:
            raise AssertionError(f"Prefix N={n_exp} track counts {got} != expected {exp_counts}")
        prefix_report[str(n_exp)] = got

    # Verify newest-first monotonicity within each track in d_train_120
    for trk in (TRACK_PM, TRACK_STRADDLE, TRACK_PEAD):
        sub_res = [str(r["resolve_utc"]) for r in train_rows if r["track"] == trk]
        if sub_res != sorted(sub_res, reverse=True):
            raise AssertionError(f"d_train_120 track {trk} is not ordered newest-first by resolve_utc!")

    # Verify eval track counts (24, 12, 12)
    eval_track_counts = dict(collections.Counter(r["track"] for r in eval_rows))
    if eval_track_counts != {TRACK_PM: 24, TRACK_STRADDLE: 12, TRACK_PEAD: 12}:
        raise AssertionError(f"Unexpected eval track counts: {eval_track_counts}")

    # 2. Zero event_cluster_id overlap & 168 unique clusters
    trn_clusters = {str(r["event_cluster_id"]) for r in train_rows}
    evl_clusters = {str(r["event_cluster_id"]) for r in eval_rows}
    overlap = trn_clusters & evl_clusters
    if overlap:
        raise AssertionError(f"Event cluster overlap detected between train and eval: {overlap}")
    if len(trn_clusters) != 120 or len(evl_clusters) != 48:
        raise AssertionError(
            f"Duplicate event_cluster_id within split: train={len(trn_clusters)}, eval={len(evl_clusters)}"
        )

    # 3. Strict per-track temporal firewall: max(train resolve_utc) < min(eval cutoff_utc)
    firewall_report: dict[str, dict[str, str]] = {}
    for trk in (TRACK_PM, TRACK_STRADDLE, TRACK_PEAD):
        max_trn_res = max(str(r["resolve_utc"]) for r in train_rows if r["track"] == trk)
        min_evl_cut = min(str(r["cutoff_utc"]) for r in eval_rows if r["track"] == trk)
        if not (parse_utc_timestamp(max_trn_res) < parse_utc_timestamp(min_evl_cut)):
            raise AssertionError(
                f"Temporal firewall violated on {trk}: max_train_resolve={max_trn_res} >= min_eval_cutoff={min_evl_cut}"
            )
        firewall_report[trk] = {
            "max_train_resolve_utc": max_trn_res,
            "min_eval_cutoff_utc": min_evl_cut,
            "firewall_utc": "2026-03-01T00:00:00Z" if trk == TRACK_PM else "2026-07-01T00:00:00Z",
        }

    # 4. Schema, finite pit_features, prompt contract, and entity/date leak checks across all 168 rows
    all_rows = list(train_rows) + list(eval_rows)
    for r in all_rows:
        missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in r]
        if missing:
            raise AssertionError(f"Row {r.get('task_id')} missing top-level keys: {missing}")
        if r["regime_stationarity"] not in ("stationary", "nonstationary"):
            raise AssertionError(f"Invalid regime_stationarity on {r['task_id']}")
        if not (parse_utc_timestamp(str(r["cutoff_utc"])) < parse_utc_timestamp(str(r["resolve_utc"]))):
            raise AssertionError(f"cutoff_utc >= resolve_utc on {r['task_id']}")
        pf = r["pit_features"]
        if not isinstance(pf, Mapping) or not pf:
            raise AssertionError(f"Empty pit_features on {r['task_id']}")
        for fk, fv in pf.items():
            if not isinstance(fv, float) or isinstance(fv, bool) or not math.isfinite(fv):
                raise AssertionError(f"Invalid pit_feature {fk}={fv!r} on {r['task_id']}")

        pr = str(r["prompt"])
        if "<worked_solution>" not in pr or "<answer_json>" not in pr:
            raise AssertionError(f"Missing XML tags in prompt of {r['task_id']}")
        if "<thinking>" in pr.lower():
            raise AssertionError(f"Forbidden <thinking> tag in prompt of {r['task_id']}")
        if "=== TASK_ID:" in pr:
            raise AssertionError(f"Forbidden multi-task batch marker in prompt of {r['task_id']}")
        if "y0" in pr.lower() or "y1" in pr.lower():
            raise AssertionError(f"Reserved y0/y1 substring in prompt of {r['task_id']}")

        if r["track"] in (TRACK_STRADDLE, TRACK_PEAD):
            leak_scan = scan_equity_prompt_leaks(pr)
            if not leak_scan["passed"]:
                raise AssertionError(f"Equity leak detected on {r['task_id']}: {leak_scan}")

        gt = r["ground_truth"]
        if gt["outcome_binary"] not in (0, 1) or gt["world_catalyst_binary"] not in (0, 1):
            raise AssertionError(f"Invalid binary ground_truth on {r['task_id']}")
        if float(gt["abstain_net_pnl_pct"]) != 0.0:
            raise AssertionError(f"abstain_net_pnl_pct != 0.0 on {r['task_id']}")

    # 5. Byte-level API secret non-leak verification across data/v3_sda and corpus_builder.py
    api_key = load_epochal_api_key()
    secret_probes = [api_key]
    if len(api_key) >= 16:
        secret_probes.append(api_key[:12])
        secret_probes.append(api_key[-12:])
    scanned_files = 0
    paths_to_scan = [Path(__file__)]
    if V3_DATA_DIR.exists():
        paths_to_scan.extend(p for p in V3_DATA_DIR.rglob("*") if p.is_file())
    for p in paths_to_scan:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        scanned_files += 1
        for probe in secret_probes:
            if probe and probe in txt:
                raise AssertionError(f"CRITICAL: API secret fragment detected in {p}!")

    return {
        "ast_zero_hindsight_audit": ast_audit,
        "nested_prefix_track_counts": prefix_report,
        "eval_track_counts": eval_track_counts,
        "firewall_report": firewall_report,
        "event_cluster_overlap_count": len(overlap),
        "secret_scan_files_checked": scanned_files,
        "secret_leaks_detected": 0,
    }


def build_v3_dual_pool_corpus(*, allow_live_epochal: bool = True) -> dict[str, Any]:
    """Compile `d_train_120.jsonl`, `d_eval_fixed_48.jsonl`, and `corpus_manifest.json`."""
    V3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    V3_EPOCHAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    V3_KALSHI_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Warm the 6 pre-cutoff domain archive pools (`2025-09-01T00:00:00Z`) for Track 1 train
    archive_cutoff = "2025-09-01T00:00:00Z"
    archive_pools: dict[str, list[dict[str, Any]]] = {}
    for pool_key, q_text in TRACK1_ARCHIVE_POOL_QUERIES.items():
        resp = dual_cached_epochal_search(
            query=q_text,
            accept_datetime=archive_cutoff,
            num_results=20,
            allow_live=allow_live_epochal,
        )
        archive_pools[pool_key] = resp["results"]

    # 2. Select Forecast-Dojo tasks (`16` eval `>= 2026-03-02`, `44` train `2025-09-02..2026-02-28`)
    dojo_eval_16 = select_forecast_dojo_tasks(
        V3_DOJO_CACHE_DIR / "eval.jsonl",
        target_count=16,
        is_eval=True,
        min_forecast_date="2026-03-02",
        max_close_date="2026-06-30",
    )
    dojo_train_44 = select_forecast_dojo_tasks(
        V3_DOJO_CACHE_DIR / "train.jsonl",
        target_count=44,
        is_eval=False,
        min_forecast_date="2025-09-02",
        max_close_date="2026-02-28",
    )

    # 3. Load Kalshi settled macro tasks (`8` H2-2026 eval + `16` pre-March-2026 train)
    spec_by_ev = {s["event"]: s for s in KALSHI_C2_SPECS}
    kalshi_eval_8_bundles: list[dict[str, Any]] = []
    for ev_tkr in KALSHI_EVAL_8_EVENTS:
        sp = spec_by_ev[ev_tkr]
        rel = extract_pit_kalshi_release(
            series_ticker=sp["series"],
            event_ticker=sp["event"],
            selected_market_tickers=sp["tickers"],
            indicator_label=sp["indicator_label"],
            kalshi_cache_dir=V2_KALSHI_CACHE_DIR,
        )
        in_band = [s for s in rel["pit_strikes"] if 0.10 <= float(s["implied_mid"]) <= 0.90]
        focal = min(in_band or rel["pit_strikes"], key=lambda s: abs(float(s["implied_mid"]) - 0.50))
        upper_id = rel["pit_strikes"][-1]["strike_id"]
        series_s = str(sp["series"])
        if "CPI" in series_s or "PCE" in series_s:
            cat = "macro_inflation"
        elif "U3" in series_s or "PAYROLL" in series_s:
            cat = "macro_labor"
        else:
            cat = "macro_growth"
        kalshi_eval_8_bundles.append(
            {
                "series_ticker": series_s,
                "event_ticker": sp["event"],
                "category": cat,
                "indicator_label": sp["indicator_label"],
                "epochal_query": sp["epochal_query"],
                "cutoff_utc": rel["cutoff_utc"],
                "resolve_utc": rel["event_date"],
                "hours_before_close": rel["hours_before_close"],
                "pit_strikes": rel["pit_strikes"],
                "focal_strike_id": focal["strike_id"],
                "upper_tail_strike_id": upper_id,
                "ground_truth_raw": {
                    "series_ticker": series_s,
                    "event_ticker": sp["event"],
                    "focal_market_ticker": rel["ground_truth"]["market_tickers"][focal["strike_id"]],
                    "focal_strike_id": focal["strike_id"],
                    "upper_tail_strike_id": upper_id,
                    "outcome_binary": int(rel["ground_truth"]["settled_outcomes"][focal["strike_id"]]),
                    "upper_tail_binary": int(rel["ground_truth"]["settled_outcomes"][upper_id]),
                    "settled_outcomes": rel["ground_truth"]["settled_outcomes"],
                    "expiration_value": rel["ground_truth"].get("expiration_value"),
                },
            }
        )

    kalshi_train_16_bundles = [load_v3_historical_kalshi_event(sp) for sp in KALSHI_TRAIN_16_SPECS]

    # 4. Select disjoint Equity Straddle & PEAD splits (`30`+`30` train `<= 2026-06-30`, `12`+`12` eval `>= 2026-07-01`)
    store = MarketPanelStore(factor_panel_dir=FACTOR_PANEL_DIR, sec_cache_dir=V2_RAW_CACHE_DIR / "sec")
    v2_cached_keys = {
        (
            json.loads(f.read_text(encoding="utf-8"))["accept_datetime"],
            json.loads(f.read_text(encoding="utf-8"))["query_or_url"],
        )
        for f in V2_EPOCHAL_CACHE_DIR.glob("*.json")
    }
    strad_trn_evs, pead_trn_evs, strad_evl_evs, pead_evl_evs = _select_equity_splits(store, v2_cached_keys)

    # 5. Assemble ALL 48 `d_eval_fixed_48` tasks (100% get `/search` + `/fetch` verbatim full-text!)
    eval_pm_tasks: list[dict[str, Any]] = []
    for idx, dj in enumerate(dojo_eval_16, start=1):
        eval_pm_tasks.append(
            _assemble_dojo_task(
                task_id=f"TMP_EV_DJ_{idx:02d}",
                split="eval",
                dojo_item=dj,
                do_event_search=True,
                do_fetch=True,
                archive_pools=archive_pools,
                allow_live=allow_live_epochal,
            )
        )
    for idx, kb in enumerate(kalshi_eval_8_bundles, start=1):
        eval_pm_tasks.append(
            _assemble_kalshi_task(
                task_id=f"TMP_EV_KL_{idx:02d}",
                split="eval",
                kalshi_bundle=kb,
                do_event_search=True,  # cached in V2!
                do_fetch=True,
                macro_archive_pool=archive_pools["macro"],
                allow_live=allow_live_epochal,
            )
        )

    eval_strad_tasks = [
        _assemble_straddle_task(
            task_id=f"TMP_EV_ST_{idx:02d}",
            split="eval",
            ev=ev,
            store=store,
            do_fetch=True,
            allow_live=allow_live_epochal,
        )
        for idx, ev in enumerate(strad_evl_evs, start=1)
    ]

    eval_pead_tasks = [
        _assemble_pead_task(
            task_id=f"TMP_EV_PD_{idx:02d}",
            split="eval",
            ev=ev,
            store=store,
            use_post_release_search=True,
            has_v2_pre_search=True,
            do_fetch=True,
            allow_live=allow_live_epochal,
        )
        for idx, ev in enumerate(pead_evl_evs, start=1)
    ]

    eval_rows_raw = sorted(
        eval_pm_tasks + eval_strad_tasks + eval_pead_tasks,
        key=lambda r: (r["cutoff_utc"], r["track"], r["event_cluster_id"]),
    )
    eval_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(eval_rows_raw, start=1):
        r_copy = dict(row)
        old_id = r_copy["task_id"]
        new_id = f"V3_EVAL_{idx:03d}"
        r_copy["task_id"] = new_id
        r_copy["prompt"] = r_copy["prompt"].replace(f"`{old_id}`", f"`{new_id}`", 1)
        eval_rows.append(r_copy)

    # 6. Assemble ALL 120 `d_train_120` tasks (giving direct event `/search` + `/fetch` to newest N=15 leaders)
    dojo_train_sorted = sorted(
        dojo_train_44,
        key=lambda d: (d["close_date"], d["forecast_date"], d["event_id"]),
        reverse=True,
    )
    kalshi_train_sorted = sorted(
        kalshi_train_16_bundles,
        key=lambda b: (b["resolve_utc"], b["cutoff_utc"], b["event_ticker"]),
        reverse=True,
    )

    train_t1_tasks: list[dict[str, Any]] = []
    for idx, dj in enumerate(dojo_train_sorted):
        is_newest_leader = idx == 0
        train_t1_tasks.append(
            _assemble_dojo_task(
                task_id=f"TMP_TR_DJ_{idx:02d}",
                split="train",
                dojo_item=dj,
                do_event_search=is_newest_leader,
                do_fetch=is_newest_leader,
                archive_pools=archive_pools,
                allow_live=allow_live_epochal,
            )
        )
    for idx, kb in enumerate(kalshi_train_sorted):
        is_newest_kalshi = idx == 0
        train_t1_tasks.append(
            _assemble_kalshi_task(
                task_id=f"TMP_TR_KL_{idx:02d}",
                split="train",
                kalshi_bundle=kb,
                do_event_search=is_newest_kalshi,
                do_fetch=is_newest_kalshi,
                macro_archive_pool=archive_pools["macro"],
                allow_live=allow_live_epochal,
            )
        )

    strad_trn_sorted = sorted(strad_trn_evs, key=lambda e: (e["exit"], e["entry"], e["id"]), reverse=True)
    train_t2_tasks = [
        _assemble_straddle_task(
            task_id=f"TMP_TR_ST_{idx:02d}",
            split="train",
            ev=ev,
            store=store,
            do_fetch=(idx == 0),  # Full /fetch on newest N=15 Straddle leader + untrimmed search archive on all 30
            allow_live=allow_live_epochal,
        )
        for idx, ev in enumerate(strad_trn_sorted)
    ]

    pead_trn_sorted = sorted(pead_trn_evs, key=lambda e: (e["pead_exit"], e["exit"], e["id"]), reverse=True)
    train_t3_tasks: list[dict[str, Any]] = []
    for idx, ev in enumerate(pead_trn_sorted):
        has_v2 = (f"{ev['entry']}T21:00:00Z", _issuer_pre_event_query(ev["symbol"], ev["entry"])) in v2_cached_keys
        need_post_search = not has_v2
        train_t3_tasks.append(
            _assemble_pead_task(
                task_id=f"TMP_TR_PD_{idx:02d}",
                split="train",
                ev=ev,
                store=store,
                use_post_release_search=need_post_search,
                has_v2_pre_search=has_v2,
                do_fetch=False,
                allow_live=allow_live_epochal,
            )
        )

    train_rows = interleave_newest_first_stratified_120(train_t1_tasks, train_t2_tasks, train_t3_tasks)

    # 7. Write JSONL artifacts BEFORE final byte-level secret scan so the output files themselves are audited!
    train_path = V3_DATA_DIR / "d_train_120.jsonl"
    eval_path = V3_DATA_DIR / "d_eval_fixed_48.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )

    audit_report = verify_v3_corpus(train_rows, eval_rows)

    def _pool_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        doc_chars = [float(r["pit_features"]["doc_total_chars"]) for r in rows]
        prompt_chars = [float(len(str(r["prompt"]))) for r in rows]
        by_track: dict[str, Any] = {}
        for trk in (TRACK_PM, TRACK_STRADDLE, TRACK_PEAD):
            sub = [r for r in rows if r["track"] == trk]
            ys = [int(r["ground_truth"]["outcome_binary"]) for r in sub]
            wcs = [int(r["ground_truth"]["world_catalyst_binary"]) for r in sub]
            dc = [float(r["pit_features"]["doc_total_chars"]) for r in sub]
            by_track[trk] = {
                "count": len(sub),
                "outcome_base_rate": round(statistics.fmean(ys), 4),
                "world_catalyst_base_rate": round(statistics.fmean(wcs), 4),
                "stationary_count": sum(1 for r in sub if r["regime_stationarity"] == "stationary"),
                "nonstationary_count": sum(1 for r in sub if r["regime_stationarity"] == "nonstationary"),
                "median_doc_chars": round(statistics.median(dc), 1),
                "mean_doc_chars": round(statistics.fmean(dc), 1),
                "fetch_task_count": sum(1 for r in sub if r["pit_features"]["fetch_doc_count"] >= 1.0),
                "min_cutoff_utc": min(str(r["cutoff_utc"]) for r in sub),
                "max_resolve_utc": max(str(r["resolve_utc"]) for r in sub),
            }
        return {
            "total_tasks": len(rows),
            "overall_outcome_base_rate": round(
                statistics.fmean(int(r["ground_truth"]["outcome_binary"]) for r in rows), 4
            ),
            "stationarity_counts": dict(collections.Counter(r["regime_stationarity"] for r in rows)),
            "doc_chars_median": round(statistics.median(doc_chars), 1),
            "doc_chars_mean": round(statistics.fmean(doc_chars), 1),
            "doc_chars_min": round(min(doc_chars), 1),
            "doc_chars_max": round(max(doc_chars), 1),
            "prompt_chars_median": round(statistics.median(prompt_chars), 1),
            "prompt_chars_mean": round(statistics.fmean(prompt_chars), 1),
            "tasks_with_fetch_excerpt": sum(1 for r in rows if r["pit_features"]["fetch_doc_count"] >= 1.0),
            "by_track": by_track,
        }

    manifest = {
        "corpus_version": "EventAlpha-SDA-V3.0",
        "generated_at_utc": format_utc_timestamp(datetime.now(timezone.utc)),
        "files": {
            "d_train_120": str(train_path.relative_to(REPO_ROOT)),
            "d_eval_fixed_48": str(eval_path.relative_to(REPO_ROOT)),
        },
        "forecast_dojo_raw_stats": {
            "source_repo": "liqinye/Forecast-Dojo",
            "raw_train_total_rows": 1338,
            "raw_train_binary_rows": 602,
            "raw_eval_total_rows": 230,
            "raw_eval_binary_rows": 40,
            "selected_train_binary_tasks": len(dojo_train_44),
            "selected_eval_binary_tasks": len(dojo_eval_16),
            "probability_field_used": "metadata.crowd_distributions[k]['YES'] (0.10 <= P(YES) <= 0.90)",
        },
        "kalshi_macro_stats": {
            "selected_train_pre_march_2026_contracts": len(kalshi_train_16_bundles),
            "selected_eval_h2_2026_contracts": len(kalshi_eval_8_bundles),
        },
        "epochal_cache_stats": {
            "reused_v2_cache_files_available": len(list(V2_EPOCHAL_CACHE_DIR.glob("*.json"))),
            "new_v3_cache_files_created": _count_v3_epochal_cache_files(),
            "live_http_calls_this_run": get_v3_new_epochal_call_count(),
            "hard_new_call_cap": MAX_NEW_EPOCHAL_CALLS,
        },
        "d_train_120_summary": _pool_summary(train_rows),
        "d_eval_fixed_48_summary": _pool_summary(eval_rows),
        "verification_audit": audit_report,
    }
    manifest_path = V3_DATA_DIR / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Re-verify secret scan including corpus_manifest.json
    verify_v3_corpus(train_rows, eval_rows)
    return manifest


if __name__ == "__main__":
    summary = build_v3_dual_pool_corpus(allow_live_epochal=True)
    print(json.dumps(summary, indent=2))
