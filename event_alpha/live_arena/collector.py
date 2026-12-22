"""Live Prospective Arena Collector & Pre-Registration Sealer for EventAlpha-CL.

Connects to Polymarket Gamma API, Polymarket CLOB Orderbook API, Kalshi Public API,
and Epochal Live Search (strictly <= 10 calls, < $0.05) to freeze a prospective
cohort of 25 to 35 high-liquidity macroeconomics, Fed interest rate, inflation/CPI/GDP,
corporate earnings/M&A/credit/tech product release, and public policy markets resolving
strictly after `2026-12-22T00:00:00Z`.

Outputs:
- `prospective_cohort_2026_12_21.jsonl`
- `precommitted_baseline_forecasts.jsonl`
- `pre_registration_manifest.json` (with UTC freeze timestamp, per-item SHA-256 hashes,
  Merkle root digest, liquidity summary, and pre-committed baseline digests)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from event_alpha.live_arena.time_portal_gateway import (
    format_utc_timestamp,
    load_epochal_api_key,
    parse_utc_timestamp,
)

POLYMARKET_GAMMA_BASE = "https://gamma-api.polymarket.com"
POLYMARKET_CLOB_BASE = "https://clob.polymarket.com"
KALSHI_API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
EPOCHAL_SEARCH_URL = "https://api.epochal.com/v1/search"

MIN_RESOLUTION_CUTOFF_UTC = "2026-12-22T00:00:00Z"
MAX_PREFERRED_RESOLUTION_UTC = "2028-03-01T00:00:00Z"
SHRINKAGE_LAMBDA = 0.15

POLYMARKET_DISCOVERY_TAGS = (
    "economy",
    "fed",
    "fed-rates",
    "inflation",
    "gdp",
    "tariffs",
    "finance",
    "business",
    "earnings",
    "tech",
    "ai",
)

KALSHI_MACRO_SERIES = (
    "KXFEDDECISION",
    "KXFED",
    "KXCPI",
    "KXCPICORE",
    "KXGDP",
    "KXPAYROLLS",
    "KXUNRATE",
    "KXPCECORE",
    "KXAGICO",
)

# Strict exclusion regexes: zero sports, zero crypto price ticks/tokens, zero pop-culture fluff
SPORTS_EXCLUDE_RE = re.compile(
    r"\b("
    r"nba|nfl|nhl|mlb|ncaa|mls|wnba|premier league|epl|la liga|serie a|bundesliga|"
    r"uefa|champions league|europa league|world cup|fifa|super bowl|stanley cup|"
    r"world series|grand prix|formula 1|f1|ufc|mma|boxing|wimbledon|pga|masters|"
    r"playoffs?|championship|quarterback|mvp|touchdown|rebounds|assists|goals|"
    r"ballon d'or|heisman|spread:|o/u|over/under"
    r")\b|\bvs\.?\s",
    re.IGNORECASE,
)

CRYPTO_EXCLUDE_RE = re.compile(
    r"\b("
    r"bitcoin|btc|ethereum|eth|solana|sol|xrp|ripple|dogecoin|doge|cardano|ada|"
    r"bnb|tether|usdt|usdc|satoshi|memecoin|altcoin|airdrop|token launch|"
    r"launch a token|fdv|hyperliquid|binance|coinbase|metamask|opensea|uniswap|"
    r"polymarket token|variational|crypto|blockchain|defi|nft|fear\s*&\s*greed"
    r")\b",
    re.IGNORECASE,
)

ENTERTAINMENT_OR_NOISE_EXCLUDE_RE = re.compile(
    r"\b("
    r"movie|box office|avengers|marvel|monica rambeau|star wars|oscar|academy award|"
    r"grammy|emmy|golden globe|spotify|billboard|youtube|mrbeast|tiktok|twitch|"
    r"tweets?|post \d+|elon musk post|gta|grand theft auto|minecraft|fortnite|"
    r"mars\b|moon\b|alien|ufo|p vs np|collatz|hodge|riemann|millennium prize|"
    r"factoring algorithm|nuclear fusion|trillionaire|nick fuentes|pope|royal|"
    r"celebrity|divorce|wedding|baby|pandemic|weather|hurricane|snowfall|temperature"
    r")\b",
    re.IGNORECASE,
)

PARTISAN_ELECTION_EXCLUDE_RE = re.compile(
    r"\b("
    r"2028 us presidential|2028 democratic|2028 republican|presidential nomination|"
    r"presidential election|parliamentary election|mayor of|governor of|"
    r"next prime minister"
    r")\b",
    re.IGNORECASE,
)

DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "fed_monetary_policy",
        re.compile(
            r"\b(fed\b|federal reserve|fomc|fed funds|interest rates?|rate cuts?|rate hikes?|bps|central bank|ecb|bank of japan|bank of england)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "inflation_cpi",
        re.compile(
            r"\b(cpi\b|core cpi|inflation|pce\b|core pce|ppi\b|consumer price index|producer price)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gdp_macro",
        re.compile(
            r"\b(gdp\b|real gdp|economic growth|recession|nonfarm payrolls?|unemployment rate|jobless)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "corporate_earnings_ma_credit",
        re.compile(
            r"\b(earnings|eps\b|revenue|acquired|acquihired|acquisition|merger|m&a|ipo\b|bankruptcy|default before|largest company|market cap|jensen huang|ceo\b|nvidia|apple|microsoft|coreweave|crusoe|cohere|figure ai|thinking machines|perplexity|openai|anthropic)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tech_ai_compute",
        re.compile(
            r"\b(h100|h200|b200|b300|gpu|rental price|best ai model|ai model|agi\b|frontier model|compute)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "public_policy_tariffs",
        re.compile(
            r"\b(tariffs?|duty rate|section 338|trade deals?|sanctions?|strait of hormuz|ceasefire|out as president|government shutdown|debt ceiling|supreme court|scotus|aluminum duty)\b",
            re.IGNORECASE,
        ),
    ),
)


def classify_market_domain(text: str, extra_hint: str = "") -> str | None:
    """Classify a market into one of the 6 benchmark domains or return None if out of scope."""
    combined = f"{text} {extra_hint}".strip()
    if SPORTS_EXCLUDE_RE.search(combined):
        return None
    if CRYPTO_EXCLUDE_RE.search(combined):
        return None
    if ENTERTAINMENT_OR_NOISE_EXCLUDE_RE.search(combined):
        return None
    if PARTISAN_ELECTION_EXCLUDE_RE.search(combined):
        return None

    # Disambiguate AI model / GPU compute rental before broad corporate match
    if DOMAIN_PATTERNS[4][1].search(combined) and re.search(
        r"\b(h100|h200|b200|b300|rental price|best ai model|achieve agi)\b",
        combined,
        re.IGNORECASE,
    ):
        return "tech_ai_compute"

    for domain_name, pattern in DOMAIN_PATTERNS:
        if pattern.search(combined):
            return domain_name
    return None


def http_get_json(
    url: str,
    *,
    timeout: float = 20.0,
    max_retries: int = 4,
    base_backoff: float = 0.7,
) -> Any:
    """Fetch JSON over HTTPS with polite backoff on HTTP 429 / 5xx."""
    headers = {
        "User-Agent": "EventAlphaBench-LiveCollector/1.0",
        "Accept": "application/json",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After")
                wait_s = (
                    float(retry_after)
                    if (retry_after and retry_after.isdigit())
                    else base_backoff * (2**attempt)
                )
                time.sleep(min(wait_s, 8.0))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(base_backoff * (2**attempt))
                continue
            raise
    raise RuntimeError(f"GET {url} failed after {max_retries} attempts: {last_err}")


def walk_orderbook_usd(
    levels: list[dict[str, float]],
    target_usd: float,
    *,
    side: str = "buy_yes",
) -> dict[str, Any]:
    """Walk sorted orderbook levels for a given USD notional budget.

    - For `side == "buy_yes"`: `levels` are YES asks sorted ascending by `price`.
      Each share costs `price` USD and pays `$1.00` if YES resolves.
    - For `side == "buy_no"`: `levels` are YES bids sorted descending by `price`.
      Taking the NO side against a resting YES bid at `p_bid` costs `no_price = 1.0 - p_bid`
      USD per share and pays `$1.00` if NO resolves.
    """
    if target_usd <= 0:
        raise ValueError("target_usd must be positive")
    if side not in ("buy_yes", "buy_no"):
        raise ValueError("side must be 'buy_yes' or 'buy_no'")

    remaining_usd = float(target_usd)
    filled_usd = 0.0
    filled_shares = 0.0
    levels_consumed = 0

    for lvl in levels:
        raw_price = float(lvl["price"])
        size = float(lvl["size"])
        if size <= 0:
            continue
        exec_price = raw_price if side == "buy_yes" else (1.0 - raw_price)
        if not (0.0 < exec_price < 1.0):
            continue

        max_level_usd = exec_price * size
        take_usd = min(remaining_usd, max_level_usd)
        if take_usd <= 1e-12:
            break
        take_shares = take_usd / exec_price
        filled_usd += take_usd
        filled_shares += take_shares
        remaining_usd -= take_usd
        levels_consumed += 1
        if remaining_usd <= 1e-9:
            remaining_usd = 0.0
            break

    vwap = round(filled_usd / filled_shares, 6) if filled_shares > 0 else None
    fill_ratio = round(min(1.0, filled_usd / target_usd), 6)

    result: dict[str, Any] = {
        "target_usd": round(target_usd, 2),
        "filled_usd": round(filled_usd, 2),
        "unfilled_usd": round(max(0.0, target_usd - filled_usd), 2),
        "filled_shares": round(filled_shares, 6),
        "vwap_price": vwap,
        "fill_ratio": fill_ratio,
        "levels_consumed": levels_consumed,
    }
    if side == "buy_no" and vwap is not None:
        result["implied_sell_yes_vwap"] = round(1.0 - vwap, 6)
    return result


def build_orderbook_snapshot(
    raw_bids: list[tuple[float, float]],
    raw_asks: list[tuple[float, float]],
    captured_at_utc: str,
) -> dict[str, Any] | None:
    """Normalize raw (price, size) YES bids & YES asks into an institutional L2 snapshot."""
    # Aggregate duplicate price ticks and filter valid (0, 1) prices
    bid_map: dict[float, float] = {}
    for p, s in raw_bids:
        rp = round(float(p), 6)
        if 0.0 < rp < 1.0 and float(s) > 0:
            bid_map[rp] = bid_map.get(rp, 0.0) + float(s)

    ask_map: dict[float, float] = {}
    for p, s in raw_asks:
        rp = round(float(p), 6)
        if 0.0 < rp < 1.0 and float(s) > 0:
            ask_map[rp] = ask_map.get(rp, 0.0) + float(s)

    if not bid_map or not ask_map:
        return None

    sorted_bids = [
        {
            "price": p,
            "size": round(sz, 4),
            "notional_usd": round(p * sz, 2),
            "no_side_notional_usd": round((1.0 - p) * sz, 2),
        }
        for p, sz in sorted(bid_map.items(), key=lambda kv: kv[0], reverse=True)
    ]
    sorted_asks = [
        {
            "price": p,
            "size": round(sz, 4),
            "notional_usd": round(p * sz, 2),
        }
        for p, sz in sorted(ask_map.items(), key=lambda kv: kv[0])
    ]

    best_bid = sorted_bids[0]["price"]
    best_ask = sorted_asks[0]["price"]
    if best_bid >= best_ask:
        return None

    midpoint = round((best_bid + best_ask) / 2.0, 6)
    spread = round(best_ask - best_bid, 6)
    spread_bp = round(spread * 10_000.0, 2)

    walk_yes_1k = walk_orderbook_usd(sorted_asks, 1_000.0, side="buy_yes")
    walk_no_1k = walk_orderbook_usd(sorted_bids, 1_000.0, side="buy_no")
    walk_yes_10k = walk_orderbook_usd(sorted_asks, 10_000.0, side="buy_yes")
    walk_no_10k = walk_orderbook_usd(sorted_bids, 10_000.0, side="buy_no")

    total_ask_yes_depth_usd = round(sum(lvl["notional_usd"] for lvl in sorted_asks), 2)
    total_bid_no_depth_usd = round(
        sum(lvl["no_side_notional_usd"] for lvl in sorted_bids), 2
    )

    top_5_bids = [
        {
            "price": lvl["price"],
            "size": lvl["size"],
            "notional_usd": lvl["notional_usd"],
        }
        for lvl in sorted_bids[:5]
    ]
    top_5_asks = [
        {
            "price": lvl["price"],
            "size": lvl["size"],
            "notional_usd": lvl["notional_usd"],
        }
        for lvl in sorted_asks[:5]
    ]

    return {
        "captured_at_utc": captured_at_utc,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "midpoint": midpoint,
        "spread": spread,
        "spread_bp": spread_bp,
        "top_5_bids": top_5_bids,
        "top_5_asks": top_5_asks,
        "depth_bids": [
            {"price": lvl["price"], "size": lvl["size"]} for lvl in sorted_bids[:25]
        ],
        "depth_asks": [
            {"price": lvl["price"], "size": lvl["size"]} for lvl in sorted_asks[:25]
        ],
        "book_depth_summary": {
            "total_bid_levels": len(sorted_bids),
            "total_ask_levels": len(sorted_asks),
            "total_ask_yes_depth_usd": total_ask_yes_depth_usd,
            "total_bid_no_depth_usd": total_bid_no_depth_usd,
        },
        "executable_vwap": {
            "1000": {
                "buy_yes_vwap": walk_yes_1k["vwap_price"],
                "buy_yes_filled_usd": walk_yes_1k["filled_usd"],
                "buy_yes_shares": walk_yes_1k["filled_shares"],
                "buy_yes_fill_ratio": walk_yes_1k["fill_ratio"],
                "buy_no_vwap": walk_no_1k["vwap_price"],
                "sell_yes_vwap": walk_no_1k.get("implied_sell_yes_vwap"),
                "buy_no_filled_usd": walk_no_1k["filled_usd"],
                "buy_no_shares": walk_no_1k["filled_shares"],
                "buy_no_fill_ratio": walk_no_1k["fill_ratio"],
            },
            "10000": {
                "buy_yes_vwap": walk_yes_10k["vwap_price"],
                "buy_yes_filled_usd": walk_yes_10k["filled_usd"],
                "buy_yes_shares": walk_yes_10k["filled_shares"],
                "buy_yes_fill_ratio": walk_yes_10k["fill_ratio"],
                "buy_no_vwap": walk_no_10k["vwap_price"],
                "sell_yes_vwap": walk_no_10k.get("implied_sell_yes_vwap"),
                "buy_no_filled_usd": walk_no_10k["filled_usd"],
                "buy_no_shares": walk_no_10k["filled_shares"],
                "buy_no_fill_ratio": walk_no_10k["fill_ratio"],
            },
        },
    }


def compute_canonical_item_sha256(item: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a cohort record (excluding `item_sha256`)."""
    payload = {k: v for k, v in item.items() if k != "item_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_merkle_root(leaf_hashes: list[str]) -> str:
    """Compute deterministic binary SHA-256 Merkle root over hex leaf hashes.

    Domain-separated:
    - Empty tree: SHA-256(b"EMPTY")
    - Internal node: SHA-256(f"NODE:{left}:{right}".encode("utf-8"))
    - Odd leaf count at any level duplicates the trailing hash (`right = left`).
    """
    if not leaf_hashes:
        return hashlib.sha256(b"EMPTY").hexdigest()
    level = [h.lower() for h in leaf_hashes]
    while len(level) > 1:
        next_level: list[str] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            combined = f"NODE:{left}:{right}".encode("utf-8")
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
    return level[0]


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return []
    return []


class LiveArenaCollector:
    """Discovers, filters, snapshots orderbooks, enriches top 10 with Epochal, and seals cohort."""

    def __init__(
        self,
        *,
        min_cutoff_utc: str = MIN_RESOLUTION_CUTOFF_UTC,
        max_preferred_utc: str = MAX_PREFERRED_RESOLUTION_UTC,
        target_count: int = 32,
        max_epochal_calls: int = 10,
        env_file_path: str | None = None,
    ) -> None:
        if not (25 <= target_count <= 35):
            raise ValueError("target_count must be strictly between 25 and 35")
        if max_epochal_calls > 10:
            raise ValueError("max_epochal_calls cannot exceed 10 (budget cap < $0.05)")
        self.min_cutoff_dt = parse_utc_timestamp(min_cutoff_utc)
        self.min_cutoff_utc = format_utc_timestamp(self.min_cutoff_dt)
        self.max_preferred_dt = parse_utc_timestamp(max_preferred_utc)
        self.target_count = target_count
        self.max_epochal_calls = max_epochal_calls
        self.env_file_path = env_file_path
        self.epochal_calls_used = 0

    def _discover_polymarket_candidates(self) -> list[dict[str, Any]]:
        """Discover qualifying Polymarket markets via volume24hr feed and macro/corporate tags."""
        seen_ids: set[str] = set()
        raw_markets: list[tuple[dict[str, Any], str]] = []

        # 1. Primary top-volume active markets feed
        for offset in (0, 100, 200):
            url = (
                f"{POLYMARKET_GAMMA_BASE}/markets?active=true&closed=false"
                f"&limit=100&offset={offset}&order=volume24hr&ascending=false"
            )
            batch = http_get_json(url)
            if not isinstance(batch, list) or not batch:
                break
            for m in batch:
                mid = str(m.get("id") or "")
                if mid and mid not in seen_ids:
                    seen_ids.add(mid)
                    raw_markets.append((m, ""))

        # 2. Domain tag feeds so high-liquidity Fed, CPI, GDP, earnings, tariff & tech books are included
        for tag in POLYMARKET_DISCOVERY_TAGS:
            url = (
                f"{POLYMARKET_GAMMA_BASE}/events?active=true&closed=false"
                f"&tag_slug={tag}&limit=25&order=volume24hr&ascending=false"
            )
            try:
                events = http_get_json(url)
            except Exception:
                continue
            if not isinstance(events, list):
                continue
            for ev in events:
                ev_title = str(ev.get("title") or "")
                for m in ev.get("markets") or []:
                    mid = str(m.get("id") or "")
                    if mid and mid not in seen_ids:
                        seen_ids.add(mid)
                        # Attach parent event context if missing
                        if not m.get("events"):
                            m["events"] = [
                                {
                                    "id": ev.get("id"),
                                    "slug": ev.get("slug"),
                                    "title": ev_title,
                                }
                            ]
                        raw_markets.append((m, f"{tag} {ev_title}"))

        candidates: list[dict[str, Any]] = []
        for m, hint in raw_markets:
            if not m.get("active") or m.get("closed") or m.get("archived"):
                continue
            if not m.get("enableOrderBook", True) or not m.get("acceptingOrders", True):
                continue
            if m.get("sportsMarketType") or m.get("gameStartTime"):
                continue

            outcomes = [str(x).strip() for x in _parse_json_list(m.get("outcomes"))]
            token_ids = [str(x).strip() for x in _parse_json_list(m.get("clobTokenIds"))]
            if len(outcomes) != 2 or len(token_ids) != 2:
                continue
            if [o.lower() for o in outcomes] != ["yes", "no"]:
                continue

            end_raw = m.get("endDate") or m.get("endDateIso")
            if not end_raw:
                continue
            try:
                end_dt = parse_utc_timestamp(str(end_raw))
            except ValueError:
                continue
            if end_dt <= self.min_cutoff_dt or end_dt > self.max_preferred_dt:
                continue

            question = str(m.get("question") or "").strip()
            description = str(m.get("description") or "").strip()
            if not question or len(description) < 20:
                continue

            ev_list = m.get("events") or []
            parent_event_id = (
                str(ev_list[0].get("id") or ev_list[0].get("slug") or question)
                if ev_list and isinstance(ev_list[0], dict)
                else str(m.get("slug") or question)
            )
            parent_title = (
                str(ev_list[0].get("title") or "")
                if ev_list and isinstance(ev_list[0], dict)
                else ""
            )

            domain = classify_market_domain(question, f"{parent_title} {hint}")
            if domain is None:
                continue

            vol_total = float(m.get("volumeNum") or m.get("volume") or 0.0)
            vol_24h = float(m.get("volume24hr") or 0.0)
            liq_usd = float(m.get("liquidityNum") or m.get("liquidity") or 0.0)
            if liq_usd < 3_000.0 or vol_total < 5_000.0:
                continue

            # Preliminary best bid/ask sanity filter before hitting CLOB
            best_bid_hint = float(m.get("bestBid") or 0.0)
            best_ask_hint = float(m.get("bestAsk") or 1.0)
            mid_hint = (best_bid_hint + best_ask_hint) / 2.0
            if mid_hint < 0.025 or mid_hint > 0.975:
                continue
            if (best_ask_hint - best_bid_hint) > 0.15:
                continue

            taker_fee_bps = float(m.get("takerBaseFee") or 0.0)
            candidates.append(
                {
                    "venue": "polymarket",
                    "market_id": str(m["id"]),
                    "parent_group": f"pm:{parent_event_id}",
                    "domain": domain,
                    "question": question,
                    "resolution_rules": description,
                    "resolution_source": str(
                        m.get("resolutionSource") or "Polymarket UMA Optimistic Oracle"
                    ).strip(),
                    "scheduled_end_utc": format_utc_timestamp(end_dt),
                    "volume_usd": round(vol_total, 2),
                    "volume_24h_usd": round(vol_24h, 2),
                    "liquidity_usd": round(liq_usd, 2),
                    "venue_metadata": {
                        "slug": m.get("slug"),
                        "condition_id": m.get("conditionId"),
                        "clob_yes_token_id": token_ids[0],
                        "clob_no_token_id": token_ids[1],
                        "parent_event_title": parent_title,
                        "taker_fee_bps": taker_fee_bps,
                    },
                    "_rank_score": math.log10(1.0 + liq_usd) * 2.0
                    + math.log10(1.0 + vol_24h + 0.05 * vol_total),
                }
            )

        candidates.sort(key=lambda c: c["_rank_score"], reverse=True)
        return candidates

    def _discover_kalshi_candidates(self) -> list[dict[str, Any]]:
        """Discover qualifying Kalshi macroeconomics, Fed, CPI, GDP, and corporate markets."""
        seen_tickers: set[str] = set()
        candidates: list[dict[str, Any]] = []

        # 1. Required baseline open-markets endpoint probe
        try:
            open_mkts = http_get_json(f"{KALSHI_API_BASE}/markets?status=open&limit=100")
            time.sleep(0.22)
        except Exception:
            open_mkts = {"markets": []}

        raw_pairs: list[tuple[dict[str, Any], str, str]] = []
        for m in open_mkts.get("markets") or []:
            if m.get("mve_collection_ticker"):
                continue
            raw_pairs.append((m, str(m.get("title") or ""), ""))

        # 2. Flagship Kalshi macro/corporate series
        for series_ticker in KALSHI_MACRO_SERIES:
            url = (
                f"{KALSHI_API_BASE}/events?status=open"
                f"&series_ticker={series_ticker}&with_nested_markets=true"
            )
            try:
                data = http_get_json(url)
                time.sleep(0.22)
            except Exception:
                continue
            for ev in data.get("events") or []:
                ev_title = str(ev.get("title") or "")
                ev_cat = str(ev.get("category") or "")
                for m in ev.get("markets") or []:
                    raw_pairs.append((m, ev_title, f"{series_ticker} {ev_cat}"))

        for m, ev_title, hint in raw_pairs:
            ticker = str(m.get("ticker") or "").strip()
            if not ticker or ticker in seen_tickers:
                continue
            seen_tickers.add(ticker)

            if m.get("status") not in ("active", "open"):
                continue
            if m.get("market_type", "binary") != "binary" or m.get("mve_collection_ticker"):
                continue

            close_raw = m.get("close_time") or m.get("expected_expiration_time")
            if not close_raw:
                continue
            try:
                close_dt = parse_utc_timestamp(str(close_raw))
            except ValueError:
                continue
            if close_dt <= self.min_cutoff_dt or close_dt > self.max_preferred_dt:
                continue

            mkt_title = str(m.get("title") or "").strip()
            yes_sub = str(m.get("yes_sub_title") or "").strip()
            if ev_title and yes_sub and yes_sub.lower() not in ev_title.lower():
                question = f"{ev_title} — {yes_sub}"
            else:
                question = mkt_title or ev_title

            rules_primary = str(m.get("rules_primary") or "").strip()
            rules_secondary = str(m.get("rules_secondary") or "").strip()
            rules = f"{rules_primary} {rules_secondary}".strip()
            if not question or len(rules) < 20:
                continue

            domain = classify_market_domain(question, f"{rules_primary} {hint}")
            if domain is None:
                continue

            vol_contracts = float(m.get("volume_fp") or m.get("volume") or 0.0)
            vol_24h = float(m.get("volume_24h_fp") or m.get("volume_24h") or 0.0)
            oi_contracts = float(m.get("open_interest_fp") or m.get("open_interest") or 0.0)
            if vol_contracts < 3_000.0 and oi_contracts < 3_000.0:
                continue

            yes_bid = float(m.get("yes_bid_dollars") or 0.0)
            yes_ask = float(m.get("yes_ask_dollars") or 1.0)
            if not (0.02 <= yes_bid < yes_ask <= 0.98):
                continue
            if (yes_ask - yes_bid) > 0.15:
                continue

            parent_event = str(m.get("event_ticker") or ticker)
            candidates.append(
                {
                    "venue": "kalshi",
                    "market_id": ticker,
                    "parent_group": f"kalshi:{parent_event}",
                    "domain": domain,
                    "question": question,
                    "resolution_rules": rules,
                    "resolution_source": "Kalshi CFTC-Regulated Designated Contract Market Rules",
                    "scheduled_end_utc": format_utc_timestamp(close_dt),
                    "volume_usd": round(vol_contracts, 2),
                    "volume_24h_usd": round(vol_24h, 2),
                    "liquidity_usd": round(max(oi_contracts, vol_contracts * 0.25), 2),
                    "venue_metadata": {
                        "event_ticker": parent_event,
                        "yes_sub_title": yes_sub,
                        "taker_fee_bps": 0.0,
                        "fee_note": "Kalshi regulated binary contract ($1.00 notional)",
                    },
                    "_rank_score": math.log10(1.0 + oi_contracts + 100.0) * 1.9
                    + math.log10(1.0 + vol_contracts),
                }
            )

        candidates.sort(key=lambda c: c["_rank_score"], reverse=True)
        return candidates

    def _fetch_live_orderbook(
        self, candidate: dict[str, Any], captured_at_utc: str
    ) -> dict[str, Any] | None:
        """Fetch live L2 orderbook from Polymarket CLOB or Kalshi and normalize it."""
        venue = candidate["venue"]
        if venue == "polymarket":
            token_id = candidate["venue_metadata"]["clob_yes_token_id"]
            url = f"{POLYMARKET_CLOB_BASE}/book?token_id={urllib.parse.quote(str(token_id))}"
            book = http_get_json(url)
            raw_bids = [
                (float(lvl["price"]), float(lvl["size"]))
                for lvl in (book.get("bids") or [])
                if "price" in lvl and "size" in lvl
            ]
            raw_asks = [
                (float(lvl["price"]), float(lvl["size"]))
                for lvl in (book.get("asks") or [])
                if "price" in lvl and "size" in lvl
            ]
            return build_orderbook_snapshot(raw_bids, raw_asks, captured_at_utc)

        if venue == "kalshi":
            ticker = candidate["market_id"]
            url = f"{KALSHI_API_BASE}/markets/{urllib.parse.quote(ticker)}/orderbook"
            time.sleep(0.22)
            resp = http_get_json(url)
            ob_fp = resp.get("orderbook_fp") or resp.get("orderbook") or {}
            yes_bids_raw = ob_fp.get("yes_dollars") or []
            no_bids_raw = ob_fp.get("no_dollars") or []

            raw_bids = [(float(row[0]), float(row[1])) for row in yes_bids_raw if len(row) >= 2]
            # Kalshi binary book identity: a resting NO bid at p_no is a resting YES ask at (1.0 - p_no)
            raw_asks = [
                (round(1.0 - float(row[0]), 6), float(row[1]))
                for row in no_bids_raw
                if len(row) >= 2
            ]
            return build_orderbook_snapshot(raw_bids, raw_asks, captured_at_utc)

        raise ValueError(f"Unsupported venue: {venue}")

    def _enrich_top_markets_with_epochal(
        self,
        selected_markets: list[dict[str, Any]],
        freeze_dt: datetime,
    ) -> int:
        """Enrich top 10 flagship macro/corporate markets via Epochal Live Search (<= 10 calls)."""
        api_key = load_epochal_api_key(env_file_path=self.env_file_path)

        # Pick up to 10 flagship markets preferring distinct parent events for maximum information breadth
        chosen_indices: list[int] = []
        used_groups: set[str] = set()
        ranked_indices = sorted(
            range(len(selected_markets)),
            key=lambda idx: (
                selected_markets[idx]["liquidity_usd"]
                + 0.5 * selected_markets[idx]["volume_usd"]
            ),
            reverse=True,
        )
        for idx in ranked_indices:
            if len(chosen_indices) >= self.max_epochal_calls:
                break
            grp = selected_markets[idx]["_parent_group"]
            if grp in used_groups:
                continue
            used_groups.add(grp)
            chosen_indices.append(idx)

        for idx in ranked_indices:
            if len(chosen_indices) >= self.max_epochal_calls:
                break
            if idx not in chosen_indices:
                chosen_indices.append(idx)

        headers = {
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "EventAlphaBench-LiveCollector/1.0",
        }
        freeze_iso = format_utc_timestamp(freeze_dt)

        for idx in chosen_indices:
            if self.epochal_calls_used >= self.max_epochal_calls:
                break
            mkt = selected_markets[idx]
            query_text = re.sub(r"\s+", " ", mkt["question"]).strip()[:240]
            payload = {
                "query": query_text,
                "num_results": 4,
                "max_snippet_characters": 320,
                "published_before": freeze_iso,
                "exclude_domains": ["polymarket.com", "kalshi.com"],
            }
            req = urllib.request.Request(
                EPOCHAL_SEARCH_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            self.epochal_calls_used += 1
            snippets: list[dict[str, Any]] = []
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                for res in body.get("results") or []:
                    pub_raw = res.get("published_at")
                    if pub_raw is not None:
                        try:
                            pub_dt = parse_utc_timestamp(
                                str(pub_raw), date_only_end_of_day=False
                            )
                            if pub_dt > freeze_dt:
                                continue
                        except ValueError:
                            continue
                    snippet_text = str(res.get("snippet") or "").strip()
                    title_text = str(res.get("title") or "").strip()
                    url_text = str(res.get("url") or "").strip()
                    if not snippet_text or not url_text:
                        continue
                    snippets.append(
                        {
                            "title": title_text,
                            "url": url_text,
                            "domain": res.get("domain"),
                            "published_at": pub_raw,
                            "snippet": snippet_text[:320],
                        }
                    )
                    if len(snippets) >= 3:
                        break
            except Exception:
                snippets = []

            mkt["news_enriched"] = len(snippets) > 0
            mkt["news_context_snippets"] = snippets

        return self.epochal_calls_used

    def collect_and_seal(self, output_dir: str | Path) -> dict[str, Any]:
        """Run live discovery, orderbook snapshotting, Epochal news enrichment, and SHA-256 sealing."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        pm_candidates = self._discover_polymarket_candidates()
        kal_candidates = self._discover_kalshi_candidates()

        # Interleave top Polymarket (~20-22) and Kalshi (~10-12) candidates with max 2 per parent event
        target_kalshi = min(12, max(8, self.target_count // 3))
        target_pm = self.target_count - target_kalshi

        selected: list[dict[str, Any]] = []
        group_counts: dict[str, int] = {}

        def _try_collect_from_pool(
            pool: list[dict[str, Any]], desired_count: int, max_per_group: int = 2
        ) -> list[dict[str, Any]]:
            collected: list[dict[str, Any]] = []
            for cand in pool:
                if len(collected) >= desired_count:
                    break
                grp = cand["parent_group"]
                if group_counts.get(grp, 0) >= max_per_group:
                    continue
                snap_utc = format_utc_timestamp(datetime.now(timezone.utc))
                try:
                    ob = self._fetch_live_orderbook(cand, snap_utc)
                except Exception:
                    continue
                if ob is None:
                    continue
                # Require genuine two-sided depth (at least 3 bid & 3 ask levels, midpoint in [0.025, 0.975], spread <= 1200 bp)
                if (
                    len(ob["top_5_bids"]) < 3
                    or len(ob["top_5_asks"]) < 3
                    or ob["midpoint"] < 0.025
                    or ob["midpoint"] > 0.975
                    or ob["spread_bp"] > 1200.0
                ):
                    continue
                if (
                    ob["executable_vwap"]["1000"]["buy_yes_vwap"] is None
                    or ob["executable_vwap"]["1000"]["buy_no_vwap"] is None
                ):
                    continue

                group_counts[grp] = group_counts.get(grp, 0) + 1
                collected.append(
                    {
                        "cohort_id": "live_arena_2026_12_21",
                        "market_id": cand["market_id"],
                        "venue": cand["venue"],
                        "domain": cand["domain"],
                        "question": cand["question"],
                        "resolution_rules": cand["resolution_rules"],
                        "resolution_source": cand["resolution_source"],
                        "scheduled_end_utc": cand["scheduled_end_utc"],
                        "volume_usd": cand["volume_usd"],
                        "volume_24h_usd": cand["volume_24h_usd"],
                        "liquidity_usd": cand["liquidity_usd"],
                        "venue_metadata": cand["venue_metadata"],
                        "orderbook_snapshot": ob,
                        "news_enriched": False,
                        "news_context_snippets": [],
                        "_parent_group": grp,
                    }
                )
            return collected

        kal_selected = _try_collect_from_pool(kal_candidates, target_kalshi, max_per_group=2)
        pm_selected = _try_collect_from_pool(
            pm_candidates, self.target_count - len(kal_selected), max_per_group=2
        )
        selected = pm_selected + kal_selected

        # Top up if needed while keeping strictly 25 <= len(selected) <= 35
        if len(selected) < 25:
            already = {(m["venue"], m["market_id"]) for m in selected}
            extra_pool = [
                c
                for c in (pm_candidates + kal_candidates)
                if (c["venue"], c["market_id"]) not in already
            ]
            selected.extend(
                _try_collect_from_pool(
                    extra_pool, 28 - len(selected), max_per_group=3
                )
            )

        selected = selected[: min(35, self.target_count)]
        if not (25 <= len(selected) <= 35):
            raise RuntimeError(
                f"Expected 25..35 qualifying live markets, got {len(selected)}"
            )

        freeze_dt = datetime.now(timezone.utc)
        freeze_utc = format_utc_timestamp(freeze_dt)

        # Enrich top 10 flagship macro/corporate markets via Epochal Live Search (<= 10 calls)
        self._enrich_top_markets_with_epochal(selected, freeze_dt)

        # Finalize canonical records, per-item SHA-256 hashes, and pre-committed baselines
        finalized_records: list[dict[str, Any]] = []
        baseline_records: list[dict[str, Any]] = []
        per_item_hashes: list[dict[str, Any]] = []

        for idx, mkt in enumerate(selected):
            mkt.pop("_parent_group", None)
            record: dict[str, Any] = {
                "cohort_id": mkt["cohort_id"],
                "item_index": idx,
                "market_id": mkt["market_id"],
                "venue": mkt["venue"],
                "domain": mkt["domain"],
                "question": mkt["question"],
                "resolution_rules": mkt["resolution_rules"],
                "resolution_source": mkt["resolution_source"],
                "scheduled_end_utc": mkt["scheduled_end_utc"],
                "frozen_at_utc": freeze_utc,
                "volume_usd": mkt["volume_usd"],
                "volume_24h_usd": mkt["volume_24h_usd"],
                "liquidity_usd": mkt["liquidity_usd"],
                "venue_metadata": mkt["venue_metadata"],
                "orderbook_snapshot": mkt["orderbook_snapshot"],
                "news_enriched": mkt["news_enriched"],
                "news_context_snippets": mkt["news_context_snippets"],
            }
            item_hash = compute_canonical_item_sha256(record)
            record["item_sha256"] = item_hash
            finalized_records.append(record)

            per_item_hashes.append(
                {
                    "item_index": idx,
                    "venue": record["venue"],
                    "market_id": record["market_id"],
                    "domain": record["domain"],
                    "scheduled_end_utc": record["scheduled_end_utc"],
                    "item_sha256": item_hash,
                }
            )

            mid = float(record["orderbook_snapshot"]["midpoint"])
            p_market = round(min(max(mid, 1e-4), 1.0 - 1e-4), 6)
            p_shrink = round(
                min(
                    max((1.0 - SHRINKAGE_LAMBDA) * p_market + SHRINKAGE_LAMBDA * 0.50, 1e-4),
                    1.0 - 1e-4,
                ),
                6,
            )
            base_rec = {
                "cohort_id": record["cohort_id"],
                "item_index": idx,
                "venue": record["venue"],
                "market_id": record["market_id"],
                "frozen_at_utc": freeze_utc,
                "source_item_sha256": item_hash,
                "forecasts": {
                    "market_implied": p_market,
                    "shrinkage_baseline": p_shrink,
                },
            }
            base_rec["forecast_sha256"] = hashlib.sha256(
                json.dumps(
                    base_rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
            ).hexdigest()
            baseline_records.append(base_rec)

        cohort_file = out_path / "prospective_cohort_2026_12_21.jsonl"
        baselines_file = out_path / "precommitted_baseline_forecasts.jsonl"
        manifest_file = out_path / "pre_registration_manifest.json"

        cohort_lines = [
            json.dumps(rec, sort_keys=False, ensure_ascii=False)
            for rec in finalized_records
        ]
        cohort_bytes = ("\n".join(cohort_lines) + "\n").encode("utf-8")
        cohort_file.write_bytes(cohort_bytes)
        cohort_file_sha256 = hashlib.sha256(cohort_bytes).hexdigest()

        baseline_lines = [
            json.dumps(rec, sort_keys=False, ensure_ascii=False)
            for rec in baseline_records
        ]
        baseline_bytes = ("\n".join(baseline_lines) + "\n").encode("utf-8")
        baselines_file.write_bytes(baseline_bytes)
        baselines_file_sha256 = hashlib.sha256(baseline_bytes).hexdigest()

        leaf_hashes = [entry["item_sha256"] for entry in per_item_hashes]
        merkle_root = compute_merkle_root(leaf_hashes)
        batch_concat_sha256 = hashlib.sha256(
            "\n".join(leaf_hashes).encode("utf-8")
        ).hexdigest()

        venue_counts: dict[str, int] = {}
        domain_counts: dict[str, int] = {}
        spreads_bp: list[float] = []
        liqs: list[float] = []
        full_1k_count = 0
        full_10k_count = 0

        for rec in finalized_records:
            venue_counts[rec["venue"]] = venue_counts.get(rec["venue"], 0) + 1
            domain_counts[rec["domain"]] = domain_counts.get(rec["domain"], 0) + 1
            ob = rec["orderbook_snapshot"]
            spreads_bp.append(float(ob["spread_bp"]))
            liqs.append(float(rec["liquidity_usd"]))
            v1k = ob["executable_vwap"]["1000"]
            v10k = ob["executable_vwap"]["10000"]
            if (
                v1k["buy_yes_fill_ratio"] >= 0.999
                and v1k["buy_no_fill_ratio"] >= 0.999
            ):
                full_1k_count += 1
            if (
                v10k["buy_yes_fill_ratio"] >= 0.999
                and v10k["buy_no_fill_ratio"] >= 0.999
            ):
                full_10k_count += 1

        manifest: dict[str, Any] = {
            "manifest_version": "1.0.0",
            "cohort_id": "live_arena_2026_12_21",
            "freeze_timestamp_utc": freeze_utc,
            "min_scheduled_resolution_cutoff_utc": self.min_cutoff_utc,
            "market_count": len(finalized_records),
            "venue_breakdown": venue_counts,
            "domain_breakdown": domain_counts,
            "liquidity_summary": {
                "total_volume_usd": round(
                    sum(r["volume_usd"] for r in finalized_records), 2
                ),
                "total_volume_24h_usd": round(
                    sum(r["volume_24h_usd"] for r in finalized_records), 2
                ),
                "total_liquidity_usd": round(sum(liqs), 2),
                "median_liquidity_usd": round(statistics.median(liqs), 2),
                "mean_spread_bp": round(statistics.mean(spreads_bp), 2),
                "median_spread_bp": round(statistics.median(spreads_bp), 2),
                "two_sided_full_1000_usd_depth_markets": full_1k_count,
                "two_sided_full_10000_usd_depth_markets": full_10k_count,
            },
            "epochal_live_enrichment": {
                "api_calls_used": self.epochal_calls_used,
                "max_api_calls_cap": self.max_epochal_calls,
                "enriched_markets_count": sum(
                    1 for r in finalized_records if r["news_enriched"]
                ),
            },
            "integrity": {
                "cohort_file": cohort_file.name,
                "cohort_file_sha256": cohort_file_sha256,
                "merkle_root_sha256": merkle_root,
                "batch_concat_sha256": batch_concat_sha256,
                "per_item_hashes": per_item_hashes,
            },
            "precommitted_baselines": {
                "file": baselines_file.name,
                "file_sha256": baselines_file_sha256,
                "models": {
                    "market_implied": "CLOB best-bid/best-ask midpoint p_mid clamped to [1e-4, 1 - 1e-4]",
                    "shrinkage_baseline": f"(1 - {SHRINKAGE_LAMBDA}) * p_mid + {SHRINKAGE_LAMBDA} * 0.50",
                },
            },
        }
        manifest_file.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return manifest


def verify_manifest_integrity(cohort_dir: str | Path) -> dict[str, Any]:
    """Verify per-item SHA-256 hashes, file digests, and Merkle root of a frozen cohort."""
    base = Path(cohort_dir)
    manifest = json.loads((base / "pre_registration_manifest.json").read_text("utf-8"))
    cohort_path = base / manifest["integrity"]["cohort_file"]
    baselines_path = base / manifest["precommitted_baselines"]["file"]

    cohort_bytes = cohort_path.read_bytes()
    actual_cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()
    if actual_cohort_sha != manifest["integrity"]["cohort_file_sha256"]:
        raise ValueError("Cohort file SHA-256 mismatch!")

    baseline_bytes = baselines_path.read_bytes()
    actual_baseline_sha = hashlib.sha256(baseline_bytes).hexdigest()
    if actual_baseline_sha != manifest["precommitted_baselines"]["file_sha256"]:
        raise ValueError("Precommitted baselines file SHA-256 mismatch!")

    items = [
        json.loads(line)
        for line in cohort_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(items) != manifest["market_count"]:
        raise ValueError("Market count mismatch between JSONL and manifest!")

    recomputed_leaves: list[str] = []
    for idx, (item, expected_meta) in enumerate(
        zip(items, manifest["integrity"]["per_item_hashes"])
    ):
        calc_sha = compute_canonical_item_sha256(item)
        if calc_sha != item.get("item_sha256") or calc_sha != expected_meta["item_sha256"]:
            raise ValueError(f"Item {idx} ({item.get('market_id')}) SHA-256 mismatch!")
        recomputed_leaves.append(calc_sha)

    calc_merkle = compute_merkle_root(recomputed_leaves)
    if calc_merkle != manifest["integrity"]["merkle_root_sha256"]:
        raise ValueError("Merkle root SHA-256 mismatch!")

    calc_batch = hashlib.sha256("\n".join(recomputed_leaves).encode("utf-8")).hexdigest()
    if calc_batch != manifest["integrity"]["batch_concat_sha256"]:
        raise ValueError("Batch concat SHA-256 mismatch!")

    return {
        "verified": True,
        "market_count": len(items),
        "merkle_root_sha256": calc_merkle,
        "cohort_file_sha256": actual_cohort_sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze prospective live prediction market cohort for EventAlpha-CL."
    )
    parser.add_argument(
        "--output-dir",
        default="/home/antigravity/event_alpha_bench/data/live_arena_2026_12_21",
        help="Target directory for prospective cohort JSONL and pre-registration manifest.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=32,
        help="Target number of qualifying markets to freeze (25..35).",
    )
    parser.add_argument(
        "--max-epochal-calls",
        type=int,
        default=10,
        help="Maximum Epochal Live Search calls for top flagship enrichment (<= 10).",
    )
    args = parser.parse_args(argv)

    collector = LiveArenaCollector(
        target_count=args.target_count,
        max_epochal_calls=args.max_epochal_calls,
    )
    manifest = collector.collect_and_seal(args.output_dir)
    verification = verify_manifest_integrity(args.output_dir)
    print(
        json.dumps(
            {
                "status": "sealed_and_verified",
                "freeze_timestamp_utc": manifest["freeze_timestamp_utc"],
                "market_count": manifest["market_count"],
                "venue_breakdown": manifest["venue_breakdown"],
                "domain_breakdown": manifest["domain_breakdown"],
                "liquidity_summary": manifest["liquidity_summary"],
                "epochal_live_enrichment": manifest["epochal_live_enrichment"],
                "merkle_root_sha256": verification["merkle_root_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
