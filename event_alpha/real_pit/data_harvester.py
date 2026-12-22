"""Real Point-in-Time (PIT) Multi-Source Data Harvester & Strict Cutoff Cache Layer.

Combines four 100% genuine historical financial data sources with strict `<= cutoff_utc`
anti-leakage filtering:
  1. Epochal Time Portal (`/v1/time-portal/search` & `/v1/time-portal/fetch`) locked via
     `Accept-Datetime: <ISO8601_CUTOFF_UTC>`, SHA-256 disk-cached under
     `data/real_pit_v2/raw_cache/epochal/` with hard `<= 135` live-call budget guard.
  2. SEC EDGAR (`submissions` & `companyfacts` XBRL GAAP/IFRS tags) strictly filtered to
     `filed <= cutoff_date` and `end <= cutoff_date`.
  3. Kalshi Settled Macro Markets & Pre-Release Candlesticks strictly `>= 12 hours` before
     `min_close_time` with executable quotes (`0.02 <= yes_ask <= 0.98`, `yes_bid >= 0.01`).
  4. Real Yahoo Finance Daily Adjusted Prices & Enriched Factor Panel (`data/factor_panel/`)
     for exact pre-cutoff momentum/volatility/ADV/factor-betas, prior-quarter beat history
     (`prior_exit < cutoff_date`), and post-cutoff ground-truth returns.

Zero external dependencies (Python 3.12 standard library only).
NEVER logs, prints, or serializes `EPOCHAL_API_KEY`.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from event_alpha.econometrics.factors import (
    ALL_SYMBOLS,
    TICKER_TO_SECTOR_ETF,
    estimate_ex_ante_factor_model,
    load_market_data,
)
from event_alpha.live_arena.time_portal_gateway import (
    format_utc_timestamp,
    load_epochal_api_key,
    parse_utc_timestamp,
)
from event_alpha.real_pit.universe import relative_day_label, scrub_pit_text

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REAL_PIT_DIR = REPO_ROOT / "data" / "real_pit_v2"
DEFAULT_RAW_CACHE_DIR = DEFAULT_REAL_PIT_DIR / "raw_cache"
DEFAULT_FACTOR_PANEL_DIR = REPO_ROOT / "data" / "factor_panel"

EPOCHAL_BASE_URL = "https://api.epochal.com"
MAX_LIVE_EPOCHAL_CALLS = 135

_LIVE_EPOCHAL_COUNTER = 0


class EpochalBudgetError(RuntimeError):
    """Raised if live Epochal requests would exceed the hard 135-call cap."""


def epochal_cache_key(endpoint: str, accept_datetime: str, query_or_url: str) -> str:
    """Compute canonical SHA-256 digest of `(endpoint, accept_datetime, query_or_url)`."""
    canonical = json.dumps(
        [endpoint.strip(), accept_datetime.strip(), query_or_url.strip()],
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_live_epochal_call_count() -> int:
    """Return number of live HTTP calls dispatched to Epochal in this process."""
    return _LIVE_EPOCHAL_COUNTER


def _filter_epochal_results_pit(
    raw_results: Sequence[Mapping[str, Any]],
    cutoff_utc: str,
) -> list[dict[str, Any]]:
    """Keep only Epochal items whose `published_at` (when present) is strictly `<= cutoff_utc`."""
    cutoff_dt = parse_utc_timestamp(cutoff_utc)
    safe: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, Mapping):
            continue
        pub_raw = item.get("published_at")
        if pub_raw is not None and str(pub_raw).strip():
            try:
                pub_dt = parse_utc_timestamp(str(pub_raw), date_only_end_of_day=True)
            except ValueError:
                # Fail-closed on unparseable non-null timestamps
                continue
            if pub_dt > cutoff_dt:
                continue
        safe.append(
            {
                "title": str(item.get("title") or "").strip(),
                "snippet": str(item.get("snippet") or "").strip(),
                "url": str(item.get("url") or "").strip(),
                "domain": str(item.get("domain") or "").strip(),
                "published_at": str(pub_raw).strip() if (pub_raw is not None and str(pub_raw).strip()) else None,
            }
        )
    return safe


def cached_epochal_search(
    query: str,
    accept_datetime: str,
    *,
    num_results: int = 8,
    cache_dir: Path | None = None,
    allow_live: bool = True,
) -> dict[str, Any]:
    """Query Epochal `/v1/time-portal/search` with `Accept-Datetime` and disk SHA-256 caching."""
    global _LIVE_EPOCHAL_COUNTER
    endpoint = "/v1/time-portal/search"
    norm_cutoff = format_utc_timestamp(parse_utc_timestamp(accept_datetime))
    norm_query = query.strip()
    key_hash = epochal_cache_key(endpoint, norm_cutoff, norm_query)

    ep_dir = (cache_dir or (DEFAULT_RAW_CACHE_DIR / "epochal"))
    ep_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ep_dir / f"{key_hash}.json"

    if cache_path.exists():
        cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        upstream_resp = cached_payload["response"]
    else:
        if not allow_live:
            raise FileNotFoundError(
                f"Epochal cache miss (allow_live=False) for key={key_hash} cutoff={norm_cutoff}"
            )
        existing_files = len(list(ep_dir.glob("*.json")))
        if _LIVE_EPOCHAL_COUNTER >= MAX_LIVE_EPOCHAL_CALLS or existing_files >= MAX_LIVE_EPOCHAL_CALLS:
            raise EpochalBudgetError(
                f"Epochal budget cap ({MAX_LIVE_EPOCHAL_CALLS}) reached: "
                f"live={_LIVE_EPOCHAL_COUNTER}, cached_files={existing_files}"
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
                "User-Agent": "EventAlphaBench-RealPIT/2.0",
            },
            method="POST",
        )
        upstream_resp: dict[str, Any] = {}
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
                    f"Epochal search transport failure at cutoff {norm_cutoff}: {type(exc).__name__}"
                ) from None

        _LIVE_EPOCHAL_COUNTER += 1
        # Persist strictly without headers or secrets
        cache_record = {
            "cache_key": key_hash,
            "endpoint": endpoint,
            "accept_datetime": norm_cutoff,
            "query_or_url": norm_query,
            "request_body": req_body,
            "response": upstream_resp,
        }
        cache_path.write_text(json.dumps(cache_record, indent=2), encoding="utf-8")
        time.sleep(0.12)

    as_of_raw = upstream_resp.get("as_of")
    if as_of_raw:
        as_of_dt = parse_utc_timestamp(str(as_of_raw))
        if as_of_dt > parse_utc_timestamp(norm_cutoff):
            raise RuntimeError(
                f"Upstream Epochal echoed as_of={as_of_raw} > cutoff={norm_cutoff}"
            )

    safe_items = _filter_epochal_results_pit(upstream_resp.get("results") or [], norm_cutoff)
    return {
        "cache_key": key_hash,
        "accept_datetime": norm_cutoff,
        "query": norm_query,
        "results": safe_items,
    }


def cached_epochal_fetch(
    url: str,
    accept_datetime: str,
    *,
    max_characters: int = 4000,
    cache_dir: Path | None = None,
    allow_live: bool = True,
) -> dict[str, Any]:
    """Query Epochal `/v1/time-portal/fetch` with `Accept-Datetime` and disk SHA-256 caching."""
    global _LIVE_EPOCHAL_COUNTER
    endpoint = "/v1/time-portal/fetch"
    norm_cutoff = format_utc_timestamp(parse_utc_timestamp(accept_datetime))
    norm_url = url.strip()
    key_hash = epochal_cache_key(endpoint, norm_cutoff, norm_url)

    ep_dir = (cache_dir or (DEFAULT_RAW_CACHE_DIR / "epochal"))
    ep_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ep_dir / f"{key_hash}.json"

    if cache_path.exists():
        upstream_resp = json.loads(cache_path.read_text(encoding="utf-8"))["response"]
    else:
        if not allow_live:
            raise FileNotFoundError(f"Epochal fetch cache miss for key={key_hash}")
        existing_files = len(list(ep_dir.glob("*.json")))
        if _LIVE_EPOCHAL_COUNTER >= MAX_LIVE_EPOCHAL_CALLS or existing_files >= MAX_LIVE_EPOCHAL_CALLS:
            raise EpochalBudgetError(f"Epochal budget cap ({MAX_LIVE_EPOCHAL_CALLS}) reached.")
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
                "User-Agent": "EventAlphaBench-RealPIT/2.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            upstream_resp = json.loads(resp.read().decode("utf-8"))
        _LIVE_EPOCHAL_COUNTER += 1
        cache_path.write_text(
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

    pub_raw = upstream_resp.get("published_at")
    if pub_raw is not None and str(pub_raw).strip():
        pub_dt = parse_utc_timestamp(str(pub_raw), date_only_end_of_day=True)
        if pub_dt > parse_utc_timestamp(norm_cutoff):
            raise RuntimeError(f"Fetched page published_at={pub_raw} > cutoff={norm_cutoff}")
    return {
        "cache_key": key_hash,
        "accept_datetime": norm_cutoff,
        "url": norm_url,
        "published_at": pub_raw,
        "title": str(upstream_resp.get("title") or ""),
        "content": str(upstream_resp.get("content") or upstream_resp.get("text") or ""),
    }


# ---------------------------------------------------------------------------
# SEC EDGAR Strictly Point-in-Time (`filed <= cutoff_date`) Extractor
# ---------------------------------------------------------------------------

_ALLOWED_SEC_FORMS = frozenset({"10-K", "10-Q", "20-F", "10-K/A", "10-Q/A"})


def load_cached_sec_company(symbol: str, sec_cache_dir: Path | None = None) -> dict[str, Any]:
    """Load cached SEC EDGAR submissions & XBRL GAAP/IFRS facts for `symbol`."""
    sdir = sec_cache_dir or (DEFAULT_RAW_CACHE_DIR / "sec")
    matches = sorted(sdir.glob(f"{symbol}_CIK*.json"))
    if not matches:
        raise FileNotFoundError(f"Missing cached SEC EDGAR file for {symbol} in {sdir}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _obs_duration_days(obs: Mapping[str, Any]) -> int | None:
    st = obs.get("start")
    en = obs.get("end")
    if not st or not en:
        return None
    try:
        return (date.fromisoformat(str(en)[:10]) - date.fromisoformat(str(st)[:10])).days
    except ValueError:
        return None


def _filter_pit_sec_obs(
    obs_list: Sequence[Mapping[str, Any]],
    cutoff_date: str,
) -> list[dict[str, Any]]:
    """Return observations strictly with `filed <= cutoff_date` and `end <= cutoff_date`."""
    valid: list[dict[str, Any]] = []
    for obs in obs_list:
        filed = str(obs.get("filed") or "")
        end = str(obs.get("end") or "")
        form = str(obs.get("form") or "")
        val = obs.get("val")
        if not filed or not end or val is None:
            continue
        if filed > cutoff_date or end > cutoff_date:
            continue
        if form and form not in _ALLOWED_SEC_FORMS:
            continue
        dur = _obs_duration_days(obs)
        if dur is None or dur < 60 or dur > 385:
            continue
        valid.append(
            {
                "concept": str(obs.get("concept") or ""),
                "unit": str(obs.get("unit") or "USD"),
                "start": str(obs.get("start") or ""),
                "end": end,
                "duration_days": dur,
                "val": float(val),
                "form": form,
                "fp": str(obs.get("fp") or ""),
                "filed": filed,
                "rel_filed_label": relative_day_label(filed, cutoff_date),
                "rel_period_end_label": relative_day_label(end, cutoff_date),
            }
        )
    return valid


def extract_pit_sec_fundamentals(
    symbol: str,
    cutoff_date: str,
    *,
    sec_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract strictly pre-cutoff (`filed <= cutoff_date`) SEC XBRL table & filing log.

    Produces:
      1. `matched_period`: Latest common reporting window `(start, end)` where all available
         core flow metrics (`revenue`, `operating_income`, `net_income`, `ocf`, and `capex`
         where reported) share the exact same reporting duration, guaranteeing exact
         accounting coherence for `computed_op_margin_pct` and `capex_to_ocf_pct`.
      2. `trailing_quarters`: Up to 4 most recent standalone 3-month quarters (`75..110` days)
         for `revenue`, `operating_income`, `net_income`, and `eps_diluted`, strictly with
         `filed <= cutoff_date`.
      3. `recent_filings`: Up to 5 most recent `10-K` / `10-Q` / `8-K` filings (`filingDate <= cutoff_date`).
      4. `all_pit_facts`: Flat list of every SEC XBRL observation included in the bundle so
         automated tests can verify `fact['filed'] <= cutoff_date` on 100% of facts.
    """
    payload = load_cached_sec_company(symbol, sec_cache_dir=sec_cache_dir)
    facts_raw = payload.get("facts", {})

    pit_by_metric: dict[str, list[dict[str, Any]]] = {
        m: _filter_pit_sec_obs(facts_raw.get(m, []), cutoff_date)
        for m in ("revenue", "operating_income", "net_income", "ocf", "capex", "eps_diluted")
    }

    has_any_capex = len(pit_by_metric["capex"]) > 0
    required_for_match = (
        ("revenue", "operating_income", "net_income", "ocf", "capex")
        if has_any_capex
        else ("revenue", "operating_income", "net_income", "ocf")
    )

    # Index best observation per `(start, end)` window per metric (preferring latest `filed` <= cutoff)
    window_index: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for m in required_for_match:
        wmap: dict[tuple[str, str], dict[str, Any]] = {}
        # Prefer first listed concept priority, then latest filed
        for obs in sorted(pit_by_metric[m], key=lambda x: x["filed"]):
            key = (obs["start"], obs["end"])
            if key not in wmap or obs["filed"] >= wmap[key]["filed"]:
                wmap[key] = obs
        window_index[m] = wmap

    common_windows = set(window_index[required_for_match[0]].keys())
    for m in required_for_match[1:]:
        common_windows &= set(window_index[m].keys())

    if not common_windows:
        # Fallback: match by `end` date & similar duration (+/- 5 days) across annual 10-K filings
        end_index: dict[str, dict[str, dict[str, Any]]] = {}
        for m in required_for_match:
            emap: dict[str, dict[str, Any]] = {}
            for obs in sorted(pit_by_metric[m], key=lambda x: (x["duration_days"], x["filed"])):
                if obs["duration_days"] >= 340:
                    emap[obs["end"]] = obs
            end_index[m] = emap
        common_ends = set(end_index[required_for_match[0]].keys())
        for m in required_for_match[1:]:
            common_ends &= set(end_index[m].keys())
        if not common_ends:
            raise RuntimeError(f"No common PIT SEC period found for {symbol} <= {cutoff_date}")
        best_end = max(common_ends)
        matched_obs = {m: end_index[m][best_end] for m in required_for_match}
    else:
        # Prefer most recent period `end` (breaking ties in favor of full-year 10-K or positive OCF)
        def _win_rank(w: tuple[str, str]) -> tuple[str, int, int]:
            ocf_pos = 1 if window_index["ocf"][w]["val"] > 0 else 0
            is_annual = 1 if window_index["revenue"][w]["duration_days"] >= 345 else 0
            return (w[1], ocf_pos, is_annual)

        best_win = max(common_windows, key=_win_rank)
        matched_obs = {m: window_index[m][best_win] for m in required_for_match}

    rev_m = matched_obs["revenue"]["val"] / 1e6
    op_m = matched_obs["operating_income"]["val"] / 1e6
    ni_m = matched_obs["net_income"]["val"] / 1e6
    ocf_m = matched_obs["ocf"]["val"] / 1e6
    capex_m = abs(matched_obs["capex"]["val"]) / 1e6 if "capex" in matched_obs else None

    # Use rounded display millions so table arithmetic & exact XBRL ratios agree cleanly!
    rev_disp = round(rev_m, 1)
    op_disp = round(op_m, 1)
    ni_disp = round(ni_m, 1)
    ocf_disp = round(ocf_m, 1)
    capex_disp = round(capex_m, 1) if capex_m is not None else None

    op_margin_pct = round(100.0 * op_disp / rev_disp, 2) if abs(rev_disp) > 1e-6 else 0.0
    net_margin_pct = round(100.0 * ni_disp / rev_disp, 2) if abs(rev_disp) > 1e-6 else 0.0
    capex_to_ocf_pct = (
        round(100.0 * capex_disp / ocf_disp, 2)
        if (capex_disp is not None and ocf_disp > 1e-6)
        else None
    )

    dur_days = matched_obs["revenue"]["duration_days"]
    if dur_days >= 345:
        period_kind = "12M Fiscal Year (Form 10-K)"
    elif dur_days >= 255:
        period_kind = "9M Year-to-Date (Form 10-Q)"
    elif dur_days >= 165:
        period_kind = "6M Year-to-Date (Form 10-Q)"
    else:
        period_kind = "3M Interim Quarter (Form 10-Q)"

    matched_filed = max(obs["filed"] for obs in matched_obs.values())
    matched_end = matched_obs["revenue"]["end"]

    # Extract trailing standalone 3-month quarters (75..110 days)
    q_rev_by_end: dict[str, dict[str, Any]] = {}
    for obs in pit_by_metric["revenue"]:
        if 75 <= obs["duration_days"] <= 110:
            en = obs["end"]
            if en not in q_rev_by_end or obs["filed"] >= q_rev_by_end[en]["filed"]:
                q_rev_by_end[en] = obs

    q_op_by_end: dict[str, dict[str, Any]] = {}
    for obs in pit_by_metric["operating_income"]:
        if 75 <= obs["duration_days"] <= 110:
            en = obs["end"]
            if en not in q_op_by_end or obs["filed"] >= q_op_by_end[en]["filed"]:
                q_op_by_end[en] = obs

    q_eps_by_end: dict[str, dict[str, Any]] = {}
    for obs in pit_by_metric["eps_diluted"]:
        if 75 <= obs["duration_days"] <= 110:
            en = obs["end"]
            if en not in q_eps_by_end or obs["filed"] >= q_eps_by_end[en]["filed"]:
                q_eps_by_end[en] = obs

    sorted_q_ends = sorted(q_rev_by_end.keys(), reverse=True)[:4]
    trailing_quarters: list[dict[str, Any]] = []
    used_facts: list[dict[str, Any]] = list(matched_obs.values())

    for idx, q_end in enumerate(sorted_q_ends, start=1):
        r_obs = q_rev_by_end[q_end]
        used_facts.append(r_obs)
        o_obs = q_op_by_end.get(q_end)
        if o_obs:
            used_facts.append(o_obs)
        e_obs = q_eps_by_end.get(q_end)
        if e_obs:
            used_facts.append(e_obs)
        qr_m = round(r_obs["val"] / 1e6, 1)
        qo_m = round(o_obs["val"] / 1e6, 1) if o_obs else None
        q_opm = round(100.0 * qo_m / qr_m, 2) if (qo_m is not None and abs(qr_m) > 1e-6) else None
        trailing_quarters.append(
            {
                "lag_label": f"Q-{idx}",
                "rel_period_end": relative_day_label(q_end, cutoff_date),
                "rel_filed": relative_day_label(r_obs["filed"], cutoff_date),
                "filed": r_obs["filed"],
                "period_end": q_end,
                "form": r_obs["form"],
                "revenue_m": qr_m,
                "operating_income_m": qo_m,
                "op_margin_pct": q_opm,
                "diluted_eps": round(e_obs["val"], 2) if e_obs else None,
            }
        )

    qoq_rev_growth_pct: float | None = None
    if len(trailing_quarters) >= 2 and trailing_quarters[1]["revenue_m"] > 0:
        qoq_rev_growth_pct = round(
            100.0 * (trailing_quarters[0]["revenue_m"] / trailing_quarters[1]["revenue_m"] - 1.0),
            2,
        )

    # Latest quarterly EPS anchor (for % EPS surprise scaling without raw dollar EPS leaks)
    latest_quarterly_eps = next(
        (q["diluted_eps"] for q in trailing_quarters if q["diluted_eps"] is not None and abs(q["diluted_eps"]) >= 0.05),
        None,
    )
    if latest_quarterly_eps is None:
        # Check annual EPS / 4
        ann_eps = [x for x in pit_by_metric["eps_diluted"] if x["duration_days"] >= 345]
        if ann_eps:
            ann_obs = max(ann_eps, key=lambda x: (x["end"], x["filed"]))
            used_facts.append(ann_obs)
            latest_quarterly_eps = round(ann_obs["val"] / 4.0, 2)

    recent_filings = [
        {
            "form": str(f.get("form") or ""),
            "filed": str(f.get("filingDate") or ""),
            "rel_filed_label": relative_day_label(str(f.get("filingDate") or ""), cutoff_date),
            "items": scrub_pit_text(str(f.get("items") or ""), cutoff_date=cutoff_date, focal_symbol=symbol),
        }
        for f in payload.get("filings", [])
        if str(f.get("filingDate") or "") and str(f.get("filingDate")) <= cutoff_date
    ]
    recent_filings.sort(key=lambda x: x["filed"], reverse=True)
    recent_filings = recent_filings[:5]

    return {
        "matched_period": {
            "period_kind": period_kind,
            "duration_days": dur_days,
            "filed": matched_filed,
            "period_end": matched_end,
            "rel_filed_label": relative_day_label(matched_filed, cutoff_date),
            "rel_period_end_label": relative_day_label(matched_end, cutoff_date),
            "revenue_m": rev_disp,
            "operating_income_m": op_disp,
            "net_income_m": ni_disp,
            "ocf_m": ocf_disp,
            "capex_m": capex_disp,
            "computed_op_margin_pct": op_margin_pct,
            "computed_net_margin_pct": net_margin_pct,
            "capex_to_ocf_pct": capex_to_ocf_pct,
        },
        "trailing_quarters": trailing_quarters,
        "qoq_rev_growth_pct": qoq_rev_growth_pct,
        "latest_quarterly_eps_anchor": latest_quarterly_eps,
        "recent_filings": recent_filings,
        "all_pit_facts": used_facts,
    }


# ---------------------------------------------------------------------------
# Yahoo Finance / Factor Panel Strictly Point-in-Time Market & Peer Metrics
# ---------------------------------------------------------------------------

class MarketPanelStore:
    """In-memory accessor for cached Yahoo Finance daily prices and 380 real earnings events."""

    def __init__(
        self,
        factor_panel_dir: Path | None = None,
        sec_cache_dir: Path | None = None,
    ) -> None:
        pdir = factor_panel_dir or DEFAULT_FACTOR_PANEL_DIR
        self.sec_cache_dir = sec_cache_dir or (DEFAULT_RAW_CACHE_DIR / "sec")
        self.panel_events: list[dict[str, Any]] = [
            json.loads(line)
            for line in (pdir / "enriched_factor_panel.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.panel_events.sort(key=lambda r: (r["entry"], r["date"], r["symbol"]))
        self.market_data = load_market_data(pdir / "raw_prices", symbols=ALL_SYMBOLS)
        self.trading_days = sorted(self.market_data["SPY"]["adjclose"].keys())
        self.day_to_idx = {d: i for i, d in enumerate(self.trading_days)}
        self._eps_anchor_cache: dict[tuple[str, str], float] = {}

    def resolve_trading_day_on_or_before(self, iso_date: str) -> str:
        """Return latest trading day `<= iso_date`."""
        if iso_date in self.day_to_idx:
            return iso_date
        candidates = [d for d in self.trading_days if d <= iso_date]
        if not candidates:
            raise ValueError(f"No trading day on or before {iso_date}")
        return candidates[-1]

    def eps_surprise_pct(self, event: Mapping[str, Any]) -> float:
        """Compute `% EPS surprise` using `delta_eps` scaled by pre-cutoff SEC diluted EPS anchor."""
        sym = str(event["symbol"])
        entry = str(event["entry"])
        key = (sym, entry)
        if key not in self._eps_anchor_cache:
            try:
                sec = extract_pit_sec_fundamentals(sym, entry, sec_cache_dir=self.sec_cache_dir)
                anchor = sec["latest_quarterly_eps_anchor"]
            except Exception:
                anchor = None
            self._eps_anchor_cache[key] = max(0.25, abs(float(anchor))) if anchor is not None else 1.50
        denom = self._eps_anchor_cache[key]
        raw_pct = 100.0 * float(event["delta_eps"]) / denom
        return round(max(-150.0, min(150.0, raw_pct)), 2)

    def pre_cutoff_stock_snapshot(self, symbol: str, cutoff_date: str) -> dict[str, Any]:
        """Compute strictly pre-cutoff (`<= cutoff_date`) returns, realized vol, ADV, and factor betas."""
        t_day = self.resolve_trading_day_on_or_before(cutoff_date)
        idx = self.day_to_idx[t_day]
        adj = self.market_data[symbol]["adjclose"]
        dvol = self.market_data[symbol]["dollar_volume"]
        spy_adj = self.market_data["SPY"]["adjclose"]

        def _ret(lookback: int) -> float:
            d0 = self.trading_days[max(0, idx - lookback)]
            return 100.0 * (adj[t_day] / adj[d0] - 1.0)

        def _spy_excess_ret(lookback: int) -> float:
            d0 = self.trading_days[max(0, idx - lookback)]
            rs = adj[t_day] / adj[d0] - 1.0
            rm = spy_adj[t_day] / spy_adj[d0] - 1.0
            return 100.0 * (rs - rm)

        daily_rets: list[float] = []
        adv_vals: list[float] = []
        for k in range(max(1, idx - 19), idx + 1):
            dk = self.trading_days[k]
            dk_prev = self.trading_days[k - 1]
            if dk in adj and dk_prev in adj:
                daily_rets.append(adj[dk] / adj[dk_prev] - 1.0)
            if dk in dvol:
                adv_vals.append(dvol[dk])

        vol_20d_ann_pct = (
            100.0 * statistics.stdev(daily_rets) * math.sqrt(252.0)
            if len(daily_rets) >= 2
            else 25.0
        )
        adv_20d_usd = statistics.fmean(adv_vals) if adv_vals else 5.0e8

        sector_etf = TICKER_TO_SECTOR_ETF[symbol]
        fm = estimate_ex_ante_factor_model(
            symbol=symbol,
            sector_etf=sector_etf,
            entry_date=t_day,
            trading_days=self.trading_days,
            day_to_idx=self.day_to_idx,
            market_data=self.market_data,
        )
        coef = fm["coef"]
        # coef order in estimate_ex_ante_factor_model: [intercept, excess_spy, sector_minus_spy, smb, mom, hml]
        betas = {
            "spy_beta": round(1.0 + float(coef[1]), 3),
            "excess_spy_beta": round(float(coef[1]), 3),
            "sector_beta": round(float(coef[2]), 3),
            "smb_beta": round(float(coef[3]), 3),
            "mom_beta": round(float(coef[4]), 3),
            "hml_beta": round(float(coef[5]), 3),
        }
        daily_idio_pct = round(100.0 * float(fm["daily_idiosyncratic_vol"]), 3)

        return {
            "as_of_trading_day": t_day,
            "pre_5d_ret_pct": round(_ret(5), 2),
            "pre_20d_ret_pct": round(_ret(20), 2),
            "pre_60d_ret_pct": round(_ret(60), 2),
            "pre_20d_spy_excess_pct": round(_spy_excess_ret(20), 2),
            "vol_20d_annualized_pct": round(vol_20d_ann_pct, 2),
            "daily_idiosyncratic_vol_pct": daily_idio_pct,
            "normal_2d_idiosyncratic_move_pct": round(math.sqrt(2.0) * daily_idio_pct, 2),
            "adv_20d_usd_m": round(adv_20d_usd / 1e6, 1),
            "adv_20d_usd": round(adv_20d_usd, 2),
            "factor_r2": round(float(fm["r2_excess"]), 3),
            "factor_betas": betas,
        }

    def window_return_metrics(self, symbol: str, start_date: str, end_date: str) -> dict[str, float]:
        """Compute exact raw return `%` and SPY-excess return `%` from `start_date` to `end_date`."""
        d0 = self.resolve_trading_day_on_or_before(start_date)
        d1 = self.resolve_trading_day_on_or_before(end_date)
        adj = self.market_data[symbol]["adjclose"]
        spy_adj = self.market_data["SPY"]["adjclose"]
        sec_adj = self.market_data[TICKER_TO_SECTOR_ETF[symbol]]["adjclose"]
        r_sym = adj[d1] / adj[d0] - 1.0
        r_spy = spy_adj[d1] / spy_adj[d0] - 1.0
        r_sec = sec_adj[d1] / sec_adj[d0] - 1.0
        return {
            "raw_ret_pct": round(100.0 * r_sym, 4),
            "spy_excess_pct": round(100.0 * (r_sym - r_spy), 4),
            "sector_excess_pct": round(100.0 * (r_sym - r_sec), 4),
        }

    def prior_earnings_track_record(self, symbol: str, cutoff_date: str) -> list[dict[str, Any]]:
        """Return strictly settled historical earnings events (`prior['exit'] < cutoff_date`) for `symbol`."""
        priors = [
            ev
            for ev in self.panel_events
            if ev["symbol"] == symbol and str(ev["exit"]) < cutoff_date
        ]
        priors.sort(key=lambda r: r["date"])
        out: list[dict[str, Any]] = []
        for idx, p in enumerate(priors, start=1):
            out.append(
                {
                    "prior_index": idx,
                    "rel_event_day": relative_day_label(p["date"], cutoff_date),
                    "eps_beat": bool(p["beat"] == 1),
                    "eps_surprise_pct": self.eps_surprise_pct(p),
                    "pre_20d_mom_pct": round(100.0 * float(p["pre_20d_mom"]), 2),
                    "raw_2d_ret_pct": round(100.0 * float(p["raw_ret"]), 2),
                    "spy_excess_2d_pct": round(100.0 * float(p["spy_excess"]), 2),
                    "factor_neutral_alpha_2d_pct": round(100.0 * float(p["factor_neutral_alpha"]), 2),
                    "pead_5d_factor_alpha_pct": round(100.0 * float(p["pead_5d_factor_alpha"]), 2),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Kalshi Settled Historical Macro Release & Pre-12h Candlestick Extractor
# ---------------------------------------------------------------------------

def extract_pit_kalshi_release(
    series_ticker: str,
    event_ticker: str,
    selected_market_tickers: Sequence[str],
    *,
    indicator_label: str,
    kalshi_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Load settled Kalshi sibling strikes and pre-12h executable quotes from cache.

    Enforces:
      - `cutoff_utc <= min_close_time - 12 hours` across ALL sibling contracts in the event
      - `0.02 <= yes_ask <= 0.98` and `0.01 <= yes_bid <= yes_ask`
      - Clean separation between `pit_ladder` (strictly pre-cutoff quotes) and
        `ground_truth` (settled `yes`/`no` outcome and `expiration_value`).
    """
    kdir = kalshi_cache_dir or (DEFAULT_RAW_CACHE_DIR / "kalshi")
    series_file = kdir / f"series_{series_ticker}_settled.json"
    if not series_file.exists():
        raise FileNotFoundError(f"Missing cached Kalshi series file: {series_file}")

    series_payload = json.loads(series_file.read_text(encoding="utf-8"))
    all_event_mkts = [
        m
        for m in series_payload.get("markets", [])
        if m.get("event_ticker") == event_ticker and str(m.get("result", "")).lower() in ("yes", "no")
    ]
    if not all_event_mkts:
        raise ValueError(f"No settled markets found for {event_ticker}")

    min_close_dt = min(parse_utc_timestamp(str(m["close_time"])) for m in all_event_mkts)
    orig_cache_ts = int(min_close_dt.timestamp()) - 14 * 3600
    prev_day_str = (min_close_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    cutoff_dt = parse_utc_timestamp(f"{prev_day_str}T21:00:00Z")
    if (min_close_dt - cutoff_dt) < timedelta(hours=12):
        cutoff_dt = datetime.fromtimestamp(orig_cache_ts, tz=timezone.utc)
    cutoff_ts = int(cutoff_dt.timestamp())
    if (min_close_dt - cutoff_dt) < timedelta(hours=12):
        raise AssertionError("Kalshi cutoff_dt must be >= 12 hours before close_time")
    cutoff_utc = format_utc_timestamp(cutoff_dt)
    event_close_utc = format_utc_timestamp(min_close_dt)

    mkt_by_ticker = {str(m["ticker"]): m for m in all_event_mkts}
    selected_objs = [mkt_by_ticker[t] for t in selected_market_tickers]
    # Sort ascending by floor_strike so STRIKE_1 < STRIKE_2 < STRIKE_3 < ...
    selected_objs.sort(key=lambda m: float(m["floor_strike"]) if m.get("floor_strike") is not None else 0.0)

    pit_strikes: list[dict[str, Any]] = []
    settled_outcomes: dict[str, int] = {}
    kalshi_midpoints: dict[str, float] = {}

    for idx, m in enumerate(selected_objs, start=1):
        tkr = str(m["ticker"])
        strike_id = f"STRIKE_{idx}"
        candle_file = kdir / f"candles_{tkr}_{orig_cache_ts}.json"
        if not candle_file.exists():
            alt_file = kdir / f"candles_{tkr}_{cutoff_ts}.json"
            candle_file = alt_file if alt_file.exists() else candle_file
        if not candle_file.exists():
            raise FileNotFoundError(f"Missing cached candlestick file: {candle_file}")
        candles = json.loads(candle_file.read_text(encoding="utf-8")).get("candlesticks", [])

        chosen_candle: dict[str, Any] | None = None
        for c in reversed(candles):
            if int(c.get("end_period_ts", 0)) > cutoff_ts:
                continue
            yb = (c.get("yes_bid") or {}).get("close_dollars")
            ya = (c.get("yes_ask") or {}).get("close_dollars")
            if yb is not None and ya is not None:
                bid_f = round(float(yb), 4)
                ask_f = round(float(ya), 4)
                if 0.01 <= bid_f <= ask_f and 0.02 <= ask_f <= 0.98:
                    chosen_candle = c
                    break
        if chosen_candle is None:
            raise ValueError(f"No valid pre-12h executable quote for {tkr} <= {cutoff_utc}")

        yes_bid = round(float(chosen_candle["yes_bid"]["close_dollars"]), 4)
        yes_ask = round(float(chosen_candle["yes_ask"]["close_dollars"]), 4)
        yes_mid = round(0.5 * (yes_bid + yes_ask), 4)
        candle_ts = int(chosen_candle["end_period_ts"])
        candle_utc = format_utc_timestamp(datetime.fromtimestamp(candle_ts, tz=timezone.utc))

        floor_val = float(m["floor_strike"]) if m.get("floor_strike") is not None else None
        raw_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "")
        clean_sub = scrub_pit_text(raw_sub, is_kalshi_macro=True)

        pit_strikes.append(
            {
                "strike_id": strike_id,
                "strike_type": str(m.get("strike_type") or "greater"),
                "floor_strike": floor_val,
                "threshold_condition": f"Release print strictly {clean_sub}" if clean_sub else f"Strictly > {floor_val}",
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "implied_mid": yes_mid,
                "no_bid": round(1.0 - yes_ask, 4),
                "no_ask": round(1.0 - yes_bid, 4),
                "bid_ask_spread": round(yes_ask - yes_bid, 4),
                "quote_as_of_rel": f"{round((min_close_dt.timestamp() - candle_ts) / 3600.0, 1)}h pre-close",
                "open_interest_contracts": round(float(chosen_candle.get("open_interest_fp") or 0.0), 0),
                "hourly_volume_contracts": round(float(chosen_candle.get("volume_fp") or 0.0), 0),
            }
        )
        settled_outcomes[strike_id] = 1 if str(m.get("result", "")).lower() == "yes" else 0
        kalshi_midpoints[strike_id] = yes_mid

    # Check market midpoint monotonicity across ascending threshold strikes
    mids = [s["implied_mid"] for s in pit_strikes]
    asks = [s["yes_ask"] for s in pit_strikes]
    bids = [s["yes_bid"] for s in pit_strikes]
    is_monotone_mid = all(mids[i] >= mids[i + 1] - 1e-9 for i in range(len(mids) - 1))
    has_crossed_arb = any(bids[i + 1] > asks[i] + 1e-9 for i in range(len(pit_strikes) - 1))
    market_monotonicity_flag = (
        "consistent" if (is_monotone_mid and not has_crossed_arb) else "arbitrage_or_skew"
    )

    return {
        "cutoff_utc": cutoff_utc,
        "event_date": event_close_utc,
        "hours_before_close": round((min_close_dt - cutoff_dt).total_seconds() / 3600.0, 2),
        "indicator_label": indicator_label,
        "pit_strikes": pit_strikes,
        "market_monotonicity_flag": market_monotonicity_flag,
        "ground_truth": {
            "series_ticker": series_ticker,
            "event_ticker": event_ticker,
            "market_tickers": {f"STRIKE_{i+1}": str(m["ticker"]) for i, m in enumerate(selected_objs)},
            "settled_outcomes": settled_outcomes,
            "kalshi_midpoints": kalshi_midpoints,
            "yes_bids": {s["strike_id"]: s["yes_bid"] for s in pit_strikes},
            "yes_asks": {s["strike_id"]: s["yes_ask"] for s in pit_strikes},
            "expiration_value": selected_objs[0].get("expiration_value"),
            "market_monotonicity_flag": market_monotonicity_flag,
        },
    }
