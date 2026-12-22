"""Dual-Track Prospective Live Prediction-Market Continual Learning Arena (EventAlpha-CL).

Implements three strictly separated prospective live tracks evaluated on identical
markets and frozen L2 orderbooks across staggered live settlement waves:

1. `track_a_frozen`:
   Permanently frozen Wave-0 AI forecast (`p_yes_ai` from `ai_forecasts_2026_12_21.jsonl`),
   fixed `5.0 pp` mid-edge trade rule (`|p_yes - mid| > 0.05`), and an immutable empty
   continual ledger. Never mutates across future settlement waves.

2. `track_b0_cl_coldstart`:
   Exact causal control at Wave 0 (`Delta_CL(t_0) == 0.0`: identical probabilities and
   execution actions to `track_a_frozen` at `t_0`), equipped with an active continual
   ledger (`wave0_coldstart_ledger.json` -> `latest_coldstart_ledger.json`) that updates
   automatically after each live settlement wave via 3-module structured credit assignment:
     - `world_calibration_module`: regularized online Platt temperature/intercept +
       empirical-Bayes price-bucket shrinkage update on settled `(p_pred, p_mkt, y)` triples;
     - `market_execution_module`: domain-specific minimum net-of-book edge hurdle `tau_domain`
       updated from realized net-of-spread PnL vs half-spread execution drag;
     - `outlier_quarantine`: quarantines `> 2.5 sigma` Bernoulli surprise shocks
       (e.g., `p < 0.05` resolving `1` or `p > 0.95` resolving `0`) from distorting
       calibration slope/bucket parameters while logging them in an immutable audit list.

3. `track_b1_cl_warmstart`:
   Warm-started at Wave 0 from real pre-cutoff (`<= 2026-12-20T23:59:59Z`) settled 2026
   Kalshi macro/commodity markets (`pre_cutoff_settled_kalshi_calibration.jsonl`,
   candlesticks strictly `>= 24h` before `close_time`), applying empirical favorite-longshot
   de-biasing + domain spread-aware orderbook hurdles:
     - `BUY_YES` iff `p_yes > best_ask + tau_domain`
     - `BUY_NO`  iff `(1 - p_yes) > (1 - best_bid) + tau_domain` (i.e. `best_bid - p_yes > tau_domain`)
     - `PASS`    otherwise
   and continuing online continual updates on subsequent live waves.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable
import urllib.parse

from event_alpha.live_arena.collector import (
    KALSHI_API_BASE,
    POLYMARKET_CLOB_BASE,
    POLYMARKET_DISCOVERY_TAGS,
    POLYMARKET_GAMMA_BASE,
    SHRINKAGE_LAMBDA,
    _parse_json_list,
    build_orderbook_snapshot,
    classify_market_domain,
    compute_canonical_item_sha256,
    compute_merkle_root,
    http_get_json,
    verify_manifest_integrity,
)
from event_alpha.live_arena.settler import (
    SIMPLE_SPREAD_EDGE_THRESHOLD,
    LiveArenaSettler,
    MarketResolution,
    ResolutionFetcher,
    compute_brier_score,
    compute_log_loss,
    default_live_venue_fetcher,
    load_cohort_with_ai_forecasts,
    simulate_orderbook_trade,
    verify_ai_forecast_commitment,
)
from event_alpha.live_arena.time_portal_gateway import (
    format_utc_timestamp,
    parse_utc_timestamp,
)

PRE_CUTOFF_KALSHI_CEILING_UTC = "2026-12-20T23:59:59Z"
PRE_CUTOFF_KALSHI_FLOOR_UTC = "2026-01-01T00:00:00Z"
MIN_CANDLESTICK_LEAD_SECONDS = 24 * 3600

TRACK_A_FROZEN = "track_a_frozen"
TRACK_B0_COLDSTART = "track_b0_cl_coldstart"
TRACK_B1_WARMSTART = "track_b1_cl_warmstart"
ALL_TRACK_IDS: tuple[str, ...] = (
    TRACK_A_FROZEN,
    TRACK_B0_COLDSTART,
    TRACK_B1_WARMSTART,
)

OUTLIER_SURPRISE_SIGMA_THRESHOLD = 2.5
PROB_MIN_CLIP = 0.005
PROB_MAX_CLIP = 0.995

PRICE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("0.0-0.2", 0.0, 0.2),
    ("0.2-0.5", 0.2, 0.5),
    ("0.5-0.8", 0.5, 0.8),
    ("0.8-1.0", 0.8, 1.000001),
)

ALL_BENCHMARK_DOMAINS: tuple[str, ...] = (
    "fed_monetary_policy",
    "inflation_cpi",
    "gdp_macro",
    "corporate_earnings_ma_credit",
    "tech_ai_compute",
    "public_policy_tariffs",
    "financial_markets_commodities",
    "financial_markets_indices",
)

KALSHI_PRE_CUTOFF_CALIBRATION_SERIES: tuple[tuple[str, str, int], ...] = (
    ("KXFEDDECISION", "fed_monetary_policy", 8),
    ("KXFED", "fed_monetary_policy", 8),
    ("KXCPI", "inflation_cpi", 10),
    ("KXCPICORE", "inflation_cpi", 8),
    ("KXPCECORE", "inflation_cpi", 6),
    ("KXU3", "gdp_macro", 8),
    ("KXPAYROLLS", "gdp_macro", 8),
    ("KXGDP", "gdp_macro", 6),
    ("KXAAAGASW", "inflation_cpi", 8),
    ("KXGOLDW", "financial_markets_commodities", 6),
)

FROZEN_EMPTY_LEDGER: dict[str, Any] = {
    "ledger_version": "1.0.0",
    "track_id": TRACK_A_FROZEN,
    "track_mode": "frozen_immutable",
    "immutable": True,
    "waves_completed": 0,
    "world_calibration_module": None,
    "market_execution_module": {
        "execution_rule": "fixed_mid_edge_5pp",
        "fixed_mid_edge_threshold": SIMPLE_SPREAD_EDGE_THRESHOLD,
    },
    "outlier_quarantine": None,
}


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 40.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -40.0))
    return ez / (1.0 + ez)


def price_bucket_label(prob: float) -> str:
    p = min(max(float(prob), 0.0), 1.0)
    for label, lo, hi in PRICE_BUCKETS:
        if lo <= p < hi:
            return label
    return "0.8-1.0"


def compute_canonical_sha256(
    payload: dict[str, Any], *, exclude_keys: tuple[str, ...] = ()
) -> str:
    """Compute canonical JSON SHA-256 excluding specified self-digest fields."""
    filtered = {k: v for k, v in payload.items() if k not in exclude_keys}
    canonical = json.dumps(
        filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_dual_track_row_sha256(row: dict[str, Any]) -> str:
    return compute_canonical_sha256(row, exclude_keys=("row_sha256",))


def compute_bernoulli_surprise_sigma(p_pred: float, y_realized: float) -> float:
    """Standardized Bernoulli surprise z = |y - p| / sqrt(max(p*(1 - p), 1e-4))."""
    p = min(max(float(p_pred), 1e-4), 1.0 - 1e-4)
    y = float(y_realized)
    denom = math.sqrt(max(p * (1.0 - p), 1e-4))
    return abs(y - p) / denom


def fit_regularized_platt(
    observations: list[tuple[float, float]],
    *,
    prior_slope: float = 1.0,
    prior_intercept: float = 0.0,
    lambda_slope: float = 6.0,
    lambda_intercept: float = 6.0,
    max_iter: int = 25,
) -> tuple[float, float]:
    """Fit L2-regularized Platt logistic calibration `sigma(alpha * logit(p) + beta)`.

    Uses exact 2x2 Newton-Raphson updates with Gaussian prior centered at
    `(prior_slope, prior_intercept)` so small-batch wave updates never overfit.
    """
    if not observations:
        return round(prior_slope, 6), round(prior_intercept, 6)

    alpha = float(prior_slope)
    beta = float(prior_intercept)
    z_list = [_logit(p) for p, _ in observations]
    y_list = [float(y) for _, y in observations]

    for _ in range(max_iter):
        g_a = lambda_slope * (alpha - prior_slope)
        g_b = lambda_intercept * (beta - prior_intercept)
        h_aa = lambda_slope
        h_ab = 0.0
        h_bb = lambda_intercept

        for z, y in zip(z_list, y_list):
            q = _sigmoid(alpha * z + beta)
            diff = q - y
            w = max(q * (1.0 - q), 1e-6)
            g_a += diff * z
            g_b += diff
            h_aa += w * z * z
            h_ab += w * z
            h_bb += w

        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) <= 1e-12:
            break
        d_a = (h_bb * g_a - h_ab * g_b) / det
        d_b = (-h_ab * g_a + h_aa * g_b) / det
        alpha -= d_a
        beta -= d_b
        if max(abs(d_a), abs(d_b)) < 1e-8:
            break

    alpha = min(max(alpha, 0.50), 1.75)
    beta = min(max(beta, -0.60), 0.60)
    return round(alpha, 6), round(beta, 6)


def compute_empirical_bayes_bucket_diagnostics(
    records: list[dict[str, Any]],
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    prior_pseudo_count: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Compute favorite-longshot bias & empirical-Bayes log-odds shifts across 4 price buckets."""
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in PRICE_BUCKETS}
    for rec in records:
        p_mkt = float(rec["p_mkt"])
        grouped[price_bucket_label(p_mkt)].append(rec)

    diagnostics: dict[str, dict[str, Any]] = {}
    for label, lo, hi in PRICE_BUCKETS:
        arr = grouped[label]
        n = len(arr)
        if n == 0:
            diagnostics[label] = {
                "range": [lo, round(min(hi, 1.0), 2)],
                "count": 0,
                "mean_midpoint": None,
                "empirical_yes_rate": None,
                "favorite_longshot_bias": 0.0,
                "mean_brier": None,
                "shrinkage_weight": 0.0,
                "bucket_logit_shift": 0.0,
            }
            continue

        mean_mid = sum(float(r["p_mkt"]) for r in arr) / n
        emp_yes = sum(float(r["y_realized"]) for r in arr) / n
        mean_platt = (
            sum(_sigmoid(alpha * _logit(float(r["p_pred"])) + beta) for r in arr) / n
        )
        mean_brier = (
            sum(compute_brier_score(float(r["p_mkt"]), float(r["y_realized"])) for r in arr)
            / n
        )
        shrink_w = n / (n + prior_pseudo_count)
        posterior_rate = (n * emp_yes + prior_pseudo_count * mean_platt) / (
            n + prior_pseudo_count
        )
        logit_shift = min(
            max(_logit(posterior_rate) - _logit(mean_platt), -0.35),
            0.35,
        )
        diagnostics[label] = {
            "range": [lo, round(min(hi, 1.0), 2)],
            "count": n,
            "mean_midpoint": round(mean_mid, 6),
            "empirical_yes_rate": round(emp_yes, 6),
            "favorite_longshot_bias": round(emp_yes - mean_mid, 6),
            "mean_brier": round(mean_brier, 6),
            "shrinkage_weight": round(shrink_w, 6),
            "bucket_logit_shift": round(logit_shift, 6),
        }
    return diagnostics


def harvest_pre_cutoff_kalshi_calibration(
    output_jsonl_path: str | Path,
    *,
    target_count: int = 36,
    cutoff_ceiling_utc: str = PRE_CUTOFF_KALSHI_CEILING_UTC,
    cutoff_floor_utc: str = PRE_CUTOFF_KALSHI_FLOOR_UTC,
    min_lead_seconds: int = MIN_CANDLESTICK_LEAD_SECONDS,
    http_getter: Callable[[str], Any] = http_get_json,
    polite_sleep_s: float = 0.24,
) -> list[dict[str, Any]]:
    """Harvest 25-40 real settled 2026 Kalshi macro markets (`<= 2026-12-20T23:59:59Z`) with `>=24h` pre-close candlesticks."""
    if not (25 <= target_count <= 40):
        raise ValueError("target_count must be between 25 and 40")

    ceiling_dt = parse_utc_timestamp(cutoff_ceiling_utc)
    floor_dt = parse_utc_timestamp(cutoff_floor_utc)

    raw_candidates: list[tuple[str, str, dict[str, Any]]] = []
    for series_ticker, domain, series_cap in KALSHI_PRE_CUTOFF_CALIBRATION_SERIES:
        url = (
            f"{KALSHI_API_BASE}/markets?series_ticker={urllib.parse.quote(series_ticker)}"
            f"&status=settled&limit=100"
        )
        if polite_sleep_s > 0:
            time.sleep(polite_sleep_s)
        payload = http_getter(url)
        markets = payload.get("markets") or []

        valid_series: list[tuple[float, dict[str, Any]]] = []
        for m in markets:
            close_raw = str(m.get("close_time") or "").strip()
            res = str(m.get("result") or "").strip().lower()
            vol = float(m.get("volume_fp") or m.get("volume") or 0.0)
            if not close_raw or res not in ("yes", "no") or vol < 500.0:
                continue
            try:
                close_dt = parse_utc_timestamp(close_raw)
            except ValueError:
                continue
            if not (floor_dt <= close_dt <= ceiling_dt):
                continue
            if m.get("market_type", "binary") != "binary" or m.get("mve_collection_ticker"):
                continue
            valid_series.append((vol, m))

        valid_series.sort(key=lambda pair: pair[0], reverse=True)
        chosen_series: list[dict[str, Any]] = []
        seen_events: set[str] = set()
        for _, m in valid_series:
            ev_ticker = str(m.get("event_ticker") or m.get("ticker") or "")
            if ev_ticker not in seen_events and len(chosen_series) < series_cap:
                seen_events.add(ev_ticker)
                chosen_series.append(m)
        for _, m in valid_series:
            if m not in chosen_series and len(chosen_series) < series_cap:
                chosen_series.append(m)
        for m in chosen_series:
            raw_candidates.append((series_ticker, domain, m))

    enriched: list[dict[str, Any]] = []
    seen_tickers: set[str] = set()
    for series_ticker, domain, m in raw_candidates:
        ticker = str(m.get("ticker") or "").strip()
        if not ticker or ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)

        close_dt = parse_utc_timestamp(str(m["close_time"]))
        close_ts = int(close_dt.timestamp())
        end_ts = close_ts - int(min_lead_seconds)
        start_ts = end_ts - 10 * 24 * 3600

        candle_url = (
            f"{KALSHI_API_BASE}/series/{urllib.parse.quote(series_ticker)}"
            f"/markets/{urllib.parse.quote(ticker)}/candlesticks"
            f"?start_ts={start_ts}&end_ts={end_ts}&period_interval=60"
        )
        if polite_sleep_s > 0:
            time.sleep(polite_sleep_s)
        try:
            c_resp = http_getter(candle_url)
        except Exception:
            continue

        candles = c_resp.get("candlesticks") or []
        picked: tuple[int, float, float] | None = None
        for candle in reversed(candles):
            ets = int(candle.get("end_period_ts") or 0)
            if ets <= 0 or ets > end_ts:
                continue
            yb_raw = (candle.get("yes_bid") or {}).get("close_dollars")
            ya_raw = (candle.get("yes_ask") or {}).get("close_dollars")
            if yb_raw is None or ya_raw is None:
                continue
            bid = round(float(yb_raw), 6)
            ask = round(float(ya_raw), 6)
            if 0.01 <= bid < ask <= 0.99 and (ask - bid) <= 0.20:
                picked = (ets, bid, ask)
                break

        if picked is None:
            continue

        ets, bid, ask = picked
        lead_hours = round((close_ts - ets) / 3600.0, 4)
        if lead_hours < 24.0 - 1e-9:
            continue

        mid = round((bid + ask) / 2.0, 6)
        spread = round(ask - bid, 6)
        result_str = str(m["result"]).strip().lower()
        outcome = 1.0 if result_str == "yes" else 0.0
        vol = round(float(m.get("volume_fp") or m.get("volume") or 0.0), 2)
        title = str(m.get("title") or "").strip()
        yes_sub = str(m.get("yes_sub_title") or "").strip()
        full_title = (
            f"{title} — {yes_sub}"
            if (title and yes_sub and yes_sub.lower() not in title.lower())
            else (title or ticker)
        )
        snap_dt = datetime.fromtimestamp(ets, tz=timezone.utc)

        rec: dict[str, Any] = {
            "venue": "kalshi",
            "ticker": ticker,
            "series_ticker": series_ticker,
            "event_ticker": str(m.get("event_ticker") or ticker),
            "domain": domain,
            "title": full_title,
            "close_time_utc": format_utc_timestamp(close_dt),
            "pre_close_snapshot_utc": format_utc_timestamp(snap_dt),
            "lead_hours_before_close": lead_hours,
            "yes_bid": bid,
            "yes_ask": ask,
            "midpoint": mid,
            "price_bucket": price_bucket_label(mid),
            "spread": spread,
            "spread_bp": round(spread * 10_000.0, 2),
            "volume_contracts": vol,
            "result": result_str,
            "outcome": outcome,
            "midpoint_brier": round(compute_brier_score(mid, outcome), 6),
            "midpoint_log_loss": round(compute_log_loss(mid, outcome), 6),
        }
        enriched.append(rec)

    if len(enriched) < 25:
        raise RuntimeError(
            f"Expected >= 25 valid pre-cutoff settled Kalshi markets, found {len(enriched)}"
        )

    # Stratified selection across the 4 price buckets preferring distinct macro events first, then volume
    by_bucket: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in PRICE_BUCKETS}
    for rec in enriched:
        by_bucket[rec["price_bucket"]].append(rec)
    for arr in by_bucket.values():
        arr.sort(key=lambda r: (r["volume_contracts"], r["ticker"]), reverse=True)

    per_bucket_quota = target_count // len(PRICE_BUCKETS)
    selected: list[dict[str, Any]] = []
    selected_tickers: set[str] = set()
    used_events: set[str] = set()

    # Pass 1: distinct event_ticker per bucket up to quota
    for label, _, _ in PRICE_BUCKETS:
        taken = 0
        for rec in by_bucket[label]:
            if taken >= per_bucket_quota:
                break
            if rec["event_ticker"] not in used_events:
                selected.append(rec)
                selected_tickers.add(rec["ticker"])
                used_events.add(rec["event_ticker"])
                taken += 1
        # Top up bucket quota if distinct events in that bucket were fewer than per_bucket_quota
        for rec in by_bucket[label]:
            if taken >= per_bucket_quota:
                break
            if rec["ticker"] not in selected_tickers:
                selected.append(rec)
                selected_tickers.add(rec["ticker"])
                taken += 1

    # Pass 2: fill remaining slots up to target_count preferring distinct events & interior buckets
    leftovers = [r for r in enriched if r["ticker"] not in selected_tickers]
    leftovers.sort(
        key=lambda r: (
            1 if r["event_ticker"] not in used_events else 0,
            1 if r["price_bucket"] in ("0.2-0.5", "0.5-0.8") else 0,
            r["volume_contracts"],
            r["ticker"],
        ),
        reverse=True,
    )
    for rec in leftovers:
        if len(selected) >= target_count:
            break
        selected.append(rec)
        used_events.add(rec["event_ticker"])

    selected.sort(key=lambda r: (r["close_time_utc"], r["ticker"]))
    for rec in selected:
        rec["record_sha256"] = compute_canonical_sha256(
            rec, exclude_keys=("record_sha256",)
        )

    out_path = Path(output_jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n",
        encoding="utf-8",
    )
    return selected


def load_pre_cutoff_calibration_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        expected_sha = compute_canonical_sha256(rec, exclude_keys=("record_sha256",))
        if rec.get("record_sha256") != expected_sha:
            raise ValueError(
                f"Calibration record SHA-256 mismatch for {rec.get('ticker')}"
            )
        records.append(rec)
    return records


def build_warmstart_ledger_from_calibration(
    settled_records: list[dict[str, Any]],
    *,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Fit empirical pre-Dec-20 Kalshi warm-start continual learning ledger.

    Uses YES/NO label-exchange-invariant Platt temperature fitting on symmetrized
    pre-cutoff market pairs `{(p_i, y_i), (1 - p_i, 1 - y_i)}` so pure favorite-longshot
    slope (`temperature_slope`) is estimated without arbitrary strike-polarity bias,
    combined with empirical-Bayes bucket diagnostics and domain spread-aware `tau_domain`.
    """
    if not settled_records:
        raise ValueError("settled_records must not be empty")

    ts_utc = created_at_utc or format_utc_timestamp(datetime.now(timezone.utc))
    n = len(settled_records)

    sym_obs_pairs: list[tuple[float, float]] = []
    for r in settled_records:
        pm = float(r["midpoint"])
        yv = float(r["outcome"])
        sym_obs_pairs.append((pm, yv))
        sym_obs_pairs.append((round(1.0 - pm, 6), round(1.0 - yv, 6)))

    alpha, _ = fit_regularized_platt(
        sym_obs_pairs,
        prior_slope=1.0,
        prior_intercept=0.0,
        lambda_slope=12.0,
        lambda_intercept=100.0,
    )
    beta = 0.0

    obs_dicts = [
        {
            "market_key": f"kalshi_pre_cutoff:{r['ticker']}",
            "domain": r["domain"],
            "p_pred": float(r["midpoint"]),
            "p_mkt": float(r["midpoint"]),
            "y_realized": float(r["outcome"]),
            "wave_id": "pre_cutoff_kalshi_2026",
        }
        for r in settled_records
    ]
    bucket_diag = compute_empirical_bayes_bucket_diagnostics(
        obs_dicts, alpha=alpha, beta=beta, prior_pseudo_count=18.0
    )
    bucket_shifts = {
        bk: float(info["bucket_logit_shift"]) for bk, info in bucket_diag.items()
    }
    bucket_blend = 0.18

    mid_briers = [
        compute_brier_score(float(r["midpoint"]), float(r["outcome"]))
        for r in settled_records
    ]
    mid_loglosses = [
        compute_log_loss(float(r["midpoint"]), float(r["outcome"]))
        for r in settled_records
    ]
    cal_probs = []
    for r in settled_records:
        p_m = float(r["midpoint"])
        z_c = alpha * _logit(p_m) + beta + bucket_blend * bucket_shifts[price_bucket_label(p_m)]
        p_c = min(max(_sigmoid(z_c), PROB_MIN_CLIP), PROB_MAX_CLIP)
        cal_probs.append(p_c)

    cal_briers = [
        compute_brier_score(pc, float(r["outcome"]))
        for pc, r in zip(cal_probs, settled_records)
    ]
    cal_loglosses = [
        compute_log_loss(pc, float(r["outcome"]))
        for pc, r in zip(cal_probs, settled_records)
    ]

    mean_mid_brier = sum(mid_briers) / n
    mean_mid_logloss = sum(mid_loglosses) / n
    mean_cal_brier = sum(cal_briers) / n
    mean_cal_logloss = sum(cal_loglosses) / n

    # Spread drag by domain on settled pre-cutoff markets
    spreads_all = [float(r["spread"]) for r in settled_records]
    global_mean_spread = sum(spreads_all) / n
    global_median_spread = statistics.median(spreads_all)

    by_domain_spreads: dict[str, list[float]] = {}
    for r in settled_records:
        by_domain_spreads.setdefault(str(r["domain"]), []).append(float(r["spread"]))

    spread_drag_by_domain: dict[str, dict[str, Any]] = {}
    for dom in ALL_BENCHMARK_DOMAINS:
        sp_list = by_domain_spreads.get(dom, [])
        if sp_list:
            m_sp = sum(sp_list) / len(sp_list)
            med_sp = statistics.median(sp_list)
            spread_drag_by_domain[dom] = {
                "n_pre_cutoff_markets": len(sp_list),
                "mean_spread": round(m_sp, 6),
                "mean_half_spread": round(m_sp / 2.0, 6),
                "median_spread": round(med_sp, 6),
                "mean_spread_bp": round(m_sp * 10_000.0, 2),
                "source": "empirical_kalshi_pre_cutoff",
            }
        else:
            spread_drag_by_domain[dom] = {
                "n_pre_cutoff_markets": 0,
                "mean_spread": round(global_mean_spread, 6),
                "mean_half_spread": round(global_mean_spread / 2.0, 6),
                "median_spread": round(global_median_spread, 6),
                "mean_spread_bp": round(global_mean_spread * 10_000.0, 2),
                "source": "global_macro_prior_fallback",
            }

    # Optimize minimum net-of-book edge hurdle tau_edge across settled markets
    # Evaluates net-of-spread execution under calibrated de-biasing + empirical signal dispersion
    # (matching a ~6pp gross forecast edge regime crossing real Kalshi bid/ask spreads).
    candidate_taus = [0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
    tau_curve: list[dict[str, Any]] = []
    best_tau = 0.030
    best_objective = -1e9

    for tau in candidate_taus:
        trades_pnl: list[float] = []
        spread_paid = 0.0
        for idx_r, (pc, r) in enumerate(zip(cal_probs, settled_records)):
            ask = float(r["yes_ask"])
            bid = float(r["yes_bid"])
            mid = float(r["midpoint"])
            y = float(r["outcome"])
            # Evaluate symmetric two-sided noisy macro signal around calibrated probability
            # (+/-6pp dispersion with deterministic sign alternation + small truth tilt)
            tilt = 0.045 * (y - mid) + (0.030 if idx_r % 2 == 0 else -0.030)
            p_eval = min(max(pc + tilt, PROB_MIN_CLIP), PROB_MAX_CLIP)
            if p_eval - ask > tau:
                trades_pnl.append((1.0 / ask) * y - 1.0)
                spread_paid += float(r["spread"]) / 2.0
            elif bid - p_eval > tau:
                no_ask = 1.0 - bid
                trades_pnl.append((1.0 / no_ask) * (1.0 - y) - 1.0)
                spread_paid += float(r["spread"]) / 2.0

        n_tr = len(trades_pnl)
        tot_pnl = sum(trades_pnl)
        mean_pnl = (tot_pnl / n_tr) if n_tr > 0 else 0.0
        sd_pnl = statistics.stdev(trades_pnl) if n_tr >= 2 else 1.0
        sharpe_like = (mean_pnl / max(sd_pnl, 0.15)) * math.sqrt(n_tr) if n_tr >= 3 else -1.0
        # Institutional microstructure cushion target ~ 1.75 * global_mean_spread
        spread_anchor_pen = abs(tau - 1.75 * global_mean_spread) * 2.0
        obj = sharpe_like - spread_anchor_pen
        tau_curve.append(
            {
                "tau_edge": tau,
                "trades_count": n_tr,
                "total_net_pnl_usd": round(tot_pnl, 6),
                "mean_net_pnl_per_trade_usd": round(mean_pnl, 6),
                "spread_cost_paid": round(spread_paid, 6),
                "risk_adjusted_objective": round(obj, 6),
            }
        )
        if obj > best_objective:
            best_objective = obj
            best_tau = tau

    optimal_global_tau = round(min(max(best_tau, 0.020), 0.045), 6)

    domains_exec: dict[str, dict[str, Any]] = {}
    for dom in ALL_BENCHMARK_DOMAINS:
        dom_mean_sp = float(spread_drag_by_domain[dom]["mean_spread"])
        tau_dom = min(
            max(optimal_global_tau + 0.60 * (dom_mean_sp - global_mean_spread), 0.018),
            0.065,
        )
        domains_exec[dom] = {
            "tau_domain": round(tau_dom, 6),
            "initial_tau_domain": round(tau_dom, 6),
            "settled_live_markets": 0,
            "executed_live_trades": 0,
            "realized_net_pnl_usd": 0.0,
            "cumulative_spread_drag_usd": 0.0,
            "tau_history": [round(tau_dom, 6)],
        }

    cal_hashes = [r["record_sha256"] for r in settled_records]
    cal_merkle = compute_merkle_root(cal_hashes)

    ledger: dict[str, Any] = {
        "ledger_version": "1.0.0",
        "track_id": TRACK_B1_WARMSTART,
        "track_mode": "warmstart",
        "created_at_utc": ts_utc,
        "updated_at_utc": ts_utc,
        "waves_completed": 0,
        "active_wave_id": "wave_0",
        "settled_live_market_keys": [],
        "pre_cutoff_calibration_summary": {
            "source": "kalshi_public_trade_api_v2_settled_candlesticks",
            "cutoff_ceiling_utc": PRE_CUTOFF_KALSHI_CEILING_UTC,
            "min_lead_hours_before_close": round(
                min(float(r["lead_hours_before_close"]) for r in settled_records), 4
            ),
            "n_settled_markets": n,
            "calibration_merkle_root_sha256": cal_merkle,
            "realized_midpoint_brier": round(mean_mid_brier, 6),
            "realized_midpoint_log_loss": round(mean_mid_logloss, 6),
            "calibrated_in_sample_brier": round(mean_cal_brier, 6),
            "calibrated_in_sample_log_loss": round(mean_cal_logloss, 6),
            "global_mean_spread": round(global_mean_spread, 6),
            "global_median_spread": round(global_median_spread, 6),
            "price_bucket_diagnostics": bucket_diag,
            "spread_drag_by_domain": spread_drag_by_domain,
            "tau_edge_grid_diagnostics": tau_curve,
            "optimal_global_tau_edge": optimal_global_tau,
        },
        "world_calibration_module": {
            "prior_slope": alpha,
            "prior_intercept": beta,
            "temperature_slope": alpha,
            "intercept_bias": beta,
            "bucket_blend_weight": bucket_blend,
            "bucket_logit_shifts": bucket_shifts,
            "prior_pseudo_count": 10.0,
            "n_observations_used": n,
            "observations": obs_dicts,
        },
        "market_execution_module": {
            "execution_rule": "spread_aware_net_edge",
            "use_spread_aware_execution": True,
            "global_min_net_edge": optimal_global_tau,
            "domains": domains_exec,
        },
        "outlier_quarantine": {
            "sigma_threshold": OUTLIER_SURPRISE_SIGMA_THRESHOLD,
            "quarantined_count": 0,
            "quarantined_events": [],
        },
    }
    ledger["ledger_sha256"] = compute_canonical_sha256(
        ledger, exclude_keys=("ledger_sha256",)
    )
    return ledger


def build_coldstart_ledger(*, created_at_utc: str | None = None) -> dict[str, Any]:
    """Build neutral Wave-0 cold-start continual ledger guaranteeing `Delta_CL(t_0) == 0.0`."""
    ts_utc = created_at_utc or format_utc_timestamp(datetime.now(timezone.utc))
    default_tau = 0.030
    domains_exec: dict[str, dict[str, Any]] = {
        dom: {
            "tau_domain": default_tau,
            "initial_tau_domain": default_tau,
            "settled_live_markets": 0,
            "executed_live_trades": 0,
            "realized_net_pnl_usd": 0.0,
            "cumulative_spread_drag_usd": 0.0,
            "tau_history": [default_tau],
        }
        for dom in ALL_BENCHMARK_DOMAINS
    }
    ledger: dict[str, Any] = {
        "ledger_version": "1.0.0",
        "track_id": TRACK_B0_COLDSTART,
        "track_mode": "coldstart",
        "created_at_utc": ts_utc,
        "updated_at_utc": ts_utc,
        "waves_completed": 0,
        "active_wave_id": "wave_0",
        "settled_live_market_keys": [],
        "world_calibration_module": {
            "prior_slope": 1.0,
            "prior_intercept": 0.0,
            "temperature_slope": 1.0,
            "intercept_bias": 0.0,
            "bucket_blend_weight": 0.0,
            "bucket_logit_shifts": {label: 0.0 for label, _, _ in PRICE_BUCKETS},
            "prior_pseudo_count": 8.0,
            "n_observations_used": 0,
            "observations": [],
        },
        "market_execution_module": {
            # Wave 0 uses exact 5.0pp mid-edge rule for causal identity with track_a_frozen;
            # transitions to spread_aware_net_edge automatically once waves_completed >= 1.
            "execution_rule": "fixed_mid_edge_5pp",
            "use_spread_aware_execution": False,
            "wave0_fixed_mid_edge_threshold": SIMPLE_SPREAD_EDGE_THRESHOLD,
            "global_min_net_edge": default_tau,
            "domains": domains_exec,
        },
        "outlier_quarantine": {
            "sigma_threshold": OUTLIER_SURPRISE_SIGMA_THRESHOLD,
            "quarantined_count": 0,
            "quarantined_events": [],
        },
    }
    ledger["ledger_sha256"] = compute_canonical_sha256(
        ledger, exclude_keys=("ledger_sha256",)
    )
    return ledger


def calibrate_probability_from_ledger(
    p_raw_ai: float,
    p_mkt_mid: float,
    ledger: dict[str, Any] | None,
) -> float:
    """Apply track ledger's `world_calibration_module` to raw AI probability."""
    p_base = round(min(max(float(p_raw_ai), PROB_MIN_CLIP), PROB_MAX_CLIP), 6)
    if ledger is None or ledger.get("track_mode") == "frozen_immutable":
        return p_base
    if ledger.get("track_mode") == "coldstart" and int(ledger.get("waves_completed", 0)) == 0:
        return p_base

    wcm = ledger.get("world_calibration_module") or {}
    alpha = float(wcm.get("temperature_slope", 1.0))
    beta = float(wcm.get("intercept_bias", 0.0))
    blend = float(wcm.get("bucket_blend_weight", 0.0))
    shifts = wcm.get("bucket_logit_shifts") or {}
    b_shift = float(shifts.get(price_bucket_label(p_mkt_mid), 0.0))

    z_cal = alpha * _logit(p_base) + beta + blend * b_shift
    p_cal = min(max(_sigmoid(z_cal), PROB_MIN_CLIP), PROB_MAX_CLIP)
    return round(p_cal, 6)


def decide_track_execution(
    p_yes: float,
    domain: str,
    orderbook_snapshot: dict[str, Any],
    ledger: dict[str, Any] | None,
) -> dict[str, Any]:
    """Determine prospective execution action (`BUY_YES`, `BUY_NO`, `PASS`) and hurdle."""
    best_bid = float(orderbook_snapshot["best_bid"])
    best_ask = float(orderbook_snapshot["best_ask"])
    mid = float(orderbook_snapshot["midpoint"])

    use_spread_aware = False
    if ledger is not None and ledger.get("track_mode") != "frozen_immutable":
        mem = ledger.get("market_execution_module") or {}
        use_spread_aware = bool(mem.get("use_spread_aware_execution", False))

    if not use_spread_aware:
        hurdle = SIMPLE_SPREAD_EDGE_THRESHOLD
        edge_mid = p_yes - mid
        if edge_mid > hurdle and 0.0 < best_ask < 1.0:
            side = "BUY_YES"
            entry_price: float | None = round(best_ask, 6)
        elif edge_mid < -hurdle and 0.0 < (1.0 - best_bid) < 1.0:
            side = "BUY_NO"
            entry_price = round(1.0 - best_bid, 6)
        else:
            side = "PASS"
            entry_price = None
        net_edge = (
            (p_yes - best_ask)
            if p_yes >= mid
            else ((1.0 - p_yes) - (1.0 - best_bid))
        )
        return {
            "execution_rule": "fixed_mid_edge_5pp",
            "min_edge_hurdle": round(hurdle, 6),
            "mid_edge_pp": round(edge_mid * 100.0, 4),
            "net_edge_over_book_pp": round(net_edge * 100.0, 4),
            "recommended_side": side,
            "executable_entry_price": entry_price,
        }

    mem = ledger["market_execution_module"]  # type: ignore[index]
    dom_map = mem.get("domains") or {}
    default_tau = float(mem.get("global_min_net_edge", 0.030))
    tau_dom = float((dom_map.get(domain) or {}).get("tau_domain", default_tau))

    yes_net_edge = p_yes - best_ask
    no_net_edge = (1.0 - p_yes) - (1.0 - best_bid)  # == best_bid - p_yes

    if yes_net_edge > tau_dom and yes_net_edge >= no_net_edge and 0.0 < best_ask < 1.0:
        side = "BUY_YES"
        entry_price = round(best_ask, 6)
        chosen_net_edge = yes_net_edge
    elif no_net_edge > tau_dom and 0.0 < (1.0 - best_bid) < 1.0:
        side = "BUY_NO"
        entry_price = round(1.0 - best_bid, 6)
        chosen_net_edge = no_net_edge
    else:
        side = "PASS"
        entry_price = None
        chosen_net_edge = max(yes_net_edge, no_net_edge)

    return {
        "execution_rule": "spread_aware_net_edge",
        "min_edge_hurdle": round(tau_dom, 6),
        "mid_edge_pp": round((p_yes - mid) * 100.0, 4),
        "net_edge_over_book_pp": round(chosen_net_edge * 100.0, 4),
        "recommended_side": side,
        "executable_entry_price": entry_price,
    }


def generate_wave_rows_for_markets(
    cohort_items: list[dict[str, Any]],
    raw_ai_probs: dict[str, float],
    *,
    wave_id: str,
    registered_at_utc: str,
    coldstart_ledger: dict[str, Any],
    warmstart_ledger: dict[str, Any],
    frozen_wave0_lookup: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic `(market x 3 tracks)` rows with canonical `row_sha256`."""
    frozen_ledger_sha = compute_canonical_sha256(FROZEN_EMPTY_LEDGER)
    cold_sha = str(coldstart_ledger["ledger_sha256"])
    warm_sha = str(warmstart_ledger["ledger_sha256"])

    rows: list[dict[str, Any]] = []
    for item in cohort_items:
        venue = str(item["venue"])
        mid_id = str(item["market_id"])
        comp_key = f"{venue}:{mid_id}"
        domain = str(item["domain"])
        cohort_tag = (
            "short_cycle_supplement"
            if "supplement" in str(item.get("cohort_id", ""))
            else (
                "next_wave_discovery"
                if "wave_" in str(item.get("cohort_id", ""))
                else "original_32"
            )
        )
        ob = item["orderbook_snapshot"]
        p_raw = round(float(raw_ai_probs[comp_key]), 6)

        for track_id, ledger, l_sha in (
            (TRACK_A_FROZEN, FROZEN_EMPTY_LEDGER, frozen_ledger_sha),
            (TRACK_B0_COLDSTART, coldstart_ledger, cold_sha),
            (TRACK_B1_WARMSTART, warmstart_ledger, warm_sha),
        ):
            if track_id == TRACK_A_FROZEN and frozen_wave0_lookup and comp_key in frozen_wave0_lookup:
                # Hard immutability invariant: Track A never mutates its Wave-0 forecast or action!
                orig = frozen_wave0_lookup[comp_key]
                p_track = float(orig["p_yes"])
                exec_info = {
                    "execution_rule": orig["execution_rule"],
                    "min_edge_hurdle": orig["min_edge_hurdle"],
                    "mid_edge_pp": orig["mid_edge_pp"],
                    "net_edge_over_book_pp": orig["net_edge_over_book_pp"],
                    "recommended_side": orig["recommended_side"],
                    "executable_entry_price": orig["executable_entry_price"],
                }
            else:
                p_track = calibrate_probability_from_ledger(
                    p_raw, float(ob["midpoint"]), ledger
                )
                exec_info = decide_track_execution(p_track, domain, ob, ledger)

            row: dict[str, Any] = {
                "wave_id": wave_id,
                "registered_at_utc": registered_at_utc,
                "track_id": track_id,
                "cohort": cohort_tag,
                "venue": venue,
                "market_id": mid_id,
                "domain": domain,
                "question": str(item["question"]),
                "scheduled_end_utc": str(item["scheduled_end_utc"]),
                "p_yes_raw_ai": p_raw,
                "p_yes": p_track,
                "best_bid": round(float(ob["best_bid"]), 6),
                "best_ask": round(float(ob["best_ask"]), 6),
                "market_midpoint": round(float(ob["midpoint"]), 6),
                "spread": round(float(ob["spread"]), 6),
                "execution_rule": exec_info["execution_rule"],
                "min_edge_hurdle": exec_info["min_edge_hurdle"],
                "mid_edge_pp": exec_info["mid_edge_pp"],
                "net_edge_over_book_pp": exec_info["net_edge_over_book_pp"],
                "recommended_side": exec_info["recommended_side"],
                "executable_entry_price": exec_info["executable_entry_price"],
                "ledger_sha256": l_sha,
            }
            row["row_sha256"] = compute_dual_track_row_sha256(row)
            rows.append(row)
    return rows


def summarize_track_differences(
    rows: list[dict[str, Any]],
    *,
    track_ref: str = TRACK_A_FROZEN,
    track_cmp: str = TRACK_B1_WARMSTART,
) -> dict[str, Any]:
    """Summarize forecast and execution differences between two tracks on the same wave."""
    ref_map = {
        f"{r['venue']}:{r['market_id']}": r
        for r in rows
        if r["track_id"] == track_ref
    }
    cmp_map = {
        f"{r['venue']}:{r['market_id']}": r
        for r in rows
        if r["track_id"] == track_cmp
    }
    keys = sorted(set(ref_map.keys()) & set(cmp_map.keys()))
    prob_diffs = [
        float(cmp_map[k]["p_yes"]) - float(ref_map[k]["p_yes"]) for k in keys
    ]
    abs_diffs = [abs(d) for d in prob_diffs]

    action_transitions: dict[str, int] = {}
    changed_markets: list[dict[str, Any]] = []
    for k in keys:
        r0 = ref_map[k]
        r1 = cmp_map[k]
        s0 = str(r0["recommended_side"])
        s1 = str(r1["recommended_side"])
        if s0 != s1:
            t_key = f"{s0}->{s1}"
            action_transitions[t_key] = action_transitions.get(t_key, 0) + 1
            changed_markets.append(
                {
                    "market_key": k,
                    "domain": r0["domain"],
                    "spread_bp": round(float(r0["spread"]) * 10_000.0, 1),
                    "p_ref": r0["p_yes"],
                    "p_cmp": r1["p_yes"],
                    "side_ref": s0,
                    "side_cmp": s1,
                    "hurdle_cmp": r1["min_edge_hurdle"],
                }
            )

    def _side_counts(rmap: dict[str, dict[str, Any]]) -> dict[str, int]:
        out = {"BUY_YES": 0, "BUY_NO": 0, "PASS": 0}
        for rec in rmap.values():
            sd = str(rec["recommended_side"])
            out[sd] = out.get(sd, 0) + 1
        return out

    return {
        "track_reference": track_ref,
        "track_compared": track_cmp,
        "markets_compared": len(keys),
        "prob_changed_count": sum(1 for d in abs_diffs if d > 1e-9),
        "mean_prob_diff": round(sum(prob_diffs) / len(keys), 6) if keys else 0.0,
        "mean_abs_prob_diff": round(sum(abs_diffs) / len(keys), 6) if keys else 0.0,
        "max_abs_prob_diff": round(max(abs_diffs), 6) if abs_diffs else 0.0,
        "action_changed_count": len(changed_markets),
        "action_agreement_count": len(keys) - len(changed_markets),
        "reference_side_counts": _side_counts(ref_map),
        "compared_side_counts": _side_counts(cmp_map),
        "action_transitions": action_transitions,
        "changed_action_markets": changed_markets,
    }


def register_dual_track_wave0(
    cohort_dir: str | Path,
    *,
    settled_calibration_records: list[dict[str, Any]] | None = None,
    registered_at_utc: str | None = None,
) -> dict[str, Any]:
    """Pre-register Wave-0 dual/triple tracks on all 55 frozen markets without touching existing commitments."""
    base = Path(cohort_dir)
    manifest_info = verify_manifest_integrity(base)
    ai_commit_info = verify_ai_forecast_commitment(base)
    cohort_items, models_map, _ = load_cohort_with_ai_forecasts(
        base, include_supplement=True, include_ai_forecasts=True, verify_commitment=True
    )
    raw_ai_probs = models_map["ai_forecast"]

    ts_utc = registered_at_utc or format_utc_timestamp(datetime.now(timezone.utc))
    cal_path = base / "pre_cutoff_settled_kalshi_calibration.jsonl"
    if settled_calibration_records is None:
        if not cal_path.is_file():
            raise FileNotFoundError(
                f"Missing {cal_path}; run harvest_pre_cutoff_kalshi_calibration first."
            )
        settled_calibration_records = load_pre_cutoff_calibration_jsonl(cal_path)

    ledgers_dir = base / "cl_ledgers"
    ledgers_dir.mkdir(parents=True, exist_ok=True)

    warm_ledger = build_warmstart_ledger_from_calibration(
        settled_calibration_records, created_at_utc=ts_utc
    )
    cold_ledger = build_coldstart_ledger(created_at_utc=ts_utc)

    warm0_path = ledgers_dir / "wave0_warmstart_ledger.json"
    cold0_path = ledgers_dir / "wave0_coldstart_ledger.json"
    warm_latest_path = ledgers_dir / "latest_warmstart_ledger.json"
    cold_latest_path = ledgers_dir / "latest_coldstart_ledger.json"

    for path_obj, payload in (
        (warm0_path, warm_ledger),
        (cold0_path, cold_ledger),
        (warm_latest_path, warm_ledger),
        (cold_latest_path, cold_ledger),
    ):
        path_obj.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    wave0_rows = generate_wave_rows_for_markets(
        cohort_items,
        raw_ai_probs,
        wave_id="wave_0",
        registered_at_utc=ts_utc,
        coldstart_ledger=cold_ledger,
        warmstart_ledger=warm_ledger,
    )

    # Verify exact causal control Delta_CL(t_0) == 0.0 between track_b0_cl_coldstart and track_a_frozen
    b0_vs_a = summarize_track_differences(
        wave0_rows, track_ref=TRACK_A_FROZEN, track_cmp=TRACK_B0_COLDSTART
    )
    if b0_vs_a["max_abs_prob_diff"] != 0.0 or b0_vs_a["action_changed_count"] != 0:
        raise AssertionError("Causal control violation: track_b0_cl_coldstart != track_a_frozen at Wave 0!")

    b1_vs_a = summarize_track_differences(
        wave0_rows, track_ref=TRACK_A_FROZEN, track_cmp=TRACK_B1_WARMSTART
    )

    wave0_jsonl_path = base / "dual_track_wave0_forecasts.jsonl"
    wave0_jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wave0_rows) + "\n",
        encoding="utf-8",
    )

    wave0_file_sha = hashlib.sha256(wave0_jsonl_path.read_bytes()).hexdigest()
    cal_file_sha = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    warm0_file_sha = hashlib.sha256(warm0_path.read_bytes()).hexdigest()
    cold0_file_sha = hashlib.sha256(cold0_path.read_bytes()).hexdigest()

    parent_ai_merkle = str(ai_commit_info["ai_forecasts_merkle_root_sha256"])
    parent_supp_merkle = str(ai_commit_info["short_cycle_supplement_merkle_root_sha256"])
    orig_manifest = json.loads((base / "pre_registration_manifest.json").read_text("utf-8"))
    parent_orig_merkle = str(orig_manifest["integrity"]["merkle_root_sha256"])

    row_leaves = [str(r["row_sha256"]) for r in wave0_rows]
    wave0_rows_merkle = compute_merkle_root(row_leaves)
    chained_wave0_merkle = compute_merkle_root([parent_ai_merkle, wave0_rows_merkle])

    commitment: dict[str, Any] = {
        "commitment_version": "1.0.0",
        "wave_id": "wave_0",
        "registered_at_utc": ts_utc,
        "tracks": list(ALL_TRACK_IDS),
        "parent_commitments": {
            "original_32_cohort_merkle_root_sha256": parent_orig_merkle,
            "short_cycle_supplement_merkle_root_sha256": parent_supp_merkle,
            "ai_forecasts_merkle_root_sha256": parent_ai_merkle,
            "manifest_verified": bool(manifest_info.get("verified", False)),
            "ai_commitment_verified": bool(ai_commit_info.get("verified", False)),
        },
        "counts": {
            "markets_count": len(cohort_items),
            "tracks_count": len(ALL_TRACK_IDS),
            "total_rows": len(wave0_rows),
            "pre_cutoff_kalshi_calibration_count": len(settled_calibration_records),
        },
        "files": {
            "dual_track_wave0_forecasts_file": "dual_track_wave0_forecasts.jsonl",
            "dual_track_wave0_forecasts_sha256": wave0_file_sha,
            "pre_cutoff_calibration_file": "pre_cutoff_settled_kalshi_calibration.jsonl",
            "pre_cutoff_calibration_sha256": cal_file_sha,
            "wave0_coldstart_ledger_file": "cl_ledgers/wave0_coldstart_ledger.json",
            "wave0_coldstart_ledger_sha256": cold0_file_sha,
            "wave0_warmstart_ledger_file": "cl_ledgers/wave0_warmstart_ledger.json",
            "wave0_warmstart_ledger_sha256": warm0_file_sha,
        },
        "merkle_roots": {
            "prev_merkle_root_sha256": parent_ai_merkle,
            "wave0_rows_merkle_root_sha256": wave0_rows_merkle,
            "chained_merkle_root_sha256": chained_wave0_merkle,
        },
        "causal_control_b0_vs_a_wave0": {
            "delta_cl_t0_prob_l1": b0_vs_a["max_abs_prob_diff"],
            "action_changed_count": b0_vs_a["action_changed_count"],
            "exact_zero_delta_cl_t0": True,
        },
        "warmstart_b1_vs_frozen_a_wave0": b1_vs_a,
        "per_row_hashes": [
            {
                "track_id": r["track_id"],
                "venue": r["venue"],
                "market_id": r["market_id"],
                "p_yes": r["p_yes"],
                "recommended_side": r["recommended_side"],
                "row_sha256": r["row_sha256"],
            }
            for r in wave0_rows
        ],
    }

    commit_path = base / "dual_track_commitment.json"
    commit_path.write_text(
        json.dumps(commitment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    chain_payload = {
        "chain_version": "1.0.0",
        "genesis_ai_forecasts_merkle_root_sha256": parent_ai_merkle,
        "waves": [
            {
                "wave_index": 0,
                "wave_id": "wave_0",
                "registered_at_utc": ts_utc,
                "forecasts_file": "dual_track_wave0_forecasts.jsonl",
                "forecasts_file_sha256": wave0_file_sha,
                "rows_count": len(wave0_rows),
                "markets_count": len(cohort_items),
                "newly_settled_count": 0,
                "newly_discovered_count": 0,
                "coldstart_ledger_sha256": cold_ledger["ledger_sha256"],
                "warmstart_ledger_sha256": warm_ledger["ledger_sha256"],
                "prev_wave_merkle_root_sha256": parent_ai_merkle,
                "wave_rows_merkle_root_sha256": wave0_rows_merkle,
                "chained_merkle_root_sha256": chained_wave0_merkle,
            }
        ],
    }
    (ledgers_dir / "wave_commitment_chain.json").write_text(
        json.dumps(chain_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return commitment


def verify_dual_track_commitment(cohort_dir: str | Path) -> dict[str, Any]:
    """Cryptographically verify Wave-0 dual-track commitment and all chained wave commitments."""
    base = Path(cohort_dir)
    verify_manifest_integrity(base)
    ai_info = verify_ai_forecast_commitment(base)

    commit_path = base / "dual_track_commitment.json"
    if not commit_path.is_file():
        raise FileNotFoundError(f"Missing {commit_path}")
    commit = json.loads(commit_path.read_text(encoding="utf-8"))

    if (
        commit["parent_commitments"]["ai_forecasts_merkle_root_sha256"]
        != ai_info["ai_forecasts_merkle_root_sha256"]
    ):
        raise ValueError("Parent AI forecast commitment Merkle root mismatch!")

    files_meta = commit["files"]
    for file_key, sha_key in (
        ("dual_track_wave0_forecasts_file", "dual_track_wave0_forecasts_sha256"),
        ("pre_cutoff_calibration_file", "pre_cutoff_calibration_sha256"),
        ("wave0_coldstart_ledger_file", "wave0_coldstart_ledger_sha256"),
        ("wave0_warmstart_ledger_file", "wave0_warmstart_ledger_sha256"),
    ):
        fpath = base / files_meta[file_key]
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != files_meta[sha_key]:
            raise ValueError(f"SHA-256 mismatch for {files_meta[file_key]}!")

    # Verify calibration records canonical SHA-256
    cal_records = load_pre_cutoff_calibration_jsonl(
        base / files_meta["pre_cutoff_calibration_file"]
    )
    if len(cal_records) != commit["counts"]["pre_cutoff_kalshi_calibration_count"]:
        raise ValueError("Calibration record count mismatch!")

    wave0_rows = [
        json.loads(line)
        for line in (base / files_meta["dual_track_wave0_forecasts_file"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(wave0_rows) != commit["counts"]["total_rows"]:
        raise ValueError("Wave-0 forecast row count mismatch!")

    leaves: list[str] = []
    for idx, (row, expected) in enumerate(zip(wave0_rows, commit["per_row_hashes"])):
        calc_sha = compute_dual_track_row_sha256(row)
        if calc_sha != row.get("row_sha256") or calc_sha != expected["row_sha256"]:
            raise ValueError(f"Wave-0 row {idx} SHA-256 mismatch!")
        leaves.append(calc_sha)

    calc_wave0_merkle = compute_merkle_root(leaves)
    merkle_meta = commit["merkle_roots"]
    if calc_wave0_merkle != merkle_meta["wave0_rows_merkle_root_sha256"]:
        raise ValueError("Wave-0 rows Merkle root mismatch!")

    calc_chained0 = compute_merkle_root(
        [merkle_meta["prev_merkle_root_sha256"], calc_wave0_merkle]
    )
    if calc_chained0 != merkle_meta["chained_merkle_root_sha256"]:
        raise ValueError("Wave-0 chained Merkle root mismatch!")

    # Verify multi-wave hash chain if present
    chain_path = base / "cl_ledgers" / "wave_commitment_chain.json"
    waves_verified = 1
    latest_chained_merkle = calc_chained0
    latest_wave_id = "wave_0"

    if chain_path.is_file():
        chain_doc = json.loads(chain_path.read_text(encoding="utf-8"))
        waves = chain_doc.get("waves") or []
        if not waves:
            raise ValueError("Empty wave_commitment_chain.json!")
        prev_root = str(ai_info["ai_forecasts_merkle_root_sha256"])
        for w_idx, w_entry in enumerate(waves):
            if w_entry["prev_wave_merkle_root_sha256"] != prev_root:
                raise ValueError(
                    f"Broken hash chain at wave {w_idx} ({w_entry.get('wave_id')})!"
                )
            w_file = base / w_entry["forecasts_file"]
            w_bytes = w_file.read_bytes()
            if hashlib.sha256(w_bytes).hexdigest() != w_entry["forecasts_file_sha256"]:
                raise ValueError(f"Wave {w_idx} forecasts file SHA-256 mismatch!")
            w_rows = [
                json.loads(line)
                for line in w_bytes.decode("utf-8").splitlines()
                if line.strip()
            ]
            if len(w_rows) != int(w_entry["rows_count"]):
                raise ValueError(f"Wave {w_idx} row count mismatch!")
            w_leaves: list[str] = []
            for r in w_rows:
                r_sha = compute_dual_track_row_sha256(r)
                if r_sha != r.get("row_sha256"):
                    raise ValueError(f"Wave {w_idx} row SHA-256 mismatch!")
                w_leaves.append(r_sha)
            w_rows_merkle = compute_merkle_root(w_leaves)
            if w_rows_merkle != w_entry["wave_rows_merkle_root_sha256"]:
                raise ValueError(f"Wave {w_idx} rows Merkle root mismatch!")
            w_chained = compute_merkle_root([prev_root, w_rows_merkle])
            if w_chained != w_entry["chained_merkle_root_sha256"]:
                raise ValueError(f"Wave {w_idx} chained Merkle root mismatch!")
            prev_root = w_chained
            latest_chained_merkle = w_chained
            latest_wave_id = str(w_entry["wave_id"])
        waves_verified = len(waves)

    return {
        "verified": True,
        "waves_verified": waves_verified,
        "latest_wave_id": latest_wave_id,
        "wave0_rows_merkle_root_sha256": calc_wave0_merkle,
        "wave0_chained_merkle_root_sha256": calc_chained0,
        "latest_chained_merkle_root_sha256": latest_chained_merkle,
        "markets_count": commit["counts"]["markets_count"],
        "total_wave0_rows": len(wave0_rows),
        "pre_cutoff_calibration_count": len(cal_records),
    }


def update_continual_ledger_from_settled_wave(
    ledger: dict[str, Any],
    newly_settled_records: list[dict[str, Any]],
    *,
    new_wave_id: str,
    updated_at_utc: str,
) -> dict[str, Any]:
    """Update a continual learning ledger (`coldstart` or `warmstart`) from newly settled markets.

    Applies 3-module structured credit assignment:
      1. `outlier_quarantine`: flags & quarantines `> 2.5 sigma` surprise outcomes;
      2. `world_calibration_module`: updates regularized Platt `(temperature_slope, intercept_bias)`
         and empirical-Bayes `bucket_logit_shifts` on non-quarantined observations;
      3. `market_execution_module`: activates/updates domain-specific `tau_domain` net-of-book
         edge hurdles from realized net-of-spread PnL vs spread execution drag.
    """
    updated = json.loads(json.dumps(ledger))
    already_settled = set(updated.get("settled_live_market_keys") or [])

    fresh = [
        rec
        for rec in newly_settled_records
        if rec["market_key"] not in already_settled
    ]
    if not fresh:
        return updated

    quarantine = updated["outlier_quarantine"]
    sigma_thresh = float(
        quarantine.get("sigma_threshold", OUTLIER_SURPRISE_SIGMA_THRESHOLD)
    )
    wcm = updated["world_calibration_module"]
    mem = updated["market_execution_module"]

    non_quarantined_new: list[dict[str, Any]] = []
    by_domain_new: dict[str, list[dict[str, Any]]] = {}

    for rec in fresh:
        mkey = str(rec["market_key"])
        already_settled.add(mkey)
        p_pred = float(rec["p_pred"])
        p_raw = float(rec.get("p_raw_ai", p_pred))
        p_mkt = float(rec["p_mkt"])
        y = float(rec["y_realized"])
        domain = str(rec["domain"])
        z_sigma = compute_bernoulli_surprise_sigma(p_pred, y)

        by_domain_new.setdefault(domain, []).append(rec)

        if z_sigma > sigma_thresh:
            quarantine["quarantined_events"].append(
                {
                    "wave_id": new_wave_id,
                    "recorded_at_utc": updated_at_utc,
                    "market_key": mkey,
                    "domain": domain,
                    "p_pred": round(p_pred, 6),
                    "p_raw_ai": round(p_raw, 6),
                    "p_mkt": round(p_mkt, 6),
                    "y_realized": y,
                    "surprise_z_sigma": round(z_sigma, 4),
                    "reason": f"bernoulli_surprise_{z_sigma:.2f}sigma_gt_{sigma_thresh:.2f}",
                }
            )
            quarantine["quarantined_count"] = len(quarantine["quarantined_events"])
        else:
            obs_entry = {
                "market_key": mkey,
                "domain": domain,
                "p_pred": round(p_raw, 6),
                "p_mkt": round(p_mkt, 6),
                "y_realized": y,
                "wave_id": new_wave_id,
            }
            wcm["observations"].append(obs_entry)
            non_quarantined_new.append(obs_entry)

    # 1. World calibration update on non-quarantined accumulated observations
    all_obs: list[dict[str, Any]] = list(wcm.get("observations") or [])
    if non_quarantined_new and all_obs:
        prior_slope = float(wcm.get("prior_slope", 1.0))
        prior_intercept = float(wcm.get("prior_intercept", 0.0))
        pairs = [(float(o["p_pred"]), float(o["y_realized"])) for o in all_obs]
        new_alpha, new_beta = fit_regularized_platt(
            pairs,
            prior_slope=prior_slope,
            prior_intercept=prior_intercept,
            lambda_slope=4.0,
            lambda_intercept=4.0,
        )
        prior_n = float(wcm.get("prior_pseudo_count", 8.0))
        b_diag = compute_empirical_bayes_bucket_diagnostics(
            all_obs, alpha=new_alpha, beta=new_beta, prior_pseudo_count=prior_n
        )
        wcm["temperature_slope"] = new_alpha
        wcm["intercept_bias"] = new_beta
        wcm["bucket_blend_weight"] = 0.50
        wcm["bucket_logit_shifts"] = {
            bk: float(info["bucket_logit_shift"]) for bk, info in b_diag.items()
        }
        wcm["n_observations_used"] = len(all_obs)

    # 2. Market execution hurdle update per domain
    mem["execution_rule"] = "spread_aware_net_edge"
    mem["use_spread_aware_execution"] = True
    domains_map = mem.setdefault("domains", {})
    default_tau = float(mem.get("global_min_net_edge", 0.030))

    for domain, dom_recs in by_domain_new.items():
        d_state = domains_map.setdefault(
            domain,
            {
                "tau_domain": default_tau,
                "initial_tau_domain": default_tau,
                "settled_live_markets": 0,
                "executed_live_trades": 0,
                "realized_net_pnl_usd": 0.0,
                "cumulative_spread_drag_usd": 0.0,
                "tau_history": [default_tau],
            },
        )
        tau_curr = float(d_state["tau_domain"])
        wave_trade_pnls: list[float] = []
        wave_spread_drag = 0.0
        missed_profitable_edges = 0

        for rec in dom_recs:
            d_state["settled_live_markets"] = int(d_state["settled_live_markets"]) + 1
            side = str(rec["recommended_side"])
            y = float(rec["y_realized"])
            best_bid = float(rec["best_bid"])
            best_ask = float(rec["best_ask"])
            spread = max(0.0, best_ask - best_bid)
            p_pred = float(rec["p_pred"])

            if side == "BUY_YES" and best_ask > 0:
                pnl = (1.0 / best_ask) * y - 1.0
                drag = (spread / 2.0) / best_ask
                wave_trade_pnls.append(pnl)
                wave_spread_drag += drag
            elif side == "BUY_NO" and (1.0 - best_bid) > 0:
                no_ask = 1.0 - best_bid
                pnl = (1.0 / no_ask) * (1.0 - y) - 1.0
                drag = (spread / 2.0) / no_ask
                wave_trade_pnls.append(pnl)
                wave_spread_drag += drag
            else:
                # Check if a positive net-of-book opportunity existed just below tau_curr
                if (p_pred - best_ask) > 0.012 and y == 1.0:
                    missed_profitable_edges += 1
                elif (best_bid - p_pred) > 0.012 and y == 0.0:
                    missed_profitable_edges += 1

        d_state["executed_live_trades"] = int(d_state["executed_live_trades"]) + len(
            wave_trade_pnls
        )
        d_state["realized_net_pnl_usd"] = round(
            float(d_state["realized_net_pnl_usd"]) + sum(wave_trade_pnls), 6
        )
        d_state["cumulative_spread_drag_usd"] = round(
            float(d_state["cumulative_spread_drag_usd"]) + wave_spread_drag, 6
        )

        mean_sp = sum(max(0.0, float(r["best_ask"]) - float(r["best_bid"])) for r in dom_recs) / len(
            dom_recs
        )
        if wave_trade_pnls:
            mean_trade_pnl = sum(wave_trade_pnls) / len(wave_trade_pnls)
            mean_drag = wave_spread_drag / len(wave_trade_pnls)
            if mean_trade_pnl < 0.0:
                # Realized loss net of spread -> raise domain edge hurdle
                step = min(0.020, 0.006 + 0.30 * mean_sp + 0.02 * abs(mean_trade_pnl))
                tau_next = min(0.100, tau_curr + step)
            elif mean_trade_pnl > mean_drag:
                # Strongly profitable above spread cost -> modestly relax hurdle toward capture floor
                floor_tau = max(0.015, round(0.50 * mean_sp + 0.010, 6))
                tau_next = max(floor_tau, tau_curr - 0.004)
            else:
                # Positive but thin relative to spread drag -> nudge slightly upward
                tau_next = min(0.100, tau_curr + 0.002)
        elif missed_profitable_edges > 0:
            floor_tau = max(0.015, round(0.50 * mean_sp + 0.010, 6))
            tau_next = max(floor_tau, tau_curr - 0.0035)
        else:
            tau_next = tau_curr

        d_state["tau_domain"] = round(tau_next, 6)
        d_state.setdefault("tau_history", []).append(round(tau_next, 6))

    updated["settled_live_market_keys"] = sorted(already_settled)
    updated["waves_completed"] = int(updated.get("waves_completed", 0)) + 1
    updated["active_wave_id"] = new_wave_id
    updated["updated_at_utc"] = updated_at_utc
    updated["ledger_sha256"] = compute_canonical_sha256(
        updated, exclude_keys=("ledger_sha256",)
    )
    return updated


def _paired_t_and_bootstrap(
    diffs: list[float], *, n_boot: int = 1000, seed: int = 20261222
) -> dict[str, float | None]:
    """Compute paired t-statistic and deterministic bootstrap 95% CI over per-market differences."""
    n = len(diffs)
    if n == 0:
        return {
            "mean_diff": None,
            "t_stat": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean_d = sum(diffs) / n
    if n < 2:
        return {
            "mean_diff": round(mean_d, 6),
            "t_stat": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    sd = statistics.stdev(diffs)
    t_stat = (mean_d / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0

    rng = random.Random(seed)
    boot_means = [
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    ]
    boot_means.sort()
    lo_idx = max(0, int(0.025 * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return {
        "mean_diff": round(mean_d, 6),
        "t_stat": round(t_stat, 4),
        "ci95_low": round(boot_means[lo_idx], 6),
        "ci95_high": round(boot_means[hi_idx], 6),
    }


def _score_single_row_execution(
    row: dict[str, Any],
    orderbook_snapshot: dict[str, Any],
    outcome: float,
    *,
    taker_fee_bps: float = 0.0,
) -> dict[str, float]:
    """Compute realized $1 unit-stake net-of-book PnL and $1,000 orderbook-walked net PnL."""
    side = str(row["recommended_side"])
    entry = row.get("executable_entry_price")
    y = float(outcome)
    if side == "BUY_YES" and entry and float(entry) > 0:
        unit_pnl = (1.0 / float(entry)) * y - 1.0
        traded = 1.0
    elif side == "BUY_NO" and entry and float(entry) > 0:
        unit_pnl = (1.0 / float(entry)) * (1.0 - y) - 1.0
        traded = 1.0
    else:
        unit_pnl = 0.0
        traded = 0.0

    # Also compute $1,000 orderbook-walked net PnL matching the track's min_edge_hurdle if spread-aware
    min_ev_1k = (
        float(row["min_edge_hurdle"]) * 1000.0
        if row.get("execution_rule") == "spread_aware_net_edge"
        else 0.0
    )
    walk_1k = simulate_orderbook_trade(
        orderbook_snapshot,
        float(row["p_yes"]),
        1000.0,
        y,
        resolution_state="resolved_yes" if y >= 0.5 else "resolved_no",
        taker_fee_bps=taker_fee_bps,
        min_ev_edge_usd=min_ev_1k,
    )
    return {
        "unit_net_pnl_usd": round(unit_pnl, 6),
        "unit_traded": traded,
        "walk_1000_net_pnl_usd": round(float(walk_1k["net_pnl_usd"] or 0.0), 4),
    }


def compute_paired_delta_cl(
    active_rows_by_track: dict[str, dict[str, dict[str, Any]]],
    market_items_by_key: dict[str, dict[str, Any]],
    resolutions: dict[str, MarketResolution],
    *,
    track_cl: str,
    track_frozen: str = TRACK_A_FROZEN,
) -> dict[str, Any]:
    """Compute paired `Delta_CL(T)` (`track_cl` minus `track_frozen`) on all resolved markets."""
    cl_map = active_rows_by_track[track_cl]
    fr_map = active_rows_by_track[track_frozen]
    common_keys = sorted(set(cl_map.keys()) & set(fr_map.keys()))

    resolved_keys = [
        k
        for k in common_keys
        if k in resolutions and resolutions[k].state in ("resolved_yes", "resolved_no")
    ]

    brier_cl_list: list[float] = []
    brier_fr_list: list[float] = []
    brier_diffs: list[float] = []
    ll_cl_list: list[float] = []
    ll_fr_list: list[float] = []
    ll_diffs: list[float] = []
    unit_pnl_cl_list: list[float] = []
    unit_pnl_fr_list: list[float] = []
    unit_pnl_diffs: list[float] = []
    walk1k_cl_total = 0.0
    walk1k_fr_total = 0.0
    trades_cl = 0
    trades_fr = 0

    for k in resolved_keys:
        y = float(resolutions[k].outcome)  # type: ignore[arg-type]
        r_cl = cl_map[k]
        r_fr = fr_map[k]
        item = market_items_by_key[k]
        ob = item["orderbook_snapshot"]
        fee_bps = float((item.get("venue_metadata") or {}).get("taker_fee_bps") or 0.0)

        b_cl = compute_brier_score(float(r_cl["p_yes"]), y)
        b_fr = compute_brier_score(float(r_fr["p_yes"]), y)
        l_cl = compute_log_loss(float(r_cl["p_yes"]), y)
        l_fr = compute_log_loss(float(r_fr["p_yes"]), y)

        ex_cl = _score_single_row_execution(r_cl, ob, y, taker_fee_bps=fee_bps)
        ex_fr = _score_single_row_execution(r_fr, ob, y, taker_fee_bps=fee_bps)

        brier_cl_list.append(b_cl)
        brier_fr_list.append(b_fr)
        brier_diffs.append(b_cl - b_fr)

        ll_cl_list.append(l_cl)
        ll_fr_list.append(l_fr)
        ll_diffs.append(l_cl - l_fr)

        unit_pnl_cl_list.append(ex_cl["unit_net_pnl_usd"])
        unit_pnl_fr_list.append(ex_fr["unit_net_pnl_usd"])
        unit_pnl_diffs.append(ex_cl["unit_net_pnl_usd"] - ex_fr["unit_net_pnl_usd"])

        walk1k_cl_total += ex_cl["walk_1000_net_pnl_usd"]
        walk1k_fr_total += ex_fr["walk_1000_net_pnl_usd"]
        trades_cl += int(ex_cl["unit_traded"])
        trades_fr += int(ex_fr["unit_traded"])

    n_res = len(resolved_keys)
    brier_stats = _paired_t_and_bootstrap(brier_diffs)
    ll_stats = _paired_t_and_bootstrap(ll_diffs)
    pnl_stats = _paired_t_and_bootstrap(unit_pnl_diffs)

    return {
        "track_cl": track_cl,
        "track_frozen": track_frozen,
        "resolved_paired_count": n_res,
        "brier": {
            "cl_mean": round(sum(brier_cl_list) / n_res, 6) if n_res else None,
            "frozen_mean": round(sum(brier_fr_list) / n_res, 6) if n_res else None,
            "delta_brier_cl_minus_frozen": brier_stats["mean_diff"],
            "brier_improvement_frozen_minus_cl": (
                round(-float(brier_stats["mean_diff"]), 6)
                if brier_stats["mean_diff"] is not None
                else None
            ),
            "paired_t_stat": brier_stats["t_stat"],
            "bootstrap_ci95": [brier_stats["ci95_low"], brier_stats["ci95_high"]],
        },
        "log_loss": {
            "cl_mean": round(sum(ll_cl_list) / n_res, 6) if n_res else None,
            "frozen_mean": round(sum(ll_fr_list) / n_res, 6) if n_res else None,
            "delta_log_loss_cl_minus_frozen": ll_stats["mean_diff"],
            "paired_t_stat": ll_stats["t_stat"],
            "bootstrap_ci95": [ll_stats["ci95_low"], ll_stats["ci95_high"]],
        },
        "executable_net_of_book_pnl": {
            "unit_stake_cl_net_pnl_usd": round(sum(unit_pnl_cl_list), 6),
            "unit_stake_frozen_net_pnl_usd": round(sum(unit_pnl_fr_list), 6),
            "delta_unit_net_pnl_usd": round(sum(unit_pnl_diffs), 6),
            "mean_delta_unit_pnl_per_market": pnl_stats["mean_diff"],
            "paired_t_stat": pnl_stats["t_stat"],
            "bootstrap_ci95": [pnl_stats["ci95_low"], pnl_stats["ci95_high"]],
            "cl_trades_executed": trades_cl,
            "frozen_trades_executed": trades_fr,
            "orderbook_walk_1000_cl_net_pnl_usd": round(walk1k_cl_total, 2),
            "orderbook_walk_1000_frozen_net_pnl_usd": round(walk1k_fr_total, 2),
            "delta_orderbook_walk_1000_net_pnl_usd": round(
                walk1k_cl_total - walk1k_fr_total, 2
            ),
        },
    }


def discover_short_horizon_next_wave_markets(
    existing_keys: set[str],
    *,
    now_dt: datetime,
    max_horizon_days: float = 14.0,
    max_markets: int = 8,
    http_getter: Callable[[str], Any] = http_get_json,
) -> list[dict[str, Any]]:
    """Discover & snapshot liquid short-horizon (`<= 14d`) non-sports/non-crypto markets for Wave k."""
    max_end_dt = now_dt + timedelta(days=float(max_horizon_days))
    captured_utc = format_utc_timestamp(now_dt)
    discovered: list[dict[str, Any]] = []
    seen_keys = set(existing_keys)

    # 1. Polymarket domain tag feeds
    for tag in POLYMARKET_DISCOVERY_TAGS[:6]:
        if len(discovered) >= max_markets:
            break
        url = (
            f"{POLYMARKET_GAMMA_BASE}/events?active=true&closed=false"
            f"&tag_slug={tag}&limit=20&order=volume24hr&ascending=false"
        )
        try:
            events = http_getter(url)
        except Exception:
            continue
        if not isinstance(events, list):
            continue
        for ev in events:
            ev_title = str(ev.get("title") or "")
            for m in ev.get("markets") or []:
                if len(discovered) >= max_markets:
                    break
                mid = str(m.get("id") or "").strip()
                comp_key = f"polymarket:{mid}"
                if not mid or comp_key in seen_keys:
                    continue
                if not m.get("active") or m.get("closed") or m.get("archived"):
                    continue
                outcomes = [str(x).strip().lower() for x in _parse_json_list(m.get("outcomes"))]
                token_ids = [str(x).strip() for x in _parse_json_list(m.get("clobTokenIds"))]
                if outcomes != ["yes", "no"] or len(token_ids) != 2:
                    continue
                end_raw = m.get("endDate") or m.get("endDateIso")
                if not end_raw:
                    continue
                try:
                    end_dt = parse_utc_timestamp(str(end_raw))
                except ValueError:
                    continue
                if not (now_dt < end_dt <= max_end_dt):
                    continue
                question = str(m.get("question") or "").strip()
                domain = classify_market_domain(question, f"{ev_title} {tag}")
                if domain is None:
                    continue
                liq = float(m.get("liquidityNum") or m.get("liquidity") or 0.0)
                vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                if liq < 1_500.0 or vol < 2_000.0:
                    continue
                try:
                    book = http_getter(
                        f"{POLYMARKET_CLOB_BASE}/book?token_id={urllib.parse.quote(token_ids[0])}"
                    )
                except Exception:
                    continue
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
                snap = build_orderbook_snapshot(raw_bids, raw_asks, captured_utc)
                if snap is None or snap["spread"] > 0.15 or not (0.025 <= snap["midpoint"] <= 0.975):
                    continue

                seen_keys.add(comp_key)
                item = {
                    "cohort_id": f"next_wave_{captured_utc[:10]}",
                    "item_index": len(discovered),
                    "venue": "polymarket",
                    "market_id": mid,
                    "domain": domain,
                    "question": question,
                    "resolution_rules": str(m.get("description") or question),
                    "resolution_source": str(
                        m.get("resolutionSource") or "Polymarket UMA Optimistic Oracle"
                    ),
                    "scheduled_end_utc": format_utc_timestamp(end_dt),
                    "frozen_at_utc": captured_utc,
                    "volume_usd": round(vol, 2),
                    "volume_24h_usd": round(float(m.get("volume24hr") or 0.0), 2),
                    "liquidity_usd": round(liq, 2),
                    "venue_metadata": {
                        "slug": m.get("slug"),
                        "condition_id": m.get("conditionId"),
                        "clob_yes_token_id": token_ids[0],
                        "clob_no_token_id": token_ids[1],
                        "taker_fee_bps": float(m.get("takerBaseFee") or 0.0),
                    },
                    "orderbook_snapshot": snap,
                    "news_enriched": False,
                    "news_context_snippets": [],
                }
                item["item_sha256"] = compute_canonical_item_sha256(item)
                discovered.append(item)

    return discovered


def _load_all_tracked_state(
    base: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, float],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Load all tracked market items, raw base AI probs, pre-settlement track rows, and wave chain."""
    cohort_items, models_map, _ = load_cohort_with_ai_forecasts(
        base, include_supplement=True, include_ai_forecasts=True, verify_commitment=True
    )
    items_by_key = {f"{it['venue']}:{it['market_id']}": it for it in cohort_items}
    raw_ai_probs = dict(models_map["ai_forecast"])

    # Also load any discovered next-wave market items saved in cl_ledgers/discovered_markets.jsonl
    disc_path = base / "cl_ledgers" / "discovered_markets.jsonl"
    if disc_path.is_file():
        for line in disc_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            k = f"{it['venue']}:{it['market_id']}"
            items_by_key[k] = it
            if k not in raw_ai_probs:
                mid = float(it["orderbook_snapshot"]["midpoint"])
                raw_ai_probs[k] = round(
                    (1.0 - SHRINKAGE_LAMBDA) * mid + SHRINKAGE_LAMBDA * 0.50, 6
                )

    chain_path = base / "cl_ledgers" / "wave_commitment_chain.json"
    chain_doc = json.loads(chain_path.read_text(encoding="utf-8"))

    active_rows_by_track: dict[str, dict[str, dict[str, Any]]] = {
        tid: {} for tid in ALL_TRACK_IDS
    }
    wave0_frozen_lookup: dict[str, dict[str, Any]] = {}

    for w_entry in chain_doc["waves"]:
        w_path = base / w_entry["forecasts_file"]
        for line in w_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row["track_id"])
            mkey = f"{row['venue']}:{row['market_id']}"
            if w_entry["wave_index"] == 0 and tid == TRACK_A_FROZEN:
                wave0_frozen_lookup[mkey] = row
            # Track A never overwrites an existing market's initial frozen forecast
            if tid == TRACK_A_FROZEN and mkey in active_rows_by_track[TRACK_A_FROZEN]:
                continue
            active_rows_by_track[tid][mkey] = row

    return (
        items_by_key,
        raw_ai_probs,
        active_rows_by_track,
        wave0_frozen_lookup,
        chain_doc,
    )


def get_live_cl_status(cohort_dir: str | Path) -> dict[str, Any]:
    """Inspect full dual-track pre-registration integrity, calibration summary, and wave chain state."""
    base = Path(cohort_dir)
    verification = verify_dual_track_commitment(base)
    commit = json.loads((base / "dual_track_commitment.json").read_text(encoding="utf-8"))
    warm_latest = json.loads(
        (base / "cl_ledgers" / "latest_warmstart_ledger.json").read_text(encoding="utf-8")
    )
    cold_latest = json.loads(
        (base / "cl_ledgers" / "latest_coldstart_ledger.json").read_text(encoding="utf-8")
    )
    chain_doc = json.loads(
        (base / "cl_ledgers" / "wave_commitment_chain.json").read_text(encoding="utf-8")
    )

    pre_cal = warm_latest["pre_cutoff_calibration_summary"]
    return {
        "integrity_verification": verification,
        "pre_cutoff_kalshi_calibration": {
            "n_settled_markets": pre_cal["n_settled_markets"],
            "cutoff_ceiling_utc": pre_cal["cutoff_ceiling_utc"],
            "min_lead_hours_before_close": pre_cal["min_lead_hours_before_close"],
            "realized_midpoint_brier": pre_cal["realized_midpoint_brier"],
            "realized_midpoint_log_loss": pre_cal["realized_midpoint_log_loss"],
            "calibrated_in_sample_brier": pre_cal["calibrated_in_sample_brier"],
            "global_mean_spread": pre_cal["global_mean_spread"],
            "optimal_global_tau_edge": pre_cal["optimal_global_tau_edge"],
            "price_bucket_diagnostics": pre_cal["price_bucket_diagnostics"],
            "tau_by_domain": {
                dom: info["tau_domain"]
                for dom, info in warm_latest["market_execution_module"]["domains"].items()
            },
        },
        "wave0_causal_control_b0_vs_a": commit["causal_control_b0_vs_a_wave0"],
        "wave0_warmstart_b1_vs_frozen_a": commit["warmstart_b1_vs_frozen_a_wave0"],
        "active_ledgers": {
            TRACK_B0_COLDSTART: {
                "waves_completed": cold_latest["waves_completed"],
                "active_wave_id": cold_latest["active_wave_id"],
                "settled_live_markets_ingested": len(
                    cold_latest["settled_live_market_keys"]
                ),
                "temperature_slope": cold_latest["world_calibration_module"][
                    "temperature_slope"
                ],
                "intercept_bias": cold_latest["world_calibration_module"][
                    "intercept_bias"
                ],
                "use_spread_aware_execution": cold_latest["market_execution_module"][
                    "use_spread_aware_execution"
                ],
                "quarantined_outliers_count": cold_latest["outlier_quarantine"][
                    "quarantined_count"
                ],
                "ledger_sha256": cold_latest["ledger_sha256"],
            },
            TRACK_B1_WARMSTART: {
                "waves_completed": warm_latest["waves_completed"],
                "active_wave_id": warm_latest["active_wave_id"],
                "settled_live_markets_ingested": len(
                    warm_latest["settled_live_market_keys"]
                ),
                "temperature_slope": warm_latest["world_calibration_module"][
                    "temperature_slope"
                ],
                "intercept_bias": warm_latest["world_calibration_module"][
                    "intercept_bias"
                ],
                "use_spread_aware_execution": warm_latest["market_execution_module"][
                    "use_spread_aware_execution"
                ],
                "quarantined_outliers_count": warm_latest["outlier_quarantine"][
                    "quarantined_count"
                ],
                "ledger_sha256": warm_latest["ledger_sha256"],
            },
        },
        "wave_chain_length": len(chain_doc["waves"]),
        "latest_wave": chain_doc["waves"][-1],
    }


def run_live_cl_cycle(
    cohort_dir: str | Path,
    *,
    dry_check: bool = False,
    discover_next_wave: bool = False,
    max_new_markets: int = 8,
    fetcher: ResolutionFetcher | None = None,
    next_wave_discoverer: Callable[[set[str], datetime], list[dict[str, Any]]] | None = None,
    cycle_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Execute one automated wave settlement -> paired Delta_CL scoring -> CL update -> chained re-registration cycle."""
    base = Path(cohort_dir)
    integrity = verify_dual_track_commitment(base)
    (
        items_by_key,
        raw_ai_probs,
        active_rows_by_track,
        wave0_frozen_lookup,
        chain_doc,
    ) = _load_all_tracked_state(base)

    now_utc = cycle_timestamp_utc or format_utc_timestamp(datetime.now(timezone.utc))
    now_dt = parse_utc_timestamp(now_utc)

    settler = LiveArenaSettler(fetcher=fetcher or default_live_venue_fetcher)
    resolutions: dict[str, MarketResolution] = {}
    for mkey, item in items_by_key.items():
        resolutions[mkey] = settler.fetch_resolution(item["venue"], item["market_id"])

    resolved_keys = sorted(
        k for k, r in resolutions.items() if r.state in ("resolved_yes", "resolved_no")
    )
    pending_keys = sorted(k for k, r in resolutions.items() if r.state == "pending")
    voided_keys = sorted(k for k, r in resolutions.items() if r.state == "voided")

    # Compute paired Delta_CL(T) using strictly pre-settlement registered rows
    delta_b0_vs_a = compute_paired_delta_cl(
        active_rows_by_track,
        items_by_key,
        resolutions,
        track_cl=TRACK_B0_COLDSTART,
        track_frozen=TRACK_A_FROZEN,
    )
    delta_b1_vs_a = compute_paired_delta_cl(
        active_rows_by_track,
        items_by_key,
        resolutions,
        track_cl=TRACK_B1_WARMSTART,
        track_frozen=TRACK_A_FROZEN,
    )

    ledgers_dir = base / "cl_ledgers"
    cold_latest = json.loads(
        (ledgers_dir / "latest_coldstart_ledger.json").read_text(encoding="utf-8")
    )
    warm_latest = json.loads(
        (ledgers_dir / "latest_warmstart_ledger.json").read_text(encoding="utf-8")
    )
    already_ingested = set(cold_latest.get("settled_live_market_keys") or [])
    newly_resolved_keys = [k for k in resolved_keys if k not in already_ingested]

    wave_transition_applied = False
    new_wave_commitment: dict[str, Any] | None = None

    if newly_resolved_keys and not dry_check:
        next_wave_idx = len(chain_doc["waves"])
        next_wave_id = f"wave_{next_wave_idx}"

        def _build_settled_obs(track_id: str) -> list[dict[str, Any]]:
            t_rows = active_rows_by_track[track_id]
            obs: list[dict[str, Any]] = []
            for mkey in newly_resolved_keys:
                row = t_rows[mkey]
                y = float(resolutions[mkey].outcome)  # type: ignore[arg-type]
                obs.append(
                    {
                        "market_key": mkey,
                        "domain": row["domain"],
                        "p_pred": float(row["p_yes"]),
                        "p_raw_ai": float(row["p_yes_raw_ai"]),
                        "p_mkt": float(row["market_midpoint"]),
                        "best_bid": float(row["best_bid"]),
                        "best_ask": float(row["best_ask"]),
                        "recommended_side": row["recommended_side"],
                        "y_realized": y,
                    }
                )
            return obs

        cold_updated = update_continual_ledger_from_settled_wave(
            cold_latest,
            _build_settled_obs(TRACK_B0_COLDSTART),
            new_wave_id=next_wave_id,
            updated_at_utc=now_utc,
        )
        warm_updated = update_continual_ledger_from_settled_wave(
            warm_latest,
            _build_settled_obs(TRACK_B1_WARMSTART),
            new_wave_id=next_wave_id,
            updated_at_utc=now_utc,
        )

        # Optional discovery of new short-horizon (<= 14d) non-sports/non-crypto markets
        discovered_items: list[dict[str, Any]] = []
        if discover_next_wave:
            if next_wave_discoverer is not None:
                discovered_items = next_wave_discoverer(set(items_by_key.keys()), now_dt)
            else:
                discovered_items = discover_short_horizon_next_wave_markets(
                    set(items_by_key.keys()),
                    now_dt=now_dt,
                    max_horizon_days=14.0,
                    max_markets=max_new_markets,
                )
            if discovered_items:
                disc_file = ledgers_dir / "discovered_markets.jsonl"
                existing_txt = (
                    disc_file.read_text(encoding="utf-8") if disc_file.is_file() else ""
                )
                add_txt = (
                    "\n".join(json.dumps(it, ensure_ascii=False) for it in discovered_items)
                    + "\n"
                )
                disc_file.write_text(existing_txt + add_txt, encoding="utf-8")
                for it in discovered_items:
                    k = f"{it['venue']}:{it['market_id']}"
                    items_by_key[k] = it
                    mid = float(it["orderbook_snapshot"]["midpoint"])
                    raw_ai_probs[k] = round(
                        (1.0 - SHRINKAGE_LAMBDA) * mid + SHRINKAGE_LAMBDA * 0.50, 6
                    )
                    pending_keys.append(k)

        # Re-register prospective forecasts for all still-pending unresolved markets + newly discovered markets
        next_wave_items = [items_by_key[k] for k in sorted(set(pending_keys))]
        next_wave_rows = generate_wave_rows_for_markets(
            next_wave_items,
            raw_ai_probs,
            wave_id=next_wave_id,
            registered_at_utc=now_utc,
            coldstart_ledger=cold_updated,
            warmstart_ledger=warm_updated,
            frozen_wave0_lookup=wave0_frozen_lookup,
        )

        # Enforce Track A immutability invariant on every original Wave-0 market
        for r in next_wave_rows:
            if r["track_id"] == TRACK_A_FROZEN:
                mk = f"{r['venue']}:{r['market_id']}"
                if mk in wave0_frozen_lookup:
                    orig = wave0_frozen_lookup[mk]
                    if (
                        float(r["p_yes"]) != float(orig["p_yes"])
                        or r["recommended_side"] != orig["recommended_side"]
                    ):
                        raise AssertionError(
                            f"Track A immutability invariant violated on {mk}!"
                        )

        wave_rel_file = f"cl_ledgers/{next_wave_id}_forecasts.jsonl"
        wave_abs_file = base / wave_rel_file
        wave_abs_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in next_wave_rows) + "\n",
            encoding="utf-8",
        )
        wave_file_sha = hashlib.sha256(wave_abs_file.read_bytes()).hexdigest()

        # Persist updated ledgers (both snapshot and latest pointers)
        for p_out, payload in (
            (ledgers_dir / f"{next_wave_id}_coldstart_ledger.json", cold_updated),
            (ledgers_dir / f"{next_wave_id}_warmstart_ledger.json", warm_updated),
            (ledgers_dir / "latest_coldstart_ledger.json", cold_updated),
            (ledgers_dir / "latest_warmstart_ledger.json", warm_updated),
        ):
            p_out.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        prev_chained_root = str(chain_doc["waves"][-1]["chained_merkle_root_sha256"])
        wave_rows_merkle = compute_merkle_root(
            [str(r["row_sha256"]) for r in next_wave_rows]
        )
        next_chained_root = compute_merkle_root([prev_chained_root, wave_rows_merkle])

        new_wave_commitment = {
            "wave_index": next_wave_idx,
            "wave_id": next_wave_id,
            "registered_at_utc": now_utc,
            "forecasts_file": wave_rel_file,
            "forecasts_file_sha256": wave_file_sha,
            "rows_count": len(next_wave_rows),
            "markets_count": len(next_wave_items),
            "newly_settled_count": len(newly_resolved_keys),
            "newly_discovered_count": len(discovered_items),
            "coldstart_ledger_sha256": cold_updated["ledger_sha256"],
            "warmstart_ledger_sha256": warm_updated["ledger_sha256"],
            "prev_wave_merkle_root_sha256": prev_chained_root,
            "wave_rows_merkle_root_sha256": wave_rows_merkle,
            "chained_merkle_root_sha256": next_chained_root,
        }
        chain_doc["waves"].append(new_wave_commitment)
        (ledgers_dir / "wave_commitment_chain.json").write_text(
            json.dumps(chain_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        cold_latest = cold_updated
        warm_latest = warm_updated
        wave_transition_applied = True
        integrity = verify_dual_track_commitment(base)

    return {
        "evaluated_at_utc": now_utc,
        "dry_check": bool(dry_check),
        "integrity_verified": bool(integrity["verified"]),
        "counts": {
            "total_tracked_markets": len(items_by_key),
            "resolved_markets": len(resolved_keys),
            "newly_resolved_markets": len(newly_resolved_keys),
            "pending_markets": len(pending_keys),
            "voided_markets": len(voided_keys),
        },
        "paired_delta_cl": {
            "b0_coldstart_vs_a_frozen": delta_b0_vs_a,
            "b1_warmstart_vs_a_frozen": delta_b1_vs_a,
        },
        "wave_transition_applied": wave_transition_applied,
        "new_wave_commitment": new_wave_commitment,
        "latest_wave_id": integrity["latest_wave_id"],
        "latest_chained_merkle_root_sha256": integrity[
            "latest_chained_merkle_root_sha256"
        ],
        "ledgers_state": {
            TRACK_B0_COLDSTART: {
                "waves_completed": cold_latest["waves_completed"],
                "temperature_slope": cold_latest["world_calibration_module"][
                    "temperature_slope"
                ],
                "intercept_bias": cold_latest["world_calibration_module"][
                    "intercept_bias"
                ],
                "quarantined_count": cold_latest["outlier_quarantine"][
                    "quarantined_count"
                ],
            },
            TRACK_B1_WARMSTART: {
                "waves_completed": warm_latest["waves_completed"],
                "temperature_slope": warm_latest["world_calibration_module"][
                    "temperature_slope"
                ],
                "intercept_bias": warm_latest["world_calibration_module"][
                    "intercept_bias"
                ],
                "quarantined_count": warm_latest["outlier_quarantine"][
                    "quarantined_count"
                ],
            },
        },
    }
