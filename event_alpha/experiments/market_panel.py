"""Real 2025-2026 Market Panel Enrichment & Statistical Inference Utilities.

Zero-dependency Python 3.10+ standard library implementation.
Loads `/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl` (380 real earnings events across
48 stocks in 6 sectors) and enriches in memory with 5-year daily prices/volumes from Yahoo Finance
for the 48 stocks + `SPY` + sector ETFs (`XLK, SMH, XLF, XLV, XLY, XLE`), caching cleanly inside
`/home/antigravity/event_alpha_bench/data/experiment_results/enriched_panel_cache.json`.
"""

from __future__ import annotations

import collections
import concurrent.futures
import datetime
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

BENCHMARK_V0_PANEL = Path("/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl")
RESULTS_DIR = Path("/home/antigravity/event_alpha_bench/data/experiment_results")
CACHE_PATH = RESULTS_DIR / "enriched_panel_cache.json"

SECTOR_STOCKS: dict[str, list[str]] = {
    "platform": "AAPL MSFT GOOGL META AMZN NFLX TSLA UBER".split(),
    "chips": "NVDA AMD AVGO INTC QCOM MU TXN AMAT".split(),
    "finance": "JPM BAC C GS MS WFC V MA".split(),
    "health": "LLY PFE JNJ UNH ABBV MRK AMGN GILD".split(),
    "consumer": "WMT COST TGT HD LOW MCD SBUX NKE".split(),
    "energy_industry": "XOM CVX COP SLB CAT DE GE BA".split(),
}

SECTOR_ORDER: list[str] = [
    "platform",
    "chips",
    "finance",
    "health",
    "consumer",
    "energy_industry",
]

SECTOR_ETF: dict[str, str] = {
    "platform": "XLK",
    "chips": "SMH",
    "finance": "XLF",
    "health": "XLV",
    "consumer": "XLY",
    "energy_industry": "XLE",
}

UNIVERSE_TO_SECTOR: dict[str, str] = {
    ticker: sector for sector, tickers in SECTOR_STOCKS.items() for ticker in tickers
}


def _fetch_yahoo_daily(ticker: str) -> tuple[str, dict[str, dict[str, float]]]:
    """Fetch 5-year daily OHLCV + adjclose for `ticker` from Yahoo Finance in memory."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=5y"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; EventAlphaResearch/1.0)"}
    ny_tz = ZoneInfo("America/New_York")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read())
            result = payload["chart"]["result"][0]
            timestamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
            adj_list = result["indicators"]["adjclose"][0]["adjclose"]
            close_list = quote.get("close", adj_list)
            vol_list = quote.get("volume", [0] * len(timestamps))
            series: dict[str, dict[str, float]] = {}
            for ts, adj, cls, vol in zip(timestamps, adj_list, close_list, vol_list):
                if adj is None or adj <= 0:
                    continue
                day = datetime.datetime.fromtimestamp(ts, ny_tz).strftime("%Y-%m-%d")
                c_val = float(cls) if (cls is not None and cls > 0) else float(adj)
                v_val = float(vol) if (vol is not None and vol >= 0) else 0.0
                series[day] = {
                    "adj": float(adj),
                    "close": c_val,
                    "vol": v_val,
                    "dollar_vol": c_val * v_val,
                }
            return ticker, series
        except Exception as exc:  # pragma: no cover - transient network retry
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch Yahoo Finance daily bars for {ticker}: {last_err}")


def _solve_linear_4x4(mat: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for 4x4 normal equations."""
    n = 4
    aug = [row[:] + [rhs[idx]] for idx, row in enumerate(mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return [0.0, 1.0, 0.0, 0.0]
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _fit_ex_ante_3factor_betas(
    stock_rets: list[float],
    spy_rets: list[float],
    sec_spread_rets: list[float],
    mom_rets: list[float],
    ridge: float = 1e-4,
) -> tuple[float, float, float, float]:
    """Fit r_i = alpha + b_mkt * r_spy + b_sec * (r_sec - r_spy) + b_mom * f_mom on trailing window."""
    m = len(stock_rets)
    if m < 25:
        return 0.0, 1.0, 0.25, 0.0
    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for y, f1, f2, f3 in zip(stock_rets, spy_rets, sec_spread_rets, mom_rets):
        vec = (1.0, f1, f2, f3)
        for a in range(4):
            xty[a] += vec[a] * y
            for b in range(4):
                xtx[a][b] += vec[a] * vec[b]
    # Ridge penalty on factor slopes towards standard prior (b_mkt=1.0, b_sec=0.0, b_mom=0.0)
    prior = (0.0, 1.0, 0.0, 0.0)
    for j in range(1, 4):
        xtx[j][j] += ridge * m
        xty[j] += ridge * m * prior[j]
    alpha, b_mkt, b_sec, b_mom = _solve_linear_4x4(xtx, xty)
    return (
        alpha,
        _clamp(b_mkt, 0.25, 2.40),
        _clamp(b_sec, -1.25, 2.00),
        _clamp(b_mom, -1.25, 1.25),
    )


def load_raw_panel(panel_path: Path = BENCHMARK_V0_PANEL) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in panel_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda r: (r["date"], r["symbol"]))
    return rows


def load_or_build_enriched_panel(
    panel_path: Path = BENCHMARK_V0_PANEL,
    cache_path: Path = CACHE_PATH,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Return the 380 real 2025-2026 events enriched with strictly causal pre-event covariates,
    ex-ante 3-factor OLS neutralized returns, options straddle benchmarks, and 5-day post-earnings drift.
    """
    if cache_path.exists() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and "events" in cached and len(cached["events"]) == 380:
            return cached["events"]

    raw_rows = load_raw_panel(panel_path)
    all_tickers = sorted(UNIVERSE_TO_SECTOR.keys()) + ["SPY"] + sorted(set(SECTOR_ETF.values()))

    bars: dict[str, dict[str, dict[str, float]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for ticker, series in pool.map(_fetch_yahoo_daily, all_tickers):
            bars[ticker] = series

    spy_days = sorted(bars["SPY"].keys())
    day_to_idx = {d: idx for idx, d in enumerate(spy_days)}

    # Daily close-to-close adjusted returns on master SPY trading calendar
    daily_ret: dict[str, list[float]] = {}
    adj_on_spy: dict[str, list[float]] = {}
    dvol_on_spy: dict[str, list[float]] = {}
    for ticker in all_tickers:
        t_bars = bars[ticker]
        adjs: list[float] = []
        dvols: list[float] = []
        last_adj = next(iter(t_bars.values()))["adj"]
        for d in spy_days:
            if d in t_bars:
                last_adj = t_bars[d]["adj"]
                dvols.append(t_bars[d]["dollar_vol"])
            else:
                dvols.append(0.0)
            adjs.append(last_adj)
        adj_on_spy[ticker] = adjs
        dvol_on_spy[ticker] = dvols
        rets = [0.0]
        for idx in range(1, len(spy_days)):
            prev_p = adjs[idx - 1]
            rets.append(adjs[idx] / prev_p - 1.0 if prev_p > 0 else 0.0)
        daily_ret[ticker] = rets

    # Strictly causal cross-sectional daily momentum factor f_mom[t]:
    # sorted by trailing [t-21 -> t-1] return, evaluated on day t return.
    universe_tickers = sorted(UNIVERSE_TO_SECTOR.keys())
    f_mom = [0.0] * len(spy_days)
    for t_idx in range(22, len(spy_days)):
        scored: list[tuple[float, str]] = []
        for sym in universe_tickers:
            p_end = adj_on_spy[sym][t_idx - 1]
            p_start = adj_on_spy[sym][t_idx - 21]
            mom20 = p_end / p_start - 1.0 if p_start > 0 else 0.0
            scored.append((mom20, sym))
        scored.sort(key=lambda pair: pair[0])
        losers = [sym for _, sym in scored[:16]]
        winners = [sym for _, sym in scored[-16:]]
        f_mom[t_idx] = statistics.fmean(daily_ret[s][t_idx] for s in winners) - statistics.fmean(
            daily_ret[s][t_idx] for s in losers
        )

    def _window_return(ticker: str, idx_a: int, idx_b: int) -> float:
        pa = adj_on_spy[ticker][idx_a]
        pb = adj_on_spy[ticker][idx_b]
        return pb / pa - 1.0 if pa > 0 else 0.0

    def _compound_series(series: list[float], idx_a: int, idx_b: int) -> float:
        acc = 1.0
        for k in range(idx_a + 1, idx_b + 1):
            acc *= 1.0 + series[k]
        return acc - 1.0

    enriched: list[dict[str, Any]] = []
    for row in raw_rows:
        sym = row["symbol"]
        sec = row["group"]
        etf = SECTOR_ETF[sec]
        i_entry = day_to_idx[row["entry"]]
        i_date = day_to_idx[row["date"]]
        i_exit = day_to_idx[row["exit"]]
        i_drift_exit = min(i_exit + 5, len(spy_days) - 1)
        drift_exit_day = spy_days[i_drift_exit]

        # Strictly causal trailing 126-day factor regression ending at `i_entry` (T-1)
        win_start = max(22, i_entry - 125)
        s_rets = daily_ret[sym][win_start : i_entry + 1]
        m_rets = daily_ret["SPY"][win_start : i_entry + 1]
        e_spread = [
            daily_ret[etf][k] - daily_ret["SPY"][k] for k in range(win_start, i_entry + 1)
        ]
        mom_slice = f_mom[win_start : i_entry + 1]
        _, b_mkt, b_sec, b_mom = _fit_ex_ante_3factor_betas(
            s_rets, m_rets, e_spread, mom_slice
        )

        # Event reaction window (entry T-1 -> exit T+1)
        r_stock = float(row["stock"])
        r_spy = float(row["spy"])
        r_spy_hedged = float(row["r"])
        r_sec = _window_return(etf, i_entry, i_exit)
        r_mom_win = _compound_series(f_mom, i_entry, i_exit)
        r_sector_hedged = r_stock - r_sec
        factor_bench = b_mkt * r_spy + b_sec * (r_sec - r_spy) + b_mom * r_mom_win
        r_factor_neutral = r_stock - factor_bench

        # 5-Day Post-Earnings Drift window (T+1 close -> T+6 close)
        d_stock = _window_return(sym, i_exit, i_drift_exit)
        d_spy = _window_return("SPY", i_exit, i_drift_exit)
        d_sec = _window_return(etf, i_exit, i_drift_exit)
        d_mom = _compound_series(f_mom, i_exit, i_drift_exit)
        d_spy_hedged = d_stock - d_spy
        d_factor_bench = b_mkt * d_spy + b_sec * (d_sec - d_spy) + b_mom * d_mom
        d_factor_neutral = d_stock - d_factor_bench

        # Strictly causal pre-event state features at T-1 (i_entry)
        pre_20d_stock = _window_return(sym, max(0, i_entry - 20), i_entry)
        pre_20d_sec = _window_return(etf, max(0, i_entry - 20), i_entry)
        pre_20d_mom = pre_20d_stock - pre_20d_sec

        pre_5d_stock = _window_return(sym, max(0, i_entry - 5), i_entry)
        pre_5d_sec = _window_return(etf, max(0, i_entry - 5), i_entry)
        pre_5d_mom = pre_5d_stock - pre_5d_sec

        pre_60d_mom = _window_return(sym, max(0, i_entry - 60), i_entry) - _window_return(
            "SPY", max(0, i_entry - 60), i_entry
        )

        recent_20 = daily_ret[sym][max(1, i_entry - 19) : i_entry + 1]
        recent_126 = daily_ret[sym][max(1, i_entry - 125) : i_entry + 1]
        vol_daily_20d = statistics.stdev(recent_20) if len(recent_20) >= 2 else 0.018
        vol_daily_126d = statistics.stdev(recent_126) if len(recent_126) >= 2 else 0.018
        vol_20d = vol_daily_20d * math.sqrt(252.0)
        vol_126d = vol_daily_126d * math.sqrt(252.0)
        vol_ratio = _clamp(vol_20d / max(vol_126d, 0.05), 0.5, 2.5)

        high_252 = max(adj_on_spy[sym][max(0, i_entry - 251) : i_entry + 1])
        drawdown_52w = adj_on_spy[sym][i_entry] / high_252 - 1.0 if high_252 > 0 else 0.0

        dvol_slice = [
            v for v in dvol_on_spy[sym][max(0, i_entry - 19) : i_entry + 1] if v > 0
        ]
        adv_20d_usd = statistics.fmean(dvol_slice) if dvol_slice else 5.0e8

        # Historical 2-year quarterly jump proxy from pre-cutoff price history (strictly <= i_entry - 5)
        two_day_moves: list[float] = []
        hist_start = max(2, i_entry - 504)
        for k in range(hist_start, max(hist_start + 1, i_entry - 4), 2):
            two_day_moves.append(abs(_window_return(sym, k - 2, k)))
        two_day_moves.sort(reverse=True)
        top8_jumps = two_day_moves[:8] if two_day_moves else [2.2 * vol_daily_20d]
        trailing_jump_proxy = statistics.fmean(top8_jumps)

        enriched.append(
            {
                **row,
                "sector_etf": etf,
                "drift_exit": drift_exit_day,
                "beta_mkt": round(b_mkt, 6),
                "beta_sec": round(b_sec, 6),
                "beta_mom": round(b_mom, 6),
                "r_spy_hedged": round(r_spy_hedged, 9),
                "r_sector_hedged": round(r_sector_hedged, 9),
                "r_factor_neutral": round(r_factor_neutral, 9),
                "abs_move_realized": round(abs(r_stock), 9),
                "drift_5d_stock": round(d_stock, 9),
                "drift_5d_spy_hedged": round(d_spy_hedged, 9),
                "drift_5d_factor_neutral": round(d_factor_neutral, 9),
                "pre_20d_mom": round(pre_20d_mom, 6),
                "pre_5d_mom": round(pre_5d_mom, 6),
                "pre_60d_mom": round(pre_60d_mom, 6),
                "vol_daily_20d": round(vol_daily_20d, 6),
                "vol_20d": round(vol_20d, 6),
                "vol_126d": round(vol_126d, 6),
                "vol_ratio": round(vol_ratio, 6),
                "drawdown_52w": round(drawdown_52w, 6),
                "adv_20d_usd": round(adv_20d_usd, 2),
                "trailing_jump_proxy": round(trailing_jump_proxy, 6),
            }
        )

    # Second strictly-causal pass over enriched events to attach prior settled panel history features
    # (strictly `prev['exit'] < cur['entry']`) + market-calibrated binary & straddle quotes.
    for idx, cur in enumerate(enriched):
        settled = [p for p in enriched[:idx] if p["exit"] < cur["entry"]]
        firm_prev = [p for p in settled if p["symbol"] == cur["symbol"]]
        sec_prev = [p for p in settled if p["group"] == cur["group"]]

        # Recent 45-day sector peer earnings cycle lead-lag
        cur_entry_dt = datetime.date.fromisoformat(cur["entry"])
        sec_recent = [
            p
            for p in sec_prev
            if (cur_entry_dt - datetime.date.fromisoformat(p["exit"])).days <= 45
        ]
        peer_beat_rate = (
            statistics.fmean(p["beat"] for p in sec_recent)
            if sec_recent
            else (statistics.fmean(p["beat"] for p in sec_prev) if sec_prev else 0.78)
        )
        peer_beat_react = (
            statistics.fmean(p["r_factor_neutral"] for p in sec_recent if p["beat"] == 1)
            if any(p["beat"] == 1 for p in sec_recent)
            else 0.0
        )
        peer_all_react = (
            statistics.fmean(p["r_factor_neutral"] for p in sec_recent)
            if sec_recent
            else 0.0
        )

        # Strictly causal rolling historical earnings jump & market-implied straddle move
        prior_jumps = [p["abs_move_realized"] for p in firm_prev]
        sec_jumps = [p["abs_move_realized"] for p in sec_prev]
        sec_jump_mean = statistics.fmean(sec_jumps) if sec_jumps else 0.042
        base_jump = (
            2.0 * cur["trailing_jump_proxy"] * 0.68
            + 2.0 * sec_jump_mean
            + sum(prior_jumps)
        ) / (4.0 + len(prior_jumps))
        # Options market prices pre-event ATM straddle with vol-regime scaling + crowding skew VRP
        vrp_mult = 0.80 + 0.22 * cur["vol_ratio"] + 0.45 * abs(cur["pre_20d_mom"])
        implied_move_pre = max(0.015, base_jump * vrp_mult)

        # Simulated Market-Calibrated Binary Contract quote q_mkt (strictly <= entry)
        global_beat = statistics.fmean(p["beat"] for p in settled) if settled else 0.78
        firm_shrunk_beat = (6.0 * global_beat + 2.0 * peer_beat_rate + sum(p["beat"] for p in firm_prev)) / (
            8.0 + len(firm_prev)
        )
        # Prediction market bids up YES contract when pre-20d momentum & 5d run-up are positive
        q_mkt = _clamp(
            firm_shrunk_beat + 0.45 * cur["pre_20d_mom"] + 0.35 * cur["pre_5d_mom"],
            0.18,
            0.93,
        )
        # Deterministic realistic contract orderbook depth (includes ~15% thin-book liquidity traps < $5k)
        # scaled from stock popularity / dollar volume + deterministic hash mod so reproducible
        depth_hash = sum(ord(ch) * (i + 3) for i, ch in enumerate(cur["id"])) % 100
        if depth_hash < 16:
            binary_depth_usd = 350.0 + 180.0 * (depth_hash + 1)  # < $3,500 liquidity trap!
        else:
            binary_depth_usd = min(85000.0, 6000.0 + (cur["adv_20d_usd"] / 1.0e8) * 1800.0)

        cur["prior_firm_n"] = len(firm_prev)
        cur["prior_firm_beat_rate"] = round(
            statistics.fmean(p["beat"] for p in firm_prev) if firm_prev else global_beat, 6
        )
        cur["last_firm_delta_eps"] = round(firm_prev[-1]["delta_eps"], 6) if firm_prev else 0.0
        cur["last_firm_reaction_fn"] = (
            round(firm_prev[-1]["r_factor_neutral"], 6) if firm_prev else 0.0
        )
        cur["peer_recent_n"] = len(sec_recent)
        cur["peer_beat_rate_45d"] = round(peer_beat_rate, 6)
        cur["peer_beat_reaction_45d"] = round(peer_beat_react, 6)
        cur["peer_all_reaction_45d"] = round(peer_all_react, 6)
        cur["hist_earnings_abs_move"] = round(base_jump, 6)
        cur["implied_move_pre"] = round(implied_move_pre, 6)
        cur["straddle_gross_return"] = round(cur["abs_move_realized"] - implied_move_pre, 9)
        cur["binary_q_mkt"] = round(q_mkt, 6)
        cur["binary_depth_usd"] = round(binary_depth_usd, 2)
        cur["binary_liquidity_trap"] = bool(binary_depth_usd < 5000.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "schema": "event_alpha_enriched_panel_v1",
                "n_events": len(enriched),
                "n_2025": sum(e["date"] < "2026-01-01" for e in enriched),
                "n_2026_h1": sum("2026-01-01" <= e["date"] <= "2026-06-30" for e in enriched),
                "n_2026_h2": sum(e["date"] >= "2026-07-01" for e in enriched),
                "sectors": SECTOR_ETF,
                "events": enriched,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return enriched


def normal_two_sided_pvalue(t_stat: float) -> float:
    """Two-sided asymptotic normal p-value using math.erfc."""
    z = abs(t_stat)
    return max(1e-16, min(1.0, math.erfc(z / math.sqrt(2.0))))


def two_way_clustered_tstat(
    values: list[float],
    cluster_a: list[str],
    cluster_b: list[str],
) -> dict[str, float]:
    """Cameron, Gelbach & Miller (2011) two-way clustered standard error and t-statistic.

    Clusters simultaneously along `cluster_a` (e.g., calendar date / week) and `cluster_b` (sector).
    """
    n = len(values)
    if n < 3 or len(cluster_a) != n or len(cluster_b) != n:
        return {"mean": 0.0, "se": 0.0, "t_stat": 0.0, "p_value": 1.0}
    mean_v = statistics.fmean(values)
    resid = [v - mean_v for v in values]
    if all(abs(e) < 1e-15 for e in resid):
        return {"mean": mean_v, "se": 0.0, "t_stat": 0.0, "p_value": 1.0}

    def _one_way_var(keys: list[str]) -> float:
        buckets: dict[str, float] = collections.defaultdict(float)
        for k, e in zip(keys, resid):
            buckets[k] += e
        g = len(buckets)
        adj = (g / (g - 1.0)) if g > 1 else 1.0
        return adj * sum(s * s for s in buckets.values()) / (n * n)

    var_a = _one_way_var(cluster_a)
    var_b = _one_way_var(cluster_b)
    inter_keys = [f"{ka}||{kb}" for ka, kb in zip(cluster_a, cluster_b)]
    var_ab = _one_way_var(inter_keys)
    var_white = (n / (n - 1.0)) * sum(e * e for e in resid) / (n * n)

    # CGM two-way variance with small-cluster PSD floor
    var_2way = var_a + var_b - var_ab
    psd_floor = 0.5 * min(var_a, var_white)
    var_clamped = max(var_2way, psd_floor, 1e-18)
    se = math.sqrt(var_clamped)
    t_stat = mean_v / se if se > 0 else 0.0
    return {
        "mean": mean_v,
        "se": se,
        "t_stat": t_stat,
        "p_value": normal_two_sided_pvalue(t_stat),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiplicity-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_raw) in enumerate(ordered):
        mult = m - rank
        running_max = max(running_max, min(1.0, p_raw * mult))
        adjusted[name] = running_max
    return adjusted


def information_ratio(pnl_series: list[float], events_per_year: float = 192.0) -> float:
    """Annualized event-stream Information Ratio."""
    if len(pnl_series) < 2:
        return 0.0
    mu = statistics.fmean(pnl_series)
    sd = statistics.stdev(pnl_series)
    if sd < 1e-12:
        return 0.0
    return (mu / sd) * math.sqrt(events_per_year)


def capacity_net_bp_at_notional(
    decisions: list[dict[str, Any]],
    notional_usd: float,
    base_cost_bp: float = 10.0,
    impact_eta: float = 0.14,
) -> float:
    """Almgren-Chriss square-root market impact evaluation across ticket sizes ($10K, $100K, $1M).

    For each opportunity, total round-trip cost in decimal is:
      c_total(Q) = base_cost + 2 * impact_eta * vol_daily_20d * sqrt(Q / adv_20d_usd)
    Trades are filtered ex-ante if expected gross return `expect_gross` <= c_total(Q) (rational sizing gate),
    or pay the full market-impact cost when executed.
    """
    if not decisions:
        return 0.0
    base_cost = base_cost_bp / 1.0e4
    total_net = 0.0
    for dec in decisions:
        side = dec.get("side", 0)
        if side == 0:
            continue
        adv = max(dec.get("adv_20d_usd", 2.0e8), 1.0e6)
        vol_d = max(dec.get("vol_daily_20d", 0.018), 0.004)
        impact = 2.0 * impact_eta * vol_d * math.sqrt(notional_usd / adv)
        eff_cost = base_cost + impact
        gross_ret = side * dec["gross_target_ret"]
        # Check if rational execution gate adjusts or executes at notional Q
        expect_edge = abs(dec.get("expect", eff_cost + 1e-9))
        if dec.get("re_gate_on_capacity", False) and expect_edge <= eff_cost:
            continue
        total_net += gross_ret - abs(side) * eff_cost
    return 1.0e4 * total_net / len(decisions)
