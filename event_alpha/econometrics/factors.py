"""Ex-ante rolling multi-factor neutralization and Yahoo Finance panel builder.

Zero-dependency Python 3.10+ standard-library implementation of:
1. Offline-cached 5-year daily adjusted close & volume ingestion from Yahoo Finance
   using ``ZoneInfo('America/New_York')`` session date alignment.
2. Strictly causal 126-trading-day rolling Ridge-OLS 5-factor model ending at
   ``entry - 5 trading days`` (5-day pre-event embargo):
       y = r_stock - r_SPY ~ [1, r_SPY, r_Sector - r_SPY, r_SMB, r_MOM, r_HML]
   with ridge penalty ``lambda = 1e-4`` on factor slopes.
3. Event-window (``T-1 -> T+1``) and 5-day Post-Earnings Announcement Drift
   (``exit [T+1] -> T+6``) factor-neutralized alpha extraction, ex-ante
   conditioning features, and cross-sectional correlation / variance diagnostics.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Mapping, Sequence
import urllib.request
from zoneinfo import ZoneInfo

from .inference import two_way_clustered_se

NY_TZ = ZoneInfo("America/New_York")

PANEL_GROUPS: dict[str, tuple[str, ...]] = {
    "platform": ("AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX", "TSLA", "UBER"),
    "chips": ("NVDA", "AMD", "AVGO", "INTC", "QCOM", "MU", "TXN", "AMAT"),
    "finance": ("JPM", "BAC", "C", "GS", "MS", "WFC", "V", "MA"),
    "health": ("LLY", "PFE", "JNJ", "UNH", "ABBV", "MRK", "AMGN", "GILD"),
    "consumer": ("WMT", "COST", "TGT", "HD", "LOW", "MCD", "SBUX", "NKE"),
    "energy_industry": ("XOM", "CVX", "COP", "SLB", "CAT", "DE", "GE", "BA"),
}

TICKER_TO_GROUP: dict[str, str] = {
    ticker: group for group, tickers in PANEL_GROUPS.items() for ticker in tickers
}

# Exact GICS / thematic Sector ETF mapping across the 8 benchmark Sector ETFs.
TICKER_TO_SECTOR_ETF: dict[str, str] = {
    # Platform (Tech, Comm Services, Consumer Discretionary, Industrials)
    "AAPL": "XLK",
    "MSFT": "XLK",
    "GOOGL": "XLC",
    "META": "XLC",
    "NFLX": "XLC",
    "AMZN": "XLY",
    "TSLA": "XLY",
    "UBER": "XLI",
    # Chips (Semiconductors)
    "NVDA": "SMH",
    "AMD": "SMH",
    "AVGO": "SMH",
    "INTC": "SMH",
    "QCOM": "SMH",
    "MU": "SMH",
    "TXN": "SMH",
    "AMAT": "SMH",
    # Finance
    "JPM": "XLF",
    "BAC": "XLF",
    "C": "XLF",
    "GS": "XLF",
    "MS": "XLF",
    "WFC": "XLF",
    "V": "XLF",
    "MA": "XLF",
    # Health Care
    "LLY": "XLV",
    "PFE": "XLV",
    "JNJ": "XLV",
    "UNH": "XLV",
    "ABBV": "XLV",
    "MRK": "XLV",
    "AMGN": "XLV",
    "GILD": "XLV",
    # Consumer
    "WMT": "XLY",
    "COST": "XLY",
    "TGT": "XLY",
    "HD": "XLY",
    "LOW": "XLY",
    "MCD": "XLY",
    "SBUX": "XLY",
    "NKE": "XLY",
    # Energy & Industrials
    "XOM": "XLE",
    "CVX": "XLE",
    "COP": "XLE",
    "SLB": "XLE",
    "CAT": "XLI",
    "DE": "XLI",
    "GE": "XLI",
    "BA": "XLI",
}

MARKET_ETF = "SPY"
STYLE_ETFS: tuple[str, ...] = ("IWM", "MTUM", "VLUE", "QUAL")
SECTOR_ETFS: tuple[str, ...] = ("XLK", "SMH", "XLF", "XLV", "XLY", "XLE", "XLI", "XLC")
ALL_FACTOR_ETFS: tuple[str, ...] = (MARKET_ETF, *STYLE_ETFS, *SECTOR_ETFS)
ALL_PANEL_TICKERS: tuple[str, ...] = tuple(TICKER_TO_GROUP.keys())
ALL_SYMBOLS: tuple[str, ...] = (*ALL_PANEL_TICKERS, *ALL_FACTOR_ETFS)


def yahoo_chart_url(symbol: str, interval: str = "1d", range_str: str = "5y") -> str:
    """Construct Yahoo Finance v8 chart URL."""
    return f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={range_str}"


def fetch_yahoo_chart(
    symbol: str,
    raw_cache_dir: Path,
    *,
    force_refresh: bool = False,
    max_retries: int = 3,
) -> Path:
    """Fetch and cache raw Yahoo Finance 5y daily JSON response for ``symbol``."""
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_cache_dir / f"{symbol}.json"
    if out_path.exists() and not force_refresh and out_path.stat().st_size > 100:
        return out_path

    url = yahoo_chart_url(symbol)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; FinanceResearch/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            payload = json.loads(data)
            result = payload["chart"]["result"][0]
            if result["meta"]["symbol"] != symbol:
                raise ValueError(f"Symbol mismatch: expected {symbol}, got {result['meta']['symbol']}")
            out_path.write_bytes(data)
            time.sleep(0.25)
            return out_path
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"Failed to fetch Yahoo chart for {symbol}: {last_err}")


def fetch_all_prices(
    raw_cache_dir: Path,
    symbols: Sequence[str] = ALL_SYMBOLS,
    *,
    max_workers: int = 5,
    force_refresh: bool = False,
) -> dict[str, Path]:
    """Fetch and cache all panel tickers and factor/sector ETFs."""
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    def _worker(sym: str) -> tuple[str, Path]:
        return sym, fetch_yahoo_chart(sym, raw_cache_dir, force_refresh=force_refresh)

    paths: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sym, p in pool.map(_worker, symbols):
            paths[sym] = p
    return paths


def parse_yahoo_daily_series(raw_json_path: Path, expected_symbol: str | None = None) -> dict[str, dict[str, float]]:
    """Parse cached Yahoo Finance chart JSON into NY-date aligned daily series.

    Returns a dictionary with keys:
      - ``adjclose``: ``{YYYY-MM-DD: float}``
      - ``close``: ``{YYYY-MM-DD: float}``
      - ``volume``: ``{YYYY-MM-DD: float}``
      - ``dollar_volume``: ``{YYYY-MM-DD: close * volume}``
    """
    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    result = payload["chart"]["result"][0]
    if expected_symbol is not None and result["meta"]["symbol"] != expected_symbol:
        raise ValueError(f"Expected {expected_symbol}, found {result['meta']['symbol']}")

    timestamps = result["timestamp"]
    dates = [datetime.fromtimestamp(ts, NY_TZ).strftime("%Y-%m-%d") for ts in timestamps]
    quote = result["indicators"]["quote"][0]
    closes = quote.get("close", [None] * len(dates))
    volumes = quote.get("volume", [None] * len(dates))
    adjcloses = result["indicators"]["adjclose"][0]["adjclose"]

    adj_map: dict[str, float] = {}
    close_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}
    dvol_map: dict[str, float] = {}

    for d_str, c_val, ac_val, v_val in zip(dates, closes, adjcloses, volumes):
        if ac_val is not None and ac_val > 0:
            adj_map[d_str] = float(ac_val)
        px_for_dvol = float(c_val) if (c_val is not None and c_val > 0) else (
            float(ac_val) if (ac_val is not None and ac_val > 0) else None
        )
        if c_val is not None and c_val > 0:
            close_map[d_str] = float(c_val)
        if v_val is not None and v_val >= 0:
            vf = float(v_val)
            vol_map[d_str] = vf
            if px_for_dvol is not None:
                dvol_map[d_str] = px_for_dvol * vf

    return {
        "adjclose": adj_map,
        "close": close_map,
        "volume": vol_map,
        "dollar_volume": dvol_map,
    }


def load_market_data(
    raw_cache_dir: Path,
    symbols: Sequence[str] = ALL_SYMBOLS,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load all cached daily series from ``raw_cache_dir``."""
    data: dict[str, dict[str, dict[str, float]]] = {}
    for sym in symbols:
        p = raw_cache_dir / f"{sym}.json"
        if not p.exists():
            raise FileNotFoundError(f"Cached price file missing: {p}")
        data[sym] = parse_yahoo_daily_series(p, expected_symbol=sym)
    return data


def solve_linear_system(a_mat: Sequence[Sequence[float]], b_vec: Sequence[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting (pure stdlib)."""
    k = len(b_vec)
    aug = [[float(a_mat[i][j]) for j in range(k)] + [float(b_vec[i])] for i in range(k)]

    for col in range(k):
        pivot_row = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-18:
            raise ValueError("Singular or near-singular matrix in linear solver")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot_val = aug[col][col]
        for row in range(col + 1, k):
            factor = aug[row][col] / pivot_val
            if factor == 0.0:
                continue
            for j in range(col, k + 1):
                aug[row][j] -= factor * aug[col][j]

    x = [0.0] * k
    for row in range(k - 1, -1, -1):
        rhs = aug[row][k] - sum(aug[row][j] * x[j] for j in range(row + 1, k))
        x[row] = rhs / aug[row][row]
    return x


def fit_ridge_ols(
    design_x: Sequence[Sequence[float]],
    target_y: Sequence[float],
    l2_lambda: float = 1e-4,
    *,
    penalize_intercept: bool = False,
) -> dict[str, Any]:
    """Fit Ridge-regularized OLS ``(X'X + Lambda)^{-1} X'y``.

    By default ``design_x[t][0] == 1.0`` is treated as the intercept and is not
    penalized, while slope coefficients receive ridge penalty ``l2_lambda``.
    """
    n = len(design_x)
    if n == 0 or len(target_y) != n:
        raise ValueError("design_x and target_y must be non-empty and equal length")
    p = len(design_x[0])
    if n <= p:
        raise ValueError(f"Need n > p observations for residual variance, got n={n}, p={p}")
    if l2_lambda < 0.0 or not math.isfinite(l2_lambda):
        raise ValueError(f"l2_lambda must be finite and >= 0, got {l2_lambda!r}")

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p

    for row_x, y_val in zip(design_x, target_y):
        for i in range(p):
            xi = row_x[i]
            xty[i] += xi * y_val
            for j in range(i, p):
                xtx[i][j] += xi * row_x[j]

    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0 or penalize_intercept:
            xtx[i][i] += l2_lambda

    coef = solve_linear_system(xtx, xty)
    residuals = [
        y_val - sum(c * x_j for c, x_j in zip(coef, row_x))
        for row_x, y_val in zip(design_x, target_y)
    ]
    rss = sum(e * e for e in residuals)
    y_mean = statistics.fmean(target_y)
    tss = sum((y_val - y_mean) ** 2 for y_val in target_y)
    r2 = 1.0 - (rss / tss) if tss > 0.0 else 0.0
    dof = n - p
    residual_se = math.sqrt(rss / dof)

    return {
        "coef": coef,
        "residuals": residuals,
        "rss": rss,
        "r2": r2,
        "dof": dof,
        "daily_idiosyncratic_vol": residual_se,
    }


def _window_return(adjclose: Mapping[str, float], start_date: str, end_date: str) -> float:
    return adjclose[end_date] / adjclose[start_date] - 1.0


def estimate_ex_ante_factor_model(
    symbol: str,
    sector_etf: str,
    entry_date: str,
    trading_days: Sequence[str],
    day_to_idx: Mapping[str, int],
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    window_days: int = 126,
    embargo_days: int = 5,
    ridge_lambda: float = 1e-4,
    include_quality: bool = False,
) -> dict[str, Any]:
    """Estimate strictly ex-ante 126-day rolling multi-factor model ending at ``entry - 5d``.

    Regresses daily stock excess return ``r_stock - r_SPY`` on:
        ``[1, r_SPY, r_SectorETF - r_SPY, r_SMB, r_MOM, r_HML]``
    (plus ``r_QUAL - r_SPY`` when ``include_quality=True``) using only returns up to
    and including ``trading_days[i_entry - embargo_days]``.
    """
    if entry_date not in day_to_idx:
        raise ValueError(f"entry_date {entry_date!r} not in trading calendar")
    i_entry = day_to_idx[entry_date]
    i_embargo_end = i_entry - embargo_days
    i_window_start_ret = i_embargo_end - window_days + 1
    if i_window_start_ret < 1:
        raise ValueError(
            f"Insufficient history prior to {entry_date} for {window_days}d window + {embargo_days}d embargo"
        )

    embargo_end_date = trading_days[i_embargo_end]
    estimation_start_date = trading_days[i_window_start_ret - 1]

    stock_adj = market_data[symbol]["adjclose"]
    spy_adj = market_data["SPY"]["adjclose"]
    sec_adj = market_data[sector_etf]["adjclose"]
    iwm_adj = market_data["IWM"]["adjclose"]
    mtum_adj = market_data["MTUM"]["adjclose"]
    vlue_adj = market_data["VLUE"]["adjclose"]
    qual_adj = market_data["QUAL"]["adjclose"] if include_quality else None

    design_x: list[list[float]] = []
    target_y: list[float] = []

    for idx in range(i_window_start_ret, i_embargo_end + 1):
        d_prev = trading_days[idx - 1]
        d_curr = trading_days[idx]
        # Strict causal guardrail: never touch any date after embargo_end_date.
        assert d_curr <= embargo_end_date < entry_date

        r_stock = _window_return(stock_adj, d_prev, d_curr)
        r_spy = _window_return(spy_adj, d_prev, d_curr)
        r_sec = _window_return(sec_adj, d_prev, d_curr)
        r_iwm = _window_return(iwm_adj, d_prev, d_curr)
        r_mtum = _window_return(mtum_adj, d_prev, d_curr)
        r_vlue = _window_return(vlue_adj, d_prev, d_curr)

        row = [
            1.0,
            r_spy,
            r_sec - r_spy,
            r_iwm - r_spy,
            r_mtum - r_spy,
            r_vlue - r_spy,
        ]
        if include_quality and qual_adj is not None:
            r_qual = _window_return(qual_adj, d_prev, d_curr)
            row.append(r_qual - r_spy)

        design_x.append(row)
        target_y.append(r_stock - r_spy)

    assert len(design_x) == window_days
    fit = fit_ridge_ols(design_x, target_y, l2_lambda=ridge_lambda, penalize_intercept=False)
    coef = fit["coef"]

    betas: dict[str, float] = {
        "intercept": coef[0],
        "spy": 1.0 + coef[1],
        "excess_spy": coef[1],
        "sector": coef[2],
        "smb": coef[3],
        "mom": coef[4],
        "hml": coef[5],
    }
    if include_quality:
        betas["qual"] = coef[6]

    return {
        "betas": betas,
        "coef": coef,
        "daily_idiosyncratic_vol": fit["daily_idiosyncratic_vol"],
        "r2_excess": fit["r2"],
        "embargo_end_date": embargo_end_date,
        "estimation_start_date": estimation_start_date,
        "n_obs": len(design_x),
    }


def neutralize_window_return(
    symbol: str,
    sector_etf: str,
    start_date: str,
    end_date: str,
    betas: Mapping[str, float],
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, float]:
    """Compute raw, SPY-excess, sector-excess, and ex-ante factor-neutral returns over ``[start_date, end_date]``."""
    r_stock = _window_return(market_data[symbol]["adjclose"], start_date, end_date)
    r_spy = _window_return(market_data["SPY"]["adjclose"], start_date, end_date)
    r_sec = _window_return(market_data[sector_etf]["adjclose"], start_date, end_date)
    r_iwm = _window_return(market_data["IWM"]["adjclose"], start_date, end_date)
    r_mtum = _window_return(market_data["MTUM"]["adjclose"], start_date, end_date)
    r_vlue = _window_return(market_data["VLUE"]["adjclose"], start_date, end_date)

    f_spy = r_spy
    f_sec = r_sec - r_spy
    f_smb = r_iwm - r_spy
    f_mom = r_mtum - r_spy
    f_hml = r_vlue - r_spy

    factor_benchmark = (
        betas["spy"] * f_spy
        + betas["sector"] * f_sec
        + betas["smb"] * f_smb
        + betas["mom"] * f_mom
        + betas["hml"] * f_hml
    )
    if "qual" in betas:
        r_qual = _window_return(market_data["QUAL"]["adjclose"], start_date, end_date)
        factor_benchmark += betas["qual"] * (r_qual - r_spy)

    return {
        "raw_ret": r_stock,
        "spy_ret": r_spy,
        "sector_ret": r_sec,
        "spy_excess": r_stock - r_spy,
        "sector_excess": r_stock - r_sec,
        "factor_neutral_alpha": r_stock - factor_benchmark,
    }


def compute_ex_ante_conditioning_features(
    symbol: str,
    entry_date: str,
    trading_days: Sequence[str],
    day_to_idx: Mapping[str, int],
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, float]:
    """Compute strictly ex-ante conditioning features observed at or before ``entry_date``."""
    i_entry = day_to_idx[entry_date]
    if i_entry < 60:
        raise ValueError(f"Insufficient pre-entry history at {entry_date} for 60d features")

    stock_adj = market_data[symbol]["adjclose"]
    stock_dvol = market_data[symbol]["dollar_volume"]

    pre_20d_mom = _window_return(stock_adj, trading_days[i_entry - 20], entry_date)
    pre_60d_mom = _window_return(stock_adj, trading_days[i_entry - 60], entry_date)

    rets_20d = [
        _window_return(stock_adj, trading_days[k - 1], trading_days[k])
        for k in range(i_entry - 19, i_entry + 1)
    ]
    vol_20d_annualized = math.sqrt(252.0) * statistics.stdev(rets_20d)

    dvols_20d = [stock_dvol[trading_days[k]] for k in range(i_entry - 19, i_entry + 1)]
    adv_20d_usd = statistics.fmean(dvols_20d)

    return {
        "pre_20d_mom": pre_20d_mom,
        "pre_60d_mom": pre_60d_mom,
        "vol_20d_annualized": vol_20d_annualized,
        "adv_20d_usd": adv_20d_usd,
    }


def enrich_event_panel(
    panel_rows: Sequence[Mapping[str, Any]],
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    window_days: int = 126,
    embargo_days: int = 5,
    pead_horizon_days: int = 5,
    ridge_lambda: float = 1e-4,
) -> list[dict[str, Any]]:
    """Enrich all 380 panel events with ex-ante factor neutralization, PEAD, and conditioning features."""
    trading_days = sorted(market_data["SPY"]["adjclose"].keys())
    day_to_idx = {d: idx for idx, d in enumerate(trading_days)}

    enriched: list[dict[str, Any]] = []
    for row in panel_rows:
        sym = str(row["symbol"])
        sector_etf = TICKER_TO_SECTOR_ETF[sym]
        entry_date = str(row["entry"])
        event_date = str(row["date"])
        exit_date = str(row["exit"])

        if not (entry_date < event_date < exit_date):
            raise ValueError(f"Invalid causal ordering in event {row.get('id')}: {entry_date}, {event_date}, {exit_date}")

        i_exit = day_to_idx[exit_date]
        if i_exit + pead_horizon_days >= len(trading_days):
            raise ValueError(f"Missing T+6 PEAD trading session after {exit_date} for {row.get('id')}")
        pead_exit_date = trading_days[i_exit + pead_horizon_days]

        model = estimate_ex_ante_factor_model(
            symbol=sym,
            sector_etf=sector_etf,
            entry_date=entry_date,
            trading_days=trading_days,
            day_to_idx=day_to_idx,
            market_data=market_data,
            window_days=window_days,
            embargo_days=embargo_days,
            ridge_lambda=ridge_lambda,
            include_quality=False,
        )
        betas = model["betas"]
        idio_vol = model["daily_idiosyncratic_vol"]

        ev_rets = neutralize_window_return(
            symbol=sym,
            sector_etf=sector_etf,
            start_date=entry_date,
            end_date=exit_date,
            betas=betas,
            market_data=market_data,
        )
        pead_rets = neutralize_window_return(
            symbol=sym,
            sector_etf=sector_etf,
            start_date=exit_date,
            end_date=pead_exit_date,
            betas=betas,
            market_data=market_data,
        )
        cond = compute_ex_ante_conditioning_features(
            symbol=sym,
            entry_date=entry_date,
            trading_days=trading_days,
            day_to_idx=day_to_idx,
            market_data=market_data,
        )

        factor_alpha = ev_rets["factor_neutral_alpha"]
        vol_scaled_t = factor_alpha / (math.sqrt(2.0) * idio_vol)

        enriched_row: dict[str, Any] = {
            **dict(row),
            "sector_etf": sector_etf,
            "embargo_end_date": model["embargo_end_date"],
            "estimation_start_date": model["estimation_start_date"],
            "pead_exit": pead_exit_date,
            "raw_ret": round(ev_rets["raw_ret"], 9),
            "spy_excess": round(ev_rets["spy_excess"], 9),
            "sector_excess": round(ev_rets["sector_excess"], 9),
            "factor_neutral_alpha": round(factor_alpha, 9),
            "pead_5d_raw": round(pead_rets["raw_ret"], 9),
            "pead_5d_spy_excess": round(pead_rets["spy_excess"], 9),
            "pead_5d_sector_excess": round(pead_rets["sector_excess"], 9),
            "pead_5d_factor_alpha": round(pead_rets["factor_neutral_alpha"], 9),
            "pre_20d_mom": round(cond["pre_20d_mom"], 9),
            "pre_60d_mom": round(cond["pre_60d_mom"], 9),
            "vol_20d_annualized": round(cond["vol_20d_annualized"], 9),
            "adv_20d_usd": round(cond["adv_20d_usd"], 2),
            "daily_idiosyncratic_vol": round(idio_vol, 9),
            "vol_scaled_t_stat": round(vol_scaled_t, 6),
            "pre_event_factor_r2_excess": round(model["r2_excess"], 6),
            "factor_betas": {k: round(v, 6) for k, v in betas.items()},
        }
        enriched.append(enriched_row)

    return enriched


def _pairwise_intra_cluster_correlation(
    records: Sequence[Mapping[str, Any]],
    field: str,
    pair_predicate: Any,
) -> tuple[float, int]:
    """Compute standardized pairwise cross-product correlation across matching event pairs."""
    vals = [float(r[field]) for r in records]
    mean_v = statistics.fmean(vals)
    var_v = statistics.variance(vals)
    if var_v <= 0.0:
        return 0.0, 0

    centered = [v - mean_v for v in vals]
    cross_sum = 0.0
    n_pairs = 0
    n = len(records)
    for i in range(n):
        ci = centered[i]
        ri = records[i]
        for j in range(i + 1, n):
            if pair_predicate(ri, records[j]):
                cross_sum += ci * centered[j]
                n_pairs += 1

    if n_pairs == 0:
        return 0.0, 0
    return (cross_sum / n_pairs) / var_v, n_pairs


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return num / (dx * dy)


def compute_out_of_sample_daily_cross_section_diagnostics(
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    start_date: str = "2025-01-02",
    end_date: str = "2026-11-30",
    window_days: int = 126,
    embargo_days: int = 5,
    refit_stride: int = 10,
    ridge_lambda: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate strictly out-of-sample daily return variance & 48-stock pairwise correlation reduction.

    For each trading day in ``[start_date, end_date]`` across all 48 panel tickers,
    applies strictly ex-ante 126-day rolling 5-factor betas (with 5-day embargo)
    and compares raw, SPY-hedged, sector-hedged, and 5-factor neutralized daily returns.
    """
    trading_days = sorted(market_data["SPY"]["adjclose"].keys())
    day_to_idx = {d: idx for idx, d in enumerate(trading_days)}
    eval_indices = [idx for idx, d in enumerate(trading_days) if start_date <= d <= end_date]

    series: dict[str, dict[str, list[float]]] = {
        mode: {sym: [] for sym in ALL_PANEL_TICKERS}
        for mode in ("raw", "spy_excess", "sector_excess", "factor_neutral")
    }

    cached_betas: dict[str, dict[str, float]] = {}
    for step_num, idx in enumerate(eval_indices):
        d_prev = trading_days[idx - 1]
        d_curr = trading_days[idx]

        if step_num % refit_stride == 0:
            for sym in ALL_PANEL_TICKERS:
                sec_etf = TICKER_TO_SECTOR_ETF[sym]
                m = estimate_ex_ante_factor_model(
                    symbol=sym,
                    sector_etf=sec_etf,
                    entry_date=d_curr,
                    trading_days=trading_days,
                    day_to_idx=day_to_idx,
                    market_data=market_data,
                    window_days=window_days,
                    embargo_days=embargo_days,
                    ridge_lambda=ridge_lambda,
                )
                cached_betas[sym] = m["betas"]

        for sym in ALL_PANEL_TICKERS:
            sec_etf = TICKER_TO_SECTOR_ETF[sym]
            res = neutralize_window_return(
                symbol=sym,
                sector_etf=sec_etf,
                start_date=d_prev,
                end_date=d_curr,
                betas=cached_betas[sym],
                market_data=market_data,
            )
            series["raw"][sym].append(res["raw_ret"])
            series["spy_excess"][sym].append(res["spy_excess"])
            series["sector_excess"][sym].append(res["sector_excess"])
            series["factor_neutral"][sym].append(res["factor_neutral_alpha"])

    summary: dict[str, Any] = {"n_eval_days": len(eval_indices), "n_tickers": len(ALL_PANEL_TICKERS)}
    raw_mean_var: float | None = None
    spy_mean_var: float | None = None

    for mode in ("raw", "spy_excess", "sector_excess", "factor_neutral"):
        ticker_vars = [statistics.variance(series[mode][sym]) for sym in ALL_PANEL_TICKERS]
        mean_var = statistics.fmean(ticker_vars)
        if mode == "raw":
            raw_mean_var = mean_var
        if mode == "spy_excess":
            spy_mean_var = mean_var

        all_corrs: list[float] = []
        abs_corrs: list[float] = []
        within_group_corrs: list[float] = []
        within_sector_etf_corrs: list[float] = []

        for i in range(len(ALL_PANEL_TICKERS)):
            si = ALL_PANEL_TICKERS[i]
            for j in range(i + 1, len(ALL_PANEL_TICKERS)):
                sj = ALL_PANEL_TICKERS[j]
                c = _pearson_corr(series[mode][si], series[mode][sj])
                all_corrs.append(c)
                abs_corrs.append(abs(c))
                if TICKER_TO_GROUP[si] == TICKER_TO_GROUP[sj]:
                    within_group_corrs.append(c)
                if TICKER_TO_SECTOR_ETF[si] == TICKER_TO_SECTOR_ETF[sj]:
                    within_sector_etf_corrs.append(c)

        assert raw_mean_var is not None
        summary[mode] = {
            "mean_daily_variance": round(mean_var, 8),
            "mean_daily_vol_bp": round(1e4 * math.sqrt(mean_var), 2),
            "variance_reduction_vs_raw_pct": round(100.0 * (1.0 - mean_var / raw_mean_var), 2),
            "variance_reduction_vs_spy_excess_pct": (
                round(100.0 * (1.0 - mean_var / spy_mean_var), 2) if spy_mean_var else None
            ),
            "mean_pairwise_corr_all_1128_pairs": round(statistics.fmean(all_corrs), 4),
            "mean_abs_pairwise_corr_all_1128_pairs": round(statistics.fmean(abs_corrs), 4),
            "mean_pairwise_corr_within_group": round(statistics.fmean(within_group_corrs), 4),
            "mean_pairwise_corr_within_sector_etf": round(statistics.fmean(within_sector_etf_corrs), 4),
        }

    return summary


def compute_factor_diagnostics(
    enriched_rows: Sequence[Mapping[str, Any]],
    market_data: Mapping[str, Mapping[str, Mapping[str, float]]],
    raw_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute comprehensive event-level and panel-level variance & correlation reduction diagnostics."""
    n = len(enriched_rows)

    def _window_block(
        fields: Sequence[tuple[str, str]],
        same_window_fn: Any,
        same_window_same_sector_fn: Any,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        raw_field = fields[0][1]
        spy_field = fields[1][1]
        raw_var = statistics.variance(float(r[raw_field]) for r in enriched_rows)
        spy_var = statistics.variance(float(r[spy_field]) for r in enriched_rows)

        for label, fld in fields:
            vals = [float(r[fld]) for r in enriched_rows]
            v = statistics.variance(vals)
            sd_bp = 1e4 * math.sqrt(v)
            icc_same_window, n_pairs_win = _pairwise_intra_cluster_correlation(
                enriched_rows, fld, same_window_fn
            )
            icc_same_sector, n_pairs_sec = _pairwise_intra_cluster_correlation(
                enriched_rows, fld, same_window_same_sector_fn
            )
            tw = two_way_clustered_se(
                vals,
                [r["date"] for r in enriched_rows],
                [r["group"] for r in enriched_rows],
            )
            out[label] = {
                "field": fld,
                "mean_bp": round(1e4 * statistics.fmean(vals), 3),
                "std_bp": round(sd_bp, 3),
                "variance": round(v, 8),
                "variance_reduction_vs_raw_pct": round(100.0 * (1.0 - v / raw_var), 2),
                "variance_reduction_vs_spy_excess_pct": round(100.0 * (1.0 - v / spy_var), 2),
                "concurrent_event_pairwise_icc": round(icc_same_window, 4),
                "concurrent_event_pairs": n_pairs_win,
                "concurrent_same_sector_pairwise_icc": round(icc_same_sector, 4),
                "concurrent_same_sector_pairs": n_pairs_sec,
                "twoway_clustered_se_bp": round(1e4 * tw["se"], 3),
                "effective_sample_size_n_eff": round(tw["n_eff"], 2),
            }
        return out

    reaction_metrics = _window_block(
        fields=(
            ("raw", "raw_ret"),
            ("spy_hedged", "spy_excess"),
            ("sector_hedged", "sector_excess"),
            ("ex_ante_5factor_neutral", "factor_neutral_alpha"),
        ),
        same_window_fn=lambda a, b: a["date"] == b["date"],
        same_window_same_sector_fn=lambda a, b: a["date"] == b["date"] and a["sector_etf"] == b["sector_etf"],
    )

    pead_metrics = _window_block(
        fields=(
            ("raw", "pead_5d_raw"),
            ("spy_hedged", "pead_5d_spy_excess"),
            ("sector_hedged", "pead_5d_sector_excess"),
            ("ex_ante_5factor_neutral", "pead_5d_factor_alpha"),
        ),
        same_window_fn=lambda a, b: (a["exit"] < b["pead_exit"]) and (b["exit"] < a["pead_exit"]),
        same_window_same_sector_fn=lambda a, b: (
            (a["exit"] < b["pead_exit"])
            and (b["exit"] < a["pead_exit"])
            and (a["sector_etf"] == b["sector_etf"])
        ),
    )

    daily_cross_section = compute_out_of_sample_daily_cross_section_diagnostics(market_data)

    # Summarize average ex-ante factor betas by group
    betas_by_group: dict[str, dict[str, float]] = {}
    for grp in PANEL_GROUPS:
        sub = [r for r in enriched_rows if r["group"] == grp]
        betas_by_group[grp] = {
            k: round(statistics.fmean(r["factor_betas"][k] for r in sub), 4)
            for k in ("spy", "sector", "smb", "mom", "hml")
        }

    # Check exact consistency against original panel.jsonl stock/spy/r columns
    max_stock_diff = max(abs(float(r["raw_ret"]) - float(r["stock"])) for r in enriched_rows)
    max_spy_excess_diff = max(abs(float(r["spy_excess"]) - float(r["r"])) for r in enriched_rows)

    cache_hashes: dict[str, str] = {}
    if raw_cache_dir is not None and raw_cache_dir.exists():
        for sym in ALL_SYMBOLS:
            p = raw_cache_dir / f"{sym}.json"
            if p.exists():
                cache_hashes[sym] = hashlib.sha256(p.read_bytes()).hexdigest()

    return {
        "schema_version": "event_alpha_factor_diagnostics_v1.0",
        "n_events": n,
        "n_unique_tickers": len({r["symbol"] for r in enriched_rows}),
        "n_sector_groups": len({r["group"] for r in enriched_rows}),
        "n_factor_etfs": len(ALL_FACTOR_ETFS),
        "date_range": {
            "min_event_date": min(str(r["date"]) for r in enriched_rows),
            "max_event_date": max(str(r["date"]) for r in enriched_rows),
            "max_pead_exit_date": max(str(r["pead_exit"]) for r in enriched_rows),
        },
        "model_specification": {
            "estimation_window_trading_days": 126,
            "pre_event_embargo_trading_days": 5,
            "ridge_lambda": 1e-4,
            "dependent_variable": "r_stock - r_SPY",
            "regressors": ["1", "r_SPY", "r_SectorETF - r_SPY", "r_IWM - r_SPY", "r_MTUM - r_SPY", "r_VLUE - r_SPY"],
            "auxiliary_cached_etfs": ["QUAL"],
            "pead_window": "exit (T+1 close) -> T+6 close (5 trading days post-reaction)",
        },
        "v0_panel_reconciliation": {
            "max_abs_diff_raw_ret_vs_v0_stock": round(max_stock_diff, 12),
            "max_abs_diff_spy_excess_vs_v0_r": round(max_spy_excess_diff, 12),
        },
        "pre_event_126d_estimation_fit": {
            "mean_r2_beyond_spy_capm": round(
                statistics.fmean(float(r["pre_event_factor_r2_excess"]) for r in enriched_rows), 4
            ),
            "mean_daily_idiosyncratic_vol_bp": round(
                1e4 * statistics.fmean(float(r["daily_idiosyncratic_vol"]) for r in enriched_rows), 2
            ),
            "mean_adv_20d_usd_m": round(
                statistics.fmean(float(r["adv_20d_usd"]) for r in enriched_rows) / 1e6, 2
            ),
            "mean_factor_betas_by_group": betas_by_group,
        },
        "earnings_reaction_window_T_minus_1_to_T_plus_1": reaction_metrics,
        "pead_5d_window_T_plus_1_to_T_plus_6": pead_metrics,
        "out_of_sample_2025_2026_daily_48_stock_cross_section": daily_cross_section,
        "raw_price_cache_sha256_count": len(cache_hashes),
        "raw_price_cache_sha256": cache_hashes,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write newline-delimited JSON records deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def build_factor_panel_artifacts(
    v0_panel_path: Path = Path("/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl"),
    output_dir: Path = Path("/home/antigravity/event_alpha_bench/data/factor_panel"),
    *,
    force_refresh_prices: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """End-to-end offline-cached factor panel build & diagnostics writer."""
    raw_cache_dir = output_dir / "raw_prices"
    fetch_all_prices(raw_cache_dir, ALL_SYMBOLS, force_refresh=force_refresh_prices)
    market_data = load_market_data(raw_cache_dir, ALL_SYMBOLS)
    panel_rows = load_jsonl(v0_panel_path)

    enriched = enrich_event_panel(panel_rows, market_data)
    diagnostics = compute_factor_diagnostics(enriched, market_data, raw_cache_dir=raw_cache_dir)

    enriched_path = output_dir / "enriched_factor_panel.jsonl"
    diag_path = output_dir / "factor_diagnostics.json"

    save_jsonl(enriched_path, enriched)
    diag_path.write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return enriched, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EventAlpha ex-ante multi-factor panel.")
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("/home/antigravity/Event_Alpha_Benchmark_v0/panel.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/antigravity/event_alpha_bench/data/factor_panel"),
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    enriched, diag = build_factor_panel_artifacts(
        v0_panel_path=args.panel,
        output_dir=args.out_dir,
        force_refresh_prices=args.refresh,
    )
    print(f"Enriched {len(enriched)} events across {diag['n_unique_tickers']} tickers.")
    print(
        json.dumps(
            {
                "v0_panel_reconciliation": diag["v0_panel_reconciliation"],
                "pre_event_126d_estimation_fit": diag["pre_event_126d_estimation_fit"],
                "earnings_reaction_window_T_minus_1_to_T_plus_1": diag[
                    "earnings_reaction_window_T_minus_1_to_T_plus_1"
                ],
                "pead_5d_window_T_plus_1_to_T_plus_6": diag["pead_5d_window_T_plus_1_to_T_plus_6"],
                "out_of_sample_2025_2026_daily_48_stock_cross_section": diag[
                    "out_of_sample_2025_2026_daily_48_stock_cross_section"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
