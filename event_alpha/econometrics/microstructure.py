"""Orderbook microstructure, market impact models, and strategy capacity decay.

Zero-dependency Python 3.10+ standard-library implementation of:
1. Exact CLOB orderbook walking (Polymarket / Kalshi / equity limit books) with
   VWAP, slippage (bp), proportional fees, and strict insufficient-depth rejection.
2. Almgren-Chriss square-root equity market impact model.
3. Single-stock earnings options straddle bid-ask + dealer gamma-hedging cost model.
4. Multi-tier strategy capacity decay curve reporting Net Alpha (bp) and
   Information Ratio across capital tiers from $1k to $5M+.
"""

from __future__ import annotations

from datetime import date
import math
import statistics
from typing import Any, Mapping, Sequence


def _parse_book_level(level: Any) -> tuple[float, float]:
    """Normalize an orderbook level into ``(price, size_shares)``."""
    if isinstance(level, Mapping):
        if "price" not in level:
            raise ValueError(f"Orderbook level missing 'price': {level!r}")
        price = float(level["price"])
        if price <= 0.0 or not math.isfinite(price):
            raise ValueError(f"Orderbook price must be finite and > 0, got {price!r}")
        if "size" in level:
            size = float(level["size"])
        elif "shares" in level:
            size = float(level["shares"])
        elif "quantity" in level:
            size = float(level["quantity"])
        elif "notional_usd" in level:
            size = float(level["notional_usd"]) / price
        else:
            raise ValueError(f"Orderbook level missing size/shares/notional_usd: {level!r}")
    elif isinstance(level, (tuple, list)) and len(level) >= 2:
        price = float(level[0])
        size = float(level[1])
    else:
        raise ValueError(f"Unsupported orderbook level format: {level!r}")

    if price <= 0.0 or not math.isfinite(price):
        raise ValueError(f"Orderbook price must be finite and > 0, got {price!r}")
    if size < 0.0 or not math.isfinite(size):
        raise ValueError(f"Orderbook size must be finite and >= 0, got {size!r}")
    return price, size


def walk_clob_orderbook(
    asks_or_bids: Sequence[Any],
    target_notional_usd: float,
    fee_rate: float = 0.0,
    *,
    side: str | None = None,
) -> dict[str, Any]:
    """Walk a central limit orderbook (CLOB) to fill ``target_notional_usd``.

    Supports both ask books (ascending prices) and bid books (descending prices),
    with levels given as ``(price, size)`` pairs or ``{"price": p, "size": s}`` dicts.
    When total available USD book depth is strictly less than ``target_notional_usd``,
    flags the order as rejected (``rejected=True``) and reports the partial
    ``fill_ratio = available_depth_usd / target_notional_usd``.
    """
    target = float(target_notional_usd)
    fee = float(fee_rate)
    if not math.isfinite(target) or target < 0.0:
        raise ValueError(f"target_notional_usd must be finite and >= 0, got {target!r}")
    if not math.isfinite(fee) or fee < 0.0:
        raise ValueError(f"fee_rate must be finite and >= 0, got {fee!r}")

    parsed = [(p, s) for p, s in (_parse_book_level(lvl) for lvl in asks_or_bids) if s > 0.0]

    if side is not None:
        side_norm = side.strip().lower()
        if side_norm in ("buy", "ask", "asks"):
            is_ask = True
            parsed.sort(key=lambda x: x[0])
        elif side_norm in ("sell", "bid", "bids"):
            is_ask = False
            parsed.sort(key=lambda x: x[0], reverse=True)
        else:
            raise ValueError(f"Unknown side {side!r}; expected 'ask'/'buy' or 'bid'/'sell'")
    else:
        if len(parsed) >= 2 and parsed[0][0] > parsed[-1][0]:
            is_ask = False
            parsed.sort(key=lambda x: x[0], reverse=True)
        else:
            is_ask = True
            parsed.sort(key=lambda x: x[0])

    available_depth_usd = sum(p * s for p, s in parsed)
    fee_bp = 1e4 * fee

    if target == 0.0:
        best = parsed[0][0] if parsed else None
        eff = (best * (1.0 + fee if is_ask else max(0.0, 1.0 - fee))) if best is not None else None
        return {
            "vwap_price": best,
            "effective_price": eff,
            "best_price": best,
            "fill_ratio": 1.0,
            "slippage_bp": 0.0,
            "fee_bp": fee_bp,
            "total_cost_bp": fee_bp,
            "rejected": False,
            "is_filled": True,
            "rejection_reason": None,
            "target_notional_usd": 0.0,
            "available_depth_usd": available_depth_usd,
            "fillable_notional_usd": 0.0,
            "unfilled_notional_usd": 0.0,
            "executed_notional_usd": 0.0,
            "executed_shares": 0.0,
            "levels_consumed": 0,
        }

    if not parsed:
        return {
            "vwap_price": None,
            "effective_price": None,
            "best_price": None,
            "fill_ratio": 0.0,
            "slippage_bp": None,
            "fee_bp": fee_bp,
            "total_cost_bp": None,
            "rejected": True,
            "is_filled": False,
            "rejection_reason": "empty_orderbook",
            "target_notional_usd": target,
            "available_depth_usd": 0.0,
            "fillable_notional_usd": 0.0,
            "unfilled_notional_usd": target,
            "executed_notional_usd": 0.0,
            "executed_shares": 0.0,
            "levels_consumed": 0,
        }

    best_price = parsed[0][0]
    filled_notional = 0.0
    filled_shares = 0.0
    levels_consumed = 0

    for price, size in parsed:
        remaining = target - filled_notional
        if remaining <= 1e-12:
            break
        level_notional = price * size
        take_notional = min(remaining, level_notional)
        take_shares = take_notional / price
        filled_notional += take_notional
        filled_shares += take_shares
        levels_consumed += 1

    vwap_price = filled_notional / filled_shares
    if is_ask:
        effective_price = vwap_price * (1.0 + fee)
        slippage_bp = 1e4 * max(0.0, (vwap_price - best_price) / best_price)
        total_cost_bp = 1e4 * max(0.0, (effective_price - best_price) / best_price)
    else:
        effective_price = vwap_price * max(0.0, 1.0 - fee)
        slippage_bp = 1e4 * max(0.0, (best_price - vwap_price) / best_price)
        total_cost_bp = 1e4 * max(0.0, (best_price - effective_price) / best_price)

    rejected = (available_depth_usd + 1e-9) < target
    fill_ratio = 1.0 if not rejected else min(1.0, available_depth_usd / target)
    unfilled_notional = 0.0 if not rejected else max(0.0, target - available_depth_usd)

    return {
        "vwap_price": vwap_price,
        "effective_price": effective_price,
        "best_price": best_price,
        "fill_ratio": fill_ratio,
        "slippage_bp": slippage_bp,
        "fee_bp": fee_bp,
        "total_cost_bp": total_cost_bp,
        "rejected": rejected,
        "is_filled": not rejected,
        "rejection_reason": "insufficient_depth" if rejected else None,
        "target_notional_usd": target,
        "available_depth_usd": available_depth_usd,
        "fillable_notional_usd": filled_notional,
        "unfilled_notional_usd": unfilled_notional,
        "executed_notional_usd": 0.0 if rejected else filled_notional,
        "executed_shares": 0.0 if rejected else filled_shares,
        "levels_consumed": levels_consumed,
    }


def equity_impact_cost_bp(
    notional_usd: float,
    adv_usd: float,
    daily_vol: float,
    half_spread_bp: float = 2.5,
    impact_eta: float = 0.14,
) -> float:
    """Almgren-Chriss square-root cash equity round-trip execution cost in bp.

    Formula:
        cost_bp = 2 * half_spread_bp + 1e4 * impact_eta * daily_vol * sqrt(notional_usd / adv_usd)
    """
    notional = float(notional_usd)
    adv = float(adv_usd)
    vol = float(daily_vol)
    half_spread = float(half_spread_bp)
    eta = float(impact_eta)

    if not math.isfinite(notional) or notional < 0.0:
        raise ValueError(f"notional_usd must be finite and >= 0, got {notional!r}")
    if not math.isfinite(adv) or adv <= 0.0:
        raise ValueError(f"adv_usd must be finite and > 0, got {adv!r}")
    if not math.isfinite(vol) or vol < 0.0:
        raise ValueError(f"daily_vol must be finite and >= 0, got {vol!r}")
    if not math.isfinite(half_spread) or half_spread < 0.0:
        raise ValueError(f"half_spread_bp must be finite and >= 0, got {half_spread!r}")
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError(f"impact_eta must be finite and >= 0, got {eta!r}")

    return half_spread * 2.0 + 1e4 * eta * vol * math.sqrt(notional / adv)


def options_straddle_cost_bp(
    notional_usd: float,
    underlying_adv_usd: float,
    bid_ask_pct_of_premium: float = 0.06,
    premium_pct_of_spot: float = 0.08,
) -> float:
    """ATM earnings straddle execution cost in underlying spot-equivalent basis points.

    Combines wide options bid-ask spread (``bid_ask_pct_of_premium * premium_pct_of_spot``)
    with non-linear dealer gamma-hedging inventory pressure scaled against the
    effective options liquidity pool (``underlying_adv_usd * premium_pct_of_spot``).
    """
    notional = float(notional_usd)
    adv = float(underlying_adv_usd)
    ba_pct = float(bid_ask_pct_of_premium)
    prem_pct = float(premium_pct_of_spot)

    if not math.isfinite(notional) or notional < 0.0:
        raise ValueError(f"notional_usd must be finite and >= 0, got {notional!r}")
    if not math.isfinite(adv) or adv <= 0.0:
        raise ValueError(f"underlying_adv_usd must be finite and > 0, got {adv!r}")
    if not math.isfinite(ba_pct) or ba_pct < 0.0:
        raise ValueError(f"bid_ask_pct_of_premium must be finite and >= 0, got {ba_pct!r}")
    if not math.isfinite(prem_pct) or prem_pct <= 0.0:
        raise ValueError(f"premium_pct_of_spot must be finite and > 0, got {prem_pct!r}")

    base_spread_bp = 1e4 * ba_pct * prem_pct
    gamma_liquidity_pool_usd = adv * max(prem_pct, 0.01)
    participation = notional / gamma_liquidity_pool_usd
    gamma_hedging_bp = 120.0 * math.sqrt(participation) + 380.0 * participation
    return base_spread_bp + gamma_hedging_bp


def _extract_signal(ev: Mapping[str, Any]) -> float:
    for k in ("signal", "side", "weight", "position"):
        if k in ev and ev[k] is not None:
            return float(ev[k])
    return 1.0


def _extract_gross_return(ev: Mapping[str, Any], return_key: str | None) -> float:
    if return_key is not None:
        return float(ev[return_key])
    for k in ("gross_alpha", "factor_neutral_alpha", "alpha", "r", "spy_excess", "raw_ret", "ret"):
        if k in ev and ev[k] is not None:
            return float(ev[k])
    raise KeyError("Event record missing return field (expected factor_neutral_alpha, r, etc.)")


def _extract_adv_usd(ev: Mapping[str, Any]) -> float:
    for k in ("adv_20d_usd", "adv_usd", "underlying_adv_usd"):
        if k in ev and ev[k] is not None:
            return float(ev[k])
    return 5.0e8


def _extract_daily_vol(ev: Mapping[str, Any]) -> float:
    if "daily_vol" in ev and ev["daily_vol"] is not None:
        return float(ev["daily_vol"])
    if "vol_20d_annualized" in ev and ev["vol_20d_annualized"] is not None:
        return float(ev["vol_20d_annualized"]) / math.sqrt(252.0)
    if "daily_idiosyncratic_vol" in ev and ev["daily_idiosyncratic_vol"] is not None:
        return float(ev["daily_idiosyncratic_vol"])
    return 0.02


def _infer_events_per_year(events: Sequence[Mapping[str, Any]]) -> float:
    parsed_dates: list[date] = []
    for ev in events:
        d = ev.get("date")
        if isinstance(d, str) and len(d) >= 10:
            try:
                parsed_dates.append(date.fromisoformat(d[:10]))
            except ValueError:
                pass
    if len(parsed_dates) == len(events) and len(parsed_dates) >= 2:
        span_days = (max(parsed_dates) - min(parsed_dates)).days
        if span_days >= 30:
            span_years = span_days / 365.25
            return len(events) / span_years
    return 252.0


def capacity_decay_curve(
    events_with_signals: Sequence[Mapping[str, Any]],
    notional_tiers: Sequence[float] = (1e3, 1e4, 5e4, 2.5e5, 1e6, 5e6),
    *,
    return_key: str | None = None,
    events_per_year: float | None = None,
) -> list[dict[str, Any]]:
    """Compute net alpha (bp) and Information Ratio across capital tiers.

    Supports equity (Almgren-Chriss impact), options straddles (spread + gamma
    hedging scaling), and CLOB binary contracts (exact orderbook walking with
    insufficient-depth rejection).
    """
    if not events_with_signals:
        raise ValueError("events_with_signals must be non-empty")

    tiers = [float(t) for t in notional_tiers]
    if any(not math.isfinite(t) or t <= 0.0 for t in tiers):
        raise ValueError("All notional_tiers must be finite and > 0")

    ann_events = (
        float(events_per_year)
        if events_per_year is not None
        else _infer_events_per_year(events_with_signals)
    )
    ann_sqrt = math.sqrt(max(1.0, ann_events))
    n_events = len(events_with_signals)

    results: list[dict[str, Any]] = []
    for tier_usd in tiers:
        gross_bps: list[float] = []
        net_bps: list[float] = []
        traded_costs_bp: list[float] = []
        traded_net_bps: list[float] = []
        n_active_signals = 0
        n_executed = 0
        n_rejected = 0
        total_net_pnl_usd = 0.0

        for ev in events_with_signals:
            sig = _extract_signal(ev)
            abs_sig = abs(sig)
            raw_r = _extract_gross_return(ev, return_key)

            if abs_sig == 0.0:
                gross_bps.append(0.0)
                net_bps.append(0.0)
                continue

            n_active_signals += 1
            order_notional = abs_sig * tier_usd
            instrument = str(ev.get("instrument", "equity")).strip().lower()

            if instrument == "clob" or "orderbook" in ev:
                book = ev.get("orderbook", ev.get("asks", ev.get("bids", ())))
                fee_rate = float(ev.get("fee_rate", 0.0))
                walk = walk_clob_orderbook(book, order_notional, fee_rate)
                if walk["rejected"]:
                    n_rejected += 1
                    gross_bps.append(0.0)
                    net_bps.append(0.0)
                    continue
                unit_cost_bp = float(walk["total_cost_bp"])
            elif instrument in ("options_straddle", "straddle", "options"):
                adv = _extract_adv_usd(ev)
                ba_pct = float(ev.get("bid_ask_pct_of_premium", 0.06))
                prem_pct = float(ev.get("premium_pct_of_spot", 0.08))
                unit_cost_bp = options_straddle_cost_bp(order_notional, adv, ba_pct, prem_pct)
            else:
                adv = _extract_adv_usd(ev)
                vol = _extract_daily_vol(ev)
                half_spread = float(ev.get("half_spread_bp", 2.5))
                eta = float(ev.get("impact_eta", 0.14))
                unit_cost_bp = equity_impact_cost_bp(order_notional, adv, vol, half_spread, eta)

            n_executed += 1
            ev_gross_bp = 1e4 * sig * raw_r
            ev_cost_bp = abs_sig * unit_cost_bp
            ev_net_bp = ev_gross_bp - ev_cost_bp

            gross_bps.append(ev_gross_bp)
            net_bps.append(ev_net_bp)
            traded_costs_bp.append(unit_cost_bp)
            traded_net_bps.append(ev_net_bp)
            total_net_pnl_usd += tier_usd * (ev_net_bp / 1e4)

        mean_gross_bp = statistics.fmean(gross_bps)
        mean_net_bp = statistics.fmean(net_bps)
        avg_cost_bp = statistics.fmean(traded_costs_bp) if traded_costs_bp else 0.0
        net_per_trade_bp = statistics.fmean(traded_net_bps) if traded_net_bps else 0.0

        if len(net_bps) >= 2:
            sd_net = statistics.stdev(net_bps)
            per_event_ir = (mean_net_bp / sd_net) if sd_net > 0.0 else 0.0
        else:
            per_event_ir = 0.0

        results.append(
            {
                "notional_usd": tier_usd,
                "gross_alpha_bp": mean_gross_bp,
                "avg_cost_bp": avg_cost_bp,
                "net_alpha_bp": mean_net_bp,
                "net_alpha_per_trade_bp": net_per_trade_bp,
                "information_ratio": per_event_ir * ann_sqrt,
                "per_event_ir": per_event_ir,
                "n_events": n_events,
                "n_active_signals": n_active_signals,
                "n_traded": n_executed,
                "n_rejected": n_rejected,
                "fill_rate": (n_executed / n_active_signals) if n_active_signals > 0 else 1.0,
                "total_net_pnl_usd": total_net_pnl_usd,
            }
        )

    return results
