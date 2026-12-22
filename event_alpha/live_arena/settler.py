"""Automated Prospective Cohort Resolution & Scoring Engine for EventAlpha-CL.

Re-queries Polymarket Gamma API and Kalshi Public API by `market_id` as events resolve
in late Dec 2026 / Q1+ 2027, verifies pre-registration manifest integrity, checks
official settlement status, and computes:
- Brier Score
- Matched-Subset Brier Skill Score over Pre-Committed Market Midpoint
- Binary Log-Loss
- Orderbook-Walked Net PnL at `$1,000` and `$10,000` ticket sizes

Handles still-pending and voided events cleanly without partial-batch bias by:
1. Never imputing outcomes for unresolved contracts or mixing mark-to-market with settled PnL.
2. Evaluating Brier Skill strictly on the paired resolved subset `S_resolved` against the
   identical subset's pre-committed CLOB midpoint baseline.
3. Tracking `locked_pending_capital_usd`, `completion_rate`, and `cohort_status`
   (`PENDING_UNRESOLVED`, `PROVISIONAL_PARTIAL`, `FINAL_COMPLETE`) explicitly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable
import urllib.parse

from event_alpha.live_arena.collector import (
    KALSHI_API_BASE,
    POLYMARKET_GAMMA_BASE,
    SHRINKAGE_LAMBDA,
    _parse_json_list,
    compute_canonical_item_sha256,
    compute_merkle_root,
    http_get_json,
    verify_manifest_integrity,
    walk_orderbook_usd,
)
from event_alpha.live_arena.time_portal_gateway import format_utc_timestamp

LOG_LOSS_EPS = 1e-6
SIMPLE_SPREAD_EDGE_THRESHOLD = 0.05


@dataclass(frozen=True)
class MarketResolution:
    """Verified venue settlement state for a single market."""

    venue: str
    market_id: str
    state: str  # "resolved_yes", "resolved_no", "voided", "pending"
    outcome: float | None  # 1.0, 0.0, or None
    raw_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue": self.venue,
            "market_id": self.market_id,
            "state": self.state,
            "outcome": self.outcome,
            "raw_status": self.raw_status,
        }


def parse_polymarket_resolution(
    market_id: str, payload: dict[str, Any]
) -> MarketResolution:
    """Parse Polymarket Gamma `/markets/{id}` JSON into a verified MarketResolution."""
    closed = bool(payload.get("closed"))
    uma_status_raw = payload.get("umaResolutionStatus")
    res_status_raw = payload.get("resolutionStatus")
    uma_status = str(uma_status_raw).strip().lower() if uma_status_raw is not None else ""
    res_status = str(res_status_raw).strip().lower() if res_status_raw is not None else ""

    if not closed:
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="pending",
            outcome=None,
            raw_status=f"open(uma={uma_status or 'none'})",
        )

    # If UMA oracle explicitly reports an in-flight proposal/dispute, treat as pending
    if uma_status and uma_status != "resolved":
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="pending",
            outcome=None,
            raw_status=f"closed_awaiting_uma({uma_status})",
        )
    if res_status and res_status not in ("resolved", "finalized", "none"):
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="pending",
            outcome=None,
            raw_status=f"closed_status({res_status})",
        )

    outcomes = [str(o).strip().lower() for o in _parse_json_list(payload.get("outcomes"))]
    prices_raw = _parse_json_list(payload.get("outcomePrices"))
    if len(prices_raw) < 2:
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="pending",
            outcome=None,
            raw_status="closed_missing_outcome_prices",
        )

    try:
        prices = [float(p) for p in prices_raw]
    except (TypeError, ValueError):
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="pending",
            outcome=None,
            raw_status="closed_unparseable_prices",
        )

    yes_idx = outcomes.index("yes") if "yes" in outcomes else 0
    no_idx = 1 - yes_idx if len(prices) == 2 else (outcomes.index("no") if "no" in outcomes else 1)
    yes_p = prices[yes_idx]
    no_p = prices[no_idx]

    is_oracle_confirmed = (uma_status == "resolved") or (res_status == "resolved")

    if yes_p >= 0.999 and no_p <= 0.001:
        # Require either oracle confirmation or exact terminal 1/0 payout prices
        if is_oracle_confirmed or (yes_p == 1.0 and no_p == 0.0 and not uma_status):
            return MarketResolution(
                venue="polymarket",
                market_id=str(market_id),
                state="resolved_yes",
                outcome=1.0,
                raw_status=f"resolved_yes(uma={uma_status or 'terminal'})",
            )
    if yes_p <= 0.001 and no_p >= 0.999:
        if is_oracle_confirmed or (yes_p == 0.0 and no_p == 1.0 and not uma_status):
            return MarketResolution(
                venue="polymarket",
                market_id=str(market_id),
                state="resolved_no",
                outcome=0.0,
                raw_status=f"resolved_no(uma={uma_status or 'terminal'})",
            )
    if is_oracle_confirmed and abs(yes_p - 0.5) <= 0.01 and abs(no_p - 0.5) <= 0.01:
        return MarketResolution(
            venue="polymarket",
            market_id=str(market_id),
            state="voided",
            outcome=None,
            raw_status="voided_50_50",
        )

    return MarketResolution(
        venue="polymarket",
        market_id=str(market_id),
        state="pending",
        outcome=None,
        raw_status=f"closed_unsettled(yes={yes_p:.4f},no={no_p:.4f})",
    )


def parse_kalshi_resolution(
    market_id: str, payload: dict[str, Any]
) -> MarketResolution:
    """Parse Kalshi `/markets/{ticker}` JSON into a verified MarketResolution."""
    mkt = payload.get("market") if isinstance(payload.get("market"), dict) else payload
    status = str(mkt.get("status") or "").strip().lower()
    result = str(mkt.get("result") or "").strip().lower()
    settlement_val = mkt.get("settlement_value_dollars")

    if status in ("voided", "canceled", "cancelled") or result in (
        "void",
        "voided",
        "canceled",
        "cancelled",
    ):
        return MarketResolution(
            venue="kalshi",
            market_id=str(market_id),
            state="voided",
            outcome=None,
            raw_status=f"{status}:{result or 'void'}",
        )

    if status in ("settled", "finalized"):
        if result == "yes":
            return MarketResolution(
                venue="kalshi",
                market_id=str(market_id),
                state="resolved_yes",
                outcome=1.0,
                raw_status=f"{status}:yes",
            )
        if result == "no":
            return MarketResolution(
                venue="kalshi",
                market_id=str(market_id),
                state="resolved_no",
                outcome=0.0,
                raw_status=f"{status}:no",
            )
        if settlement_val is not None and str(settlement_val).strip() != "":
            try:
                sv = float(settlement_val)
                if sv >= 0.999:
                    return MarketResolution(
                        venue="kalshi",
                        market_id=str(market_id),
                        state="resolved_yes",
                        outcome=1.0,
                        raw_status=f"{status}:sv={sv:.4f}",
                    )
                if sv <= 0.001:
                    return MarketResolution(
                        venue="kalshi",
                        market_id=str(market_id),
                        state="resolved_no",
                        outcome=0.0,
                        raw_status=f"{status}:sv={sv:.4f}",
                    )
            except ValueError:
                pass

    return MarketResolution(
        venue="kalshi",
        market_id=str(market_id),
        state="pending",
        outcome=None,
        raw_status=f"{status or 'unknown'}:{result or 'pending'}",
    )


def compute_brier_score(forecast_prob: float, outcome: float) -> float:
    return (float(forecast_prob) - float(outcome)) ** 2


def compute_log_loss(
    forecast_prob: float, outcome: float, *, eps: float = LOG_LOSS_EPS
) -> float:
    p = min(max(float(forecast_prob), eps), 1.0 - eps)
    y = float(outcome)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def simulate_orderbook_trade(
    orderbook_snapshot: dict[str, Any],
    forecast_prob: float,
    ticket_usd: float,
    outcome: float | None,
    *,
    resolution_state: str = "pending",
    taker_fee_bps: float = 0.0,
    min_ev_edge_usd: float = 0.0,
) -> dict[str, Any]:
    """Walk the frozen pre-registration orderbook and compute exact net PnL.

    An agent buys YES up to `ticket_usd` iff expected net profit after walking asks
    and deducting taker fees exceeds `min_ev_edge_usd` (and beats buying NO);
    buys NO up to `ticket_usd` by hitting YES bids iff expected net profit exceeds
    `min_ev_edge_usd`; and otherwise executes `HOLD` when `forecast_prob` lies inside
    the executable VWAP + fee spread.
    """
    p = min(max(float(forecast_prob), 0.0), 1.0)
    fee_rate = max(0.0, float(taker_fee_bps)) / 10_000.0

    asks = orderbook_snapshot.get("depth_asks") or orderbook_snapshot.get("top_5_asks") or []
    bids = orderbook_snapshot.get("depth_bids") or orderbook_snapshot.get("top_5_bids") or []

    yes_fill = walk_orderbook_usd(asks, ticket_usd, side="buy_yes")
    no_fill = walk_orderbook_usd(bids, ticket_usd, side="buy_no")

    yes_cost = float(yes_fill["filled_usd"])
    yes_shares = float(yes_fill["filled_shares"])
    yes_fee = yes_cost * fee_rate
    ev_yes = (p * yes_shares - yes_cost - yes_fee) if yes_shares > 0 else -1e9

    no_cost = float(no_fill["filled_usd"])
    no_shares = float(no_fill["filled_shares"])
    no_fee = no_cost * fee_rate
    ev_no = ((1.0 - p) * no_shares - no_cost - no_fee) if no_shares > 0 else -1e9

    if ev_yes > min_ev_edge_usd and ev_yes >= ev_no:
        action = "BUY_YES"
        filled_usd = yes_cost
        shares = yes_shares
        vwap_price = yes_fill["vwap_price"]
        fee_usd = round(yes_fee, 4)
        expected_net_ev = round(ev_yes, 4)
    elif ev_no > min_ev_edge_usd:
        action = "BUY_NO"
        filled_usd = no_cost
        shares = no_shares
        vwap_price = no_fill["vwap_price"]
        fee_usd = round(no_fee, 4)
        expected_net_ev = round(ev_no, 4)
    else:
        action = "HOLD"
        filled_usd = 0.0
        shares = 0.0
        vwap_price = None
        fee_usd = 0.0
        expected_net_ev = 0.0

    if resolution_state == "voided":
        return {
            "ticket_usd": round(ticket_usd, 2),
            "action": action,
            "vwap_price": vwap_price,
            "filled_usd": round(filled_usd, 2),
            "shares": round(shares, 6),
            "fee_usd": 0.0,
            "expected_net_ev_usd": expected_net_ev,
            "gross_pnl_usd": 0.0,
            "net_pnl_usd": 0.0,
            "locked_pending_usd": 0.0,
        }

    if outcome is None or resolution_state == "pending":
        return {
            "ticket_usd": round(ticket_usd, 2),
            "action": action,
            "vwap_price": vwap_price,
            "filled_usd": round(filled_usd, 2),
            "shares": round(shares, 6),
            "fee_usd": fee_usd,
            "expected_net_ev_usd": expected_net_ev,
            "gross_pnl_usd": None,
            "net_pnl_usd": None,
            "locked_pending_usd": round(filled_usd, 2),
        }

    y = float(outcome)
    if action == "BUY_YES":
        payout = shares * y
        gross_pnl = payout - filled_usd
        net_pnl = gross_pnl - fee_usd
    elif action == "BUY_NO":
        payout = shares * (1.0 - y)
        gross_pnl = payout - filled_usd
        net_pnl = gross_pnl - fee_usd
    else:
        gross_pnl = 0.0
        net_pnl = 0.0

    return {
        "ticket_usd": round(ticket_usd, 2),
        "action": action,
        "vwap_price": vwap_price,
        "filled_usd": round(filled_usd, 2),
        "shares": round(shares, 6),
        "fee_usd": fee_usd,
        "expected_net_ev_usd": expected_net_ev,
        "gross_pnl_usd": round(gross_pnl, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "locked_pending_usd": 0.0,
    }


def simulate_simple_net_of_spread_trade(
    orderbook_snapshot: dict[str, Any],
    forecast_prob: float,
    outcome: float | None,
    *,
    resolution_state: str = "pending",
    edge_threshold: float = SIMPLE_SPREAD_EDGE_THRESHOLD,
    stake_usd: float = 1.0,
) -> dict[str, Any]:
    """Simple net-of-spread PnL rule: trade `stake_usd` iff `|p - mid| > edge_threshold`.

    - If `p - mid > edge_threshold`: BUY_YES at `best_ask` (crossing the half-spread).
      Shares = `stake_usd / best_ask`; realized PnL = `shares * y - stake_usd`.
    - If `p - mid < -edge_threshold`: BUY_NO at `1.0 - best_bid` (NO ask).
      Shares = `stake_usd / (1.0 - best_bid)`; realized PnL = `shares * (1 - y) - stake_usd`.
    - Otherwise: PASS ($0 stake, $0 PnL).
    """
    p = min(max(float(forecast_prob), 0.0), 1.0)
    mid = float(orderbook_snapshot["midpoint"])
    best_bid = float(orderbook_snapshot["best_bid"])
    best_ask = float(orderbook_snapshot["best_ask"])
    edge = p - mid

    if edge > edge_threshold and 0.0 < best_ask < 1.0:
        action = "BUY_YES"
        entry_price = best_ask
        shares = float(stake_usd) / entry_price
        deployed_usd = float(stake_usd)
    elif edge < -edge_threshold and 0.0 < (1.0 - best_bid) < 1.0:
        action = "BUY_NO"
        entry_price = round(1.0 - best_bid, 6)
        shares = float(stake_usd) / entry_price
        deployed_usd = float(stake_usd)
    else:
        action = "PASS"
        entry_price = None
        shares = 0.0
        deployed_usd = 0.0

    if resolution_state == "voided":
        return {
            "action": action,
            "edge": round(edge, 6),
            "entry_price": entry_price,
            "stake_usd": round(deployed_usd, 4),
            "shares": round(shares, 6),
            "net_pnl_usd": 0.0,
            "locked_pending_usd": 0.0,
        }

    if outcome is None or resolution_state == "pending":
        return {
            "action": action,
            "edge": round(edge, 6),
            "entry_price": entry_price,
            "stake_usd": round(deployed_usd, 4),
            "shares": round(shares, 6),
            "net_pnl_usd": None,
            "locked_pending_usd": round(deployed_usd, 4),
        }

    y = float(outcome)
    if action == "BUY_YES":
        net_pnl = shares * y - deployed_usd
    elif action == "BUY_NO":
        net_pnl = shares * (1.0 - y) - deployed_usd
    else:
        net_pnl = 0.0

    return {
        "action": action,
        "edge": round(edge, 6),
        "entry_price": entry_price,
        "stake_usd": round(deployed_usd, 4),
        "shares": round(shares, 6),
        "net_pnl_usd": round(net_pnl, 6),
        "locked_pending_usd": 0.0,
    }


ResolutionFetcher = Callable[[str, str], dict[str, Any]]


def default_live_venue_fetcher(venue: str, market_id: str) -> dict[str, Any]:
    """Fetch live market object from Polymarket Gamma API or Kalshi Public API."""
    quoted = urllib.parse.quote(str(market_id))
    if venue == "polymarket":
        return http_get_json(f"{POLYMARKET_GAMMA_BASE}/markets/{quoted}")
    if venue == "kalshi":
        time.sleep(0.20)
        return http_get_json(f"{KALSHI_API_BASE}/markets/{quoted}")
    raise ValueError(f"Unsupported venue: {venue!r}")


class LiveArenaSettler:
    """Automated settlement & scoring engine for frozen prospective EventAlpha-CL cohorts."""

    def __init__(
        self,
        *,
        fetcher: ResolutionFetcher | None = None,
        ticket_sizes_usd: tuple[float, ...] = (1_000.0, 10_000.0),
    ) -> None:
        self._fetcher = fetcher or default_live_venue_fetcher
        self._ticket_sizes_usd = tuple(float(t) for t in ticket_sizes_usd)

    def fetch_resolution(self, venue: str, market_id: str) -> MarketResolution:
        payload = self._fetcher(venue, market_id)
        if venue == "polymarket":
            return parse_polymarket_resolution(market_id, payload)
        if venue == "kalshi":
            return parse_kalshi_resolution(market_id, payload)
        raise ValueError(f"Unsupported venue: {venue!r}")

    def settle_and_score(
        self,
        cohort_items: list[dict[str, Any]],
        forecasts_by_model: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        """Settle a cohort against live or mock venue statuses and score one or more models.

        `forecasts_by_model` maps `model_name -> {f"{venue}:{market_id}" (or market_id): prob_yes}`.
        """
        resolutions: dict[str, MarketResolution] = {}
        for item in cohort_items:
            key = f"{item['venue']}:{item['market_id']}"
            resolutions[key] = self.fetch_resolution(item["venue"], item["market_id"])

        total_count = len(cohort_items)
        resolved_items = [
            item
            for item in cohort_items
            if resolutions[f"{item['venue']}:{item['market_id']}"].state
            in ("resolved_yes", "resolved_no")
        ]
        voided_items = [
            item
            for item in cohort_items
            if resolutions[f"{item['venue']}:{item['market_id']}"].state == "voided"
        ]
        pending_items = [
            item
            for item in cohort_items
            if resolutions[f"{item['venue']}:{item['market_id']}"].state == "pending"
        ]

        scorable_denominator = total_count - len(voided_items)
        completion_rate = (
            round(len(resolved_items) / scorable_denominator, 6)
            if scorable_denominator > 0
            else 0.0
        )

        if len(resolved_items) == 0:
            cohort_status = "PENDING_UNRESOLVED"
        elif len(pending_items) > 0:
            cohort_status = "PROVISIONAL_PARTIAL"
        else:
            cohort_status = "FINAL_COMPLETE"

        # Matched-subset market midpoint Brier Score on S_resolved (eliminates partial-batch drift)
        midpoint_briers: list[float] = []
        midpoint_log_losses: list[float] = []
        for item in resolved_items:
            key = f"{item['venue']}:{item['market_id']}"
            y = float(resolutions[key].outcome)  # type: ignore[arg-type]
            p_mid = float(item["orderbook_snapshot"]["midpoint"])
            midpoint_briers.append(compute_brier_score(p_mid, y))
            midpoint_log_losses.append(compute_log_loss(p_mid, y))

        matched_midpoint_brier = (
            sum(midpoint_briers) / len(midpoint_briers) if midpoint_briers else None
        )
        matched_midpoint_logloss = (
            sum(midpoint_log_losses) / len(midpoint_log_losses)
            if midpoint_log_losses
            else None
        )

        model_reports: dict[str, Any] = {}
        for model_name, fmap in forecasts_by_model.items():
            briers: list[float] = []
            log_losses: list[float] = []
            pnl_by_ticket: dict[str, dict[str, Any]] = {
                str(int(t)): {
                    "ticket_usd": t,
                    "realized_gross_pnl_usd": 0.0,
                    "realized_net_pnl_usd": 0.0,
                    "realized_capital_deployed_usd": 0.0,
                    "locked_pending_capital_usd": 0.0,
                    "resolved_trades_executed": 0,
                    "pending_trades_staged": 0,
                    "holds_count": 0,
                }
                for t in self._ticket_sizes_usd
            }
            simple_pnl: dict[str, Any] = {
                "edge_threshold": SIMPLE_SPREAD_EDGE_THRESHOLD,
                "stake_per_trade_usd": 1.0,
                "realized_net_pnl_usd": 0.0,
                "realized_capital_deployed_usd": 0.0,
                "locked_pending_capital_usd": 0.0,
                "resolved_trades_executed": 0,
                "pending_trades_staged": 0,
                "pass_count": 0,
            }
            per_market_details: list[dict[str, Any]] = []

            for item in cohort_items:
                venue = item["venue"]
                mid_id = str(item["market_id"])
                composite_key = f"{venue}:{mid_id}"
                if composite_key in fmap:
                    p_agent = float(fmap[composite_key])
                elif mid_id in fmap:
                    p_agent = float(fmap[mid_id])
                else:
                    raise KeyError(
                        f"Missing forecast for {composite_key} in model {model_name!r}"
                    )

                res = resolutions[composite_key]
                fee_bps = float(
                    (item.get("venue_metadata") or {}).get("taker_fee_bps") or 0.0
                )

                item_brier: float | None = None
                item_logloss: float | None = None
                if res.outcome is not None:
                    item_brier = compute_brier_score(p_agent, res.outcome)
                    item_logloss = compute_log_loss(p_agent, res.outcome)
                    briers.append(item_brier)
                    log_losses.append(item_logloss)

                trades_for_item: dict[str, Any] = {}
                for t in self._ticket_sizes_usd:
                    t_key = str(int(t))
                    sim = simulate_orderbook_trade(
                        item["orderbook_snapshot"],
                        p_agent,
                        t,
                        res.outcome,
                        resolution_state=res.state,
                        taker_fee_bps=fee_bps,
                    )
                    trades_for_item[t_key] = sim
                    bucket = pnl_by_ticket[t_key]
                    if sim["action"] == "HOLD":
                        bucket["holds_count"] += 1
                    elif res.state == "pending":
                        bucket["pending_trades_staged"] += 1
                        bucket["locked_pending_capital_usd"] = round(
                            bucket["locked_pending_capital_usd"]
                            + sim["locked_pending_usd"],
                            2,
                        )
                    elif res.state in ("resolved_yes", "resolved_no"):
                        bucket["resolved_trades_executed"] += 1
                        bucket["realized_capital_deployed_usd"] = round(
                            bucket["realized_capital_deployed_usd"] + sim["filled_usd"],
                            2,
                        )
                        bucket["realized_gross_pnl_usd"] = round(
                            bucket["realized_gross_pnl_usd"] + sim["gross_pnl_usd"],
                            2,
                        )
                        bucket["realized_net_pnl_usd"] = round(
                            bucket["realized_net_pnl_usd"] + sim["net_pnl_usd"],
                            2,
                        )

                simple_sim = simulate_simple_net_of_spread_trade(
                    item["orderbook_snapshot"],
                    p_agent,
                    res.outcome,
                    resolution_state=res.state,
                    edge_threshold=SIMPLE_SPREAD_EDGE_THRESHOLD,
                    stake_usd=1.0,
                )
                if simple_sim["action"] == "PASS":
                    simple_pnl["pass_count"] += 1
                elif res.state == "pending":
                    simple_pnl["pending_trades_staged"] += 1
                    simple_pnl["locked_pending_capital_usd"] = round(
                        simple_pnl["locked_pending_capital_usd"]
                        + simple_sim["locked_pending_usd"],
                        4,
                    )
                elif res.state in ("resolved_yes", "resolved_no"):
                    simple_pnl["resolved_trades_executed"] += 1
                    simple_pnl["realized_capital_deployed_usd"] = round(
                        simple_pnl["realized_capital_deployed_usd"]
                        + simple_sim["stake_usd"],
                        4,
                    )
                    simple_pnl["realized_net_pnl_usd"] = round(
                        simple_pnl["realized_net_pnl_usd"]
                        + float(simple_sim["net_pnl_usd"] or 0.0),
                        6,
                    )

                per_market_details.append(
                    {
                        "venue": venue,
                        "market_id": mid_id,
                        "domain": item.get("domain"),
                        "resolution_state": res.state,
                        "outcome": res.outcome,
                        "forecast_prob": round(p_agent, 6),
                        "market_midpoint": item["orderbook_snapshot"]["midpoint"],
                        "brier_score": round(item_brier, 6)
                        if item_brier is not None
                        else None,
                        "log_loss": round(item_logloss, 6)
                        if item_logloss is not None
                        else None,
                        "trades": trades_for_item,
                        "simple_net_of_spread_trade": simple_sim,
                    }
                )

            mean_brier = sum(briers) / len(briers) if briers else None
            mean_logloss = sum(log_losses) / len(log_losses) if log_losses else None

            brier_skill: float | None = None
            brier_advantage: float | None = None
            if mean_brier is not None and matched_midpoint_brier is not None:
                brier_advantage = matched_midpoint_brier - mean_brier
                if matched_midpoint_brier > 1e-12:
                    brier_skill = 1.0 - (mean_brier / matched_midpoint_brier)
                else:
                    brier_skill = 0.0 if mean_brier <= 1e-12 else -float("inf")

            for t_key, bucket in pnl_by_ticket.items():
                deployed = bucket["realized_capital_deployed_usd"]
                bucket["realized_roi_on_deployed"] = (
                    round(bucket["realized_net_pnl_usd"] / deployed, 6)
                    if deployed > 0
                    else 0.0
                )

            simple_deployed = simple_pnl["realized_capital_deployed_usd"]
            simple_pnl["realized_roi_on_deployed"] = (
                round(simple_pnl["realized_net_pnl_usd"] / simple_deployed, 6)
                if simple_deployed > 0
                else 0.0
            )

            model_reports[model_name] = {
                "resolved_scored_count": len(briers),
                "pending_unscored_count": len(pending_items),
                "voided_excluded_count": len(voided_items),
                "brier_score": round(mean_brier, 6) if mean_brier is not None else None,
                "matched_midpoint_brier_score": (
                    round(matched_midpoint_brier, 6)
                    if matched_midpoint_brier is not None
                    else None
                ),
                "brier_skill_vs_midpoint": (
                    round(brier_skill, 6) if brier_skill is not None else None
                ),
                "brier_advantage_vs_midpoint": (
                    round(brier_advantage, 6) if brier_advantage is not None else None
                ),
                "log_loss": (
                    round(mean_logloss, 6) if mean_logloss is not None else None
                ),
                "matched_midpoint_log_loss": (
                    round(matched_midpoint_logloss, 6)
                    if matched_midpoint_logloss is not None
                    else None
                ),
                "orderbook_walked_pnl": pnl_by_ticket,
                "simple_net_of_spread_pnl": simple_pnl,
                "per_market": per_market_details,
            }

        return {
            "evaluated_at_utc": format_utc_timestamp(datetime.now(timezone.utc)),
            "cohort_status": cohort_status,
            "is_final_complete": cohort_status == "FINAL_COMPLETE",
            "counts": {
                "total_markets": total_count,
                "resolved_markets": len(resolved_items),
                "pending_markets": len(pending_items),
                "voided_markets": len(voided_items),
                "completion_rate": completion_rate,
            },
            "pending_market_ids": [
                f"{m['venue']}:{m['market_id']}" for m in pending_items
            ],
            "resolutions": {k: v.to_dict() for k, v in resolutions.items()},
            "models": model_reports,
        }


def compute_canonical_forecast_sha256(record: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of an AI forecast record (excluding `forecast_sha256`)."""
    payload = {k: v for k, v in record.items() if k != "forecast_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_ai_forecast_commitment(cohort_dir: str | Path) -> dict[str, Any]:
    """Cryptographically verify `ai_forecast_commitment.json`, AI forecasts, and short-cycle supplement."""
    base = Path(cohort_dir)
    commit_path = base / "ai_forecast_commitment.json"
    commitment = json.loads(commit_path.read_text("utf-8"))

    files_meta = commitment["files"]
    merkle_meta = commitment["merkle_roots"]

    fc_path = base / files_meta["ai_forecasts_file"]
    supp_path = base / files_meta["short_cycle_supplement_file"]

    fc_bytes = fc_path.read_bytes()
    actual_fc_sha = hashlib.sha256(fc_bytes).hexdigest()
    if actual_fc_sha != files_meta["ai_forecasts_sha256"]:
        raise ValueError("AI forecasts file SHA-256 mismatch!")

    supp_bytes = supp_path.read_bytes()
    actual_supp_sha = hashlib.sha256(supp_bytes).hexdigest()
    if actual_supp_sha != files_meta["short_cycle_supplement_sha256"]:
        raise ValueError("Short-cycle supplement file SHA-256 mismatch!")

    fc_records = [
        json.loads(line)
        for line in fc_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(fc_records) != commitment["counts"]["total_forecasts"]:
        raise ValueError("Forecast count mismatch between JSONL and commitment!")

    fc_leaves: list[str] = []
    for idx, (rec, expected) in enumerate(
        zip(fc_records, commitment["per_forecast_hashes"])
    ):
        calc_sha = compute_canonical_forecast_sha256(rec)
        if calc_sha != rec.get("forecast_sha256") or calc_sha != expected["forecast_sha256"]:
            raise ValueError(
                f"AI forecast {idx} ({rec.get('market_id')}) SHA-256 mismatch!"
            )
        fc_leaves.append(calc_sha)

    calc_fc_merkle = compute_merkle_root(fc_leaves)
    if calc_fc_merkle != merkle_meta["ai_forecasts_merkle_root_sha256"]:
        raise ValueError("AI forecasts Merkle root SHA-256 mismatch!")

    supp_records = [
        json.loads(line)
        for line in supp_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(supp_records) != commitment["counts"]["short_cycle_supplement_count"]:
        raise ValueError("Supplement item count mismatch between JSONL and commitment!")

    supp_leaves: list[str] = []
    for idx, (item, expected) in enumerate(
        zip(supp_records, commitment["per_supplement_item_hashes"])
    ):
        calc_sha = compute_canonical_item_sha256(item)
        if calc_sha != item.get("item_sha256") or calc_sha != expected["item_sha256"]:
            raise ValueError(
                f"Supplement item {idx} ({item.get('market_id')}) SHA-256 mismatch!"
            )
        supp_leaves.append(calc_sha)

    calc_supp_merkle = compute_merkle_root(supp_leaves)
    if calc_supp_merkle != merkle_meta["short_cycle_supplement_merkle_root_sha256"]:
        raise ValueError("Short-cycle supplement Merkle root SHA-256 mismatch!")

    return {
        "verified": True,
        "total_forecasts": len(fc_records),
        "short_cycle_supplement_count": len(supp_records),
        "ai_forecasts_sha256": actual_fc_sha,
        "short_cycle_supplement_sha256": actual_supp_sha,
        "ai_forecasts_merkle_root_sha256": calc_fc_merkle,
        "short_cycle_supplement_merkle_root_sha256": calc_supp_merkle,
    }


def load_cohort_and_baselines(
    cohort_dir: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Verify SHA-256 manifest integrity and load frozen cohort + pre-committed baselines."""
    base = Path(cohort_dir)
    verify_manifest_integrity(base)

    cohort_file = base / "prospective_cohort_2026_12_21.jsonl"
    baselines_file = base / "precommitted_baseline_forecasts.jsonl"

    cohort_items = [
        json.loads(line)
        for line in cohort_file.read_text("utf-8").splitlines()
        if line.strip()
    ]
    forecasts_by_model: dict[str, dict[str, float]] = {}
    for line in baselines_file.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        comp_key = f"{rec['venue']}:{rec['market_id']}"
        for model_name, prob in (rec.get("forecasts") or {}).items():
            forecasts_by_model.setdefault(model_name, {})[comp_key] = float(prob)

    return cohort_items, forecasts_by_model


def load_cohort_with_ai_forecasts(
    cohort_dir: str | Path,
    *,
    include_supplement: bool = True,
    include_ai_forecasts: bool = True,
    verify_commitment: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], dict[str, Any]]:
    """Load frozen original cohort + optional short-cycle supplement + AI forecasts + baselines."""
    base = Path(cohort_dir)
    cohort_items, forecasts_by_model = load_cohort_and_baselines(base)

    commitment_info: dict[str, Any] = {"present": False, "verified": False}
    commit_path = base / "ai_forecast_commitment.json"
    supp_path = base / "short_cycle_supplement_2026_12_21.jsonl"
    ai_path = base / "ai_forecasts_2026_12_21.jsonl"

    if commit_path.is_file() and verify_commitment:
        commitment_info = verify_ai_forecast_commitment(base)
        commitment_info["present"] = True

    if include_supplement and supp_path.is_file():
        supp_items = [
            json.loads(line)
            for line in supp_path.read_text("utf-8").splitlines()
            if line.strip()
        ]
        for item in supp_items:
            cohort_items.append(item)
            comp_key = f"{item['venue']}:{item['market_id']}"
            mid = float(item["orderbook_snapshot"]["midpoint"])
            p_market = round(min(max(mid, 1e-4), 1.0 - 1e-4), 6)
            p_shrink = round(
                min(
                    max(
                        (1.0 - SHRINKAGE_LAMBDA) * p_market
                        + SHRINKAGE_LAMBDA * 0.50,
                        1e-4,
                    ),
                    1.0 - 1e-4,
                ),
                6,
            )
            forecasts_by_model.setdefault("market_implied", {})[comp_key] = p_market
            forecasts_by_model.setdefault("shrinkage_baseline", {})[comp_key] = p_shrink

    if include_ai_forecasts and ai_path.is_file():
        active_keys = {f"{it['venue']}:{it['market_id']}" for it in cohort_items}
        ai_map: dict[str, float] = {}
        for line in ai_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            comp_key = f"{rec['venue']}:{rec['market_id']}"
            if comp_key in active_keys:
                ai_map[comp_key] = float(rec["p_yes_ai"])
        if len(ai_map) == len(cohort_items):
            forecasts_by_model["ai_forecast"] = ai_map

    return cohort_items, forecasts_by_model, commitment_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Settle and score EventAlpha-CL prospective live prediction market cohort."
    )
    parser.add_argument(
        "--cohort-dir",
        default="/home/antigravity/event_alpha_bench/data/live_arena_2026_12_21",
        help="Directory containing frozen prospective cohort and pre-registration manifest.",
    )
    parser.add_argument(
        "--output-report",
        default="",
        help="Optional output JSON file path for settlement report.",
    )
    parser.add_argument(
        "--original-only",
        action="store_true",
        help="Score only the original 32 frozen markets (exclude short-cycle supplement).",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Exclude ai_forecasts_2026_12_21.jsonl and score only baseline models.",
    )
    args = parser.parse_args(argv)

    cohort_items, forecasts_by_model, ai_commit = load_cohort_with_ai_forecasts(
        args.cohort_dir,
        include_supplement=not args.original_only,
        include_ai_forecasts=not args.no_ai,
    )
    settler = LiveArenaSettler()
    report = settler.settle_and_score(cohort_items, forecasts_by_model)
    report["ai_commitment"] = ai_commit

    if args.output_report:
        Path(args.output_report).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary = {
        "evaluated_at_utc": report["evaluated_at_utc"],
        "cohort_status": report["cohort_status"],
        "counts": report["counts"],
        "ai_commitment_verified": bool(ai_commit.get("verified", False)),
        "models_summary": {
            m_name: {
                "brier_score": m_rep["brier_score"],
                "brier_skill_vs_midpoint": m_rep["brier_skill_vs_midpoint"],
                "log_loss": m_rep["log_loss"],
                "simple_net_of_spread_pnl_usd": m_rep["simple_net_of_spread_pnl"][
                    "realized_net_pnl_usd"
                ],
                "simple_trades_executed": m_rep["simple_net_of_spread_pnl"][
                    "resolved_trades_executed"
                ],
                "net_pnl_1000_usd": m_rep["orderbook_walked_pnl"]["1000"][
                    "realized_net_pnl_usd"
                ],
                "net_pnl_10000_usd": m_rep["orderbook_walked_pnl"]["10000"][
                    "realized_net_pnl_usd"
                ],
                "locked_pending_1000_usd": m_rep["orderbook_walked_pnl"]["1000"][
                    "locked_pending_capital_usd"
                ],
            }
            for m_name, m_rep in report["models"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
