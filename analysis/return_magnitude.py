"""Return-magnitude analysis: what does "+0.3% per trade" mean, and what is the ceiling?

Uses only real data on disk:
  - data/factor_panel/enriched_factor_panel.jsonl  (380 real earnings events; r = stock - SPY, close T-1 -> close T+1)
  - data/factor_panel/raw_prices/SPY.json          (real SPY adjusted closes)
Writes data/experiment_results/return_magnitude_analysis.json
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COST = 0.0010  # 10 bp round trip


def load_panel():
    rows = [json.loads(l) for l in open(ROOT / "data/factor_panel/enriched_factor_panel.jsonl")]
    return sorted(rows, key=lambda r: r["date"])


def load_spy():
    raw = json.load(open(ROOT / "data/factor_panel/raw_prices/SPY.json"))
    if isinstance(raw, dict) and "chart" in raw:
        import datetime as _dt
        res = raw["chart"]["result"][0]
        ts = res["timestamp"]
        ind = res["indicators"]
        closes = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
        off = res["meta"].get("gmtoffset", 0)
        return sorted((_dt.datetime.utcfromtimestamp(t + off).strftime("%Y-%m-%d"), float(c))
                      for t, c in zip(ts, closes) if c is not None)
    if isinstance(raw, dict):
        for k in ("prices", "data", "closes", "series"):
            if k in raw:
                raw = raw[k]
                break
    pts = []
    if isinstance(raw, dict):
        pts = sorted((d, float(v)) for d, v in raw.items())
    else:
        for p in raw:
            d = p.get("date") or p.get("Date")
            c = p.get("adjclose") or p.get("adj_close") or p.get("close") or p.get("Close")
            if d and c:
                pts.append((d[:10], float(c)))
        pts.sort()
    return pts


def stats(xs):
    if not xs:
        return {"n": 0}
    m = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean_bp": round(m * 1e4, 2), "sd_bp": round(sd * 1e4, 2),
            "t": round(m / (sd / math.sqrt(len(xs))), 3) if sd > 0 else None,
            "hit_rate": round(sum(1 for x in xs if x > 0) / len(xs), 4)}


def main():
    panel = load_panel()
    test = [r for r in panel if r["date"] >= "2026-01-01"]
    train = [r for r in panel if r["date"] < "2026-01-01"]
    out = {"n_train": len(train), "n_test": len(test)}

    # 1. Size of the pie: average absolute 2-day excess move
    abs_moves = [abs(r["r"]) for r in test]
    out["avg_abs_excess_move_pct"] = round(statistics.fmean(abs_moves) * 100, 3)
    out["median_abs_excess_move_pct"] = round(statistics.median(abs_moves) * 100, 3)

    # 2. Strategy ladder on the 2026 test set (per-trade net of 10bp)
    ladder = {}
    ladder["always_long_every_event"] = stats([r["r"] - COST for r in test])
    ladder["oracle_EPS_beat_only_long"] = stats([r["r"] - COST for r in test if r["beat"] == 1])
    ladder["oracle_reaction_direction_perfect"] = stats([abs(r["r"]) - COST for r in test])
    # reaction-direction accuracy needed: with symmetric |move| ~ M, edge = (2a-1)*M - cost
    M = statistics.fmean(abs_moves)
    out["breakeven_direction_accuracy"] = round(0.5 + COST / (2 * M), 4)
    out["direction_accuracy_for_33bp"] = round(0.5 + (0.003363 + COST) / (2 * M), 4)
    for acc in (0.52, 0.55, 0.60, 0.65, 0.70):
        ladder[f"direction_accuracy_{int(acc*100)}pct_expected"] = {
            "expected_mean_bp_per_trade": round(((2 * acc - 1) * M - COST) * 1e4, 1)}
    out["strategy_ladder"] = ladder

    # 3. SPY comparison: SPY's average 2-trading-day return over the same 2026 window
    spy = load_spy()
    spy26 = [(d, c) for d, c in spy if "2026-01-01" <= d <= "2026-11-30"]
    if len(spy26) > 3:
        two_day = [spy26[i + 2][1] / spy26[i][1] - 1 for i in range(len(spy26) - 2)]
        out["spy_2026_jan_nov_total_return_pct"] = round((spy26[-1][1] / spy26[0][1] - 1) * 100, 2)
        out["spy_avg_2day_return_bp"] = round(statistics.fmean(two_day) * 1e4, 2)
        out["spy_trading_days"] = len(spy26)

    # 4. Annualisation of a +33.63 bp/trade market-neutral edge under realistic capital sharing.
    #    Each event holds 2 trading days. Capital is split equally across positions open on the same day.
    edge = 0.003363
    by_entry = defaultdict(int)
    for r in test:
        by_entry[r["entry"]] += 1
    n_days = out.get("spy_trading_days", 230)
    active_days = len(by_entry)
    max_conc = max(by_entry.values())
    # (a) fully invested on each event window, equal split among same-day entries
    gross_equal_split = sum(edge for _ in by_entry)  # one unit of capital per entry-day cluster
    out["annualisation"] = {
        "events_in_test": len(test),
        "distinct_entry_days": active_days,
        "max_same_day_entries": max_conc,
        "capital_fully_rotated_equal_split_simple_return_pct": round(gross_equal_split * 100, 2),
        "capital_fixed_1_over_peak_concurrency_return_pct": round(len(test) * edge / max_conc * 100, 2),
        "fraction_of_days_capital_in_use": round(active_days * 2 / n_days, 3),
        "note": "Market-neutral: this return is ON TOP OF cash yield and has ~zero SPY beta; it is not the same as 'beating SPY' in a long-only sense.",
    }

    # 5. Concentration: top-5 contribution
    oracle_beat = sorted([r["r"] - COST for r in test if r["beat"] == 1], reverse=True)
    out["oracle_beat_ex_top5_mean_bp"] = round(statistics.fmean(oracle_beat[5:]) * 1e4, 2)

    # 6. PEAD (5-day) vs event window
    pead = [r.get("pead_5d_spy_excess") for r in test if r.get("pead_5d_spy_excess") is not None]
    out["pead_5d_avg_abs_pct"] = round(statistics.fmean(abs(x) for x in pead) * 100, 3) if pead else None
    same_sign = [1 if (r["r"] > 0) == (r.get("pead_5d_spy_excess", 0) > 0) else 0 for r in test if r.get("pead_5d_spy_excess") is not None]
    out["pead_continuation_rate"] = round(statistics.fmean(same_sign), 4) if same_sign else None

    # 7. Implied vs realized move: straddle-style edge is about |move|, not direction
    vols = [r["daily_idiosyncratic_vol"] for r in test if r.get("daily_idiosyncratic_vol")]
    if vols:
        normal_2d = statistics.fmean(v * math.sqrt(2) for v in vols)
        out["normal_day_2d_idio_move_pct"] = round(normal_2d * 100, 3)
        out["earnings_move_multiple_of_normal"] = round(M / normal_2d, 2)

    dst = ROOT / "data/experiment_results/return_magnitude_analysis.json"
    dst.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
