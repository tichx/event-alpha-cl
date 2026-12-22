"""Comprehensive unit tests for event_alpha.econometrics.

Covers:
1. Strict zero-lookahead & 5-day pre-event embargo invariance in ex-ante factor loadings.
2. Synthetic factor recovery and empirical variance / cross-sectional correlation reduction
   across all 380 events in enriched_factor_panel.jsonl and factor_diagnostics.json.
3. CLOB orderbook walking (exact VWAP, slippage_bp, fees, bid/ask symmetry, and
   unfilled depth rejection), Almgren-Chriss equity impact, options straddle gamma
   scaling, and strict capacity decay monotonicity across $1k -> $5M tiers.
4. Cameron-Gelbach-Miller (2011) two-way clustered standard errors, correlated-block
   variance inflation, N_eff reduction, finite-sample PSD floor, and exact Student-t CDF.
5. Step-down Holm-Bonferroni and step-up Benjamini-Hochberg FDR adjustments.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import unittest

from event_alpha.econometrics import (
    ALL_SYMBOLS,
    TICKER_TO_SECTOR_ETF,
    benjamini_hochberg_fdr,
    capacity_decay_curve,
    compute_ex_ante_conditioning_features,
    equity_impact_cost_bp,
    estimate_ex_ante_factor_model,
    holm_bonferroni,
    load_market_data,
    neutralize_window_return,
    normal_cdf,
    options_straddle_cost_bp,
    student_t_cdf,
    two_way_clustered_from_records,
    two_way_clustered_se,
    walk_clob_orderbook,
)
from event_alpha.econometrics.factors import load_jsonl

BENCH_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = BENCH_ROOT / "data" / "factor_panel"
RAW_CACHE_DIR = DATA_DIR / "raw_prices"
ENRICHED_PANEL_PATH = DATA_DIR / "enriched_factor_panel.jsonl"
DIAGNOSTICS_PATH = DATA_DIR / "factor_diagnostics.json"


def _make_synthetic_market_data(n_days: int = 220, seed: int = 42) -> tuple[list[str], dict]:
    """Generate deterministic synthetic 5-factor market data with known ground-truth betas."""
    rng = random.Random(seed)
    days: list[str] = []
    year, month, day = 2025, 1, 2
    while len(days) < n_days:
        days.append(f"{year:04d}-{month:02d}-{day:02d}")
        day += 1
        if day > 28:
            day = 1
            month += 1
            if month > 12:
                month = 1
                year += 1

    syms = ("TEST", "SPY", "XLK", "IWM", "MTUM", "VLUE", "QUAL")
    prices = {s: {days[0]: 100.0} for s in syms}
    dvols = {s: {days[0]: 1.0e9} for s in syms}

    true_betas = {"spy": 1.35, "sector": 0.85, "smb": -0.30, "mom": 0.45, "hml": -0.25}

    for idx in range(1, n_days):
        d_prev, d_curr = days[idx - 1], days[idx]
        r_spy = rng.gauss(0.0004, 0.011)
        f_sec = rng.gauss(0.0001, 0.007)
        f_smb = rng.gauss(0.0, 0.006)
        f_mom = rng.gauss(0.0001, 0.008)
        f_hml = rng.gauss(0.0, 0.006)
        f_qual = rng.gauss(0.0, 0.005)
        eps = rng.gauss(0.0, 0.002)

        # Inject a pure +400 bp idiosyncratic earnings jump at idx == 180
        if idx == 180:
            eps = 0.0400

        r_stock = (
            true_betas["spy"] * r_spy
            + true_betas["sector"] * f_sec
            + true_betas["smb"] * f_smb
            + true_betas["mom"] * f_mom
            + true_betas["hml"] * f_hml
            + eps
        )

        ret_map = {
            "SPY": r_spy,
            "XLK": r_spy + f_sec,
            "IWM": r_spy + f_smb,
            "MTUM": r_spy + f_mom,
            "VLUE": r_spy + f_hml,
            "QUAL": r_spy + f_qual,
            "TEST": r_stock,
        }
        for s, r_val in ret_map.items():
            prices[s][d_curr] = prices[s][d_prev] * (1.0 + r_val)
            dvols[s][d_curr] = 5.0e8 + 1.0e7 * (idx % 10)

    market_data = {
        s: {
            "adjclose": dict(prices[s]),
            "close": dict(prices[s]),
            "volume": {d: dvols[s][d] / prices[s][d] for d in days},
            "dollar_volume": dict(dvols[s]),
        }
        for s in syms
    }
    return days, market_data


class TestExAnteFactorsAndPanel(unittest.TestCase):
    """Tests for strictly ex-ante rolling 5-factor model and empirical diagnostics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.market_data = load_market_data(RAW_CACHE_DIR, ALL_SYMBOLS)
        cls.enriched_rows = load_jsonl(ENRICHED_PANEL_PATH)
        cls.diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))

    def test_zero_lookahead_and_5day_embargo_on_synthetic_and_real_data(self) -> None:
        days, syn_data = _make_synthetic_market_data(n_days=220)
        day_to_idx = {d: i for i, d in enumerate(days)}
        i_entry = 179
        entry_date = days[i_entry]

        baseline = estimate_ex_ante_factor_model(
            symbol="TEST",
            sector_etf="XLK",
            entry_date=entry_date,
            trading_days=days,
            day_to_idx=day_to_idx,
            market_data=syn_data,
            window_days=126,
            embargo_days=5,
            ridge_lambda=1e-4,
        )
        base_cond = compute_ex_ante_conditioning_features(
            symbol="TEST",
            entry_date=entry_date,
            trading_days=days,
            day_to_idx=day_to_idx,
            market_data=syn_data,
        )

        # Mutate ALL dates strictly after entry - 5 trading days (i_entry - 4 .. end)
        mutated_embargo = copy.deepcopy(syn_data)
        for idx in range(i_entry - 4, len(days)):
            d = days[idx]
            for s in mutated_embargo:
                mutated_embargo[s]["adjclose"][d] *= 9.75 if idx % 2 == 0 else 0.12
                mutated_embargo[s]["dollar_volume"][d] *= 50.0

        after_embargo_shock = estimate_ex_ante_factor_model(
            symbol="TEST",
            sector_etf="XLK",
            entry_date=entry_date,
            trading_days=days,
            day_to_idx=day_to_idx,
            market_data=mutated_embargo,
            window_days=126,
            embargo_days=5,
            ridge_lambda=1e-4,
        )
        self.assertEqual(baseline["betas"], after_embargo_shock["betas"])
        self.assertEqual(
            baseline["daily_idiosyncratic_vol"],
            after_embargo_shock["daily_idiosyncratic_vol"],
        )

        # Conditioning features at cutoff == entry must be invariant to any shock >= T (i_entry + 1)
        mutated_post_entry = copy.deepcopy(syn_data)
        for idx in range(i_entry + 1, len(days)):
            d = days[idx]
            mutated_post_entry["TEST"]["adjclose"][d] *= 25.0
            mutated_post_entry["TEST"]["dollar_volume"][d] *= 100.0

        after_post_entry_shock = compute_ex_ante_conditioning_features(
            symbol="TEST",
            entry_date=entry_date,
            trading_days=days,
            day_to_idx=day_to_idx,
            market_data=mutated_post_entry,
        )
        self.assertEqual(base_cond, after_post_entry_shock)

        # Verify on real NVDA event as well
        trading_days = sorted(self.market_data["SPY"]["adjclose"].keys())
        real_idx = {d: i for i, d in enumerate(trading_days)}
        nvda_event = next(r for r in self.enriched_rows if r["id"] == "NVDA_2026-11-17")
        nvda_entry = nvda_event["entry"]
        i_nvda_entry = real_idx[nvda_entry]

        real_base = estimate_ex_ante_factor_model(
            "NVDA", "SMH", nvda_entry, trading_days, real_idx, self.market_data
        )
        real_corrupted = {
            s: {"adjclose": dict(self.market_data[s]["adjclose"])}
            for s in ("NVDA", "SPY", "SMH", "IWM", "MTUM", "VLUE")
        }
        for idx in range(i_nvda_entry - 4, len(trading_days)):
            d = trading_days[idx]
            for s in real_corrupted:
                if d in real_corrupted[s]["adjclose"]:
                    real_corrupted[s]["adjclose"][d] *= 4.2
        real_after = estimate_ex_ante_factor_model(
            "NVDA", "SMH", nvda_entry, trading_days, real_idx, real_corrupted
        )
        self.assertEqual(real_base["betas"], real_after["betas"])
        self.assertEqual(
            real_base["daily_idiosyncratic_vol"],
            real_after["daily_idiosyncratic_vol"],
        )

    def test_synthetic_factor_recovery_and_jump_isolation(self) -> None:
        days, syn_data = _make_synthetic_market_data(n_days=220, seed=7)
        day_to_idx = {d: i for i, d in enumerate(days)}
        model = estimate_ex_ante_factor_model(
            "TEST", "XLK", days[179], days, day_to_idx, syn_data, ridge_lambda=1e-4
        )
        betas = model["betas"]
        self.assertAlmostEqual(betas["spy"], 1.35, delta=0.08)
        self.assertAlmostEqual(betas["sector"], 0.85, delta=0.08)
        self.assertAlmostEqual(betas["smb"], -0.30, delta=0.08)
        self.assertAlmostEqual(betas["mom"], 0.45, delta=0.08)
        self.assertAlmostEqual(betas["hml"], -0.25, delta=0.08)

        neutral = neutralize_window_return(
            "TEST", "XLK", days[179], days[181], betas, syn_data
        )
        # Injected +400 bp jump at idx=180 + 1 day of 20 bp noise -> ~+400 bp
        self.assertAlmostEqual(neutral["factor_neutral_alpha"], 0.04, delta=0.008)

    def test_enriched_panel_completeness_and_empirical_variance_reduction(self) -> None:
        self.assertEqual(len(ALL_SYMBOLS), 61)
        for sym in ALL_SYMBOLS:
            self.assertTrue((RAW_CACHE_DIR / f"{sym}.json").exists(), f"Missing cache for {sym}")

        self.assertEqual(len(self.enriched_rows), 380)
        self.assertEqual(len({r["symbol"] for r in self.enriched_rows}), 48)
        self.assertEqual(len({r["group"] for r in self.enriched_rows}), 6)

        required_fields = (
            "raw_ret",
            "spy_excess",
            "sector_excess",
            "factor_neutral_alpha",
            "pead_5d_raw",
            "pead_5d_spy_excess",
            "pead_5d_factor_alpha",
            "pre_20d_mom",
            "pre_60d_mom",
            "vol_20d_annualized",
            "adv_20d_usd",
            "daily_idiosyncratic_vol",
            "vol_scaled_t_stat",
        )
        for row in self.enriched_rows:
            self.assertEqual(row["sector_etf"], TICKER_TO_SECTOR_ETF[row["symbol"]])
            self.assertLess(row["estimation_start_date"], row["embargo_end_date"])
            self.assertLess(row["embargo_end_date"], row["entry"])
            self.assertLess(row["entry"], row["date"])
            self.assertLess(row["date"], row["exit"])
            self.assertLess(row["exit"], row["pead_exit"])
            for fld in required_fields:
                self.assertTrue(math.isfinite(float(row[fld])), f"Non-finite {fld} in {row['id']}")
            self.assertGreater(row["adv_20d_usd"], 1.0e7)
            self.assertGreater(row["daily_idiosyncratic_vol"], 0.0)
            expected_t = row["factor_neutral_alpha"] / (
                math.sqrt(2.0) * row["daily_idiosyncratic_vol"]
            )
            self.assertAlmostEqual(row["vol_scaled_t_stat"], expected_t, places=4)

        # Empirical variance reduction across 380 earnings events & 5d PEAD
        rx = self.diagnostics["earnings_reaction_window_T_minus_1_to_T_plus_1"]
        self.assertLess(rx["ex_ante_5factor_neutral"]["variance"], rx["sector_hedged"]["variance"])
        self.assertLess(rx["sector_hedged"]["variance"], rx["spy_hedged"]["variance"])
        self.assertLess(rx["spy_hedged"]["variance"], rx["raw"]["variance"])
        self.assertGreater(rx["ex_ante_5factor_neutral"]["variance_reduction_vs_raw_pct"], 25.0)
        self.assertGreater(rx["ex_ante_5factor_neutral"]["variance_reduction_vs_spy_excess_pct"], 20.0)

        pead = self.diagnostics["pead_5d_window_T_plus_1_to_T_plus_6"]
        self.assertLess(pead["ex_ante_5factor_neutral"]["variance"], pead["spy_hedged"]["variance"])
        self.assertGreater(pead["ex_ante_5factor_neutral"]["variance_reduction_vs_raw_pct"], 40.0)
        self.assertLess(
             abs(pead["ex_ante_5factor_neutral"]["concurrent_same_sector_pairwise_icc"]),
            pead["spy_hedged"]["concurrent_same_sector_pairwise_icc"] * 0.25,
        )

        # Out-of-sample 48-stock daily cross-section correlation & variance reduction
        cs = self.diagnostics["out_of_sample_2025_2026_daily_48_stock_cross_section"]
        self.assertGreater(cs["factor_neutral"]["variance_reduction_vs_raw_pct"], 45.0)
        self.assertLess(
            abs(cs["factor_neutral"]["mean_pairwise_corr_within_sector_etf"]),
            0.05,
        )
        self.assertGreater(cs["spy_excess"]["mean_pairwise_corr_within_sector_etf"], 0.20)


class TestOrderbookMicrostructureAndCapacity(unittest.TestCase):
    """Tests for CLOB walking, impact models, and capacity decay curves."""

    def test_walk_clob_orderbook_exact_vwap_slippage_and_fees(self) -> None:
        # Level 1: 1000 shares @ $0.50 ($500), Level 2: 1000 shares @ $0.55 ($550), Level 3: 2000 @ $0.60 ($1200)
        asks = [(0.50, 1000), (0.55, 1000), (0.60, 2000)]

        # Exact top-of-book fill ($250 <= $500)
        r1 = walk_clob_orderbook(asks, target_notional_usd=250.0, fee_rate=0.01)
        self.assertFalse(r1["rejected"])
        self.assertAlmostEqual(r1["fill_ratio"], 1.0)
        self.assertAlmostEqual(r1["vwap_price"], 0.50)
        self.assertAlmostEqual(r1["effective_price"], 0.505)
        self.assertAlmostEqual(r1["slippage_bp"], 0.0)
        self.assertAlmostEqual(r1["fee_bp"], 100.0)
        self.assertAlmostEqual(r1["executed_shares"], 500.0)

        # Multi-level fill ($1050 consumes all of L1=$500 + L2=$550 -> 2000 shares, VWAP = 1050/2000 = 0.525)
        r2 = walk_clob_orderbook(asks, target_notional_usd=1050.0, fee_rate=0.005)
        self.assertFalse(r2["rejected"])
        self.assertAlmostEqual(r2["fill_ratio"], 1.0)
        self.assertAlmostEqual(r2["vwap_price"], 0.525)
        self.assertAlmostEqual(r2["slippage_bp"], 500.0)  # (0.525 - 0.50)/0.50 = 5% = 500 bp
        self.assertAlmostEqual(r2["executed_shares"], 2000.0)
        self.assertEqual(r2["levels_consumed"], 2)

        # Monotonic slippage across order sizes
        sizes = [100.0, 500.0, 800.0, 1050.0, 1800.0, 2250.0]
        slips = [walk_clob_orderbook(asks, s, 0.0)["slippage_bp"] for s in sizes]
        for a, b in zip(slips, slips[1:]):
            self.assertLessEqual(a, b)
        self.assertGreater(slips[-1], slips[0])

        # Bid book walking (descending prices)
        bids = [{"price": 0.60, "size": 1000}, {"price": 0.54, "size": 1000}]
        rb = walk_clob_orderbook(bids, target_notional_usd=1140.0, fee_rate=0.01)
        self.assertFalse(rb["rejected"])
        self.assertAlmostEqual(rb["vwap_price"], 0.57)
        self.assertAlmostEqual(rb["effective_price"], 0.57 * 0.99)
        self.assertAlmostEqual(rb["slippage_bp"], 500.0)  # (0.60 - 0.57)/0.60 = 500 bp

    def test_walk_clob_orderbook_insufficient_depth_rejection(self) -> None:
        # Thin Polymarket contract ($242 total depth vs $5,000 target notional)
        thin_book = [{"price": 0.39, "notional_usd": 142.0}, {"price": 0.42, "notional_usd": 100.0}]
        res = walk_clob_orderbook(thin_book, target_notional_usd=5000.0, fee_rate=0.0)
        self.assertTrue(res["rejected"])
        self.assertFalse(res["is_filled"])
        self.assertEqual(res["rejection_reason"], "insufficient_depth")
        self.assertAlmostEqual(res["available_depth_usd"], 242.0, places=6)
        self.assertAlmostEqual(res["fill_ratio"], 242.0 / 5000.0, places=6)
        self.assertAlmostEqual(res["unfilled_notional_usd"], 4758.0, places=6)
        self.assertEqual(res["executed_notional_usd"], 0.0)
        self.assertEqual(res["executed_shares"], 0.0)

        # Empty book
        empty = walk_clob_orderbook([], target_notional_usd=1000.0, fee_rate=0.01)
        self.assertTrue(empty["rejected"])
        self.assertEqual(empty["fill_ratio"], 0.0)
        self.assertIsNone(empty["vwap_price"])

    def test_equity_and_options_cost_models_and_capacity_decay_monotonicity(self) -> None:
        # Exact Almgren-Chriss verification
        c_eq = equity_impact_cost_bp(
            notional_usd=1.0e6, adv_usd=1.0e8, daily_vol=0.02, half_spread_bp=2.5, impact_eta=0.14
        )
        expected_eq = 5.0 + 1e4 * 0.14 * 0.02 * math.sqrt(0.01)  # 5.0 + 2.8 = 7.8 bp
        self.assertAlmostEqual(c_eq, expected_eq, places=9)

        # Options straddle cost > equity cost and strictly increasing with notional
        tiers = (1e3, 1e4, 5e4, 2.5e5, 1e6, 5e6)
        eq_costs = [equity_impact_cost_bp(n, 5e8, 0.02) for n in tiers]
        opt_costs = [options_straddle_cost_bp(n, 5e8) for n in tiers]
        for i in range(len(tiers)):
            self.assertGreater(opt_costs[i], eq_costs[i])
        for i in range(len(tiers) - 1):
            self.assertLess(eq_costs[i], eq_costs[i + 1])
            self.assertLess(opt_costs[i], opt_costs[i + 1])

        # Capacity decay curve monotonicity on real enriched panel events
        enriched = load_jsonl(ENRICHED_PANEL_PATH)
        events_with_signals = [
            {
                **row,
                "signal": 1.0 if row["factor_neutral_alpha"] >= 0.0 else -1.0,
            }
            for row in enriched[:80]
        ]
        curve = capacity_decay_curve(events_with_signals, notional_tiers=tiers)
        self.assertEqual(len(curve), len(tiers))

        net_alphas = [pt["net_alpha_bp"] for pt in curve]
        avg_costs = [pt["avg_cost_bp"] for pt in curve]
        irs = [pt["information_ratio"] for pt in curve]

        for i in range(len(tiers) - 1):
            self.assertLess(avg_costs[i], avg_costs[i + 1])
            self.assertGreater(net_alphas[i], net_alphas[i + 1])
            self.assertGreater(irs[i], irs[i + 1])


class TestClusteredInferenceAndMultipleTesting(unittest.TestCase):
    """Tests for Cameron-Gelbach-Miller two-way clustering and Holm/BH corrections."""

    def test_student_t_cdf_exact_closed_forms(self) -> None:
        # df=1 (Cauchy): CDF(t) = 0.5 + atan(t)/pi
        for t_val in (-3.0, -1.0, 0.0, 1.0, 2.5):
            expected = 0.5 + math.atan(t_val) / math.pi
            self.assertAlmostEqual(student_t_cdf(t_val, 1.0), expected, places=12)

        # df=2: CDF(t) = 0.5 + t / (2 * sqrt(2 + t^2))
        for t_val in (-2.0, -0.5, 0.5, 3.0):
            expected = 0.5 + t_val / (2.0 * math.sqrt(2.0 + t_val * t_val))
            self.assertAlmostEqual(student_t_cdf(t_val, 2.0), expected, places=12)

        # Large df converges to standard Gaussian
        self.assertAlmostEqual(student_t_cdf(1.96, 1e6), normal_cdf(1.96), places=5)

    def test_singleton_clusters_match_white_hc1(self) -> None:
        vals = [0.012, -0.005, 0.021, 0.008, -0.011, 0.017, 0.004, -0.002]
        dates = [f"2026-01-{i + 1:02d}" for i in range(len(vals))]
        sectors = [f"sec_{i}" for i in range(len(vals))]
        res = two_way_clustered_se(vals, dates, sectors)
        self.assertAlmostEqual(res["var_date"], res["var_white_hc1"], places=15)
        self.assertAlmostEqual(res["var_sector"], res["var_white_hc1"], places=15)
        self.assertAlmostEqual(res["var_twoway"], res["var_white_hc1"], places=15)
        self.assertAlmostEqual(res["n_eff"], float(len(vals)), places=12)
        self.assertFalse(res["psd_floored"])

    def test_two_way_clustered_se_inflates_on_correlated_blocks(self) -> None:
        rng = random.Random(12345)
        n_dates = 25
        n_sectors = 6
        reps_per_cell = 2

        date_shocks = [rng.gauss(0.0, 0.020) for _ in range(n_dates)]
        sector_shocks = [rng.gauss(0.0, 0.018) for _ in range(n_sectors)]

        records = []
        for d_idx in range(n_dates):
            for s_idx in range(n_sectors):
                for _ in range(reps_per_cell):
                    val = 0.005 + date_shocks[d_idx] + sector_shocks[s_idx] + rng.gauss(0.0, 0.003)
                    records.append(
                        {
                            "factor_neutral_alpha": val,
                            "date": f"D{d_idx:02d}",
                            "group": f"S{s_idx}",
                        }
                    )

        res = two_way_clustered_from_records(records)
        naive_iid_se = math.sqrt(res["var_white_hc1"])

        # Two-way clustered SE must substantially exceed naive i.i.d. SE and reduce N_eff
        self.assertGreater(res["se"], 2.5 * naive_iid_se)
        self.assertLess(res["n_eff"], 0.20 * len(records))
        self.assertAlmostEqual(
            res["var_twoway"],
            res["var_date"] + res["var_sector"] - res["var_white_hc1"],
            places=15,
        )

    def test_two_way_clustered_se_psd_floor_safety(self) -> None:
        # Construct Latin-square zero-sum cluster structure where cluster sums vanish
        # on both date and sector margins, making Var_date + Var_sector - Var_white_hc1 < 0!
        # 2x2 grid: [[+1, -1], [-1, +1]] has row sums 0 and col sums 0 -> Var_date = 0, Var_sector = 0
        # Add tiny asymmetry so max(Var_date, Var_sector) > 0 while Var_date + Var_sector < Var_white_hc1.
        vals = [1.02, -1.00, -1.00, 1.00, 0.98, -1.00, -1.00, 1.00]
        dates = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
        sectors = ["s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2"]

        res = two_way_clustered_se(vals, dates, sectors)
        self.assertLess(res["var_twoway_unfloored"], 0.0)
        self.assertTrue(res["psd_floored"])
        expected_floor = 0.5 * max(res["var_date"], res["var_sector"])
        self.assertAlmostEqual(res["var_twoway"], expected_floor, places=15)
        self.assertGreaterEqual(res["se"], 0.0)

    def test_holm_bonferroni_and_benjamini_hochberg_fdr(self) -> None:
        # Out-of-order p-values: sorted = [0.005, 0.012, 0.040, 0.250] (m = 4)
        raw_p = [0.040, 0.005, 0.250, 0.012]

        # Holm:
        # rank 1 (0.005): 4 * 0.005 = 0.020
        # rank 2 (0.012): max(0.020, 3 * 0.012) = 0.036
        # rank 3 (0.040): max(0.036, 2 * 0.040) = 0.080
        # rank 4 (0.250): max(0.080, 1 * 0.250) = 0.250
        holm_p = holm_bonferroni(raw_p)
        self.assertAlmostEqual(holm_p[0], 0.080, places=12)
        self.assertAlmostEqual(holm_p[1], 0.020, places=12)
        self.assertAlmostEqual(holm_p[2], 0.250, places=12)
        self.assertAlmostEqual(holm_p[3], 0.036, places=12)

        # BH FDR:
        # rank 4 (0.250): (4/4) * 0.250 = 0.250
        # rank 3 (0.040): min(0.250, (4/3) * 0.040) = 0.053333333333
        # rank 2 (0.012): min(0.053333..., (4/2) * 0.012) = 0.024
        # rank 1 (0.005): min(0.024, (4/1) * 0.005) = 0.020
        bh_q = benjamini_hochberg_fdr(raw_p)
        self.assertAlmostEqual(bh_q[0], 4.0 * 0.040 / 3.0, places=12)
        self.assertAlmostEqual(bh_q[1], 0.020, places=12)
        self.assertAlmostEqual(bh_q[2], 0.250, places=12)
        self.assertAlmostEqual(bh_q[3], 0.024, places=12)

        # Dominance & monotonicity across random trials + mapping input check
        rng = random.Random(99)
        sample_ps = [rng.uniform(0.0, 1.0) for _ in range(30)]
        h_adj = holm_bonferroni(sample_ps)
        b_adj = benjamini_hochberg_fdr(sample_ps)
        for p, q, h in zip(sample_ps, b_adj, h_adj):
            self.assertLessEqual(p, q + 1e-15)
            self.assertLessEqual(q, h + 1e-15)
            self.assertLessEqual(h, 1.0)

        named = {"A": 0.01, "B": 0.04, "C": 0.50}
        self.assertEqual(list(holm_bonferroni(named).keys()), ["A", "B", "C"])
        self.assertEqual(list(benjamini_hochberg_fdr(named).keys()), ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
