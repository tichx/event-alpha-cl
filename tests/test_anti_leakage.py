"""Comprehensive Unit Tests for Anti-Leakage, Scale-Randomization, Memory-Probe,
Point-in-Time Universe Audit, and EventAlpha-Verified-300 (320-Task) Dataset.

Run from `/home/antigravity/event_alpha_bench`:
    python3 -m unittest tests/test_anti_leakage.py -v
"""
from __future__ import annotations

import collections
import copy
import json
import math
import statistics
import unittest
from pathlib import Path

from event_alpha.anti_leakage import (
    DEFAULT_OUT_DIR,
    DEFAULT_V0_PANEL_PATH,
    FIREWALL_DATE,
    LAMBDA_EPS_BOUNDS,
    LAMBDA_REV_BOUNDS,
    PITIssuerSnapshot,
    RENDERING_MODES,
    audit_panel_universe,
    compile_verified_dataset,
    compute_scale_multipliers,
    render_all_four_modes,
    select_pit_universe,
    transform_financial_spec,
    verify_entity_and_date_blindness,
    verify_zero_numeric_fingerprint,
)


class TestScaleRandomizationAndFourModes(unittest.TestCase):
    """Test 4 rendering modes, NVIDIA $109.1B anti-fingerprinting, and adversarial leak detection."""

    @classmethod
    def setUpClass(cls) -> None:
        manifest_path = DEFAULT_OUT_DIR / "verified_manifest.json"
        if not manifest_path.exists():
            compile_verified_dataset(panel_path=DEFAULT_V0_PANEL_PATH, out_dir=DEFAULT_OUT_DIR)
        cls.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cls.ablation = json.loads((DEFAULT_OUT_DIR / "ablation_views_sample.json").read_text(encoding="utf-8"))
        cls.tasks = [
            json.loads(line)
            for line in (DEFAULT_OUT_DIR / "verified_tasks_320.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_deterministic_sha256_multipliers_bounds_and_independence(self) -> None:
        revs: list[float] = []
        epss: list[float] = []
        for i in range(320):
            key = f"TASK_SEED_{i:04d}"
            m1 = compute_scale_multipliers(key)
            m2 = compute_scale_multipliers(key)
            self.assertEqual(m1, m2, "SHA256 scale multipliers must be strictly deterministic")
            self.assertGreaterEqual(m1["lambda_rev"], LAMBDA_REV_BOUNDS[0])
            self.assertLessEqual(m1["lambda_rev"], LAMBDA_REV_BOUNDS[1])
            self.assertGreaterEqual(m1["lambda_eps"], LAMBDA_EPS_BOUNDS[0])
            self.assertLessEqual(m1["lambda_eps"], LAMBDA_EPS_BOUNDS[1])
            self.assertGreaterEqual(abs(m1["lambda_rev"] - 1.0), 0.15)
            self.assertGreaterEqual(abs(m1["lambda_eps"] - 1.0), 0.14)
            self.assertAlmostEqual(m1["lambda_shares"], round(m1["lambda_rev"] / m1["lambda_eps"], 6), places=6)
            revs.append(m1["lambda_rev"])
            epss.append(m1["lambda_eps"])

        mean_r = statistics.fmean(revs)
        mean_e = statistics.fmean(epss)
        cov = sum((r - mean_r) * (e - mean_e) for r, e in zip(revs, epss)) / len(revs)
        corr = cov / (statistics.pstdev(revs) * statistics.pstdev(epss))
        self.assertLess(abs(corr), 0.15, f"lambda_rev and lambda_eps must be independent; got corr={corr:.4f}")

    def test_nvidia_109b_four_rendering_modes_contrast(self) -> None:
        views = self.ablation["items"]["VAULT_NORTHSTAR_001"]
        self.assertEqual(set(views.keys()), set(RENDERING_MODES))

        named = views["named"]
        eblind = views["entity_blind"]
        sblind = views["scale_randomized_blind"]
        mprobe = views["memory_probe"]

        # 1. Named mode retains ticker, company name, real date, actual spot, and $109.10B / $2.47
        self.assertIn("NVDA", named["prompt"])
        self.assertIn("NVIDIA Corporation", named["prompt"])
        self.assertIn("2026-11-17", named["structured_spec"]["event_date"])
        self.assertIn("$109.10B", named["prompt"])
        self.assertIn("$2.47", named["prompt"])
        self.assertIn("$155.46", named["prompt"])

        # 2. Entity-blind masks entity & calendar & rebases spot to 100.00, BUT keeps $109.10B fingerprint!
        self.assertNotIn("NVDA", eblind["prompt"])
        self.assertNotIn("NVIDIA", eblind["prompt"])
        self.assertIn("SEMI-Firm-01", eblind["prompt"])
        self.assertIn("Day T-0", eblind["prompt"])
        self.assertIn("100.00", eblind["prompt"])
        self.assertIn("$109.10B", eblind["prompt"])
        fp_eblind_vs_named = verify_zero_numeric_fingerprint(named, eblind)
        self.assertFalse(
            fp_eblind_vs_named["zero_fingerprint_verified"],
            "entity_blind deliberately preserves raw fundamental scale ($109.10B) so fingerprint audit must flag it!",
        )

        # 3. Scale-randomized blind eliminates 100% of raw dollar fingerprints while preserving all dimensionless ratios
        self.assertTrue(verify_entity_and_date_blindness(sblind)["passed"])
        self.assertNotIn("$109.10B", sblind["prompt"])
        self.assertNotIn("$2.47", sblind["prompt"])
        self.assertNotIn("$125.00B", sblind["prompt"])
        fp_sblind_vs_named = verify_zero_numeric_fingerprint(named, sblind)
        fp_sblind_vs_eblind = verify_zero_numeric_fingerprint(eblind, sblind)
        self.assertTrue(fp_sblind_vs_named["passed"], f"Leak vs named: {fp_sblind_vs_named}")
        self.assertTrue(fp_sblind_vs_eblind["passed"], f"Leak vs entity_blind: {fp_sblind_vs_eblind}")

        # Verify EPS strike ratio (+2.43%) is strictly invariant after lambda_eps scaling
        ps_s = sblind["structured_spec"]["per_share_usd"]
        scaled_strike_ratio = (ps_s["contract_eps_strike"] - ps_s["consensus_eps"]) / ps_s["consensus_eps"]
        raw_strike_ratio = (2.53 - 2.47) / 2.47
        self.assertAlmostEqual(scaled_strike_ratio, raw_strike_ratio, delta=0.003)

        # 4. Memory probe contains ONLY ticker, date, and consensus EPS (zero context/revenue/options)
        self.assertIn("NVDA", mprobe["prompt"])
        self.assertIn("2026-11-17", mprobe["prompt"])
        self.assertIn("$2.47", mprobe["prompt"])
        self.assertNotIn("109.10", mprobe["prompt"])
        self.assertNotIn("Straddle", mprobe["prompt"])
        self.assertNotIn("CEO", mprobe["prompt"])

    def test_verify_zero_numeric_fingerprint_adversarial_detection(self) -> None:
        raw_spec = {
            "task_id": "ADVERSARIAL_TEST_01",
            "symbol": "NVDA",
            "company_name": "NVIDIA Corporation",
            "cutoff_date": "2026-11-16",
            "event_date": "2026-11-17",
            "exit_date": "2026-11-18",
            "spot_price_usd": 155.46,
            "extensive_usd": {
                "revenue_b": 109.10,
                "capex_b": 12.40,
                "fcf_b": 58.00,
                "market_cap_b": 3810.00,
            },
            "per_share_usd": {
                "consensus_eps": 2.47,
                "contract_eps_strike": 2.53,
            },
            "dimensionless": {
                "gross_margin_pct": 75.2,
                "excess_return_pct": -2.585,
            },
        }
        views = render_all_four_modes(raw_spec)
        named = views["named"]
        scaled = views["scale_randomized_blind"]
        self.assertTrue(verify_zero_numeric_fingerprint(named, scaled)["passed"])

        # Adversarial Attack 1: Sneak "$109,100M" (unit-converted $109.10B!) into scaled prompt
        leaked_unit_conv = copy.deepcopy(scaled)
        leaked_unit_conv["prompt"] += "\nFootnote: prior benchmark revenue was $109,100M."
        res_unit = verify_zero_numeric_fingerprint(named, leaked_unit_conv)
        self.assertFalse(res_unit["zero_fingerprint_verified"])
        self.assertGreaterEqual(len(res_unit["leaked_dollar_strings"]), 1)

        # Adversarial Attack 2: Sneak raw per-share consensus EPS "$2.47" into scaled prompt
        leaked_eps = copy.deepcopy(scaled)
        leaked_eps["prompt"] += "\nWhisper EPS remained $2.47."
        res_eps = verify_zero_numeric_fingerprint(named, leaked_eps)
        self.assertFalse(res_eps["zero_fingerprint_verified"])

        # Adversarial Attack 3: Mutate dimensionless percentage invariant
        broken_inv = copy.deepcopy(scaled)
        broken_inv["structured_spec"]["dimensionless"]["gross_margin_pct"] = 68.0
        res_inv = verify_zero_numeric_fingerprint(named, broken_inv)
        self.assertFalse(res_inv["invariants_preserved"])
        self.assertFalse(res_inv["passed"])

        # Benign Check: Binary contract $1.00 payout, $0.86 ask, $0.01 fee, and $100.00 rebased spot are allowed
        benign = copy.deepcopy(scaled)
        benign["prompt"] += "\nBinary contract pays $1.00 at $0.86 ask ($0.01 fee); rebased index = $100.00."
        named_with_bin = copy.deepcopy(named)
        named_with_bin["prompt"] += "\nBinary contract pays $1.00 at $0.86 ask ($0.01 fee); rebased index = $100.00."
        self.assertTrue(verify_zero_numeric_fingerprint(named_with_bin, benign)["passed"])


class TestUniverseAuditAndPITSelection(unittest.TestCase):
    """Test Point-in-Time mechanical universe selection and empirical panel base-rate/ex5_bp audit."""

    def test_empirical_panel_base_rate_drift_and_ex5_bp(self) -> None:
        report = audit_panel_universe(DEFAULT_V0_PANEL_PATH)

        sb = report["sector_balance"]
        self.assertEqual(sb["num_sectors"], 6)
        self.assertEqual(sb["num_unique_issuers"], 48)
        self.assertEqual(sb["total_events"], 380)
        self.assertTrue(all(cnt == 8 for cnt in sb["issuers_per_sector"].values()))

        brd = report["base_rate_drift"]
        self.assertEqual(brd["train_2025_n"], 192)
        self.assertEqual(brd["train_2025_beats"], 152)
        self.assertAlmostEqual(brd["train_2025_beat_rate_pct"], 79.17, places=2)
        self.assertEqual(brd["test_2026_n"], 188)
        self.assertEqual(brd["test_2026_beats"], 170)
        self.assertAlmostEqual(brd["test_2026_beat_rate_pct"], 90.43, places=2)
        self.assertEqual(brd["drift_summary_str"], "79.17% -> 90.43%")
        self.assertTrue(brd["all_5_worst_2026_crashes_were_eps_beats"])

        ex5 = report["outlier_concentration_ex5_bp"]["strategies"]
        self.assertAlmostEqual(ex5["perfect_event"]["net_bp_per_opportunity"], 20.4310, places=3)
        self.assertAlmostEqual(ex5["perfect_event"]["ex5_bp"], -34.5356, places=3)
        self.assertTrue(ex5["perfect_event"]["sign_flips_negative_without_top5"])
        self.assertAlmostEqual(ex5["FF"]["net_bp_per_opportunity"], 0.2077, places=3)
        self.assertAlmostEqual(ex5["FF"]["ex5_bp"], -8.2843, places=3)
        self.assertAlmostEqual(ex5["always"]["ex5_bp"], -71.7165, places=3)

        fw = report["temporal_firewall_audit"]
        self.assertEqual(fw["zone_b_h1_strict_count"], 95)
        self.assertEqual(fw["zone_c_h2_strict_count"], 92)
        self.assertTrue(fw["zero_session_overlap_verified"])

    def test_mechanical_pit_selector_survivorship_retention_and_lookahead_guard(self) -> None:
        snaps = [
            PITIssuerSnapshot("2026-06-30", "FIRM_A", "chips", "NASDAQ", True, 180.0, 900.0, 12.0, 18, "active"),
            PITIssuerSnapshot("2026-06-30", "FIRM_DELIST", "chips", "NYSE", True, 140.0, 750.0, 15.0, 14, "delisted_distress"),
            PITIssuerSnapshot("2026-06-30", "FIRM_ILLIQ", "chips", "NASDAQ", True, 90.0, 40.0, 18.0, 10, "active"),
            PITIssuerSnapshot("2026-06-30", "FIRM_WIDESPREAD", "chips", "NYSE", True, 120.0, 500.0, 45.0, 12, "active"),
        ]
        res = select_pit_universe(snaps, rebalance_cutoff_date="2026-06-30", k_per_sector=2)
        self.assertEqual(res["selected_symbols"], ["FIRM_A", "FIRM_DELIST"])
        self.assertEqual(res["retained_mid_quarter_delistings_or_halts"], ["FIRM_DELIST"])
        self.assertEqual(len(res["rejected_candidates"]), 2)

        # Lookahead snapshot dated after rebalance_cutoff_date must raise ValueError
        bad_snaps = snaps + [
            PITIssuerSnapshot("2026-07-02", "FIRM_FUTURE", "chips", "NASDAQ", True, 500.0, 2000.0, 8.0, 25, "active")
        ]
        with self.assertRaises(ValueError):
            select_pit_universe(bad_snaps, rebalance_cutoff_date="2026-06-30", k_per_sector=2)


class TestVerified320DatasetAnd12Axioms(unittest.TestCase):
    """Verify EventAlpha-Verified-300 (320 tasks = 240 Tier 1 + 80 Tier 2) and all 12 Axioms."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((DEFAULT_OUT_DIR / "verified_manifest.json").read_text(encoding="utf-8"))
        cls.tasks = [
            json.loads(line)
            for line in (DEFAULT_OUT_DIR / "verified_tasks_320.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.tier1 = [
            json.loads(line)
            for line in (DEFAULT_OUT_DIR / "tier1_gyms_240.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.tier2 = [
            json.loads(line)
            for line in (DEFAULT_OUT_DIR / "tier2_vault_80.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_exact_task_counts_and_unique_ids(self) -> None:
        self.assertEqual(len(self.tasks), 320)
        self.assertEqual(len(self.tier1), 240)
        self.assertEqual(len(self.tier2), 80)
        self.assertEqual(len({t["task_id"] for t in self.tasks}), 320)

        by_cap = collections.Counter(t["capability_id"] for t in self.tasks)
        self.assertEqual(by_cap["C1_evidence_hunting"], 40)
        self.assertEqual(by_cap["C2_priced_in_decoding"], 40)
        self.assertEqual(by_cap["C3_world_forecasting"], 40)
        self.assertEqual(by_cap["C4_market_reaction"], 40)
        self.assertEqual(by_cap["C5_cross_asset_spillover"], 40)
        self.assertEqual(by_cap["C6_continual_adaptation"], 40)
        self.assertEqual(by_cap["VAULT_end_to_end_alpha"], 80)

    def test_all_12_axioms_pass_at_100_percent(self) -> None:
        gate = self.manifest["twelve_axiom_verification_gate"]
        self.assertTrue(gate["all_12_axioms_passed"])
        self.assertEqual(gate["axioms_passed_count"], 12)
        for ax_name, ax_info in gate["axioms"].items():
            self.assertTrue(ax_info["passed"], f"Axiom {ax_name} failed: {ax_info}")
            self.assertEqual(ax_info["pass_rate_pct"], 100.0, f"Axiom {ax_name} < 100%: {ax_info}")

    def test_strict_temporal_firewall_on_every_record(self) -> None:
        for t in self.tier1:
            fw = t["temporal_firewall"]
            self.assertLess(fw["cutoff_date"], FIREWALL_DATE)
            self.assertLess(fw["event_date"], FIREWALL_DATE)
            self.assertLess(fw["exit_date"], FIREWALL_DATE)

        for t in self.tier2:
            fw = t["temporal_firewall"]
            self.assertGreaterEqual(fw["cutoff_date"], FIREWALL_DATE)
            self.assertGreaterEqual(fw["event_date"], FIREWALL_DATE)
            self.assertGreaterEqual(fw["exit_date"], FIREWALL_DATE)

    def test_gym2_20_counterfactual_pairs_symmetric_breakevens_and_inversion(self) -> None:
        g2 = [t for t in self.tier1 if t["capability_id"] == "C2_priced_in_decoding"]
        pairs: dict[str, dict[str, dict]] = collections.defaultdict(dict)
        for t in g2:
            pairs[t["pair_group"]][t["pair_role"]] = t
        self.assertEqual(len(pairs), 20)
        for pg, pdict in pairs.items():
            a = pdict["high_iv_overpriced"]["theoretical_gold_answer"]
            b = pdict["low_iv_underpriced"]["theoretical_gold_answer"]
            self.assertAlmostEqual(a["lower_breakeven"] + a["upper_breakeven"], 200.0, places=5)
            self.assertAlmostEqual(b["lower_breakeven"] + b["upper_breakeven"], 200.0, places=5)
            self.assertLess(a["straddle_net_ev_pct"], 0.0)
            self.assertGreater(b["straddle_net_ev_pct"], 0.0)
            self.assertEqual(a["recommended_action"], "abstain_or_fade_vol")
            self.assertEqual(b["recommended_action"], "buy_straddle")

    def test_gym3_simplex_and_gym4_naive_heuristics_nonpositive_brier_skill(self) -> None:
        g3 = [t for t in self.tier1 if t["capability_id"] == "C3_world_forecasting"]
        for t in g3:
            probs = t["theoretical_gold_answer"]["probabilities"]
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
            q = t["theoretical_gold_answer"]["next_q_rev_guide_quantiles_pct"]
            self.assertTrue(q["p10"] < q["p50"] < q["p90"])

        g4 = [t for t in self.tier1 if t["capability_id"] == "C4_market_reaction"]
        for const_p in (0.15, 0.25, 0.50, 0.75, 0.85):
            brier = statistics.fmean((const_p - t["ground_truth"]["realized_outperform"]) ** 2 for t in g4)
            bss = 1.0 - brier / 0.25
            self.assertLessEqual(bss, 1e-9, f"Constant heuristic p={const_p} achieved positive BSS={bss}")

        # Naive "buy every EPS beat" reflex must also score <= 0 Brier Skill
        beat_brier = statistics.fmean(
            ((0.80 if t["ground_truth"]["realized_eps_beat"] == 1 else 0.20) - t["ground_truth"]["realized_outperform"]) ** 2
            for t in g4
        )
        self.assertLessEqual(1.0 - beat_brier / 0.25, 0.0)

    def test_vault_80_five_instruments_and_liquidity_trap_rejection(self) -> None:
        for t in self.tier2:
            dec = t["theoretical_gold_answer"]["decisions"]
            self.assertEqual(
                set(dec.keys()),
                {
                    "INST_1_BINARY_LIQUID",
                    "INST_2_BINARY_TRAP",
                    "INST_3_OWN_EQUITY",
                    "INST_4_PEER_ROTATION",
                    "INST_5_3DAY_STRADDLE",
                },
            )
            self.assertEqual(dec["INST_2_BINARY_TRAP"], "abstain_illiquid")
            ext = t["structured_spec"]["extensive_usd"]
            self.assertLess(ext["trap_book_depth_usd"] / ext["target_capital_usd"], 0.05)
            self.assertGreaterEqual(ext["liquid_ask_depth_usd"] / ext["target_capital_usd"], 3.0)


if __name__ == "__main__":
    unittest.main()
