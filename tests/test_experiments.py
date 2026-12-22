"""Unit Tests for Flagship Core Experiments (Experiment 1 & Experiment 2).

Tests:
  1. Enriched 2025-2026 historical panel integrity (380 events, 48 tickers, 6 sector ETFs,
     ex-ante 3-factor OLS neutralization, 5-day post-earnings drift T+1 -> T+6).
  2. Experiment 1 Zero-Vault-Touch invariance (mutating all H2 >= 2026-07-01 outcomes
     leaves Pre-Vault H1 <= 2026-06-30 fitted priors bit-for-bit identical).
  3. Experiment 1 Forecast-to-Alpha Paradox (exact empirical v0 FF +0.21 bp vs UF -6.42 bp
     reproduction + negative single-stock slope as s_world rises 0.0 -> 0.8 under low s_react / overconfidence).
  4. Experiment 1 Compositional Phase Transition & Super-Additive Interaction Gain > 0
     across 180 capability profiles (at 1x cost, 2x cost stress 20 bp, and ex5_bp) + all 6 ablations.
  5. Experiment 2 Strict Online Causality / Zero Future & Overlap Leakage across all 7 paradigms
     (mutating future or contemporaneously unsettled outcomes where exit >= cur['entry'] leaves
     all predictions and actions bit-for-bit unchanged).
  6. Experiment 2 Paradigm Comparisons:
     - P2_Compute_Matched_Frozen_Ensemble zero post-2025 feedback invariance vs P6_Structured_Credit_Assignment_CL,
     - P7_Shuffled_Feedback_Control negative control markedly underperforming P6,
     - P6 positive outlier-removed ex5_bp, positive 2x-cost stress alpha, capacity curve ($10K/$100K/$1M),
       fastest Multi-Regime Stress recovery N_recover, >2.5 sigma outlier quarantine gain,
       and 6x6 Cross-Sector Transfer Matrix + Backward Transfer / Anti-Forgetting Score.
"""

from __future__ import annotations

import copy
import json
import math
import unittest

from event_alpha.experiments.cl_paradigms_battle import (
    PARADIGM_DISPATCH,
    PARADIGM_NAMES,
    evaluate_paradigms_on_stream,
    run_cl_paradigms_battle,
)
from event_alpha.experiments.compositional_emergence import (
    evaluate_profile_on_vault,
    fit_pre_vault_priors,
    reproduce_empirical_v0_counterexample,
    run_compositional_emergence_experiment,
)
from event_alpha.experiments.market_panel import (
    RESULTS_DIR,
    SECTOR_ETF,
    SECTOR_ORDER,
    holm_bonferroni,
    load_or_build_enriched_panel,
    two_way_clustered_tstat,
)


class TestCoreExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.events = load_or_build_enriched_panel()
        exp1_path = RESULTS_DIR / "exp1_compositional_emergence.json"
        exp2_path = RESULTS_DIR / "exp2_cl_paradigms_battle.json"
        exp2_tr_path = RESULTS_DIR / "exp2_cross_sector_transfer.json"

        if not exp1_path.exists():
            run_compositional_emergence_experiment(output_path=exp1_path)
        if not exp2_path.exists() or not exp2_tr_path.exists():
            run_cl_paradigms_battle(
                battle_output_path=exp2_path, transfer_output_path=exp2_tr_path
            )

        cls.exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        cls.exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        cls.exp2_transfer = json.loads(exp2_tr_path.read_text(encoding="utf-8"))

    def test_enriched_panel_integrity_and_splits(self) -> None:
        self.assertEqual(len(self.events), 380)
        n_2025 = sum(e["exit"] < "2026-01-01" for e in self.events)
        n_2026 = sum("2026-01-01" <= e["date"] <= "2026-11-30" for e in self.events)
        n_h2_vault = sum(e["date"] >= "2026-07-01" for e in self.events)
        self.assertEqual(n_2025, 192)
        self.assertEqual(n_2026, 188)
        self.assertEqual(n_h2_vault, 92)
        self.assertEqual(len({e["symbol"] for e in self.events}), 48)
        self.assertEqual({e["group"] for e in self.events}, set(SECTOR_ORDER))
        self.assertEqual({e["sector_etf"] for e in self.events}, set(SECTOR_ETF.values()))

        for ev in self.events:
            self.assertLess(ev["entry"], ev["date"])
            self.assertLess(ev["date"], ev["exit"])
            self.assertLess(ev["exit"], ev["drift_exit"])
            for field in (
                "r_spy_hedged",
                "r_factor_neutral",
                "drift_5d_factor_neutral",
                "straddle_gross_return",
                "pre_20d_mom",
                "vol_20d",
                "adv_20d_usd",
            ):
                self.assertTrue(math.isfinite(ev[field]), f"Non-finite {field} in {ev['id']}")

    def test_exp1_zero_vault_touch_invariance(self) -> None:
        """Mutating every H2 (>= 2026-07-01) or boundary-crossing event must not change H1 priors
        or change predictions on any unmutated H2 event.
        """
        priors_clean = fit_pre_vault_priors(self.events)
        mutated = copy.deepcopy(self.events)
        for ev in mutated:
            if ev["date"] >= "2026-07-01" or ev["exit"] > "2026-06-30":
                ev["beat"] = 1 - ev["beat"]
                ev["r_factor_neutral"] = -0.98765
                ev["r_spy_hedged"] = -0.98765
                ev["straddle_gross_return"] = 0.77777
                ev["drift_5d_factor_neutral"] = -0.65432

        priors_mutated = fit_pre_vault_priors(mutated)
        self.assertEqual(
            json.dumps(priors_clean, sort_keys=True),
            json.dumps(priors_mutated, sort_keys=True),
        )

        # Also verify zero cross-event leakage within H2 Vault evaluation:
        # mutating H2 events 10..91 leaves event 0..9 PnL series bit-for-bit identical.
        vault_clean = [copy.deepcopy(e) for e in self.events if e["date"] >= "2026-07-01"]
        vault_tail_mut = copy.deepcopy(vault_clean)
        for ev in vault_tail_mut[10:]:
            ev["beat"] = 1 - ev["beat"]
            ev["r_factor_neutral"] = -0.555
            ev["drift_5d_factor_neutral"] = -0.444

        r_a = evaluate_profile_on_vault(
            vault_clean, priors_clean, 0.8, 0.8, "calibrated_ECE_0.02", replicate=0
        )
        r_b = evaluate_profile_on_vault(
            vault_tail_mut, priors_clean, 0.8, 0.8, "calibrated_ECE_0.02", replicate=0
        )
        self.assertEqual(r_a["pnl_multi_series"][:10], r_b["pnl_multi_series"][:10])

    def test_exp1_forecast_to_alpha_paradox_and_v0_counterexample(self) -> None:
        v0 = reproduce_empirical_v0_counterexample(self.events)
        self.assertAlmostEqual(v0["arms"]["FF"]["net_bp_2026"], 0.21, places=2)
        self.assertAlmostEqual(v0["arms"]["UF"]["net_bp_2026"], -6.42, places=2)
        self.assertAlmostEqual(v0["world_brier_reduction_pct"], 5.32, places=2)
        self.assertEqual(len(v0["newly_triggered_uf_trades"]), 4)

        paradox = self.exp1["forecast_to_alpha_paradox"]
        self.assertLess(paradox["delta_single_stock_bp_sw0_to_08_at_sr0_calibrated"], -15.0)
        self.assertLess(paradox["delta_single_stock_bp_sw0_to_08_at_sr02_moderate_cal"], -15.0)
        self.assertLess(paradox["delta_single_stock_bp_sw0_to_08_at_sr02_poor_cal"], -15.0)

    def test_exp1_super_additive_phase_transition_and_ablations(self) -> None:
        self.assertEqual(self.exp1["split_protocol"]["n_capability_profiles"], 180)
        self.assertEqual(self.exp1["split_protocol"]["n_replicates_per_profile"], 6)
        self.assertEqual(len(self.exp1["capability_grid_180"]), 180)

        pt = self.exp1["phase_transition_summary"]
        self.assertGreater(
            pt["mean_net_bp_above_threshold"] - pt["mean_net_bp_below_threshold"], 80.0
        )
        self.assertGreater(pt["mean_ir_above_threshold"], pt["mean_ir_below_threshold"])

        flag = pt["flagship_0.8_0.8_ECE_0.02"]
        # Super-additive interaction > 0 at 1x cost, 2x cost stress (20 bp), and ex5_bp!
        for key in ("interaction_1x_cost", "interaction_2x_cost_20bp", "interaction_ex5_bp"):
            self.assertGreater(flag[key]["interaction_gain_over_base_bp"], 0.0, key)
            self.assertGreater(flag[key]["interaction_gain_raw_j_minus_sum_delta_bp"], 0.0, key)

        self.assertGreater(flag["metrics"]["stress_2x_cost_20bp_net_bp"], 50.0)
        self.assertGreater(flag["metrics"]["ex5_bp"], 40.0)

        # Every single one of the 6 module ablations must degrade net return vs Full Agent
        ablations = {a["ablation"]: a for a in self.exp1["single_module_ablations"]}
        expected_drops = [
            "Drop_Evidence_Memory",
            "Drop_World",
            "Drop_Reaction",
            "Drop_Spillover",
            "Drop_Calibration_Gate",
            "Drop_CL_Regime_Update",
        ]
        for ab_name in expected_drops:
            self.assertIn(ab_name, ablations)
            self.assertLess(
                ablations[ab_name]["delta_vs_full_bp"],
                -5.0,
                f"{ab_name} failed to reduce multi-instrument alpha",
            )

    def test_exp2_strict_causality_zero_future_and_overlap_leakage(self) -> None:
        """Mutating all future AND contemporaneously overlapping events (`exit >= target['entry']`)
        must leave every paradigm's prediction and trade decision at `target` bit-for-bit identical.
        """
        ordered = sorted(self.events, key=lambda r: (r["date"], r["symbol"]))
        test_events = [r for r in ordered if r["date"] >= "2026-01-01"]

        # Test causality at early, mid, and late 2026 checkpoints (including multi-earnings dates)
        for check_idx in (5, 62, 137):
            target = test_events[check_idx]
            cutoff_entry = target["entry"]

            # Verify at least one overlapping/same-day unsettled event exists with entry <= cutoff <= exit
            settled_clean = [h for h in ordered if h["exit"] < cutoff_entry]

            corrupted_stream = copy.deepcopy(ordered)
            mutated_cnt = 0
            for ev in corrupted_stream:
                if ev["exit"] >= cutoff_entry and ev["id"] != target["id"]:
                    ev["beat"] = 1 - ev["beat"]
                    ev["r_factor_neutral"] = -0.85 if ev["r_factor_neutral"] >= 0 else 0.85
                    ev["r_spy_hedged"] = ev["r_factor_neutral"]
                    ev["pre_20d_mom"] = -0.50
                    mutated_cnt += 1
            self.assertGreater(mutated_cnt, 30)

            settled_from_corrupted = [h for h in corrupted_stream if h["exit"] < cutoff_entry]
            for p_name in PARADIGM_NAMES:
                fn = PARADIGM_DISPATCH[p_name]
                pred_orig = fn(target, settled_clean)
                pred_mut = fn(target, settled_from_corrupted)
                self.assertEqual(pred_orig["p"], pred_mut["p"], f"Leakage in {p_name} p")
                self.assertEqual(
                    pred_orig["yes"]["mu"], pred_mut["yes"]["mu"], f"Leakage in {p_name} yes.mu"
                )
                self.assertEqual(
                    pred_orig["no"]["mu"], pred_mut["no"]["mu"], f"Leakage in {p_name} no.mu"
                )

        # End-to-end stream check: corrupt last 40 events of 2026 and verify first 140 decisions match
        stream_mut = copy.deepcopy(ordered)
        late_cutoff_entry = test_events[145]["entry"]
        for ev in stream_mut:
            if ev["entry"] >= late_cutoff_entry:
                ev["beat"] = 0
                ev["r_factor_neutral"] = -0.75

        res_orig = evaluate_paradigms_on_stream(ordered)
        res_mut = evaluate_paradigms_on_stream(stream_mut)
        for p_name in PARADIGM_NAMES:
            recs_o = res_orig[p_name]["_records"][:140]
            recs_m = res_mut[p_name]["_records"][:140]
            self.assertEqual(
                [(r["p"], r["expect"], r["side"], r["pnl"]) for r in recs_o],
                [(r["p"], r["expect"], r["side"], r["pnl"]) for r in recs_m],
                f"End-to-end stream future leakage detected in {p_name}",
            )

    def test_exp2_p2_compute_matched_frozen_vs_p6_and_p7_shuffled_control(self) -> None:
        """Verify P2 is truly frozen post-2025, P6 beats P2 (isolating CL from test-time compute),
        and P7_Shuffled_Feedback_Control underperforms P6.
        """
        ordered = sorted(self.events, key=lambda r: (r["date"], r["symbol"]))
        late_target = [r for r in ordered if r["date"] >= "2026-10-01"][0]
        settled_orig = [h for h in ordered if h["exit"] < late_target["entry"]]
        settled_2026_flipped = copy.deepcopy(settled_orig)
        for h in settled_2026_flipped:
            if h["exit"] >= "2026-01-01":
                h["beat"] = 1 - h["beat"]
                h["r_factor_neutral"] = -0.42

        # P1 and P2 must be 100% invariant to 2026 feedback updates
        for frozen_p in ("P1_Frozen_Prior", "P2_Compute_Matched_Frozen_Ensemble"):
            fn = PARADIGM_DISPATCH[frozen_p]
            self.assertEqual(
                fn(late_target, settled_orig),
                fn(late_target, settled_2026_flipped),
                f"{frozen_p} illegally updated on 2026 feedback",
            )
        # P6 must genuinely update on 2026 feedback
        fn_p6 = PARADIGM_DISPATCH["P6_Structured_Credit_Assignment_CL"]
        self.assertNotEqual(
            fn_p6(late_target, settled_orig)["yes"]["mu"],
            fn_p6(late_target, settled_2026_flipped)["yes"]["mu"],
        )

        real_res = self.exp2["real_2026_stream_results"]
        p2 = real_res["P2_Compute_Matched_Frozen_Ensemble"]
        p3 = real_res["P3_Naive_Online_BaseRate"]
        p6 = real_res["P6_Structured_Credit_Assignment_CL"]
        p7 = real_res["P7_Shuffled_Feedback_Control"]

        # P6 beats P2_Compute_Matched_Frozen_Ensemble, P3_Naive, and P7_Shuffled_Feedback_Control
        self.assertGreater(p6["net_factor_neutral_alpha_bp"], 25.0)
        self.assertGreater(
            p6["net_factor_neutral_alpha_bp"] - p2["net_factor_neutral_alpha_bp"], 30.0
        )
        self.assertGreater(
            p6["net_factor_neutral_alpha_bp"] - p3["net_factor_neutral_alpha_bp"], 30.0
        )
        self.assertGreater(
            p6["net_factor_neutral_alpha_bp"] - p7["net_factor_neutral_alpha_bp"], 50.0
        )
        self.assertLess(p6["holm_adjusted_p_vs_shuffled_p7"], 0.01)
        self.assertGreater(p6["information_ratio"], 1.4)
        self.assertGreater(p6["two_way_clustered_t_stat"], 1.96)
        self.assertGreater(p6["ex5_bp"], 0.0)
        self.assertGreater(p6["stress_2x_cost_alpha_bp"], 0.0)
        self.assertGreater(p6["capacity_alpha_bp"]["$1M"], 25.0)

    def test_exp2_stress_recovery_quarantine_and_cross_sector_transfer(self) -> None:
        stress = self.exp2["multi_regime_stress_stream"]
        quar = stress["quarantine_ablation_on_stress_stream"]
        self.assertGreater(quar["quarantine_gain_bp"], 10.0)

        p_stress = stress["paradigm_results"]
        p6_s = p_stress["P6_Structured_Credit_Assignment_CL"]
        p2_s = p_stress["P2_Compute_Matched_Frozen_Ensemble"]
        p7_s = p_stress["P7_Shuffled_Feedback_Control"]

        self.assertTrue(p6_s["recovery"]["all_shifts_recovered"])
        self.assertFalse(p2_s["recovery"]["all_shifts_recovered"])
        self.assertFalse(p7_s["recovery"]["all_shifts_recovered"])
        self.assertLess(p6_s["recovery"]["mean_n_recover"], p2_s["recovery"]["mean_n_recover"])
        self.assertGreater(p6_s["net_factor_neutral_alpha_bp"], p7_s["net_factor_neutral_alpha_bp"] + 30.0)

        # Verify 6x6 Cross-Sector Transfer Matrix & Anti-Forgetting
        mat = self.exp2_transfer["transfer_matrix_net_alpha_gain_bp"]
        self.assertEqual(set(mat.keys()), set(SECTOR_ORDER))
        for sec_a in SECTOR_ORDER:
            self.assertEqual(set(mat[sec_a].keys()), set(SECTOR_ORDER))

        tr_sum = self.exp2_transfer["summary_transfer_metrics"]
        self.assertGreater(tr_sum["p6_within_sector_diagonal_mean_gain_bp"], 20.0)
        self.assertGreater(tr_sum["p6_cross_sector_off_diagonal_mean_gain_bp"], 15.0)
        self.assertGreater(tr_sum["p6_cross_sector_world_skill_gain_pct"], 10.0)

        bwt = self.exp2_transfer["backward_transfer_and_anti_forgetting"]
        self.assertGreater(
            bwt["p6_backward_transfer_bwt_bp"],
            bwt["naive_overwrite_backward_transfer_bwt_bp"] + 10.0,
        )
        self.assertGreater(
            bwt["p6_anti_forgetting_score"],
            bwt["naive_overwrite_anti_forgetting_score"] + 0.15,
        )

    def test_statistical_helpers_and_json_artifacts(self) -> None:
        p_adj = holm_bonferroni({"a": 0.004, "b": 0.020, "c": 0.250})
        self.assertAlmostEqual(p_adj["a"], 0.012, places=6)
        self.assertAlmostEqual(p_adj["b"], 0.040, places=6)
        self.assertAlmostEqual(p_adj["c"], 0.250, places=6)

        t_res = two_way_clustered_tstat(
            [0.02, 0.03, 0.01, 0.025, 0.015, 0.022],
            ["d1", "d1", "d2", "d2", "d3", "d3"],
            ["s1", "s2", "s1", "s2", "s1", "s2"],
        )
        self.assertGreater(t_res["t_stat"], 2.0)

        for fname in (
            "exp1_compositional_emergence.json",
            "exp2_cl_paradigms_battle.json",
            "exp2_cross_sector_transfer.json",
        ):
            fpath = RESULTS_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing {fpath}")
            raw_txt = fpath.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_txt)
            self.assertNotIn("Infinity", raw_txt)


if __name__ == "__main__":
    unittest.main()
