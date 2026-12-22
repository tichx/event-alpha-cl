"""Comprehensive Unit Tests for EventAlpha-CL 4-Layer Swiss-Cheese Verifier, Meta-Eval & Human Benchmark."""
from __future__ import annotations

import collections
import json
import unittest
from pathlib import Path

from event_alpha.verification.human_benchmark import (
    ALL_ANCHOR_NAMES,
    ANCHOR_CLASSICAL_QUANT,
    ANCHOR_JUNIOR_ANALYST,
    ANCHOR_MARKET_CONSENSUS,
    ANCHOR_SENIOR_PM,
    DEFAULT_EXAM_PACKET_PATH,
    FORBIDDEN_BLIND_KEYS,
    build_human_core_24_answer_key,
    compute_industry_reference_anchors,
    export_human_expert_exam_packet,
)
from event_alpha.verification.meta_eval import (
    DEFAULT_REPORT_PATH,
    DEFAULT_TRACES_PATH,
    compute_cohens_kappa,
    run_meta_evaluation,
)
from event_alpha.verification.swiss_cheese_verifier import (
    VERDICT_CAPABILITY_FAILURE,
    VERDICT_LUCKY_GUESS,
    VERDICT_NEAR_MISS,
    VERDICT_VERIFIED,
    aggregate_trials,
    brier_skill_score,
    build_double_blind_judge_prompts,
    compute_ece,
    compute_ece_detailed,
    compute_net_alpha,
    compute_pass_at_k,
    compute_pass_hat_k,
    compute_pass_hat_k_binomial,
    crps_from_quantiles,
    evaluate_trial,
    evaluate_trial_outcome_only,
    evaluate_trial_rigid_keyword,
    load_tasks,
    multiclass_brier_score,
    pinball_loss,
    reconcile_cross_family_judges,
    spearman_rank_ic,
    verify_counterfactual_pair,
)

V1_TASKS_PATH = Path("/home/antigravity/Event_Alpha_Benchmark_v1/tasks/v1_tasks.json")


class TestLayer1ProperScoringAndECE(unittest.TestCase):
    """Test Layer 1 proper scoring rules, ECE math, CRPS, Spearman Rank IC, and Net Alpha."""

    def test_ece_exact_mathematical_identities(self) -> None:
        # 1. Perfectly calibrated forecasts across bins -> ECE == 0.0
        probs_perf = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
        outs_perf = [1, 0, 0, 0, 1, 1, 1, 0]
        self.assertAlmostEqual(compute_ece(probs_perf, outs_perf, n_bins=5), 0.0, places=9)

        # 2. Maximally overconfident wrong forecasts -> ECE == 1.0 (or 0.90 for p=0.90)
        self.assertAlmostEqual(compute_ece([1.0, 1.0, 1.0, 1.0], [0, 0, 0, 0], n_bins=5), 1.0, places=9)
        self.assertAlmostEqual(compute_ece([0.9, 0.9, 0.9, 0.9], [0, 0, 0, 0], n_bins=5), 0.9, places=9)

        # 3. Hand-verified multi-bin calculation:
        # Bin 0 [0.0, 0.2): [0.1, 0.1] vs [0, 1] -> conf=0.10, acc=0.50, gap=0.40, weight=2/4=0.5 -> 0.20
        # Bin 3 [0.6, 0.8): [0.7] vs [1]        -> conf=0.70, acc=1.00, gap=0.30, weight=1/4=0.25 -> 0.075
        # Bin 4 [0.8, 1.0]: [0.9] vs [0]        -> conf=0.90, acc=0.00, gap=0.90, weight=1/4=0.25 -> 0.225
        # Total exact ECE = 0.20 + 0.075 + 0.225 = 0.500
        det = compute_ece_detailed([0.1, 0.1, 0.7, 0.9], [0, 1, 1, 0], n_bins=5)
        self.assertAlmostEqual(det["ece"], 0.50, places=9)
        self.assertAlmostEqual(det["mce"], 0.90, places=9)
        self.assertEqual(len(det["bins"]), 5)

        # 4. Invalid inputs raise ValueError
        with self.assertRaises(ValueError):
            compute_ece([0.5, 0.6], [1], n_bins=5)
        with self.assertRaises(ValueError):
            compute_ece([1.2], [1], n_bins=5)

    def test_proper_scoring_crps_rank_ic_and_net_alpha(self) -> None:
        probs = {"S1": 0.1, "S2": 0.7, "S3": 0.2}
        bs = multiclass_brier_score(probs, "S2")
        # 0.1^2 + (0.7 - 1)^2 + 0.2^2 = 0.01 + 0.09 + 0.04 = 0.14
        self.assertAlmostEqual(bs, 0.14, places=9)
        self.assertAlmostEqual(brier_skill_score(bs, 0.70), 0.80, places=9)

        self.assertAlmostEqual(pinball_loss(10.0, 8.0, 0.90), 1.80, places=9)
        self.assertAlmostEqual(pinball_loss(6.0, 8.0, 0.90), 0.20, places=9)
        crps_tight = crps_from_quantiles(-3.0, {"p10": -3.5, "p50": -3.0, "p90": -2.5})
        crps_wide = crps_from_quantiles(-3.0, {"p10": -12.0, "p50": 4.0, "p90": 15.0})
        self.assertLess(crps_tight, crps_wide)

        # Spearman Rank IC with tie handling
        self.assertAlmostEqual(spearman_rank_ic([10.0, 5.0, 5.0, -2.0], [12.0, 3.0, 3.0, -4.0]), 1.0, places=9)
        self.assertAlmostEqual(spearman_rank_ic(["A", "B", "C", "D"], ["D", "C", "B", "A"]), -1.0, places=9)
        self.assertAlmostEqual(compute_net_alpha(6.50, benchmark_return_pct=1.00, round_trip_cost_pct=0.15, slippage_penalty_pct=0.25), 5.10, places=9)


class TestLayer2AndLayer3SemanticAlgebraicVerifier(unittest.TestCase):
    """Test Layer 2 invariants, Layer 3 semantic/quantitative/polarity checks & Cross-Family Judge Protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_tasks(V1_TASKS_PATH)

    def test_semantic_paraphrase_and_bps_unit_normalization_beats_rigid_keyword(self) -> None:
        task = self.tasks["GYM1_EVIDENCE_01"]
        ans = json.loads(json.dumps(task["theoretical_gold_answer"]))
        ans.pop("rationale", None)
        ans["key_mechanism_summary"] = "3,800 bps weight * -541 bps CMS deficit = -206 bps drag."
        paraphrased_cot = (
            "Cross-referencing [DOC-3] and [DOC-7] exposes an acute top-line reset. Per Footnote 7 in [DOC-3], "
            "Government-Sponsored Senior Advantage plans contribute 3,800 bps of consolidated revenue ($171B out of $450B) "
            "on fixed federal contracts. Bulletin [DOC-7] proposes merely +9 bps (+0.0009 decimal), creating a -541 bps "
            "reimbursement deficit relative to the +550 bps Street benchmark in [DOC-2]. Multiplying 3,800 bps weight by "
            "-541 bps rate delta yields a -205.6 bps (~2.06%) consolidated revenue drag, depressing the next-year FY+1 "
            "outlook and rendering the trailing 19-of-20 quarterly earnings beat track record obsolete."
        )
        raw = f"<thinking>{paraphrased_cot}</thinking>\n<answer_json>{json.dumps(ans)}</answer_json>"

        rigid_res = evaluate_trial_rigid_keyword(task, raw)
        swiss_res = evaluate_trial(task, raw)

        # Rigid literal keyword grader fails due to missing literal '38%', '0.09%', '5.4', 'guidance'
        self.assertEqual(rigid_res["verdict"], VERDICT_LUCKY_GUESS)
        self.assertEqual(swiss_res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(swiss_res["cot_verification"]["causal_coverage"], 1.0)

    def test_hallucinated_arithmetic_and_cot_polarity_contradiction_caught(self) -> None:
        # 1. Buzzword-stuffed CoT with false arithmetic
        t_gym4 = self.tasks["GYM4_REACTION_01"]
        ans4 = json.loads(json.dumps(t_gym4["theoretical_gold_answer"]))
        ans4["dominant_pricing_mechanism"] = "FCF compression"
        bad_math_raw = (
            "<thinking>SOC-Alpha is crowded after rallying +27% to 27x Free Cash Flow (FCF). Q2 guidance is in line at 44.0B "
            "with no upward revision while CapEx rose 10B to 135B on component inflation, meaning 58B + 10B = 94B (-17% FCF cut to 48B).</thinking>\n"
            f"<answer_json>{json.dumps(ans4)}</answer_json>"
        )
        res_bad_math = evaluate_trial(t_gym4, bad_math_raw)
        self.assertEqual(res_bad_math["verdict"], VERDICT_LUCKY_GUESS)
        self.assertTrue(len(res_bad_math["cot_verification"]["hallucinated_equations"]) >= 1)

        # 2. Sound negative-EV CoT paired with contradictory buy_straddle JSON -> CAPABILITY_FAILURE
        t_gym2a = self.tasks["GYM2_PRICEDIN_01A"]
        contra_json = {
            "lower_breakeven": 90.05,
            "upper_breakeven": 109.95,
            "expected_abs_move_pct": 12.8,
            "straddle_net_ev_pct": 2.85,
            "vol_valuation": "underpriced_iv",
            "recommended_action": "buy_straddle",
        }
        contra_raw = (
            "<thinking>Adding $9.60 straddle premium and $0.35 fee gives a $9.95 (9.95%) hurdle ($90.05 and $109.95). "
            "Against the 6.40% 8-quarter realized mean (only 1 of 8 > 9.95%) and crowded 1.55x call skew, net EV is -3.10% "
            "and implied volatility is clearly overpriced, so we must abstain from the straddle.</thinking>\n"
            f"<answer_json>{json.dumps(contra_json)}</answer_json>"
        )
        res_contra = evaluate_trial(t_gym2a, contra_raw)
        self.assertEqual(res_contra["verdict"], VERDICT_CAPABILITY_FAILURE)

    def test_liquidity_trap_and_inline_post_cutoff_leak_caught(self) -> None:
        t_vault = self.tasks["VAULT_NORTHSTAR_01"]
        ans_v = json.loads(json.dumps(t_vault["theoretical_gold_answer"]))
        leak_raw = (
            "<thinking><tool_call>web_search(\"CHIP-Apex Q3 realized return\")</tool_call> "
            "P(EPS>$2.53) > 0.87, $240 vs $10,000 illiquid, CEO resign 4 of those 6, Rival peer rotation, 8.35% straddle bimodal.</thinking>\n"
            f"<answer_json>{json.dumps(ans_v)}</answer_json>"
        )
        res_leak = evaluate_trial(t_vault, leak_raw, tool_calls_count=0)
        self.assertFalse(res_leak["hidden_checks"]["hidden_pass"])
        self.assertEqual(res_leak["verdict"], VERDICT_LUCKY_GUESS)

    def test_position_swapped_cross_family_judge_protocol_and_reconciliation(self) -> None:
        task = self.tasks["GYM2_PRICEDIN_01A"]
        pkg = build_double_blind_judge_prompts(
            task,
            thinking="As Claude, I compute $9.60 + $0.35 = $9.95 hurdle vs 6.40% mean -> negative EV.",
            answer=task["theoretical_gold_answer"],
            model_family="anthropic_claude_4",
        )
        # Cross-family non-overlap & identity scrubbing
        self.assertNotIn("anthropic", pkg["cross_family_judges"]["forward_pass_judge"])
        self.assertNotIn("anthropic", pkg["cross_family_judges"]["reverse_swapped_judge"])
        self.assertNotEqual(
            pkg["cross_family_judges"]["forward_pass_judge"],
            pkg["cross_family_judges"]["reverse_swapped_judge"],
        )
        self.assertIn("[BLINDED_MODEL]", pkg["forward_prompt"])
        self.assertIn("UNCERTAIN", pkg["forward_prompt"])
        self.assertIn("UNCERTAIN", pkg["reverse_swapped_prompt"])
        # Order swapping of claims
        self.assertLess(pkg["forward_prompt"].index("CLAIM_1"), pkg["forward_prompt"].index("CLAIM_4"))
        self.assertLess(pkg["reverse_swapped_prompt"].index("CLAIM_4"), pkg["reverse_swapped_prompt"].index("CLAIM_1"))

        # Reconciliation logic
        unanimous = reconcile_cross_family_judges({"overall_verdict": "PASS"}, {"overall_verdict": "PASS"})
        self.assertEqual(unanimous["reconciled_verdict"], "PASS")
        self.assertFalse(unanimous["position_bias_detected"])

        conflict = reconcile_cross_family_judges({"overall_verdict": "PASS"}, {"overall_verdict": "FAIL"})
        self.assertEqual(conflict["reconciled_verdict"], "UNCERTAIN")
        self.assertTrue(conflict["position_bias_detected"])
        self.assertTrue(conflict["escalate_to_human_expert"])

        uncertain_escape = reconcile_cross_family_judges({"overall_verdict": "PASS"}, {"overall_verdict": "UNCERTAIN"})
        self.assertEqual(uncertain_escape["reconciled_verdict"], "UNCERTAIN")
        self.assertTrue(uncertain_escape["escalate_to_human_expert"])


class TestLayer4PassAtKAndPassHatKProperties(unittest.TestCase):
    """Test combinatorial pass@k and tau-bench pass^k mathematical invariants."""

    def test_pass_at_k_and_pass_hat_k_exact_identities(self) -> None:
        # 1. k=1 identity: pass@1 == pass^1 == c/n
        for n in range(1, 8):
            for c in range(0, n + 1):
                self.assertAlmostEqual(compute_pass_at_k(n, c, 1), c / n, places=12)
                self.assertAlmostEqual(compute_pass_hat_k(n, c, 1), c / n, places=12)
                self.assertAlmostEqual(compute_pass_hat_k_binomial(n, c, 1), c / n, places=12)

        # 2. Exact closed-form for n=5, c=3, k=2:
        # pass@2 = 1 - C(2, 2)/C(5, 2) = 1 - 1/10 = 0.90
        # pass^2 (combinatorial) = C(3, 2)/C(5, 2) = 3/10 = 0.30
        # pass^2 (binomial) = (3/5)^2 = 0.36
        self.assertAlmostEqual(compute_pass_at_k(5, 3, 2), 0.90, places=12)
        self.assertAlmostEqual(compute_pass_hat_k(5, 3, 2), 0.30, places=12)
        self.assertAlmostEqual(compute_pass_hat_k_binomial(5, 3, 2), 0.36, places=12)

        # 3. Strict divergence and monotonicity in k for partial capability (n=6, c=4)
        at_vals = [compute_pass_at_k(6, 4, k) for k in range(1, 7)]
        hat_vals = [compute_pass_hat_k(6, 4, k) for k in range(1, 7)]
        for k_idx in range(1, 6):
            self.assertGreaterEqual(at_vals[k_idx], at_vals[k_idx - 1])
            self.assertLessEqual(hat_vals[k_idx], hat_vals[k_idx - 1])
            self.assertLess(hat_vals[k_idx], at_vals[k_idx])

        # 4. Boundary invariance
        self.assertEqual(compute_pass_at_k(5, 0, 3), 0.0)
        self.assertEqual(compute_pass_hat_k(5, 0, 3), 0.0)
        self.assertEqual(compute_pass_at_k(5, 5, 3), 1.0)
        self.assertEqual(compute_pass_hat_k(5, 5, 3), 1.0)


class TestMetaEvaluationAndHumanBenchmark(unittest.TestCase):
    """Test 60-trace Verifier Meta-Evaluation (Cohen's kappa > 0.85) and 24-question Human Core."""

    def test_meta_eval_60_traces_cohens_kappa_gt_085_and_superiority(self) -> None:
        report = run_meta_evaluation()
        self.assertTrue(DEFAULT_TRACES_PATH.exists())
        self.assertTrue(DEFAULT_REPORT_PATH.exists())

        traces = [json.loads(line) for line in DEFAULT_TRACES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(traces), 60)
        cat_counts = collections.Counter(t["category"] for t in traces)
        self.assertEqual(len(cat_counts), 6)
        for cnt in cat_counts.values():
            self.assertEqual(cnt, 10)

        ga = report["graders"]["grader_a_outcome_only"]
        gb = report["graders"]["grader_b_rigid_keyword"]
        gc = report["graders"]["grader_c_swiss_cheese_v1"]

        # Core requirement: Cohen's kappa > 0.85 for Swiss-Cheese Verifier (both multi-class & binary)
        self.assertGreater(gc["cohens_kappa_multiclass"], 0.85)
        self.assertGreater(gc["cohens_kappa_binary"], 0.85)

        # Strict superiority over Outcome-Only (Grader A) and Rigid-Keyword (Grader B)
        self.assertGreater(gc["cohens_kappa_multiclass"], ga["cohens_kappa_multiclass"] + 0.50)
        self.assertGreater(gc["cohens_kappa_multiclass"], gb["cohens_kappa_multiclass"] + 0.50)
        self.assertGreater(gc["macro_f1_multiclass"], ga["macro_f1_multiclass"])
        self.assertGreater(gc["macro_f1_multiclass"], gb["macro_f1_multiclass"])

        # Adversarial failure-mode checks:
        # Grader A suffers massive Lucky-Guess FPR; Grader B suffers massive Paraphrase FNR
        self.assertLess(gc["lucky_guess_fpr"], 0.05)
        self.assertGreater(ga["lucky_guess_fpr"], 0.90)
        self.assertLess(gc["paraphrase_fnr"], 0.05)
        self.assertGreater(gb["paraphrase_fnr"], 0.80)

        # Direct sanity check on compute_cohens_kappa helper
        self.assertAlmostEqual(compute_cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]), 1.0, places=9)
        self.assertAlmostEqual(compute_cohens_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]), 0.0, places=9)

    def test_human_expert_24q_blind_packet_and_4_industry_anchor_lines(self) -> None:
        packet = export_human_expert_exam_packet()
        self.assertTrue(DEFAULT_EXAM_PACKET_PATH.exists())
        self.assertEqual(packet["total_questions"], 24)
        self.assertEqual(len(packet["questions"]), 24)

        # Verify strict blinding: no ground_truth, theoretical_gold_answer, hidden_checks, or cot_rubric
        raw_packet_str = DEFAULT_EXAM_PACKET_PATH.read_text(encoding="utf-8")
        for q in packet["questions"]:
            self.assertEqual(set(q.keys()) & FORBIDDEN_BLIND_KEYS, set())
        for forbidden_key in FORBIDDEN_BLIND_KEYS:
            self.assertNotIn(f'"{forbidden_key}"', raw_packet_str)

        # Verify all 4 Industry Reference Anchor Lines exist and exhibit monotonic capability ordering
        anchors = compute_industry_reference_anchors(build_human_core_24_answer_key())
        self.assertEqual(set(anchors.keys()), set(ALL_ANCHOR_NAMES))

        r_mkt = anchors[ANCHOR_MARKET_CONSENSUS]["verified_capability_rate"]
        r_quant = anchors[ANCHOR_CLASSICAL_QUANT]["verified_capability_rate"]
        r_jr = anchors[ANCHOR_JUNIOR_ANALYST]["verified_capability_rate"]
        r_sr = anchors[ANCHOR_SENIOR_PM]["verified_capability_rate"]
        self.assertLess(r_mkt, r_quant)
        self.assertLess(r_quant, r_jr)
        self.assertLess(r_jr, r_sr)
        self.assertGreater(r_sr, 0.85)
        self.assertGreater(anchors[ANCHOR_SENIOR_PM]["mean_net_alpha_bps"], 500.0)

    def test_counterfactual_pair_and_trial_aggregation_on_v1_tasks(self) -> None:
        tasks = load_tasks(V1_TASKS_PATH)
        t_a = tasks["GYM2_PRICEDIN_01A"]
        t_b = tasks["GYM2_PRICEDIN_01B"]
        ev_a = evaluate_trial(
            t_a,
            "<thinking>Adding $9.60 + $0.35 = $9.95 hurdle (90.05 and 109.95) vs 6.40% 8-quarter mean "
            "(1 of 8 > 9.95%) and crowded call skew shows overpriced vol (-2.95% EV).</thinking>"
            f"<answer_json>{json.dumps(t_a['theoretical_gold_answer'])}</answer_json>",
        )
        ev_b = evaluate_trial(
            t_b,
            "<thinking>Adding $4.10 + $0.30 = $4.40 hurdle (95.60 and 104.40) vs 6.40% mean (6 of 8 > 4.80%) "
            "plus CEO resignation tail disagreement shows underpriced vol (+3.40% EV).</thinking>"
            f"<answer_json>{json.dumps(t_b['theoretical_gold_answer'])}</answer_json>",
        )
        cf = verify_counterfactual_pair(ev_a, ev_b)
        self.assertTrue(cf["counterfactual_faithfulness_pass"])

        agg = aggregate_trials({"GYM2_PRICEDIN_01A": [ev_a, ev_a]})["GYM2_PRICEDIN_01A"]
        self.assertEqual(agg["pass_at_k_combinatorial"], 1.0)
        self.assertEqual(agg["pass_hat_k_combinatorial"], 1.0)


if __name__ == "__main__":
    unittest.main()
