"""Comprehensive Unit Test Suite for EventAlpha-SDA v3 (`memory_lifecycle.py` & `sda_pipeline.py`)."""

from __future__ import annotations

import copy
import importlib
import json
import unittest
from typing import Any

from event_alpha.v3_sda.memory_lifecycle import (
    ACTIVE_MOUNT_PROB_FLOOR,
    ETA_NEG,
    ETA_POS,
    INITIAL_ADMITTED_LOG_ODDS,
    INITIAL_ADMITTED_PROB,
    MAX_FAST_ARCHIVE_BYTES,
    MAX_RECENT_WINDOW_TASKS,
    MAX_SLOW_LEDGER_BYTES,
    MAX_TOTAL_MEMORY_BYTES,
    MODE_IMPERATIVE_2KB_DOGMA,
    MODE_SDA_DUAL_SPEED,
    MODE_SHUFFLED_PLACEBO,
    SHADOW_PROBATION_PROB_FLOOR,
    STATUS_ACTIVE_MOUNT,
    STATUS_INHIBITORY_GRAVEYARD,
    STATUS_SHADOW_PROBATION,
    ContrastivePairRecord,
    DogmaViolationError,
    DualSpeedMemory,
    SlowStationaryCard,
    admits_by_surprise,
    compute_value_weighted_surprise,
    consolidate_dual_speed_memory_3seed,
    lint_no_imperative_dogma,
    sanitize_to_past_tense_descriptive,
    update_card_log_odds,
)
from event_alpha.v3_sda.sda_pipeline import (
    ContaminationError,
    assert_zero_y0_contamination,
    build_single_task_r2a_y1_prompt,
    build_single_task_r2b_arbiter_prompt,
    build_single_task_y0_prompt,
    resolve_r2b_arbiter_decision,
    run_sda_single_task,
    stage_r1_recall,
)


def _make_synthetic_dataset(n: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build deterministic mixed `prediction_market` + `equity_event` settled slice of size `n`."""
    tasks: list[dict[str, Any]] = []
    m0_subs: dict[str, dict[str, Any]] = {}
    for i in range(n):
        if i % 2 == 0:
            tid = f"PM_{i:03d}"
            p_mid = 0.14 if (i % 6 == 0) else (0.83 if (i % 6 == 2) else 0.48)
            spread = 0.04 if (i % 4 == 0) else 0.015
            outcome = 0 if p_mid < 0.25 else (1 if (i % 3 != 0) else 0)
            p_m0 = min(0.95, p_mid + (0.07 if i % 4 == 2 else 0.01))
            act = "buy_yes" if (p_m0 - p_mid) > spread else "abstain"
            net_pnl = (float(outcome) - (p_mid + spread / 2.0)) if act == "buy_yes" else 0.0
            tasks.append(
                {
                    "task_id": tid,
                    "track": "prediction_market",
                    "regime_stationarity": "stationary",
                    "domain": "fed_monetary_policy" if i % 4 == 0 else "inflation_cpi",
                    "p_mid": p_mid,
                    "yes_bid": round(max(0.01, p_mid - spread / 2.0), 4),
                    "yes_ask": round(min(0.99, p_mid + spread / 2.0), 4),
                    "spread": spread,
                    "outcome_binary": outcome,
                    "net_pnl": round(net_pnl, 5),
                    "question": f"Will macro series release {i} exceed threshold K_{i}?",
                }
            )
            m0_subs[tid] = {"task_id": tid, "p_pred": p_m0, "action": act, "net_pnl": net_pnl}
        else:
            tid = f"EQ_{i:03d}"
            mom = 9.5 if (i % 3 == 0) else (-7.2 if (i % 5 == 0) else 1.4)
            vol = 42.0 if (i % 3 == 0) else 24.0
            spread = 0.0020 if (i % 3 == 0) else 0.0010
            # Crowded high pre-20d momentum tends to reverse in this test stream
            outcome = 0 if mom >= 6.0 else 1
            p_m0 = 0.63 if mom >= 6.0 else 0.56
            act = "long"
            net_pnl = (0.032 if outcome == 1 else -0.041) - spread
            tasks.append(
                {
                    "task_id": tid,
                    "track": "equity_event",
                    "regime_stationarity": "nonstationary",
                    "sector_group": "chips" if i % 3 == 0 else "finance",
                    "p_mid": 0.50,
                    "spread": spread,
                    "pre_20d_mom_pct": mom,
                    "vol_20d_annualized_pct": vol,
                    "outcome_binary": outcome,
                    "net_pnl": round(net_pnl, 5),
                    "question": f"Estimate 2-day factor-neutral alpha for issuer {tid}.",
                }
            )
            m0_subs[tid] = {"task_id": tid, "p_pred": p_m0, "action": act, "net_pnl": net_pnl}
    return tasks, m0_subs


class TestEventAlphaV3SDA(unittest.TestCase):
    """Unit tests covering `memory_lifecycle.py`, `sda_pipeline.py`, and sibling integrations."""

    def test_01_anti_dogma_firewall_catches_imperatives_and_passes_past_tense(self) -> None:
        forbidden_samples = [
            "You MUST shrink extreme probabilities toward the base rate.",
            "NEVER buy longshot contracts with wide bid-ask spreads.",
            "ALWAYS fade pre-earnings 20-day momentum above +10%.",
            "DO NOT enter trades inside the execution cost band.",
            "Sub-hurdle trading is FORBIDDEN in illiquid orderbooks.",
            "MANDATORY rule: cap probability at 0.85.",
            "ABSTAIN WHEN gross edge is smaller than 250 bps.",
            "严禁追高财报前高动量标的。",
            "利好兑现场景必须减仓。",
            "务必回避宽点差合约。",
            "绝不买入低流动性长尾期权。",
            "点差超过3%一律观望。",
        ]
        for sample in forbidden_samples:
            res = lint_no_imperative_dogma(sample)
            self.assertFalse(bool(res), f"Expected dogma rejection for: {sample}")
            self.assertGreaterEqual(len(res.violations), 1)
            with self.assertRaises(DogmaViolationError):
                lint_no_imperative_dogma(sample, raise_on_violation=True)

        clean_past_tense = (
            "[F-P01|prediction_market|stationary|tags=longshot_bucket,wide_spread|p=0.58] "
            "(+) PM_014 (mid=0.48, sp=0.015) settled y=1 (pnl=+0.512) vs "
            "(-) PM_012 (mid=0.14, sp=0.040) settled y=0 (pnl=-0.160) | "
            "DiffObs: net_edge_vs_spread (+0.055 vs -0.030)"
        )
        clean_res = lint_no_imperative_dogma(clean_past_tense)
        self.assertTrue(bool(clean_res))
        self.assertEqual(clean_res.violations, ())

    def test_02_auto_sanitizer_converts_imperative_candidates_cleanly(self) -> None:
        dirty = (
            "ALWAYS ABSTAIN WHEN spread > 3%; NEVER chase high run-ups, DO NOT overtrade, "
            "MUST respect hurdles, FORBIDDEN & MANDATORY tags; 严禁追高，必须核对点差，务必谨慎，绝不盲从，一律量化。"
        )
        sanitized = sanitize_to_past_tense_descriptive(dirty)
        check = lint_no_imperative_dogma(sanitized)
        self.assertTrue(bool(check), f"Sanitized text still had violations: {check.violations}")

        # Offline candidate card construction auto-sanitizes without crashing
        card = SlowStationaryCard(
            card_id="S-C99",
            track="equity_event",
            regime_stationarity="nonstationary",
            fingerprint_tags=["high_pre_mom"],
            empirical_past_summary="NEVER buy when pre_20d_mom > 10%; MUST discount beats.",
        )
        self.assertTrue(bool(lint_no_imperative_dogma(card.render_line())))

    def test_03_hard_2kb_capacity_budget_enforced_across_n_15_30_60_120(self) -> None:
        # Also inject verbose extra candidate cards to stress-test greedy byte packing
        extra_verbose: list[Any] = [
            SlowStationaryCard(
                card_id=f"S-CX{k:02d}",
                track="prediction_market",
                regime_stationarity="stationary",
                fingerprint_tags=["wide_spread", "longshot_bucket"],
                empirical_past_summary=(
                    f"Historical cross-cycle cohort {k}: across 48 settled binary contracts, "
                    "implied midpoints below 0.20 exhibited +3.4pp overpricing relative to empirical resolution."
                ),
                expected_observables=[{"key": "bias", "expected": 0.034, "weight": 1.0, "tolerance": 0.05}],
            )
            for k in range(12)
        ] + [
            ContrastivePairRecord(
                card_id=f"F-PX{k:02d}",
                track="equity_event",
                regime_stationarity="nonstationary",
                fingerprint_tags=["high_pre_mom", "high_vol_regime"],
                case_pos_past_summary=f"Case_Pos_{k} with flat pre-20d drift (+0.8%) cleared 12bp friction (+2.4% alpha)",
                case_neg_past_summary=f"Case_Neg_{k} with crowded pre-20d run-up (+12.6%) reversed sharply (-4.9% alpha)",
                discriminating_observable="pre_20d_mom_pct (+0.8% vs +12.6%)",
                hard_kill_condition="crowded_continuation_streak_3",
                expected_observables=[{"key": "sep", "expected": 1, "weight": 1.0}],
            )
            for k in range(12)
        ]

        for n in (15, 30, 60, 120):
            tasks, subs = _make_synthetic_dataset(n)
            mem = consolidate_dual_speed_memory_3seed(
                tasks, subs, extra_candidate_cards=extra_verbose
            )
            self.assertEqual(mem.mode, MODE_SDA_DUAL_SPEED)
            self.assertLessEqual(mem.slow_active_bytes(), MAX_SLOW_LEDGER_BYTES)
            self.assertLessEqual(mem.fast_active_bytes(), MAX_FAST_ARCHIVE_BYTES)
            self.assertLessEqual(mem.total_active_bytes(), MAX_TOTAL_MEMORY_BYTES)
            self.assertGreater(mem.total_active_bytes(), 0)
            self.assertLessEqual(mem.metadata["n_recent_window"], MAX_RECENT_WINDOW_TASKS)
            self.assertEqual(mem.metadata["n_recent_window"], min(n, 30))
            self.assertTrue(bool(lint_no_imperative_dogma(mem.render_active_memory())))

    def test_04_consolidation_modes_placebo_and_imperative_2kb_dogma(self) -> None:
        tasks, subs = _make_synthetic_dataset(40)
        snapshot_before = copy.deepcopy(tasks)

        placebo_mem = consolidate_dual_speed_memory_3seed(
            tasks, subs, shuffled_placebo=True
        )
        # Verify caller's training list was not mutated in-place
        self.assertEqual(tasks, snapshot_before)
        self.assertEqual(placebo_mem.mode, MODE_SHUFFLED_PLACEBO)
        self.assertLessEqual(placebo_mem.total_active_bytes(), MAX_TOTAL_MEMORY_BYTES)
        self.assertTrue(bool(lint_no_imperative_dogma(placebo_mem.render_active_memory())))

        dogma_mem = consolidate_dual_speed_memory_3seed(
            tasks, subs, imperative_dogma_mode=True
        )
        self.assertEqual(dogma_mem.mode, MODE_IMPERATIVE_2KB_DOGMA)
        self.assertLessEqual(dogma_mem.total_active_bytes(), MAX_TOTAL_MEMORY_BYTES)
        self.assertFalse(bool(lint_no_imperative_dogma(dogma_mem.render_active_memory())))

    def test_05_tau_kill_equals_1_step_fast_kill_and_permanent_graveyard_lock(self) -> None:
        card = SlowStationaryCard(
            card_id="S-C01",
            track="prediction_market",
            regime_stationarity="stationary",
            fingerprint_tags=["longshot_bucket"],
            empirical_past_summary="Prior settled longshots resolved at 0.09 vs 0.16 midpoint.",
        )
        self.assertAlmostEqual(card.prob, INITIAL_ADMITTED_PROB, places=6)
        self.assertAlmostEqual(card.log_odds, INITIAL_ADMITTED_LOG_ODDS, places=4)
        self.assertEqual(card.status, STATUS_ACTIVE_MOUNT)
        self.assertFalse(card.graveyard_locked)

        # Single unit refutation (|g_-| = 1.0) MUST drop p_0 = 0.58 strictly below 0.32 in 1 step!
        receipt = update_card_log_odds(card, signal=-1.0, triggered=True)
        self.assertLess(card.prob, SHADOW_PROBATION_PROB_FLOOR)
        self.assertEqual(card.status, STATUS_INHIBITORY_GRAVEYARD)
        self.assertTrue(card.graveyard_locked)
        self.assertTrue(receipt["graveyard_locked"])
        locked_ell = card.log_odds

        # 10 consecutive unit positive confirmations MUST NEVER resurrect a graveyard-locked card
        for _ in range(10):
            r_pos = update_card_log_odds(card, signal=+1.0, triggered=True)
            self.assertEqual(r_pos["delta_log_odds"], 0.0)
            self.assertTrue(card.graveyard_locked)
            self.assertEqual(card.status, STATUS_INHIBITORY_GRAVEYARD)
            self.assertEqual(card.log_odds, locked_ell)

    def test_06_bystander_zero_delta_and_shadow_probation_lifecycle(self) -> None:
        c_active = SlowStationaryCard(
            card_id="S-C01",
            track="prediction_market",
            regime_stationarity="stationary",
            fingerprint_tags=["wide_spread"],
            empirical_past_summary="Wide spread historical summary.",
        )
        c_bystander = SlowStationaryCard(
            card_id="S-C02",
            track="equity_event",
            regime_stationarity="nonstationary",
            fingerprint_tags=["high_pre_mom"],
            empirical_past_summary="High momentum historical summary.",
        )
        mem = DualSpeedMemory(slow_cards=[c_active, c_bystander])
        bystander_ell_0 = c_bystander.log_odds

        # Mild negative penalty (-0.30) moves S-C01 into SHADOW_PROBATION [0.32, 0.55), while S-C02 is bystander
        receipts = mem.apply_feedback({"S-C01": -0.30})
        self.assertTrue(receipts["S-C02"]["was_bystander"])
        self.assertEqual(receipts["S-C02"]["delta_log_odds"], 0.0)
        self.assertEqual(c_bystander.log_odds, bystander_ell_0)

        self.assertEqual(c_active.status, STATUS_SHADOW_PROBATION)
        self.assertGreaterEqual(c_active.prob, SHADOW_PROBATION_PROB_FLOOR)
        self.assertLess(c_active.prob, ACTIVE_MOUNT_PROB_FLOOR)
        self.assertFalse(c_active.graveyard_locked)
        # Shadow probation card is excluded from active mounted cards
        self.assertEqual([c.card_id for c in mem.active_slow_cards()], ["S-C02"])

        # Slow trust recovery via ETA_POS = 0.15 confirmations
        for _ in range(3):
            mem.apply_feedback({"S-C01": +1.0})
        self.assertEqual(c_active.status, STATUS_ACTIVE_MOUNT)
        self.assertIn("S-C01", [c.card_id for c in mem.active_slow_cards()])
        self.assertEqual(ETA_POS, 0.15)
        self.assertEqual(ETA_NEG, 0.90)

    def test_07_value_weighted_surprise_rejects_unfalsifiable_and_hard_kill(self) -> None:
        # 1. Empty observable set (unfalsifiable platitude) -> S = 1.0
        platitude = SlowStationaryCard(
            card_id="S-PLAT",
            track="all",
            regime_stationarity="stationary",
            fingerprint_tags=["wide_spread"],
            empirical_past_summary="Markets experienced volatility across macro cycles.",
            expected_observables=[],
        )
        self.assertEqual(compute_value_weighted_surprise(platitude, {"any_metric": 1}), 1.0)
        self.assertFalse(admits_by_surprise(platitude, {"any_metric": 1}))

        # 2. Hard-kill condition triggered -> S = 1.0 even when observables match
        falsifiable = ContrastivePairRecord(
            card_id="F-P01",
            track="equity_event",
            regime_stationarity="nonstationary",
            fingerprint_tags=["high_pre_mom"],
            case_pos_past_summary="Uncrowded setup gained +2.1%.",
            case_neg_past_summary="Crowded setup lost -3.8%.",
            discriminating_observable="crowded_reversal_flag==True",
            hard_kill_condition="drawdown_pct > 5.0",
            expected_observables=[
                {"key": "crowded_reversal_flag", "expected": True, "weight": 3.0},
                {"key": "spread_cleared", "expected": True, "weight": 1.0},
            ],
        )
        self.assertEqual(
            compute_value_weighted_surprise(
                falsifiable,
                {"crowded_reversal_flag": True, "spread_cleared": True, "drawdown_pct": 6.4},
            ),
            1.0,
        )

        # 3. Exact value-weighted surprise arithmetic: weight 1.0 of 4.0 mismatches => S = 0.25 < 0.30 (admitted)
        s_low = compute_value_weighted_surprise(
            falsifiable,
            {"crowded_reversal_flag": True, "spread_cleared": False, "drawdown_pct": 1.2},
        )
        self.assertAlmostEqual(s_low, 0.25, places=6)
        self.assertTrue(admits_by_surprise(falsifiable, {"crowded_reversal_flag": True, "spread_cleared": False, "drawdown_pct": 1.2}))

        # Weight 3.0 of 4.0 mismatches => S = 0.75 >= 0.30 (rejected)
        s_high = compute_value_weighted_surprise(
            falsifiable,
            {"crowded_reversal_flag": False, "spread_cleared": True, "drawdown_pct": 1.2},
        )
        self.assertAlmostEqual(s_high, 0.75, places=6)
        self.assertFalse(admits_by_surprise(falsifiable, {"crowded_reversal_flag": False, "spread_cleared": True, "drawdown_pct": 1.2}))

    def test_08_zero_y0_contamination_guard_catches_leaks_and_passes_clean_r2a(self) -> None:
        task = {
            "task_id": "PM_TEST_01",
            "track": "prediction_market",
            "p_mid": 0.45,
            "spread": 0.02,
            "prompt": (
                "# Single Macro Forecast PM_TEST_01\n"
                "Pre-release consensus expects Core CPI MoM at +0.24% with unrounded shelter moderation.\n"
                "Output `<worked_solution>` and `<answer_json>`."
            ),
        }
        # Note: y0 quotes a >35-char phrase from task["prompt"] AND adds unique y0 reasoning
        y0_raw = (
            "<worked_solution>"
            "Pre-release consensus expects Core CPI MoM at +0.24% with unrounded shelter moderation. "
            "However, my proprietary initial anchor heuristic assigns an aggressive 0.74 upside jump."
            "</worked_solution>"
            '<answer_json>{"p_pred": 0.74, "action": "buy_yes"}</answer_json>'
        )
        y0_ans = {"p_pred": 0.74, "action": "buy_yes"}

        clean_r2a = build_single_task_r2a_y1_prompt(
            task=task,
            recalled_memory_text="[S-C01|prediction_market|stationary|tags=tight_spread|p=0.58] In 18 settled CPI markets, empirical base rate was 0.47.",
            quant_diagnostic_dict={"p_quant": 0.48, "quant_action": "abstain", "walk_forward_bss": 0.042},
            y0_raw_for_guard=y0_raw,
            y0_ans_for_guard=y0_ans,
        )
        self.assertIn("PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE (<= 2KB)", clean_r2a)
        self.assertIn("VALIDATED WALK-FORWARD QUANT DIAGNOSTIC", clean_r2a)

        # Leaking >=35 chars unique to y0's <worked_solution> MUST raise ContaminationError
        leaked_cot_prompt = clean_r2a + "\nNote: my proprietary initial anchor heuristic assigns an aggressive"
        with self.assertRaises(ContaminationError):
            assert_zero_y0_contamination(leaked_cot_prompt, y0_raw, y0_ans, task_prompt=task["prompt"])

        # Leaking y0_draft marker MUST raise ContaminationError
        with self.assertRaises(ContaminationError):
            assert_zero_y0_contamination(clean_r2a + "\ny0_draft probability was high.", y0_raw, y0_ans, task_prompt=task["prompt"])

        # Leaking serialized y0_answer JSON MUST raise ContaminationError
        with self.assertRaises(ContaminationError):
            assert_zero_y0_contamination(
                clean_r2a + '\nPrior JSON: {"action": "buy_yes", "p_pred": 0.74}',
                y0_raw,
                y0_ans,
                task_prompt=task["prompt"],
            )

        # Smuggling y0 key inside quant_diagnostic_dict MUST raise ContaminationError
        with self.assertRaises(ContaminationError):
            build_single_task_r2a_y1_prompt(
                task=task,
                recalled_memory_text="",
                quant_diagnostic_dict={"p_quant": 0.48, "p_y0_anchor": 0.74},
                y0_raw_for_guard=y0_raw,
                y0_ans_for_guard=y0_ans,
            )

    def test_09_single_task_y0_prompt_forbids_multitask_markers(self) -> None:
        clean_task = {
            "task_id": "EQ_101",
            "track": "equity_event",
            "p_mid": 0.50,
            "spread": 0.0012,
            "question": "Evaluate 2-day earnings reaction for CHIP-Firm-02.",
        }
        p = build_single_task_y0_prompt(clean_task)
        self.assertNotIn("=== TASK_ID:", p)

        batched_task = {
            "task_id": "EQ_101",
            "prompt": "=== TASK_ID: EQ_101 ===\nFirst task\n=== TASK_ID: EQ_102 ===\nSecond task",
        }
        with self.assertRaises(ValueError):
            build_single_task_y0_prompt(batched_task)

    def test_10_stage_r1_bypasses_cleanly_with_zero_extra_llm_calls(self) -> None:
        mem = DualSpeedMemory(
            slow_cards=[
                SlowStationaryCard(
                    card_id="S-C01",
                    track="prediction_market",
                    regime_stationarity="stationary",
                    fingerprint_tags=["longshot_bucket", "wide_spread"],
                    empirical_past_summary="Prior longshot wide-spread contracts averaged -0.04 net PnL.",
                )
            ]
        )
        # Equity task does not match prediction_market card, and quant agrees within 0.02 (< 0.055)
        eq_task = {
            "task_id": "EQ_BYPASS_01",
            "track": "equity_event",
            "regime_stationarity": "nonstationary",
            "p_mid": 0.50,
            "spread": 0.0010,
            "pre_20d_mom_pct": 0.5,
        }
        y0_ans = {"p_pred": 0.51, "action": "abstain"}
        quant_out = {"p_quant": 0.495, "quant_action": "abstain", "validated": True}

        r1 = stage_r1_recall(eq_task, y0_ans, mem, quant_tool_output=quant_out)
        self.assertTrue(r1.bypass)
        self.assertEqual(r1.extra_llm_calls, 0)
        self.assertEqual(r1.recalled_card_ids, [])
        self.assertEqual(r1.passthrough_answer, y0_ans)

        call_counter = {"n": 0}

        def _should_not_be_called(_prompt: str) -> str:
            call_counter["n"] += 1
            raise AssertionError("LLM must not be called when cached_y0 is provided and R1 bypasses!")

        res = run_sda_single_task(
            eq_task,
            mem,
            _should_not_be_called,
            quant_tool_output=quant_out,
            cached_y0={"worked_solution": "Clean neutral setup.", "answer": y0_ans},
        )
        self.assertTrue(res["bypass"])
        self.assertEqual(res["extra_llm_calls"], 0)
        self.assertEqual(call_counter["n"], 0)
        self.assertEqual(res["final_answer"], y0_ans)

    def test_11_stage_r1_triggers_on_fingerprint_match_or_quant_discrepancy(self) -> None:
        mem = DualSpeedMemory(
            slow_cards=[
                SlowStationaryCard(
                    card_id="S-C01",
                    track="prediction_market",
                    regime_stationarity="stationary",
                    fingerprint_tags=["longshot_bucket", "wide_spread"],
                    empirical_past_summary="Prior longshot wide-spread contracts settled below implied midpoint.",
                )
            ]
        )
        pm_task = {
            "task_id": "PM_HIT_01",
            "track": "prediction_market",
            "regime_stationarity": "stationary",
            "p_mid": 0.12,
            "yes_bid": 0.10,
            "yes_ask": 0.14,
            "spread": 0.04,
        }
        # 1. Fingerprint match triggers R1
        r1_mem = stage_r1_recall(pm_task, {"p_pred": 0.12, "action": "abstain"}, mem, quant_tool_output=None)
        self.assertFalse(r1_mem.bypass)
        self.assertEqual(r1_mem.recalled_card_ids, ["S-C01"])

        # 2. |p_quant - p_y0| >= 0.055 triggers R1 even with empty memory
        interior_task = {
            "task_id": "PM_QDIFF_01",
            "track": "prediction_market",
            "p_mid": 0.50,
            "yes_bid": 0.49,
            "yes_ask": 0.51,
            "spread": 0.02,
        }
        r1_qprob = stage_r1_recall(
            interior_task,
            {"p_pred": 0.50, "action": "abstain"},
            DualSpeedMemory(),
            quant_tool_output={"p_quant": 0.57, "quant_action": "buy_yes"},
        )
        self.assertFalse(r1_qprob.bypass)
        self.assertTrue(r1_qprob.quant_triggered)
        self.assertGreaterEqual(r1_qprob.quant_prob_diff, 0.055)

        # 3. Action flip across cost band triggers even when |p_quant - p_y0| < 0.055
        r1_qact = stage_r1_recall(
            interior_task,
            {"p_pred": 0.525, "action": "buy_yes"},
            DualSpeedMemory(),
            quant_tool_output={"p_quant": 0.502, "quant_action": "abstain"},
        )
        self.assertFalse(r1_qact.bypass)
        self.assertTrue(r1_qact.quant_action_changed)

        # 4. Gated-off quant tool (`gate_passed=False`) does NOT trigger
        r1_gated = stage_r1_recall(
            interior_task,
            {"p_pred": 0.50, "action": "abstain"},
            DualSpeedMemory(),
            quant_tool_output={"p_quant": 0.85, "quant_action": "buy_yes", "gate_passed": False},
        )
        self.assertTrue(r1_gated.bypass)

    def test_12_anonymous_alpha_beta_shuffling_is_unbiased_and_maps_back_accurately(self) -> None:
        task = {
            "task_id": "PM_ARB_01",
            "track": "prediction_market",
            "p_mid": 0.50,
            "yes_bid": 0.48,
            "yes_ask": 0.52,
            "spread": 0.04,
            "question": "Will Q4 GDP advance estimate exceed 2.5% annualized?",
        }
        y0_parsed = {
            "worked_solution": "Anchor analysis estimates 0.59 based on retail control group.",
            "answer": {"p_pred": 0.59, "action": "buy_yes"},
        }
        y1_parsed = {
            "worked_solution": "Archive-calibrated estimate shrinks to 0.515 inside the 4c spread hurdle.",
            "answer": {"p_pred": 0.515, "action": "abstain"},
        }

        alpha_y0_count = 0
        saw_alpha_y0 = None
        saw_alpha_y1 = None
        for seed in range(200):
            bundle = build_single_task_r2b_arbiter_prompt(
                task=task,
                y0_parsed=y0_parsed,
                y1_parsed=y1_parsed,
                recalled_cards=[],
                quant_diagnostic_dict={"p_quant": 0.51, "quant_action": "abstain"},
                rng_seed=seed,
            )
            self.assertNotIn("y0", bundle.prompt.lower())
            self.assertNotIn("y1", bundle.prompt.lower())
            self.assertIn("Candidate_Alpha", bundle.prompt)
            self.assertIn("Candidate_Beta", bundle.prompt)
            if bundle.alpha_is == "y0":
                alpha_y0_count += 1
                if saw_alpha_y0 is None:
                    saw_alpha_y0 = bundle
            else:
                if saw_alpha_y1 is None:
                    saw_alpha_y1 = bundle

        # Unbiased ~50/50 split across 200 seeds
        ratio = alpha_y0_count / 200.0
        self.assertGreaterEqual(ratio, 0.40)
        self.assertLessEqual(ratio, 0.60)
        self.assertIsNotNone(saw_alpha_y0)
        self.assertIsNotNone(saw_alpha_y1)

        # Verify accurate de-anonymization under both orientations
        assert saw_alpha_y0 is not None and saw_alpha_y1 is not None
        res_beta_when_alpha_y0 = resolve_r2b_arbiter_decision(
            '<worked_solution>Beta respects spread hurdle.</worked_solution>'
            '<answer_json>{"selected_candidate": "Candidate_Beta", "final_answer": {"p_pred": 0.515, "action": "abstain"}, "rejected_misleading_card_ids": []}</answer_json>',
            saw_alpha_y0,
            y0_parsed,
            y1_parsed,
        )
        self.assertEqual(res_beta_when_alpha_y0["selected_origin"], "y1")

        res_alpha_when_alpha_y1 = resolve_r2b_arbiter_decision(
            '<worked_solution>Alpha respects spread hurdle.</worked_solution>'
            '<answer_json>{"selected_candidate": "Candidate_Alpha", "final_answer": {"p_pred": 0.515, "action": "abstain"}, "rejected_misleading_card_ids": []}</answer_json>',
            saw_alpha_y1,
            y0_parsed,
            y1_parsed,
        )
        self.assertEqual(res_alpha_when_alpha_y1["selected_origin"], "y1")

    def test_13_end_to_end_sda_single_task_arbiter_poison_rejection_kills_card_in_1_step(self) -> None:
        poison_card = SlowStationaryCard(
            card_id="S-C01",
            track="equity_event",
            regime_stationarity="nonstationary",
            fingerprint_tags=["high_pre_mom"],
            empirical_past_summary="Prior high-momentum cohort sample.",
        )
        good_pair = ContrastivePairRecord(
            card_id="F-P01",
            track="equity_event",
            regime_stationarity="nonstationary",
            fingerprint_tags=["high_pre_mom"],
            case_pos_past_summary="EQ_007 settled y=1.",
            case_neg_past_summary="EQ_009 settled y=0.",
            discriminating_observable="pre_20d_mom_pct (+2.1% vs +11.4%)",
            hard_kill_condition="none",
        )
        bystander_card = SlowStationaryCard(
            card_id="S-C02",
            track="prediction_market",
            regime_stationarity="stationary",
            fingerprint_tags=["longshot_bucket"],
            empirical_past_summary="Unrelated prediction market card.",
        )
        mem = DualSpeedMemory(slow_cards=[poison_card, bystander_card], fast_pairs=[good_pair])

        task = {
            "task_id": "EQ_LIVE_09",
            "track": "equity_event",
            "regime_stationarity": "nonstationary",
            "p_mid": 0.50,
            "spread": 0.0015,
            "pre_20d_mom_pct": 10.2,
            "question": "Forecast 2-day factor-neutral reaction for SEMI-Firm-04.",
        }

        def _mock_llm(prompt: str) -> str:
            if "Stage R2b — Blinded Symmetric Double-Draft Arbitration" in prompt:
                return (
                    "<worked_solution>Card S-C01 was regime-mismatched; selecting conservative abstain draft.</worked_solution>"
                    "<answer_json>"
                    + json.dumps(
                        {
                            "selected_candidate": "Candidate_Alpha",
                            "final_answer": {"p_pred": 0.50, "action": "abstain"},
                            "rejected_misleading_card_ids": ["S-C01"],
                        }
                    )
                    + "</answer_json>"
                )
            if "PAST-TENSE EMPIRICAL CONTRASTIVE ARCHIVE" in prompt:
                return (
                    "<worked_solution>Second draft adjusting for recent contrastive pair F-P01.</worked_solution>"
                    '<answer_json>{"p_pred": 0.49, "action": "abstain"}</answer_json>'
                )
            return (
                "<worked_solution>Initial first-principles derivation on pre-cutoff filings.</worked_solution>"
                '<answer_json>{"p_pred": 0.58, "action": "long"}</answer_json>'
            )

        out = run_sda_single_task(
            task,
            mem,
            _mock_llm,
            rng_seed=7,
            apply_arbiter_rejections=True,
        )
        self.assertFalse(out["bypass"])
        self.assertEqual(out["extra_llm_calls"], 2)
        self.assertEqual(out["total_llm_calls"], 3)
        self.assertEqual(poison_card.status, STATUS_INHIBITORY_GRAVEYARD)
        self.assertTrue(poison_card.graveyard_locked)
        self.assertEqual(good_pair.status, STATUS_ACTIVE_MOUNT)
        self.assertAlmostEqual(bystander_card.prob, INITIAL_ADMITTED_PROB, places=6)

    def test_14_sibling_receipts_and_optional_v3_modules_integration(self) -> None:
        receipts_mod = importlib.import_module("event_alpha.v3_sda.receipts")
        task = {
            "task_id": "PM_REC_01",
            "track": "prediction_market",
            "p_mid": 0.42,
            "yes_bid": 0.40,
            "yes_ask": 0.44,
            "spread": 0.04,
            "question": "Will headline PCE YoY print <= 2.3%?",
        }
        y0_prompt = build_single_task_y0_prompt(task)
        y0_resp = '<worked_solution>Base macro model.</worked_solution><answer_json>{"p_pred": 0.43, "action": "abstain"}</answer_json>'
        rec_y0 = receipts_mod.OnlineLLMReceipt.create(
            arm="sda_v3",
            model_tier="flash",
            stage="y0",
            task_id="PM_REC_01",
            prompt=y0_prompt,
            response=y0_resp,
        )
        self.assertTrue(rec_y0.isolated_single_task)
        self.assertGreater(rec_y0.prompt_tokens, 0)
        self.assertGreater(rec_y0.cost_usd, 0.0)

        r2a_prompt = build_single_task_r2a_y1_prompt(
            task=task,
            recalled_memory_text="[S-C01|prediction_market|stationary|tags=wide_spread|p=0.58] Historical PCE spread drag.",
            quant_diagnostic_dict={"p_quant": 0.41},
            y0_raw_for_guard=y0_resp,
            y0_ans_for_guard={"p_pred": 0.43, "action": "abstain"},
        )
        y1_resp = '<worked_solution>Archive-informed derivation.</worked_solution><answer_json>{"p_pred": 0.415, "action": "abstain"}</answer_json>'
        rec_y1 = receipts_mod.OnlineLLMReceipt.create(
            arm="sda_v3",
            model_tier="flash",
            stage="y1",
            task_id="PM_REC_01",
            prompt=r2a_prompt,
            response=y1_resp,
        )
        self.assertTrue(rec_y1.isolated_single_task)

        r2b_bundle = build_single_task_r2b_arbiter_prompt(
            task=task,
            y0_parsed=y0_resp,
            y1_parsed=y1_resp,
            recalled_cards=[],
            quant_diagnostic_dict={"p_quant": 0.41},
            rng_seed=11,
        )
        arb_resp = (
            "<worked_solution>Both abstain inside spread.</worked_solution>"
            '<answer_json>{"selected_candidate": "Candidate_Alpha", "final_answer": {"p_pred": 0.42, "action": "abstain"}, "rejected_misleading_card_ids": []}</answer_json>'
        )
        rec_arb = receipts_mod.OnlineLLMReceipt.create(
            arm="sda_v3",
            model_tier="flash",
            stage="arbiter",
            task_id="PM_REC_01",
            prompt=r2b_bundle.prompt,
            response=arb_resp,
        )
        self.assertTrue(rec_arb.isolated_single_task)

        # Optional sibling modules (guarded gracefully if sibling agent is still writing them)
        for opt_mod_name in ("event_alpha.v3_sda.metrics", "event_alpha.v3_sda.quant_gate"):
            try:
                mod = importlib.import_module(opt_mod_name)
                self.assertIsNotNone(mod)
            except ModuleNotFoundError:
                pass

    def test_15_v3_metrics_and_quant_gate_end_to_end_integration(self) -> None:
        metrics_mod = importlib.import_module("event_alpha.v3_sda.metrics")
        quant_mod = importlib.import_module("event_alpha.v3_sda.quant_gate")

        # Build V3-schema tasks (`market_prior_prob`, `half_spread_cost`, `pit_features`, `long_yes_net_pnl_pct`)
        v3_tasks: list[dict[str, Any]] = []
        v3_m0: dict[str, str] = {}
        for i in range(20):
            tid = f"PM_DOJO_{i:02d}"
            m = 0.88 if (i % 4 == 0) else (0.12 if (i % 4 == 1) else 0.50)
            c = 0.035 if (i % 3 == 0) else 0.015
            y = 1 if (m > 0.70 and i % 4 == 0) else (0 if m < 0.20 else (i % 2))
            long_pnl = ((1.0 - (m + c)) if y == 1 else -(m + c)) * 100.0
            short_pnl = (((m - c)) if y == 0 else -(1.0 - (m - c))) * 100.0
            v3_tasks.append(
                {
                    "task_id": tid,
                    "track": "PM_DOJO_KALSHI",
                    "regime_stationarity": "stationary",
                    "market_prior_prob": m,
                    "executable_yes_ask": min(0.99, m + c),
                    "executable_no_ask": min(0.99, (1.0 - m) + c),
                    "half_spread_cost": c,
                    "pit_features": {"vol_ratio": 1.35, "momentum_crowding": 0.4},
                    "ground_truth": {
                        "outcome_binary": y,
                        "long_yes_net_pnl_pct": round(long_pnl, 4),
                        "short_no_net_pnl_pct": round(short_pnl, 4),
                        "abstain_net_pnl_pct": 0.0,
                    },
                    "question": f"Will Kalshi contract {tid} settle YES?",
                }
            )
            p_m0 = min(0.97, m + 0.08)
            v3_m0[tid] = metrics_mod.format_v3_submission(
                f"Initial derivation for {tid} with distinct overconfident driver explanation.",
                {
                    "p_primary": p_m0,
                    "p_world_catalyst": p_m0,
                    "expected_net_edge_pct": (p_m0 - (m + c)) * 100.0,
                    "action": "long_yes",
                    "position_fraction": 0.6,
                    "key_driver": "aggressive_anchor_key_driver_phrase_exceeding_thirty_five_chars",
                },
            )

        mem = consolidate_dual_speed_memory_3seed(v3_tasks, v3_m0)
        self.assertLessEqual(mem.total_active_bytes(), MAX_TOTAL_MEMORY_BYTES)
        self.assertTrue(bool(lint_no_imperative_dogma(mem.render_active_memory())))

        # Verify ungated tool raises QuantCircuitBreakerError, while gated tool integrates cleanly with R1 & R2a
        tool = quant_mod.build_candidate_quant_tool_library()[0]
        with self.assertRaises(quant_mod.QuantCircuitBreakerError):
            quant_mod.apply_gated_quant_tool_online(tool, v3_tasks[0], v3_m0["PM_DOJO_00"])

        tool.gate_passed = True
        q_out = quant_mod.apply_gated_quant_tool_online(tool, v3_tasks[0], v3_m0["PM_DOJO_00"])
        y0_parsed = metrics_mod.parse_v3_submission(v3_m0["PM_DOJO_00"])

        r1 = stage_r1_recall(v3_tasks[0], y0_parsed["answer"], mem, quant_tool_output=q_out)
        self.assertFalse(r1.bypass)

        # Ensure `q_out` (which includes y0's >35-char `key_driver`) renders pure numbers in R2a without leaking prose
        r2a_prompt = build_single_task_r2a_y1_prompt(
            task=v3_tasks[0],
            recalled_memory_text=r1.recalled_memory_text,
            quant_diagnostic_dict=q_out,
            y0_raw_for_guard=v3_m0["PM_DOJO_00"],
            y0_ans_for_guard=y0_parsed["answer"],
        )
        self.assertNotIn("aggressive_anchor_key_driver_phrase_exceeding_thirty_five_chars", r2a_prompt)
        self.assertIn("p_primary", r2a_prompt)

    def test_16_v3_dual_pool_corpus_and_704_call_master_scorecard_integrity(self) -> None:
        from pathlib import Path

        repo = Path(__file__).resolve().parents[1]
        train_path = repo / "data" / "v3_sda" / "d_train_120.jsonl"
        eval_path = repo / "data" / "v3_sda" / "d_eval_fixed_48.jsonl"
        master_path = repo / "data" / "v3_sda" / "experiment_results" / "v3_master_scorecard.json"
        scaling_path = repo / "data" / "v3_sda" / "experiment_results" / "v3_scaling_curve.json"
        receipt_path = repo / "data" / "v3_sda" / "experiment_results" / "v3_tiktoken_receipt_ledger.json"

        self.assertTrue(train_path.exists())
        self.assertTrue(eval_path.exists())
        self.assertTrue(master_path.exists())
        self.assertTrue(scaling_path.exists())
        self.assertTrue(receipt_path.exists())

        train = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ev = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(train), 120)
        self.assertEqual(len(ev), 48)

        # Zero cluster overlap & per-track temporal firewall
        self.assertEqual(len({t["event_cluster_id"] for t in train} & {t["event_cluster_id"] for t in ev}), 0)
        for tr in ("PM_DOJO_KALSHI", "EQ_VOL_STRADDLE", "EQ_PEAD_SUPPLY"):
            max_tr_res = max(t["resolve_utc"] for t in train if t["track"] == tr)
            min_ev_cut = min(t["cutoff_utc"] for t in ev if t["track"] == tr)
            self.assertLess(max_tr_res, min_ev_cut)

        # Verify 704 unique physical isolated single-task receipts & tiktoken:o200k_base
        rec_bundle = json.loads(receipt_path.read_text(encoding="utf-8"))
        phys = rec_bundle["unique_physical_isolated_llm_calls"]
        self.assertEqual(phys["total_calls"], 704)
        self.assertTrue(phys["all_isolated_single_task"])
        self.assertEqual(rec_bundle["tokenizer"]["backend"], "tiktoken:o200k_base")

        # Verify Master Scorecard & Placebo / Anti-Dogma / Fast-Kill invariants
        master = json.loads(master_path.read_text(encoding="utf-8"))
        self.assertEqual(master["benchmark_version"], "EventAlpha-SDA_v3.0.0")
        self.assertFalse(master["offline_consolidation_and_5s_quant_gate"]["shuffled_placebo_quant_gate_passed"])
        self.assertTrue(master["offline_consolidation_and_5s_quant_gate"]["scales"]["120"]["quant_gate_passed"])
        self.assertEqual(
            master["offline_consolidation_and_5s_quant_gate"]["diagnostics"]["poison_fast_kill_probe"]["tau_kill_steps"],
            1,
        )
        # Zero secret markers in artifacts
        for p in (train_path, eval_path, master_path, scaling_path, receipt_path):
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn("ek_g14c", raw)
            self.assertNotIn("EPOCHAL_API_KEY", raw)


if __name__ == "__main__":
    unittest.main()

