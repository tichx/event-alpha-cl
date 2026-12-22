"""Unit Tests for EventAlpha-SDA v4.0 (5 Continual-Learning Upgrades & 2x Corpus Invariants)."""

from __future__ import annotations

import copy
import unittest

from event_alpha.v3_sda.memory_lifecycle import (
    INITIAL_ADMITTED_LOG_ODDS,
    MAX_TOTAL_MEMORY_BYTES,
    DualSpeedMemory,
    SlowStationaryCard,
    lint_no_imperative_dogma,
)
from event_alpha.v3_sda.quant_gate import lint_formal_quant_modality
from event_alpha.v4_sda.upgrades_v4 import (
    build_v4_evidence_anchored_r2b_prompt,
    build_v4_quant_tool_workspace,
    compute_asymmetric_flyknife_hurdle,
    consolidate_regime_aware_dual_speed_memory_v4,
    detect_nonstationary_regime_breaks,
    simulate_stateful_graveyard_persistence,
    train_parametric_brier_grpo_head,
)


def _synthetic_train_task(idx: int, track: str, regime: str, y: int, date_str: str) -> dict:
    m = 0.30 if (idx % 3 == 0) else (0.72 if idx % 3 == 1 else 0.50)
    c = 0.015 if track == "PM_DOJO_KALSHI" else (0.035 if track == "EQ_VOL_STRADDLE" else 0.012)
    yes_ask = min(0.98, m + c)
    no_ask = min(0.98, (1.0 - m) + c)
    long_pnl = (float(y) - yes_ask) * 100.0 if track == "PM_DOJO_KALSHI" else (3.5 if y == 1 else -3.2)
    short_pnl = ((1.0 - float(y)) - no_ask) * 100.0 if track == "PM_DOJO_KALSHI" else (-3.5 if y == 1 else 3.0)
    return {
        "task_id": f"SYN_TRN_{idx:03d}",
        "split": "train",
        "track": track,
        "regime_stationarity": regime,
        "sector_or_category": "test_cat",
        "event_cluster_id": f"SYN_CLUST_{idx:03d}",
        "cutoff_utc": f"{date_str}T10:00:00Z",
        "resolve_utc": f"{date_str}T21:00:00Z",
        "market_prior_prob": m,
        "executable_yes_ask": yes_ask,
        "executable_no_ask": no_ask,
        "half_spread_cost": c,
        "payoff_mode": "binary_contract" if track == "PM_DOJO_KALSHI" else "linear_pead_pct",
        "round_trip_cost_pct": 200.0 * c,
        "pit_features": {
            "vol_20d_ann_pct": 0.0 if track == "PM_DOJO_KALSHI" else 38.0,
            "pre_20d_mom_pct": 14.0 if (idx % 2 == 0) else -6.0,
            "crowd_prob_drift": 0.06 if y == 1 else -0.05,
            "prior_8q_mean_abs_2d_move_pct": 6.2 if y == 1 else 3.1,
            "implied_vol_hurdle_pct": 4.5,
            "vol_ratio": 1.15 if y == 1 else 0.85,
            "initial_shock_z": 1.4 if y == 1 else -1.1,
        },
        "fingerprint_tags": ["interior_price_bucket", "high_friction_hurdle"],
        "prompt": f"# Real-PIT Benchmark Task `SYN_TRN_{idx:03d}` (`{track}`)\n<worked_solution>...</worked_solution>\n<answer_json>{{}}</answer_json>",
        "ground_truth": {
            "outcome_binary": y,
            "world_catalyst_binary": y,
            "long_yes_net_pnl_pct": round(long_pnl, 3),
            "short_no_net_pnl_pct": round(short_pnl, 3),
            "abstain_net_pnl_pct": 0.0,
        },
    }


class TestEventAlphaSDAV4Upgrades(unittest.TestCase):
    def test_upgrade1_asymmetric_flyknife_hurdle_and_cap(self) -> None:
        task = {
            "market_prior_prob": 0.22,
            "half_spread_cost": 0.01,
            "executable_yes_ask": 0.23,
            "executable_no_ask": 0.79,
            "payoff_mode": "binary_contract",
        }
        long_info = compute_asymmetric_flyknife_hurdle(task, direction=1)
        short_info = compute_asymmetric_flyknife_hurdle(task, direction=-1)
        self.assertFalse(long_info["is_flyknife_gt62c"])
        self.assertEqual(long_info["max_position_cap"], 1.0)

        # Shorting a 22c contract means buying NO at 79c (> 62c flyknife threshold!)
        self.assertTrue(short_info["is_flyknife_gt62c"])
        self.assertGreater(float(short_info["min_edge_hurdle"]), float(long_info["min_edge_hurdle"]) * 2.0)
        self.assertLess(float(short_info["max_position_cap"]), 0.65)

    def test_upgrade2_regime_break_quarantine_and_2kb_antidogma(self) -> None:
        tasks = []
        subs = {}
        # Older 12 tasks have y=1 (92%), recent 12 tasks collapse to y=0 (17%) -> clear regime break!
        for i in range(1, 13):
            t = _synthetic_train_task(i, "EQ_VOL_STRADDLE", "nonstationary", 1 if i <= 11 else 0, f"2025-10-{i:02d}")
            tasks.append(t)
            subs[t["task_id"]] = {"answer": {"p_primary": 0.52, "action": "long_yes"}}
        for i in range(13, 25):
            t = _synthetic_train_task(i, "EQ_VOL_STRADDLE", "nonstationary", 1 if i <= 14 else 0, f"2026-05-{i:02d}")
            tasks.append(t)
            subs[t["task_id"]] = {"answer": {"p_primary": 0.54, "action": "long_yes"}}

        breaks = detect_nonstationary_regime_breaks(tasks)
        self.assertTrue(breaks["EQ_VOL_STRADDLE"]["regime_break"])
        self.assertGreater(breaks["EQ_VOL_STRADDLE"]["z_score"], 1.50)

        mem, diag = consolidate_regime_aware_dual_speed_memory_v4(tasks, subs)
        rendered = mem.render_active_memory()
        self.assertLessEqual(len(rendered.encode("utf-8")), MAX_TOTAL_MEMORY_BYTES)
        self.assertTrue(lint_no_imperative_dogma(rendered).passed)
        # Ensure zero unconditional "all" slow cards survive on the broken nonstationary track
        for c in mem.active_slow_cards():
            if c.track == "EQ_VOL_STRADDLE" and "high_half_spread" not in c.fingerprint_tags:
                self.assertNotEqual(c.regime_stationarity, "all")

    def test_upgrade3_v4_quant_workspace_pure_ast_firewall(self) -> None:
        tools = build_v4_quant_tool_workspace()
        self.assertGreaterEqual(len(tools), 8)
        for tool in tools:
            lint_res = lint_formal_quant_modality(tool.python_source)
            self.assertTrue(lint_res.get("passed", True))
            self.assertFalse(tool.gate_passed)

    def test_upgrade4_evidence_anchored_r2b_and_stateful_graveyard(self) -> None:
        t1 = _synthetic_train_task(1, "PM_DOJO_KALSHI", "stationary", 1, "2026-04-01")
        t1["executable_no_ask"] = 0.78
        t2 = _synthetic_train_task(2, "PM_DOJO_KALSHI", "stationary", 0, "2026-04-10")

        poison_card = SlowStationaryCard(
            card_id="S-POISON4",
            track="PM_DOJO_KALSHI",
            regime_stationarity="stationary",
            fingerprint_tags=["interior_price_bucket"],
            empirical_past_summary="In 5 prior cases, settled rate was 0.12.",
            expected_observables=[{"key": "track_base_rate", "expected": 0.12, "weight": 1.0}],
            log_odds=INITIAL_ADMITTED_LOG_ODDS,
            consensus_votes=3,
        )
        mem = DualSpeedMemory(slow_cards=[poison_card], fast_pairs=[])

        y0 = {"worked_solution": "Anchor analysis from orderbook.", "answer": {"p_primary": 0.25, "action": "abstain"}}
        y1 = {"worked_solution": "Faded contract into high NO ask.", "answer": {"p_primary": 0.14, "action": "short_no"}}
        bundle = build_v4_evidence_anchored_r2b_prompt(
            task=t1,
            y0_parsed=y0,
            y1_parsed=y1,
            recalled_cards=[poison_card],
            quant_diagnostic_dict={"p_primary": 0.24, "action": "abstain", "gate_passed": True},
            rng_seed="unit_test_v4",
        )
        self.assertIn("v4_asymmetric_tail_and_quant_audit", bundle.numerical_diff)
        audit_blk = bundle.numerical_diff["v4_asymmetric_tail_and_quant_audit"]
        self.assertTrue(audit_blk["Alpha_flyknife_gt62c"] or audit_blk["Beta_flyknife_gt62c"])

        decisions = {
            t1["task_id"]: {
                "recalled_card_ids": ["S-POISON4"],
                "quant_triggered": False,
                "rejected_misleading_card_ids": ["S-POISON4"],
                "final_answer": {"p_primary": 0.25, "action": "abstain"},
            },
            t2["task_id"]: {
                "recalled_card_ids": ["S-POISON4"],
                "quant_triggered": False,
                "rejected_misleading_card_ids": [],
                "final_answer": {"p_primary": 0.11, "action": "short_no"},
            },
        }
        y0_pool = {
            t1["task_id"]: copy.deepcopy(y0),
            t2["task_id"]: {"answer": {"p_primary": 0.49, "action": "abstain"}},
        }
        stateful_subs, st_diag = simulate_stateful_graveyard_persistence(
            [t1, t2], mem, decisions, y0_pool
        )
        self.assertEqual(st_diag["total_cards_permanently_graveyarded"], 1)
        self.assertEqual(st_diag["prevented_subsequent_poison_recalls"], 1)
        self.assertEqual(stateful_subs[t2["task_id"]]["action"], "abstain")
        self.assertAlmostEqual(stateful_subs[t2["task_id"]]["p_primary"], 0.49)

    def test_upgrade5_proper_brier_nostd_beats_stdnorm_calibration(self) -> None:
        # Realistic stochastic Bernoulli world: high-signal bucket resolves y=1 75% of time (25% y=0!),
        # low-signal bucket resolves y=1 25% of time (75% y=0!). Std-normalized GRPO cancels |p-y|
        # and over-extremizes toward 0/1, inflating Brier & Rel!
        tasks = []
        subs = {}
        for i in range(1, 81):
            high_bucket = (i % 2 == 0)
            if high_bucket:
                y = 1 if (i // 2) % 4 != 0 else 0  # exact 75% Bernoulli rate
                p_m0 = 0.66
            else:
                y = 1 if (i // 2) % 4 == 0 else 0  # exact 25% Bernoulli rate
                p_m0 = 0.34
            t = _synthetic_train_task(i, "PM_DOJO_KALSHI", "stationary", y, f"2025-11-{(i % 28)+1:02d}")
            t["market_prior_prob"] = 0.50
            tasks.append(t)
            subs[t["task_id"]] = {"answer": {"p_primary": p_m0, "p_world_catalyst": p_m0, "action": "abstain"}}

        proper_head = train_parametric_brier_grpo_head(tasks, subs, std_normalize_advantage=False, seed=77)
        stdnorm_head = train_parametric_brier_grpo_head(tasks, subs, std_normalize_advantage=True, seed=77)
        # Un-normalized proper Brier achieves strictly lower Brier error than std-normalized pseudo-GRPO!
        self.assertLess(proper_head.train_audit["train_brier"], stdnorm_head.train_audit["train_brier"])
        p_prop_hi = proper_head.predict_prob(tasks[1], subs[tasks[1]["task_id"]]["answer"])
        p_std_hi = stdnorm_head.predict_prob(tasks[1], subs[tasks[1]["task_id"]]["answer"])
        # Std-normalized GRPO over-extremizes way past true p*=0.75, while proper Brier stays calibrated near 0.75!
        self.assertLess(abs(p_prop_hi - 0.75), abs(p_std_hi - 0.75))


if __name__ == "__main__":
    unittest.main()
