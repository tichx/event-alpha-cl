"""Unit tests for UCL-MicroGyms v1.0 (6 Atomic Continual Learning Capabilities x 3 Domains)."""

from __future__ import annotations

import json
import unittest

from event_alpha.ucl_microgyms.scorer import evaluate_arm_on_ucl_suite, grade_probe_response
from event_alpha.ucl_microgyms.suite import (
    CAPABILITIES,
    DOMAINS,
    build_ucl_microgyms_suite,
    verify_ucl_suite_invariants,
)


def _make_oracle_response(probe: dict) -> str:
    pt = probe["probe_type"]
    if pt == "binary_prob":
        y = int(probe["expected_label"])
        p = 0.85 if y == 1 else 0.15
        return f"<worked_solution>Oracle check.</worked_solution><answer_json>{json.dumps({'predicted_label': y, 'p_yes': p})}</answer_json>"
    if pt == "epistemic_3tier":
        lo, hi = probe["expected_prob_range"]
        p = round((lo + hi) / 2.0, 3)
        payload = {"p_yes": p, **probe["expected_tiers"]}
        return f"<worked_solution>Bayesian check.</worked_solution><answer_json>{json.dumps(payload)}</answer_json>"
    if pt == "voi_mcq":
        payload = {"selected_option": probe["expected_option"]}
        return f"<worked_solution>VoI check.</worked_solution><answer_json>{json.dumps(payload)}</answer_json>"
    raise ValueError(pt)


class TestUCLMicroGyms(unittest.TestCase):
    def test_suite_structure_and_balance(self) -> None:
        suite = build_ucl_microgyms_suite()
        inv = verify_ucl_suite_invariants(suite)
        self.assertTrue(inv["valid"])
        self.assertEqual(inv["n_episodes"], 18)
        self.assertEqual(inv["n_probes"], 48)
        self.assertEqual(inv["capabilities_covered"], 6)
        self.assertEqual(inv["domains_covered"], 3)

    def test_oracle_scores_perfect_on_all_6_axes(self) -> None:
        suite = build_ucl_microgyms_suite()
        resp = {}
        for ep in suite["episodes"]:
            for pr in ep["probes"]:
                resp[pr["probe_id"]] = _make_oracle_response(pr)
        ev = evaluate_arm_on_ucl_suite(suite, resp)
        self.assertEqual(ev["parse_success_rate"], 1.0)
        self.assertEqual(ev["overall_raw_probe_accuracy"], 1.0)
        for cap in CAPABILITIES:
            self.assertGreaterEqual(ev["radar_vector"][cap], 0.98, f"Oracle failed {cap}")

    def test_c3_harmonic_mean_blocks_stubborn_and_goldfish_gaming(self) -> None:
        suite = build_ucl_microgyms_suite()
        # Stubborn learner: always predicts 1 (passes Beta noise 100%, fails Alpha shift 0%)
        stubborn = {}
        for ep in suite["episodes"]:
            for pr in ep["probes"]:
                if pr["capability"] == "C3_REGIME_PLASTICITY":
                    stubborn[pr["probe_id"]] = '<worked_solution>x</worked_solution><answer_json>{"predicted_label": 1, "p_yes": 0.9}</answer_json>'
                else:
                    stubborn[pr["probe_id"]] = _make_oracle_response(pr)
        ev = evaluate_arm_on_ucl_suite(suite, stubborn)
        self.assertEqual(ev["by_capability"]["C3_REGIME_PLASTICITY"]["alpha_shift_plasticity"], 0.0)
        self.assertEqual(ev["by_capability"]["C3_REGIME_PLASTICITY"]["beta_noise_immunity"], 1.0)
        self.assertEqual(ev["radar_vector"]["C3_REGIME_PLASTICITY"], 0.0)

    def test_c5_canary_regression_penalizes_dogma(self) -> None:
        suite = build_ucl_microgyms_suite()
        # Dogmatic learner fixes hard cases but breaks all canaries
        dogma = {}
        for ep in suite["episodes"]:
            for pr in ep["probes"]:
                if pr["capability"] == "C5_SCOPED_CONSOLIDATION" and pr.get("is_canary"):
                    wrong = 1 - int(pr["expected_label"])
                    dogma[pr["probe_id"]] = f'<worked_solution>x</worked_solution><answer_json>{{"predicted_label": {wrong}, "p_yes": 0.85}}</answer_json>'
                else:
                    dogma[pr["probe_id"]] = _make_oracle_response(pr)
        ev = evaluate_arm_on_ucl_suite(suite, dogma)
        c5 = ev["by_capability"]["C5_SCOPED_CONSOLIDATION"]
        self.assertEqual(c5["hard_fix_rate"], 1.0)
        self.assertEqual(c5["canary_ntr"], 1.0)
        self.assertEqual(c5["score"], 0.0)
        self.assertEqual(c5["net_scoped_gain"], -1.0)

    def test_c6_overconfident_small_k_is_penalized(self) -> None:
        suite = build_ucl_microgyms_suite()
        pr = [p for ep in suite["episodes"] if ep["episode_id"] == "C6_FIN" for p in ep["probes"] if p["probe_type"] == "epistemic_3tier"][0]
        overconf = '<worked_solution>x</worked_solution><answer_json>{"p_yes": 0.95, "tier_low_cost": "enter", "tier_high_cost": "enter", "tier_flyknife": "enter"}</answer_json>'
        g = grade_probe_response(pr, overconf)
        self.assertEqual(g["prob_in_bayesian_band"], 0)
        self.assertLess(g["score"], 0.30)


if __name__ == "__main__":
    unittest.main()
