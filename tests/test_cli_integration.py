"""End-to-End Integration & Security Hygiene Tests for `event-alpha` CLI Package."""
from __future__ import annotations

import io
import json
from pathlib import Path
from contextlib import redirect_stdout
import unittest

from event_alpha.cli import main as cli_main

BENCH_ROOT = Path(__file__).resolve().parent.parent


class TestEventAlphaCLIIntegration(unittest.TestCase):
    def _run_cli_json(self, argv: list[str]) -> dict | list:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(argv)
        self.assertEqual(rc, 0, f"CLI {argv} exited with {rc}")
        return json.loads(buf.getvalue())

    def test_status_json_and_human(self) -> None:
        data = self._run_cli_json(["status", "--json"])
        self.assertIsInstance(data, dict)
        self.assertEqual(data["verified_dataset"]["total_tasks"], 320)
        self.assertEqual(data["verified_dataset"]["tier1_gyms_tasks"], 240)
        self.assertEqual(data["verified_dataset"]["tier2_vault_tasks"], 80)
        self.assertTrue(data["verified_dataset"]["all_12_axioms_passed"])
        self.assertTrue(data["prospective_live_arena"]["merkle_integrity_verified"])
        self.assertGreater(data["verifier_meta_evaluation"]["multiclass_cohens_kappa"], 0.90)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["status"])
        self.assertEqual(rc, 0)
        self.assertIn("EventAlpha-CL v1.0 System & Dataset Status", buf.getvalue())

    def test_audit_dataset_cached(self) -> None:
        res = self._run_cli_json(["audit-dataset"])
        self.assertEqual(res["total_tasks"], 320)
        self.assertTrue(res["all_12_axioms_passed"])
        self.assertEqual(len(res["axioms"]), 12)

    def test_meta_eval_cli(self) -> None:
        table = self._run_cli_json(["meta-eval"])
        self.assertEqual(len(table), 3)
        swiss = next(r for r in table if "Swiss-Cheese" in r["grader_name"])
        self.assertGreater(swiss["cohens_kappa_multiclass"], 0.95)
        self.assertEqual(swiss["lucky_guess_fpr"], 0.0)
        self.assertEqual(swiss["paraphrase_fnr"], 0.0)

    def test_run_experiments_cached_cli(self) -> None:
        res = self._run_cli_json(["run-experiments", "--cached"])
        self.assertEqual(res["exp1_compositional_emergence"]["n_profiles"], 180)
        self.assertGreater(
            res["exp1_compositional_emergence"]["above_threshold_mean_bp"],
            res["exp1_compositional_emergence"]["below_threshold_mean_bp"] + 80.0,
        )
        p6 = res["exp2_cl_paradigms_battle"]["P6_Structured_Credit_Assignment_CL"]
        self.assertGreater(p6["net_factor_neutral_alpha_bp"], 25.0)
        self.assertEqual(len(res["exp3_clean_room_llm_ablation"]), 4)

    def test_verify_v1_clean_room_trials(self) -> None:
        v1_tasks = Path("/home/antigravity/Event_Alpha_Benchmark_v1/tasks/v1_tasks.json")
        v1_trials = Path("/home/antigravity/Event_Alpha_Benchmark_v1/runs/baseline_v1/raw_trials.jsonl")
        if v1_tasks.exists() and v1_trials.exists():
            res = self._run_cli_json(
                ["verify", "--tasks", str(v1_tasks), "--responses", str(v1_trials), "--k", "3"]
            )
            self.assertEqual(res["tasks_evaluated"], 8)
            self.assertEqual(res["total_trials_evaluated"], 23)
            self.assertGreaterEqual(res["mean_verified_pass_at_1"], 0.85)

    def test_live_settle_dry_check_and_human_exam_export(self) -> None:
        live = self._run_cli_json(["live-settle", "--dry-check"])
        self.assertTrue(live["manifest_verified"])
        self.assertEqual(live["counts"]["total_markets"], 32)

        exam = self._run_cli_json(["export-human-exam"])
        self.assertEqual(exam["total_questions"], 24)
        self.assertIn("Senior Buy-Side PM / 2x-Cost Positive-Sharpe Hurdle", exam["industry_reference_anchor_lines"])

    def test_zero_secret_leakage_across_repository(self) -> None:
        secret_prefix = "ek_" + "g14c58"
        checked_files = 0
        for path in BENCH_ROOT.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or ".egg-info" in path.parts:
                continue
            if path.suffix in {".py", ".json", ".jsonl", ".md", ".toml"}:
                txt = path.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn(secret_prefix, txt, f"Secret token prefix leaked into {path}")
                checked_files += 1
        self.assertGreater(checked_files, 20)


if __name__ == "__main__":
    unittest.main()
