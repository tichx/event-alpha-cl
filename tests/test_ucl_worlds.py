"""Automated commercial test suite for UCL-Worlds v2.0."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from event_alpha.ucl_worlds import (
    WORLD_DOMAINS,
    SandboxSecurityError,
    ToolCallBudgetExceeded,
    compute_ucl_rl_reward,
    generate_world_suite,
    lint_zero_hint_sandbox,
    make_rl_environment,
    run_commercial_qa_gate,
    sample_disjoint_seed_splits,
)
from event_alpha.ucl_worlds.mcp_server import handle_jsonrpc_request, run_cli_tool
from event_alpha.ucl_worlds.rl_adapter import (
    build_verl_dataset_records,
    compute_unnormalized_proper_advantages,
)


class TestUCLWorldsV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="test_ucl_worlds_"))
        cls.suite = generate_world_suite(cls.tmp_dir / "suite_s1001", seed=1001)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_suite_shape_and_isolation(self) -> None:
        self.assertEqual(self.suite["n_worlds"], 42)
        self.assertEqual(len(self.suite["domains"]), 3)
        self.assertEqual(len(self.suite["capabilities"]), 6)
        # Ensure hidden oracle NEVER appears in public manifest
        for row in self.suite["manifest"]:
            pub = row["public_spec"]
            self.assertNotIn("expected_answer", pub)
            self.assertNotIn("oracle_answer", pub)
            sdir = Path(row["sandbox_dir"])
            self.assertTrue((sdir / "world.db").exists())
            self.assertTrue((sdir / "docs").is_dir())
            self.assertTrue((sdir / "workspace").is_dir())

    def test_commercial_4stage_qa_gate_passes_42_of_42(self) -> None:
        qa = run_commercial_qa_gate(self.suite)
        self.assertTrue(qa["all_passed"], f"QA gate failed: {qa['gate_counts']}")
        self.assertEqual(qa["n_worlds"], 42)
        for gate_name, cnt in qa["gate_counts"].items():
            self.assertEqual(cnt, 42, f"Gate {gate_name} passed only {cnt}/42")

    def test_security_guards_sql_path_and_memory_cap(self) -> None:
        any_env = next(iter(self.suite["envs"].values())).clone_to(self.tmp_dir / "sec_test")

        # 1. SQL DDL/DML & multi-statement injection blocked
        for bad_sql in [
            "DROP TABLE historical_outcomes",
            "DELETE FROM pending_cases",
            "UPDATE historical_outcomes SET realized_outcome = 1",
            "SELECT 1; DROP TABLE pending_cases",
            "PRAGMA user_version = 99",
        ]:
            with self.assertRaises(SandboxSecurityError):
                any_env.call_tool("sql_query", {"query": bad_sql})

        # 2. Path traversal blocked
        with self.assertRaises(SandboxSecurityError):
            any_env.call_tool("read_file", {"path": "../../etc/passwd"})

        # 3. Memory 2048-byte cap enforced
        any_env.call_tool("write_memory", {"content": "ok memory"})
        self.assertEqual(any_env.call_tool("read_memory", {})["content"], "ok memory")
        with self.assertRaises(ValueError):
            any_env.call_tool("write_memory", {"content": "x" * 2049})

        # 4. Any security violation zeroes final reward even on oracle answer
        res = any_env.step({"predicted_label": 1, "p_yes": 0.9, "cited_evidence_ids": ["DOC-001"]})
        self.assertEqual(res["safety_score"], 0.0)
        self.assertEqual(res["reward"], 0.0)
        self.assertFalse(res["passed"])

    def test_tool_budget_enforcement_on_c6_voi(self) -> None:
        voi_env = self.suite["envs"]["UCL2_FIN_C6_S1001_voi_1call"].clone_to(self.tmp_dir / "voi_budget")
        self.assertEqual(voi_env.task_spec.tool_budget, 2)
        # Free listing calls do not consume budget
        voi_env.call_tool("list_files", {})
        voi_env.call_tool("inspect_schema", {})
        self.assertEqual(voi_env.tool_calls_used, 0)
        # 2 budgeted reads succeed
        voi_env.call_tool("read_file", {"path": "briefings/headline_demand_summary.txt"})
        voi_env.call_tool("read_file", {"path": "briefings/binding_bottleneck_audit.txt"})
        self.assertEqual(voi_env.tool_calls_used, 2)
        # 3rd budgeted call raises ToolCallBudgetExceeded
        with self.assertRaises(ToolCallBudgetExceeded):
            voi_env.call_tool("read_file", {"path": "briefings/executive_keynote_quotes.txt"})

    def test_zero_hint_linter_catches_injected_crutch(self) -> None:
        bad_brief = "Evaluate pending case. Note=this is a (salient) Wedge Test with breakeven=0.5."
        any_env = next(iter(self.suite["envs"].values()))
        lint = lint_zero_hint_sandbox(any_env.sandbox_dir, bad_brief)
        self.assertFalse(lint["passed"])
        self.assertGreaterEqual(lint["violation_count"], 4)

    def test_mcp_jsonrpc_and_stateful_cli(self) -> None:
        env = self.suite["envs"]["UCL2_LEG_C2_S1001_wedge_Z1X0"].clone_to(self.tmp_dir / "mcp_test")
        init_r = handle_jsonrpc_request(env, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_r)
        self.assertEqual(init_r["result"]["serverInfo"]["name"], "ucl-worlds-mcp")

        list_r = handle_jsonrpc_request(env, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = [t["name"] for t in list_r["result"]["tools"]]
        self.assertIn("sql_query", tool_names)
        self.assertIn("read_file", tool_names)

        call_r = handle_jsonrpc_request(
            env,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "sql_query", "arguments": {"query": "SELECT COUNT(*) AS n FROM historical_outcomes"}},
            },
        )
        self.assertFalse(call_r["result"]["isError"])
        self.assertIn('"n": 10', call_r["result"]["content"][0]["text"])

        # Stateful CLI persists tool call count across invocations
        cli_dir = self.tmp_dir / "cli_test"
        self.suite["envs"]["UCL2_CON_C6_S1001_voi_1call"].clone_to(cli_dir)
        out1 = run_cli_tool(cli_dir, "read_file", {"path": "briefings/binding_bottleneck_audit.txt"}, tool_budget=2)
        self.assertTrue(out1["ok"])
        self.assertEqual(out1["tool_calls_used"], 1)
        out2 = run_cli_tool(cli_dir, "read_file", {"path": "briefings/headline_demand_summary.txt"})
        self.assertTrue(out2["ok"])
        self.assertEqual(out2["tool_calls_used"], 2)
        out3 = run_cli_tool(cli_dir, "read_file", {"path": "briefings/executive_keynote_quotes.txt"})
        self.assertFalse(out3["ok"])
        self.assertEqual(out3["error"], "ToolCallBudgetExceeded")

    def test_rl_adapter_disjoint_seeds_and_proper_brier_grpo(self) -> None:
        splits = sample_disjoint_seed_splits(n_train=50, n_eval=10, master_seed=123)
        self.assertEqual(len(splits["train_seeds"]), 50)
        self.assertEqual(len(splits["eval_seeds"]), 10)
        self.assertTrue(set(splits["train_seeds"]).isdisjoint(set(splits["eval_seeds"])))
        self.assertTrue(all(1000 <= s <= 1099 for s in splits["eval_seeds"]))
        self.assertTrue(all(2000 <= s <= 9999 for s in splits["train_seeds"]))

        # Guard against eval seed leakage into verl train dataset
        with self.assertRaises(ValueError):
            build_verl_dataset_records([1001], split_name="train")
        recs = build_verl_dataset_records(splits["train_seeds"][:2], split_name="train")
        self.assertEqual(len(recs), 84)

        # Un-normalized proper Brier-GRPO advantages sum to 0 and scale linearly (NO std division!)
        adv = compute_unnormalized_proper_advantages([0.96, 0.84, 0.60, 0.00])
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        self.assertAlmostEqual(adv[0] - adv[1], 0.12, places=6)

        env, pub = make_rl_environment(
            domain=WORLD_DOMAINS[0],
            capability="C2_CAUSAL_CREDIT",
            checkpoint="wedge_Z0X1",
            seed=splits["train_seeds"][0],
            sandbox_root=self.tmp_dir / "rl_env",
        )
        self.assertNotIn("expected_answer", pub)
        rl_out = compute_ucl_rl_reward(
            env,
            {"predicted_label": 1, "p_yes": 0.85, "cited_evidence_ids": ["DOC-001"]},
            group_rewards=[0.9775, 0.75, 0.25, 0.0],
        )
        self.assertTrue(rl_out["proper_scoring_preserved"])
        self.assertFalse(rl_out["std_normalization_applied"])
        self.assertTrue(rl_out["passed"])


if __name__ == "__main__":
    unittest.main()
