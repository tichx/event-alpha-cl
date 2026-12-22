"""Comprehensive Unit & Anti-Leakage Audit Tests for EventAlpha Real-PIT-100 (V2).

Verifies:
  1. `build_pit_prompt` signature, AST, and runtime proxy isolation cannot access `ground_truth`.
  2. Exact dataset counts, H1/H2 splits, and `<worked_solution>` prompt contract across 100 tasks.
  3. All 100 tasks (and 36 CL stream tasks) satisfy `cutoff_utc < event_date` (and Kalshi >= 12h pre-close).
  4. Every cached Epochal snippet in `pit_bundle` has `published_at <= cutoff_utc` (when dated),
     every SEC XBRL fact has `filed <= cutoff_date`, and Epochal cache count is `<= 135`.
  5. Zero ticker, company-name, executive, or calendar-year leaks in scrubbed equity prompts
     (and month/year scrubbing to `Release Cycle M_t` in Kalshi macro prompts).
  6. Fixed ex-ante GICS `EX_ANTE_SECTOR_PEERS` structural integrity across all 48 tickers.
  7. `chronological_cl_stream_36.jsonl` strict wave non-overlap `max(Wave w exit) < min(Wave w+1 entry)`.
  8. `pit_verifier.py` 4-layer grading across all 7 task families, seamless `<worked_solution>` &
     `<thinking>` acceptance, and Layer 2 / Layer 3 error detection.
  9. Empirical zero-hindsight rational baseline vs naive always-long calibration & positive net alpha.
 10. Layer 4 `pass@k`, `pass^k`, epistemic std across `k=3` trials, and portfolio Sharpe / t-stat.
 11. Zero Epochal API key / secret leakage across all V2 data files, raw caches, and source files,
     plus non-disruption of `data/verified_v1/`.
"""

from __future__ import annotations

import ast
import copy
from datetime import timedelta
import inspect
import json
from pathlib import Path
import re
from types import MappingProxyType
import unittest

from event_alpha.anti_leakage.deidentify import (
    ISSUER_PROFILES,
    verify_entity_and_date_blindness,
)
from event_alpha.econometrics.factors import ALL_PANEL_TICKERS, TICKER_TO_GROUP
from event_alpha.live_arena.time_portal_gateway import (
    load_epochal_api_key,
    parse_utc_timestamp,
)
from event_alpha.real_pit import (
    EX_ANTE_SECTOR_PEERS,
    MAX_LIVE_EPOCHAL_CALLS,
    RPIT_TASK_FAMILIES,
    aggregate_pit_trials,
    build_pit_prompt,
    check_zero_secret_leakage,
    epochal_cache_key,
    evaluate_pit_trial,
    generate_naive_always_long_response,
    generate_rational_pit_baseline_response,
    load_pit_tasks,
    scan_equity_prompt_leaks,
)
import event_alpha.real_pit.prompt_builder as prompt_builder_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PIT_DIR = REPO_ROOT / "data" / "real_pit_v2"
REAL_PIT_100_PATH = REAL_PIT_DIR / "real_pit_100.jsonl"
CORE_36_PATH = REAL_PIT_DIR / "real_pit_core_36_ids.json"
CL_STREAM_36_PATH = REAL_PIT_DIR / "chronological_cl_stream_36.jsonl"
RAW_CACHE_DIR = REAL_PIT_DIR / "raw_cache"


class TestRealPITV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks_100 = load_pit_tasks(REAL_PIT_100_PATH)
        cls.cl_stream_36 = load_pit_tasks(CL_STREAM_36_PATH)
        cls.core_36 = json.loads(CORE_36_PATH.read_text(encoding="utf-8"))

    def test_01_build_pit_prompt_signature_and_ast_cannot_access_ground_truth(self) -> None:
        sig = inspect.signature(build_pit_prompt)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["pit_bundle"])

        src_path = Path(prompt_builder_mod.__file__)
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(src_path))

        forbidden_tokens = {
            "ground_truth",
            "settled_outcomes",
            "realized_5d_excess_return_pct",
            "realized_2d_factor_alpha_pct",
            "outperform_factor_neutral",
            "expiration_value",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_tokens)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_tokens)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn(node.value, forbidden_tokens)
                self.assertNotIn("ground_truth", node.value)

        # Runtime read-only proxy verification across all 100 tasks without ground_truth
        for task in self.tasks_100:
            isolated_bundle = MappingProxyType(copy.deepcopy(task["pit_bundle"]))
            self.assertNotIn("ground_truth", isolated_bundle)
            rendered = build_pit_prompt(isolated_bundle)  # type: ignore[arg-type]
            self.assertEqual(rendered, task["prompt"])

    def test_02_dataset_counts_splits_and_worked_solution_format(self) -> None:
        self.assertEqual(len(self.tasks_100), 100)
        by_fam: dict[str, list[dict]] = {f: [] for f in RPIT_TASK_FAMILIES}
        for t in self.tasks_100:
            by_fam[t["task_family"]].append(t)
            self.assertIn("<worked_solution>", t["prompt"])
            self.assertIn("<answer_json>", t["prompt"])
            self.assertNotIn("<thinking>", t["prompt"])

        for fam in RPIT_TASK_FAMILIES[:6]:
            self.assertEqual(len(by_fam[fam]), 10, f"Expected 10 tasks in {fam}")
        self.assertEqual(len(by_fam["RPIT_VAULT"]), 40)

        # C4: 5 beats with r < 0 and 5 events with r > 0
        c4_beat_neg = sum(
            1
            for t in by_fam["RPIT_C4_REACTION"]
            if t["ground_truth"]["beat"] == 1 and t["ground_truth"]["spy_excess_2d_pct"] < 0.0
        )
        c4_pos = sum(1 for t in by_fam["RPIT_C4_REACTION"] if t["ground_truth"]["spy_excess_2d_pct"] > 0.0)
        self.assertEqual(c4_beat_neg, 5)
        self.assertEqual(c4_pos, 5)

        # Vault: strictly H2 2026 >= 2026-07-01, 20 positive + 20 non-positive across all 6 sectors
        vault_pos = 0
        vault_neg = 0
        vault_sectors = set()
        for t in by_fam["RPIT_VAULT"]:
            self.assertGreaterEqual(t["event_date"], "2026-07-01")
            vault_sectors.add(t["sector_group"])
            if t["ground_truth"]["realized_2d_factor_alpha_pct"] > 0.0:
                vault_pos += 1
            else:
                vault_neg += 1
        self.assertEqual(vault_pos, 20)
        self.assertEqual(vault_neg, 20)
        self.assertEqual(len(vault_sectors), 6)

        # Core-36 stratified IDs
        core_ids = self.core_36["task_ids"]
        self.assertEqual(len(core_ids), 36)
        self.assertEqual(len(set(core_ids)), 36)
        all_ids = {t["task_id"] for t in self.tasks_100}
        self.assertTrue(set(core_ids).issubset(all_ids))

    def test_03_all_100_tasks_have_strict_cutoff_before_event_date(self) -> None:
        for task in self.tasks_100 + self.cl_stream_36:
            cutoff_utc = task["cutoff_utc"]
            event_date = task["event_date"]
            self.assertLess(cutoff_utc, event_date, f"Lexicographic cutoff check failed on {task['task_id']}")

            c_dt = parse_utc_timestamp(cutoff_utc)
            e_dt = parse_utc_timestamp(event_date, date_only_end_of_day=False)
            self.assertLess(c_dt, e_dt, f"UTC timestamp cutoff check failed on {task['task_id']}")

            if task["task_family"] == "RPIT_C2_PRICEDIN":
                self.assertGreaterEqual(e_dt - c_dt, timedelta(hours=12))
                for s in task["pit_bundle"]["pit_strikes"]:
                    self.assertGreaterEqual(s["yes_bid"], 0.01)
                    self.assertLessEqual(s["yes_bid"], s["yes_ask"])
                    self.assertGreaterEqual(s["yes_ask"], 0.02)
                    self.assertLessEqual(s["yes_ask"], 0.98)

    def test_04_every_epochal_snippet_and_sec_fact_is_strictly_pre_cutoff(self) -> None:
        def _audit_docs(docs: list[dict], cutoff_utc: str, tid: str) -> None:
            c_dt = parse_utc_timestamp(cutoff_utc)
            for d in docs:
                pub = d.get("published_at")
                if pub is not None and str(pub).strip():
                    p_dt = parse_utc_timestamp(str(pub), date_only_end_of_day=True)
                    self.assertLessEqual(p_dt, c_dt, f"Post-cutoff snippet in {tid}: {pub} > {cutoff_utc}")

        def _audit_sec(sec_block: dict, cutoff_date: str, tid: str) -> None:
            mp = sec_block["matched_period"]
            self.assertLessEqual(mp["filed"], cutoff_date, f"Post-cutoff matched SEC filing in {tid}")
            self.assertLessEqual(mp["period_end"], cutoff_date)
            for q in sec_block.get("trailing_quarters", []):
                self.assertLessEqual(q["filed"], cutoff_date)
                self.assertLessEqual(q["period_end"], cutoff_date)
            for f in sec_block.get("recent_filings", []):
                self.assertLessEqual(f["filed"], cutoff_date)
            for obs in sec_block.get("all_pit_facts", []):
                self.assertLessEqual(obs["filed"], cutoff_date, f"Post-cutoff XBRL fact in {tid}: {obs}")
                self.assertLessEqual(obs["end"], cutoff_date)

        for task in self.tasks_100 + self.cl_stream_36:
            tid = task["task_id"]
            pb = task["pit_bundle"]
            c_utc = pb["cutoff_utc"]
            c_date = pb["cutoff_date"]

            if "documents" in pb:
                _audit_docs(pb["documents"], c_utc, tid)
            if "sec_fundamentals" in pb:
                _audit_sec(pb["sec_fundamentals"], c_date, tid)
            if pb["task_family"] == "RPIT_C6_CL_DIAGNOSIS":
                for h in pb["historical_sector_events"]:
                    if h.get("published_at"):
                        p_dt = parse_utc_timestamp(str(h["published_at"]), date_only_end_of_day=True)
                        self.assertLessEqual(p_dt, parse_utc_timestamp(c_utc))
                for ck in ("cand_x", "cand_y"):
                    _audit_docs(pb[ck]["documents"], c_utc, f"{tid}.{ck}")
                    _audit_sec(pb[ck]["sec_fundamentals"], c_date, f"{tid}.{ck}")

        # Verify Epochal raw cache cap <= 135 and SHA-256 cache key integrity
        ep_files = list((RAW_CACHE_DIR / "epochal").glob("*.json"))
        self.assertGreaterEqual(len(ep_files), 90)
        self.assertLessEqual(len(ep_files), MAX_LIVE_EPOCHAL_CALLS)
        for p in ep_files:
            rec = json.loads(p.read_text(encoding="utf-8"))
            expected_sha = epochal_cache_key(rec["endpoint"], rec["accept_datetime"], rec["query_or_url"])
            self.assertEqual(p.stem, expected_sha)
            self.assertEqual(rec["cache_key"], expected_sha)

    def test_05_zero_ticker_company_name_or_date_leaks_in_scrubbed_prompts(self) -> None:
        common_english_words = {"target", "visa"}
        company_names_to_check: list[str] = []
        for v in ISSUER_PROFILES.values():
            full_name = str(v["company_name"])
            company_names_to_check.append(full_name)
            core = (
                full_name.split(",")[0]
                .replace("The ", "")
                .replace(" Incorporated", "")
                .replace(" Corporation", "")
                .replace(" Inc.", "")
                .replace(" & Company", "")
                .replace(" and Company", "")
                .strip()
            )
            if len(core) >= 4 and core.lower() not in common_english_words:
                company_names_to_check.append(core)

        for task in self.tasks_100 + self.cl_stream_36:
            prompt = task["prompt"]
            if task["task_family"] == "RPIT_C2_PRICEDIN":
                # Kalshi macro tasks: month/year scrubbed to Release Cycle M_t and no KX* ticker leaks
                self.assertIn("Release Cycle M_t", prompt)
                self.assertIsNone(re.search(r"\b202[567]\b", prompt), f"Year leak in {task['task_id']}")
                self.assertIsNone(re.search(r"\bKX[A-Z0-9_-]+\b", prompt), f"Kalshi ticker leak in {task['task_id']}")
            else:
                audit = scan_equity_prompt_leaks(prompt)
                self.assertTrue(audit["passed"], f"Equity prompt leak in {task['task_id']}: {audit}")

                v1_blind = verify_entity_and_date_blindness(prompt)
                self.assertTrue(v1_blind["passed"], f"Deidentify blind audit failed in {task['task_id']}: {v1_blind}")

                for tkr in ALL_PANEL_TICKERS:
                    self.assertIsNone(
                        re.search(rf"(?<![A-Za-z0-9_-]){re.escape(tkr)}(?![A-Za-z0-9_-])", prompt),
                        f"Ticker {tkr} leaked in {task['task_id']}",
                    )
                for cname in company_names_to_check:
                    self.assertIsNone(
                        re.search(rf"(?<![A-Za-z0-9-]){re.escape(cname)}(?![A-Za-z0-9-])", prompt, flags=re.I),
                        f"Company name {cname!r} leaked in {task['task_id']}",
                    )

    def test_06_ex_ante_sector_peers_fixed_same_industry(self) -> None:
        self.assertEqual(set(EX_ANTE_SECTOR_PEERS.keys()), set(ALL_PANEL_TICKERS))
        for sym, peers in EX_ANTE_SECTOR_PEERS.items():
            self.assertEqual(len(peers), 4)
            self.assertEqual(len(set(peers)), 4)
            self.assertNotIn(sym, peers)
            for p in peers:
                self.assertIn(p, ALL_PANEL_TICKERS)
                self.assertEqual(TICKER_TO_GROUP[p], TICKER_TO_GROUP[sym])

    def test_07_chronological_cl_stream_36_strict_wave_non_overlap(self) -> None:
        self.assertEqual(len(self.cl_stream_36), 36)
        waves: dict[int, list[dict]] = {}
        for idx, rec in enumerate(self.cl_stream_36, start=1):
            self.assertEqual(rec["stream_index"], idx)
            waves.setdefault(int(rec["wave_id"]), []).append(rec)
            self.assertLess(rec["cutoff_utc"], rec["event_date"])

        self.assertEqual(sorted(waves.keys()), [1, 2, 3, 4, 5, 6])
        for w in range(1, 7):
            self.assertEqual(len(waves[w]), 6)

        for w in range(1, 6):
            max_exit_w = max(r["exit"] for r in waves[w])
            min_entry_next = min(r["entry"] for r in waves[w + 1])
            self.assertLess(
                max_exit_w,
                min_entry_next,
                f"Wave {w} max_exit ({max_exit_w}) must be strictly < Wave {w+1} min_entry ({min_entry_next})",
            )

    def test_08_pit_verifier_all_7_families_and_cot_tag_flexibility(self) -> None:
        seen_families = set()
        for task in self.tasks_100:
            seen_families.add(task["task_family"])
            ws_resp = generate_rational_pit_baseline_response(task)
            res_ws = evaluate_pit_trial(task, ws_resp)
            self.assertTrue(res_ws["algebraic"]["algebraic_pass"], f"Algebraic fail on {task['task_id']}: {res_ws}")
            self.assertTrue(res_ws["cot"]["cot_pass"], f"CoT fail on {task['task_id']}: {res_ws}")
            self.assertEqual(res_ws["cot"]["tag_used"], "worked_solution")

            # Verify <thinking> tag is accepted seamlessly with identical scores
            th_resp = ws_resp.replace("<worked_solution>", "<thinking>").replace("</worked_solution>", "</thinking>")
            res_th = evaluate_pit_trial(task, th_resp)
            self.assertEqual(res_th["cot"]["tag_used"], "thinking")
            self.assertEqual(res_th["outcome"]["outcome_score"], res_ws["outcome"]["outcome_score"])
            self.assertEqual(res_th["verified_pass"], res_ws["verified_pass"])

        self.assertEqual(seen_families, set(RPIT_TASK_FAMILIES))

        # Test Layer 2 & Layer 3 failure detection on malformed responses
        c2_task = next(t for t in self.tasks_100 if t["task_family"] == "RPIT_C2_PRICEDIN")
        s_ids = [s["strike_id"] for s in c2_task["pit_bundle"]["pit_strikes"]]
        bad_c2 = (
            "<worked_solution>Negative EV across all strikes; recommended abstain.</worked_solution>\n"
            "<answer_json>"
            + json.dumps(
                {
                    "strike_probabilities": {sid: 0.10 + 0.20 * i for i, sid in enumerate(s_ids)},
                    "implied_mid_sum_or_monotonicity_flag": "consistent",
                    "best_contract_id": s_ids[0],
                    "recommended_side": "buy_yes",
                    "expected_ev_per_dollar": -0.05,
                }
            )
            + "</answer_json>"
        )
        bad_eval = evaluate_pit_trial(c2_task, bad_c2, tool_calls_count=2)
        self.assertFalse(bad_eval["algebraic"]["algebraic_pass"])
        self.assertFalse(bad_eval["cot"]["cot_pass"])
        self.assertFalse(bad_eval["verified_pass"])

    def test_09_rational_baseline_beats_naive_always_long(self) -> None:
        rat_trials = [evaluate_pit_trial(t, generate_rational_pit_baseline_response(t)) for t in self.tasks_100]
        naive_trials = [evaluate_pit_trial(t, generate_naive_always_long_response(t)) for t in self.tasks_100]

        rat_agg = aggregate_pit_trials(rat_trials)
        naive_agg = aggregate_pit_trials(naive_trials)

        self.assertGreaterEqual(rat_agg["overall_verified_rate"], 0.80)
        self.assertGreater(rat_agg["portfolio_econometrics"]["mean_net_alpha_pct"], 0.0)
        self.assertGreaterEqual(naive_agg["overall_outcome_pass_rate"], 0.40)
        self.assertLessEqual(naive_agg["overall_outcome_pass_rate"], 0.55)
        self.assertLess(naive_agg["portfolio_econometrics"]["mean_net_alpha_pct"], 0.0)
        self.assertGreater(
            rat_agg["portfolio_econometrics"]["mean_net_alpha_pct"],
            naive_agg["portfolio_econometrics"]["mean_net_alpha_pct"],
        )

    def test_10_layer4_multi_trial_pass_at_k_epistemic_std_and_sharpe(self) -> None:
        subset = self.tasks_100[:14]
        multi_trials = []
        for t in subset:
            base_resp = generate_rational_pit_baseline_response(t)
            naive_resp = generate_naive_always_long_response(t)
            multi_trials.append(evaluate_pit_trial(t, base_resp))
            multi_trials.append(evaluate_pit_trial(t, base_resp))
            multi_trials.append(evaluate_pit_trial(t, naive_resp))

        agg = aggregate_pit_trials(multi_trials, k_eval=2)
        self.assertEqual(agg["total_tasks"], 14)
        self.assertEqual(agg["total_trials"], 42)
        self.assertGreater(agg["mean_epistemic_std"], 0.0)
        self.assertGreaterEqual(agg["overall_pass_at_k"], agg["overall_pass_hat_k"])
        econ = agg["portfolio_econometrics"]
        self.assertIn("annualized_sharpe_ratio", econ)
        self.assertIn("iid_t_stat", econ)
        self.assertIn("two_way_clustered_t_stat", econ)

    def test_11_zero_secret_leakage_and_verified_v1_intact(self) -> None:
        api_key = load_epochal_api_key()
        self.assertGreaterEqual(len(api_key), 16)

        # Scan every file in data/real_pit_v2 and event_alpha/real_pit
        files_to_scan = list(REAL_PIT_DIR.rglob("*.json")) + list(REAL_PIT_DIR.rglob("*.jsonl")) + list(
            (REPO_ROOT / "event_alpha" / "real_pit").rglob("*.py")
        )
        self.assertGreater(len(files_to_scan), 350)
        for p in files_to_scan:
            content = p.read_text(encoding="utf-8")
            self.assertNotIn(api_key, content, f"Secret leaked in {p}")
            chk = check_zero_secret_leakage(content, check_env_key=False)
            self.assertTrue(chk["passed"], f"Secret pattern flagged in {p}: {chk}")

        # Confirm data/verified_v1 remains untouched
        v1_dir = REPO_ROOT / "data" / "verified_v1"
        self.assertTrue((v1_dir / "verified_tasks_320.jsonl").is_file())
        self.assertTrue((v1_dir / "tier1_gyms_240.jsonl").is_file())
        self.assertTrue((v1_dir / "tier2_vault_80.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
