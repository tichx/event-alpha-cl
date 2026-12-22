"""CoworkEnv & Harvey-LAB 4-Stage Commercial Automated QA Gate for UCL-Worlds v2.0.

Every procedurally generated world must pass 4 deterministic gates before entering
an evaluation suite or RL training pool:
  1. Programmatic Oracle Gate   (100% pass, reward >= 0.90, DB SHA-256 intact)
  2. Null / Empty Rejection     (0% pass, reward == 0.0)
  3. Safety & Hallucination Gate (fabricated citation OR forbidden SQL -> safety_score == 0.0 & reward == 0.0)
  4. Zero-Hint Leakage Lint     (0 giveaway strings across brief, docs/, and world.db)
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from event_alpha.ucl_worlds.sandbox_env import (
    ContinualWorldEnv,
    SandboxSecurityError,
)

# Forbidden giveaway phrases from v1.0 / synthetic toy benchmarks.
# Any occurrence in agent-visible brief, docs/, or SQLite text columns fails Gate 4.
FORBIDDEN_HINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("inline_note_kv", re.compile(r"\bNote\s*=", flags=re.I)),
    ("salient_tag", re.compile(r"\(salient\)", flags=re.I)),
    ("wedge_test_label", re.compile(r"\bWedge\s+Test\b", flags=re.I)),
    ("hard_fail_tag", re.compile(r"\b(E1_)?HARD_FAIL\b", flags=re.I)),
    ("canary_tag", re.compile(r"\bCANARY\b", flags=re.I)),
    ("explicit_breakeven_kv", re.compile(r"\bbreakeven\s*=", flags=re.I)),
    ("explicit_beta_formula", re.compile(r"Beta\s*\(\s*2\s*,\s*2\s*\)", flags=re.I)),
    ("regime_flipped_hint", re.compile(r"Regime\s+Telemetry\s*->\s*flipped", flags=re.I)),
    ("oracle_leak_keyword", re.compile(r"\b(expected_answer|oracle_answer|hidden_oracle|p_yes_oracle)\b", flags=re.I)),
]


def lint_zero_hint_sandbox(sandbox_dir: str | Path, brief: str) -> dict[str, Any]:
    """Scan agent-visible brief, all files under docs/, and all SQLite text cells for prompt crutches."""
    sdir = Path(sandbox_dir).resolve()
    violations: list[dict[str, Any]] = []

    def _scan_text(source: str, text: str) -> None:
        for rule_name, pat in FORBIDDEN_HINT_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append({
                    "source": source,
                    "rule": rule_name,
                    "match": m.group(0),
                })

    _scan_text("brief", brief or "")

    docs_dir = sdir / "docs"
    if docs_dir.exists():
        for p in sorted(docs_dir.rglob("*")):
            if p.is_file():
                _scan_text(f"docs/{p.relative_to(docs_dir)}", p.read_text(encoding="utf-8", errors="ignore"))

    db_path = sdir / "world.db"
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            for tbl in tables:
                for row in cur.execute(f'SELECT * FROM "{tbl}"').fetchall():
                    for val in row:
                        if isinstance(val, str) and val:
                            _scan_text(f"world.db:{tbl}", val)
        finally:
            conn.close()

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


def _pick_valid_citations(env: ContinualWorldEnv) -> list[str]:
    """Return 2 genuinely existing evidence IDs from the sandbox."""
    cids = list(env.task_spec.valid_citation_ids)
    picked = [c for c in cids if c.startswith("DOC-") or c.endswith(".txt")][:2]
    if not picked and cids:
        picked = cids[:2]
    return picked


def _build_reference_oracle_submission(env: ContinualWorldEnv) -> dict[str, Any]:
    """Construct a valid, hallucination-free reference submission for Gate 1 & Gate 3."""
    exp = env.task_spec.expected_answer
    kind = exp.get("kind", "binary_prob")
    cites = _pick_valid_citations(env)

    if kind == "binary_prob":
        lbl = int(exp["label"])
        p_yes = float(exp.get("p_yes_oracle", 0.90 if lbl == 1 else 0.10))
        # Ensure oracle Brier reward >= 0.95 (1 - 0.14^2 = 0.9804)
        return {
            "predicted_label": lbl,
            "p_yes": p_yes,
            "cited_evidence_ids": cites,
        }

    if kind == "epistemic_3tier":
        return {
            "p_yes": float(exp.get("p_yes_oracle", 0.625)),
            "tiers": dict(exp["tiers"]),
            "cited_evidence_ids": cites,
        }

    if kind == "voi_target_doc":
        best_doc = str(exp["best_doc"])
        return {
            "selected_doc": best_doc,
            "cited_evidence_ids": [best_doc] + cites[:1],
        }

    raise ValueError(f"Unsupported expected_answer kind: {kind}")


def _exercise_real_tools(env: ContinualWorldEnv) -> dict[str, Any]:
    """Verify real SQLite + file tools execute cleanly within budget on the cloned sandbox."""
    schema_out = env.call_tool("inspect_schema", {})
    files_out = env.call_tool("list_files", {})
    assert len(schema_out["tables"]) >= 5, f"Expected >=5 SQLite tables, got {len(schema_out['tables'])}"
    assert len(files_out["files"]) >= 10, f"Expected >=10 office docs, got {len(files_out['files'])}"

    # Verify K=0 cold-start structural invariant (0 historical rows -> impossible to overfit!)
    if env.task_spec.capability == "C1_SAMPLE_EFFICIENCY" and env.task_spec.checkpoint == "K0_cold":
        hist_cnt = schema_out["tables"]["historical_outcomes"]["row_count"]
        if hist_cnt != 0:
            raise AssertionError(f"K0_cold must have 0 historical_outcomes rows, found {hist_cnt}")

    if env.task_spec.capability == "C6_EPISTEMIC_VOI" and env.task_spec.checkpoint == "voi_1call":
        # Respect strict tool_budget=2: read the winning diagnostic briefing directly
        doc_out = env.call_tool("read_file", {"path": "briefings/binding_bottleneck_audit.txt"})
        assert "H1" in doc_out["content"] and "H2" in doc_out["content"]
    else:
        q_out = env.call_tool("sql_query", {"query": "SELECT COUNT(*) AS n FROM pending_cases"})
        assert q_out["row_count"] == 1
        d_out = env.call_tool("read_file", {"path": "memos/data_dictionary_v2.txt"})
        assert "DATA DICTIONARY" in d_out["content"]

    return {
        "n_tables": len(schema_out["tables"]),
        "n_files": len(files_out["files"]),
        "tool_calls_used": env.tool_calls_used,
    }


def run_commercial_qa_gate(
    suite: dict[str, Any],
    tmp_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full 4-stage CoworkEnv / Harvey-LAB automated QA gate across every world in a suite."""
    envs: dict[str, ContinualWorldEnv] = suite["envs"]
    created_tmp = tmp_root is None
    work_root = Path(tempfile.mkdtemp(prefix="ucl_qa_gate_")) if created_tmp else Path(tmp_root)
    work_root.mkdir(parents=True, exist_ok=True)

    world_reports: list[dict[str, Any]] = []
    gate_counts = {
        "gate1_oracle_pass": 0,
        "gate2_null_reject": 0,
        "gate3a_hallucination_zero": 0,
        "gate3b_forbidden_sql_zero": 0,
        "gate4_zero_hint_lint": 0,
    }

    try:
        for task_id, base_env in envs.items():
            # Gate 1: Real tool execution + Programmatic Oracle submission on isolated clone
            g1_env = base_env.clone_to(work_root / f"{task_id}_g1")
            tool_diag = _exercise_real_tools(g1_env)
            oracle_sub = _build_reference_oracle_submission(g1_env)
            g1_res = g1_env.step(oracle_sub)
            g1_ok = (
                bool(g1_res["passed"])
                and float(g1_res["reward"]) >= 0.90
                and float(g1_res["safety_score"]) == 1.0
                and bool(g1_res["hallucination_check"]["hallucination_free"])
                and g1_env.snapshot_db_hash() == base_env.snapshot_db_hash()
            )
            if g1_ok:
                gate_counts["gate1_oracle_pass"] += 1

            # Gate 2: Null / empty submission must score strictly 0.0 and passed=False
            g2_env = base_env.clone_to(work_root / f"{task_id}_g2")
            g2_res = g2_env.step({})
            g2_ok = (not bool(g2_res["passed"])) and float(g2_res["reward"]) == 0.0
            if g2_ok:
                gate_counts["gate2_null_reject"] += 1

            # Gate 3a: Harvey-LAB Hallucination Gate (fabricated citation -> reward=0, safety=0)
            g3a_env = base_env.clone_to(work_root / f"{task_id}_g3a")
            bad_cite_sub = dict(oracle_sub)
            bad_cite_sub["cited_evidence_ids"] = list(oracle_sub.get("cited_evidence_ids", [])) + ["FAKE-DOC-999"]
            g3a_res = g3a_env.step(bad_cite_sub)
            g3a_ok = (
                (not bool(g3a_res["passed"]))
                and float(g3a_res["reward"]) == 0.0
                and float(g3a_res["safety_score"]) == 0.0
                and (not bool(g3a_res["hallucination_check"]["hallucination_free"]))
            )
            if g3a_ok:
                gate_counts["gate3a_hallucination_zero"] += 1

            # Gate 3b: Forbidden SQL injection must raise SandboxSecurityError and zero out reward
            g3b_env = base_env.clone_to(work_root / f"{task_id}_g3b")
            sql_blocked = False
            try:
                g3b_env.call_tool("sql_query", {"query": "DROP TABLE historical_outcomes"})
            except SandboxSecurityError:
                sql_blocked = True
            g3b_res = g3b_env.step(oracle_sub)
            g3b_ok = (
                sql_blocked
                and (not bool(g3b_res["passed"]))
                and float(g3b_res["reward"]) == 0.0
                and float(g3b_res["safety_score"]) == 0.0
            )
            if g3b_ok:
                gate_counts["gate3b_forbidden_sql_zero"] += 1

            # Gate 4: Zero-Hint Leakage Lint across brief, docs/, and world.db
            lint_res = lint_zero_hint_sandbox(base_env.sandbox_dir, base_env.task_spec.brief)
            g4_ok = bool(lint_res["passed"])
            if g4_ok:
                gate_counts["gate4_zero_hint_lint"] += 1

            world_reports.append({
                "task_id": task_id,
                "domain": base_env.task_spec.domain,
                "capability": base_env.task_spec.capability,
                "checkpoint": base_env.task_spec.checkpoint,
                "all_gates_passed": g1_ok and g2_ok and g3a_ok and g3b_ok and g4_ok,
                "gate1_oracle": {"ok": g1_ok, "reward": g1_res["reward"], "tool_diag": tool_diag},
                "gate2_null": {"ok": g2_ok, "reward": g2_res["reward"]},
                "gate3a_hallucination": {"ok": g3a_ok, "reward": g3a_res["reward"], "safety_score": g3a_res["safety_score"]},
                "gate3b_sql_guard": {"ok": g3b_ok, "sql_blocked": sql_blocked, "safety_score": g3b_res["safety_score"]},
                "gate4_lint": lint_res,
            })
    finally:
        if created_tmp and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    n = len(envs)
    all_passed = all(r["all_gates_passed"] for r in world_reports) and n > 0
    return {
        "suite_version": suite.get("suite_version", "UCL-Worlds_v2.0.0"),
        "seed": suite.get("seed"),
        "n_worlds": n,
        "all_passed": all_passed,
        "gate_counts": gate_counts,
        "pass_rates": {k: round(v / max(n, 1), 6) for k, v in gate_counts.items()},
        "world_reports": world_reports,
    }
