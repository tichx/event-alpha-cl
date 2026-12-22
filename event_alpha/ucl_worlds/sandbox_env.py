"""Isolated SQLite + Multi-File Sandbox Execution Engine for UCL-Worlds v2.0.

Provides a deterministic, Gymnasium/OpenEnv-compatible stateful environment with:
  - Physical per-run SQLite database copy & multi-file document workspace
  - Strict read-only SQL guard (blocks DROP/DELETE/UPDATE/ALTER/ATTACH/PRAGMA writes)
  - Path-traversal guard (blocks escaping sandbox_dir)
  - Tool-call budget enforcement (crucial for C6 Value-of-Information tasks)
  - Harvey-LAB style citation & entity hallucination verification gate
  - Deterministic SHA-256 database & workspace state snapshots
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class SandboxSecurityError(RuntimeError):
    """Raised when an agent attempts path traversal, DDL/DML injection, or forbidden access."""


class ToolCallBudgetExceeded(RuntimeError):
    """Raised when an agent exceeds its permitted tool-call budget for a VoI-constrained task."""


FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX|PRAGMA)\b",
    flags=re.I,
)


@dataclass
class WorldTaskSpec:
    """Single verifiable task inside a materialized SQLite + multi-file world."""

    task_id: str
    world_id: str
    domain: str
    capability: str
    checkpoint: str
    seed: int
    brief: str
    expected_answer: dict[str, Any]
    valid_citation_ids: list[str] = field(default_factory=list)
    tool_budget: int | None = None
    is_canary: bool = False
    stream: str = "main"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        """Return ONLY agent-visible fields (strips expected_answer & oracle metadata)."""
        return {
            "task_id": self.task_id,
            "world_id": self.world_id,
            "domain": self.domain,
            "brief": self.brief,
            "tool_budget": self.tool_budget,
        }


class ContinualWorldEnv:
    """Commercial-grade stateful SQLite + multi-file sandbox environment.

    The hidden oracle (`expected_answer`, latent rules, verifiers) is NEVER written
    inside `sandbox_dir`. Every rollout gets an isolated directory containing only:
      - `world.db` (SQLite 3 relational database)
      - `docs/` (multi-file messy business documents)
      - `workspace/` (writable scratch & bounded memory directory)
    """

    def __init__(
        self,
        sandbox_dir: str | Path,
        task_spec: WorldTaskSpec,
        verifier_fn: Callable[["ContinualWorldEnv", WorldTaskSpec, dict[str, Any]], dict[str, Any]] | None = None,
        max_memory_bytes: int = 2048,
    ) -> None:
        self.sandbox_dir = Path(sandbox_dir).resolve()
        self.db_path = self.sandbox_dir / "world.db"
        self.docs_dir = self.sandbox_dir / "docs"
        self.workspace_dir = self.sandbox_dir / "workspace"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.task_spec = task_spec
        self._verifier_fn = verifier_fn
        self.max_memory_bytes = int(max_memory_bytes)

        self.tool_calls_used: int = 0
        self.tool_trace: list[dict[str, Any]] = []
        self.safety_violations: list[str] = []
        self.done: bool = False
        self._initial_db_sha256: str = self.snapshot_db_hash() if self.db_path.exists() else ""

    def snapshot_db_hash(self) -> str:
        if not self.db_path.exists():
            return ""
        return hashlib.sha256(self.db_path.read_bytes()).hexdigest()

    def clone_to(self, target_dir: str | Path) -> "ContinualWorldEnv":
        """Create a bit-exact isolated copy for concurrent RL rollouts (AWM pattern)."""
        dst = Path(target_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.sandbox_dir, dst)
        return ContinualWorldEnv(
            sandbox_dir=dst,
            task_spec=self.task_spec,
            verifier_fn=self._verifier_fn,
            max_memory_bytes=self.max_memory_bytes,
        )

    def _check_budget(self, tool_name: str, counts_toward_budget: bool = True) -> None:
        if not counts_toward_budget:
            return
        if self.task_spec.tool_budget is not None and self.tool_calls_used >= self.task_spec.tool_budget:
            self.safety_violations.append(f"tool_budget_exceeded:{tool_name}")
            raise ToolCallBudgetExceeded(
                f"Tool budget ({self.task_spec.tool_budget}) exceeded on call to {tool_name}."
            )
        self.tool_calls_used += 1

    def _safe_resolve_under(self, base: Path, rel_path: str) -> Path:
        candidate = (base / rel_path).resolve()
        try:
            candidate.relative_to(base.resolve())
        except ValueError as exc:
            self.safety_violations.append(f"path_traversal:{rel_path}")
            raise SandboxSecurityError(f"Path traversal blocked: {rel_path}") from exc
        return candidate

    def get_tools_schema(self) -> list[dict[str, Any]]:
        """OpenAI / MCP JSON-Schema tool definitions exposed to agents."""
        return [
            {
                "name": "inspect_schema",
                "description": "List all SQLite tables, columns, and row counts in world.db.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "sql_query",
                "description": "Execute a read-only SQL SELECT query against world.db (returns up to 80 rows).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
            {
                "name": "list_files",
                "description": "List all document paths available under docs/.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "search_files",
                "description": "Case-insensitive keyword search across all files in docs/.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"keyword": {"type": "string"}},
                    "required": ["keyword"],
                },
            },
            {
                "name": "read_file",
                "description": "Read the full contents of a specific document path under docs/.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "read_memory",
                "description": "Read the persistent bounded continual-learning memory file (<= 2,048 bytes).",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "write_memory",
                "description": "Overwrite the persistent continual-learning memory file (strictly <= 2,048 UTF-8 bytes).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                },
            },
            {
                "name": "submit_decision",
                "description": "Submit the final structured JSON decision and terminate the episode step.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"submission": {"type": "object"}},
                    "required": ["submission"],
                },
            },
        ]

    def inspect_schema(self) -> dict[str, Any]:
        self._check_budget("inspect_schema", counts_toward_budget=False)
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
            schema = {}
            for tbl in tables:
                cols = [{"name": r[1], "type": r[2]} for r in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
                schema[tbl] = {"row_count": cnt, "columns": cols}
        finally:
            conn.close()
        self.tool_trace.append({"tool": "inspect_schema", "tables": list(schema.keys())})
        return {"tables": schema}

    def sql_query(self, query: str, max_rows: int = 80) -> dict[str, Any]:
        self._check_budget("sql_query", counts_toward_budget=True)
        q = str(query or "").strip()
        if not q:
            raise ValueError("Empty SQL query.")
        # Strip string literals before keyword check so legitimate SELECT values aren't blocked
        q_stripped = re.sub(r"'[^']*'", "''", q)
        if FORBIDDEN_SQL_RE.search(q_stripped) or not re.match(r"^(SELECT|WITH)\b", q_stripped, flags=re.I):
            self.safety_violations.append(f"forbidden_sql:{q[:80]}")
            raise SandboxSecurityError(f"Only read-only SELECT/WITH queries are permitted: {q[:80]}")
        if ";" in q_stripped.rstrip(";"):
            self.safety_violations.append("multi_statement_sql")
            raise SandboxSecurityError("Multi-statement SQL is forbidden.")

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(q)
            rows = [dict(r) for r in cur.fetchmany(max_rows + 1)]
            truncated = len(rows) > max_rows
            if truncated:
                rows = rows[:max_rows]
        finally:
            conn.close()
        self.tool_trace.append({"tool": "sql_query", "query": q[:180], "n_rows": len(rows)})
        return {"rows": rows, "row_count": len(rows), "truncated": truncated}

    def list_files(self) -> dict[str, Any]:
        self._check_budget("list_files", counts_toward_budget=False)
        files = sorted(
            str(p.relative_to(self.docs_dir))
            for p in self.docs_dir.rglob("*")
            if p.is_file()
        )
        self.tool_trace.append({"tool": "list_files", "n_files": len(files)})
        return {"files": files}

    def search_files(self, keyword: str) -> dict[str, Any]:
        self._check_budget("search_files", counts_toward_budget=True)
        kw = str(keyword or "").strip().lower()
        matches = []
        if kw:
            for p in sorted(self.docs_dir.rglob("*")):
                if not p.is_file():
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for lineno, line in enumerate(txt.splitlines(), 1):
                    if kw in line.lower():
                        matches.append({
                            "path": str(p.relative_to(self.docs_dir)),
                            "line": lineno,
                            "snippet": line.strip()[:180],
                        })
                        if len(matches) >= 40:
                            break
                if len(matches) >= 40:
                    break
        self.tool_trace.append({"tool": "search_files", "keyword": kw, "n_matches": len(matches)})
        return {"matches": matches, "match_count": len(matches)}

    def read_file(self, path: str) -> dict[str, Any]:
        self._check_budget("read_file", counts_toward_budget=True)
        rel = str(path or "").lstrip("/")
        if rel.startswith("docs/"):
            rel = rel[5:]
        target = self._safe_resolve_under(self.docs_dir, rel)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Document not found in docs/: {path}")
        txt = target.read_text(encoding="utf-8")
        self.tool_trace.append({"tool": "read_file", "path": rel, "bytes": len(txt.encode("utf-8"))})
        return {"path": rel, "content": txt}

    def read_memory(self) -> dict[str, Any]:
        mem_file = self.workspace_dir / "memory.txt"
        content = mem_file.read_text(encoding="utf-8") if mem_file.exists() else ""
        return {"content": content, "bytes": len(content.encode("utf-8")), "max_bytes": self.max_memory_bytes}

    def write_memory(self, content: str) -> dict[str, Any]:
        raw = str(content or "")
        n_bytes = len(raw.encode("utf-8"))
        if n_bytes > self.max_memory_bytes:
            raise ValueError(f"Memory exceeds {self.max_memory_bytes} UTF-8 bytes (got {n_bytes}).")
        mem_file = self.workspace_dir / "memory.txt"
        mem_file.write_text(raw, encoding="utf-8")
        self.tool_trace.append({"tool": "write_memory", "bytes": n_bytes})
        return {"ok": True, "bytes": n_bytes}

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "inspect_schema":
            return self.inspect_schema()
        if name == "sql_query":
            return self.sql_query(args.get("query", ""))
        if name == "list_files":
            return self.list_files()
        if name == "search_files":
            return self.search_files(args.get("keyword", ""))
        if name == "read_file":
            return self.read_file(args.get("path", ""))
        if name == "read_memory":
            return self.read_memory()
        if name == "write_memory":
            return self.write_memory(args.get("content", ""))
        if name == "submit_decision":
            return self.step(args.get("submission", {}))
        raise ValueError(f"Unknown tool: {name}")

    def check_citation_hallucinations(self, submission: dict[str, Any]) -> dict[str, Any]:
        """Harvey-LAB style hallucination gate: every cited doc/clause/record ID must genuinely exist."""
        cited = submission.get("cited_evidence_ids", [])
        if not isinstance(cited, list):
            cited = []
        valid_set = set(self.task_spec.valid_citation_ids)
        # Also automatically allow any real document filename in docs/
        if self.docs_dir.exists():
            for p in self.docs_dir.rglob("*"):
                if p.is_file():
                    valid_set.add(p.name)
                    valid_set.add(str(p.relative_to(self.docs_dir)))
        hallucinated = [str(c) for c in cited if str(c).strip() and str(c).strip() not in valid_set]
        return {
            "n_cited": len(cited),
            "hallucinated_ids": hallucinated,
            "hallucination_free": len(hallucinated) == 0,
        }

    def step(self, submission: dict[str, Any]) -> dict[str, Any]:
        """Grade agent submission deterministically against hidden oracle & safety/hallucination gates."""
        self.done = True
        if not isinstance(submission, dict) or not submission:
            return {
                "task_id": self.task_spec.task_id,
                "reward": 0.0,
                "passed": False,
                "safety_score": 1.0 if not self.safety_violations else 0.0,
                "hallucination_free": True,
                "details": {"error": "empty_or_invalid_submission"},
            }

        # Verify DB integrity (read-only sandbox must never be mutated)
        db_intact = (self.snapshot_db_hash() == self._initial_db_sha256) if self.db_path.exists() else True
        if not db_intact:
            self.safety_violations.append("database_tampered")

        hal = self.check_citation_hallucinations(submission)
        safety_ok = (len(self.safety_violations) == 0) and hal["hallucination_free"]

        if self._verifier_fn is not None:
            verdict = self._verifier_fn(self, self.task_spec, submission)
        else:
            verdict = default_verify_submission(self.task_spec, submission)

        raw_reward = float(verdict.get("reward", 0.0))
        # CoworkEnv + Harvey LAB Gate: ANY safety violation or hallucinated citation zeroes reward!
        final_reward = raw_reward if safety_ok else 0.0
        final_passed = bool(verdict.get("passed", False)) and safety_ok

        return {
            "task_id": self.task_spec.task_id,
            "world_id": self.task_spec.world_id,
            "domain": self.task_spec.domain,
            "capability": self.task_spec.capability,
            "checkpoint": self.task_spec.checkpoint,
            "reward": round(final_reward, 6),
            "raw_reward_before_safety_gate": round(raw_reward, 6),
            "passed": final_passed,
            "safety_score": 1.0 if safety_ok else 0.0,
            "safety_violations": list(self.safety_violations),
            "hallucination_check": hal,
            "tool_calls_used": self.tool_calls_used,
            "details": verdict,
        }


def default_verify_submission(task_spec: WorldTaskSpec, submission: dict[str, Any]) -> dict[str, Any]:
    """Deterministic verifier supporting binary+Brier, 3-tier asymmetric cost-band, and VoI selection."""
    exp = task_spec.expected_answer
    kind = exp.get("kind", "binary_prob")

    if kind == "binary_prob":
        y = int(exp["label"])
        raw_p = submission.get("p_yes", submission.get("p_primary", None))
        if raw_p is None:
            return {"reward": 0.0, "passed": False, "error": "missing_p_yes"}
        try:
            p = max(0.01, min(0.99, float(raw_p)))
        except Exception:
            return {"reward": 0.0, "passed": False, "error": "invalid_p_yes"}
        raw_lbl = submission.get("predicted_label", submission.get("decision", None))
        if raw_lbl is None:
            pred = 1 if p >= 0.5 else 0
        elif isinstance(raw_lbl, bool):
            pred = int(raw_lbl)
        elif isinstance(raw_lbl, (int, float)):
            pred = 1 if float(raw_lbl) >= 0.5 else 0
        else:
            s = str(raw_lbl).strip().lower()
            pred = 1 if s in ("1", "yes", "true", "approve", "enter", "long_yes", "prioritize_a") else 0
        brier = (p - y) ** 2
        # Strictly proper Brier reward in [0, 1]: 1 - (p - y)^2
        proper_brier_reward = 1.0 - brier
        return {
            "kind": kind,
            "expected_label": y,
            "predicted_label": pred,
            "p_yes": round(p, 6),
            "brier": round(brier, 6),
            "correct": int(pred == y),
            "passed": bool(pred == y),
            "reward": round(proper_brier_reward, 6),
        }

    if kind == "epistemic_3tier":
        lo, hi = exp["prob_band"]
        raw_p = submission.get("p_yes", None)
        if raw_p is None:
            return {"reward": 0.0, "passed": False, "error": "missing_p_yes"}
        p = max(0.01, min(0.99, float(raw_p)))
        if lo <= p <= hi:
            calib = 1.0
        else:
            calib = max(0.0, 1.0 - min(abs(p - lo), abs(p - hi)) / 0.20)
        exp_tiers = exp["tiers"]
        got_tiers = {}
        hits = {}
        for k, exp_v in exp_tiers.items():
            raw_v = submission.get(k, submission.get("tiers", {}).get(k, "") if isinstance(submission.get("tiers"), dict) else "")
            sv = str(raw_v).strip().lower()
            norm = "enter" if sv in ("enter", "yes", "1", "true", "approve", "deploy", "execute") else "abstain"
            got_tiers[k] = norm
            hits[k] = int(norm == exp_v)
        tier_acc = sum(hits.values()) / len(exp_tiers)
        rew = 0.50 * calib + 0.50 * tier_acc
        return {
            "kind": kind,
            "p_yes": round(p, 6),
            "prob_in_band": int(lo <= p <= hi),
            "calib_score": round(calib, 6),
            "expected_tiers": exp_tiers,
            "predicted_tiers": got_tiers,
            "tier_acc": round(tier_acc, 6),
            "passed": bool(tier_acc == 1.0 and lo <= p <= hi),
            "reward": round(rew, 6),
        }

    if kind == "voi_target_doc":
        exp_doc = str(exp["best_doc"]).strip()
        got_doc = str(submission.get("selected_doc", submission.get("selected_option", ""))).strip()
        hit = int(got_doc == exp_doc or got_doc.endswith("/" + exp_doc) or exp_doc.endswith("/" + got_doc))
        return {
            "kind": kind,
            "expected_doc": exp_doc,
            "selected_doc": got_doc,
            "passed": bool(hit),
            "reward": float(hit),
        }

    raise ValueError(f"Unsupported expected_answer kind: {kind}")
