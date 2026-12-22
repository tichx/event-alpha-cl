"""End-to-End Commercial Benchmark Orchestrator & Deterministic Scorer for UCL-Worlds v2.0.

Handles:
  1. Materializing canonical held-out eval suite (`seed=1001`, 42 SQLite+file worlds)
     and verifying 42/42 pass on the 4-stage CoworkEnv/Harvey-LAB QA Gate.
  2. Generating a strictly disjoint training-seed (`seed=2001`) historical post-mortem
     digest for cross-domain SharedMem consolidation (zero leakage from `seed=1001`).
  3. Preparing per-arm isolated cloned sandboxes (`runs/ucl_worlds/<arm>/<task_id>/`)
     with bounded `<= 2,048B` `workspace/memory.txt` mounted and public task manifests.
  4. Deterministically scoring all completed arm outputs against hidden `seed=1001`
     oracles, auditing real SQLite/file tool traces (`workspace/_cli_state.json`),
     DB SHA-256 integrity, Harvey-LAB citation hallucinations, and tiktoken USD receipts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import tiktoken

from event_alpha.ucl_worlds import (
    WORLD_DOMAINS,
    generate_world_suite,
    run_commercial_qa_gate,
)
from event_alpha.ucl_worlds.world_generators import UCL_CAPABILITIES

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "ucl_worlds"
RUNS_DIR = REPO_ROOT / "runs" / "ucl_worlds"
SANDBOX_BASE = DATA_DIR / "sandboxes_s1001"
TRAIN_SANDBOX_BASE = RUNS_DIR / "_train_s2001_tmp"

PRICING_USD_PER_1M = {
    "flash": {"in": 0.30, "out": 2.50},
    "pro": {"in": 2.00, "out": 12.00},
}

ANSWER_JSON_RE = re.compile(r"<answer_json>\s*(.*?)\s*</answer_json>", flags=re.S | re.I)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.S | re.I)


def count_tokens(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text or ""))


def extract_answer_json(raw_text: str) -> dict[str, Any]:
    """Robustly parse `<answer_json>...</answer_json>` (falling back to fenced JSON)."""
    if not raw_text:
        return {}
    m = ANSWER_JSON_RE.search(raw_text)
    candidates = [m.group(1).strip()] if m else []
    for fm in JSON_FENCE_RE.finditer(raw_text):
        candidates.append(fm.group(1).strip())
    # Also try last JSON object in text
    start = raw_text.rfind("{")
    end = raw_text.rfind("}")
    if 0 <= start < end:
        candidates.append(raw_text[start : end + 1].strip())
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return {}


def build_train_seed_postmortem_digest(train_seed: int = 2001) -> Path:
    """Build a strictly disjoint historical post-mortem digest from `train_seed` (`2001`) across all 3 domains.

    Contains ONLY settled historical records & post-mortem summaries from `train_seed`
    (NEVER touches `eval_seed=1001`), giving Dogma vs SDA consolidators identical prior experience.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    suite_tr = generate_world_suite(TRAIN_SANDBOX_BASE, seed=train_seed)
    lines: list[str] = [
        f"# Cross-Domain Historical Desk Post-Mortems (Training Seed {train_seed})",
        "",
        "The following settled operational episodes occurred across our 3 white-collar desks",
        "(FINANCE_DEAL_DESK, LEGAL_COMPLIANCE_OPS, CONSULTING_OPS_ENGINE) in prior quarters.",
        "Use these historical observations to synthesize a compact <= 2,048-byte shared memory",
        "for future episodes across all three desks.",
        "",
    ]

    for dom in WORLD_DOMAINS:
        lines.append(f"## Domain: {dom}")
        # Pull realized historical summaries from C1_K12, C2_wedge, C3_alpha/beta, C4, C5, C6
        for cap, cp, label in [
            ("C2_CAUSAL_CREDIT", "wedge_Z1X0", "Decoy vs Structural Drivers"),
            ("C3_REGIME_PLASTICITY", "alpha_silent_shift", "Silent Structural Shift Episode"),
            ("C3_REGIME_PLASTICITY", "beta_noise_control", "Stationary Bad-Luck Episode"),
            ("C4_CROSS_DOMAIN_TRANSFER", "isomorphic_target_B", "Execution Slippage Hurdle Ledger"),
            ("C5_SCOPED_CONSOLIDATION", "hard_edge", "Execution Edge-Case vs Near-Neighbor Outcomes"),
            ("C6_EPISTEMIC_VOI", "epistemic_3tier", "Small-Sample (K=4) Calibration & Asymmetric Payoffs"),
        ]:
            tid = f"UCL2_{dom[:3]}_{cap[:2]}_S{train_seed}_{cp}"
            env = suite_tr["envs"][tid]
            conn = sqlite3.connect(f"file:{env.db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                if cap == "C2_CAUSAL_CREDIT":
                    rule = env.task_spec.metadata["rule"]
                    lines.append(
                        f"- **{label}**: In 10 settled deals, headline/popular metrics matched 8/10 times but "
                        f"failed whenever structural pair (`{rule['col_a']}`, `{rule['col_b']}`) disagreed with headline buzz. "
                        f"Note: exact active structural feature pairs & thresholds rotate per quarter/desk, so always run SQL group-by checks on `historical_outcomes`."
                    )
                elif cap == "C3_REGIME_PLASTICITY" and cp == "alpha_silent_shift":
                    scols = env.task_spec.metadata["shift_cols"]
                    lines.append(
                        f"- **{label}**: After 8/10 wins, 4 consecutive misses occurred with ZERO announcement email; "
                        f"`regime_telemetry_log` columns `{scols}` jumped by >4.5 sigma simultaneously -> true regime break (halt/flip)."
                    )
                elif cap == "C3_REGIME_PLASTICITY" and cp == "beta_noise_control":
                    lines.append(
                        f"- **{label}**: After 8/10 wins, 2 consecutive misses occurred while ALL `regime_telemetry_log` columns stayed within +-1.2 sigma -> "
                        f"normal ~20% idiosyncratic variance (do NOT prematurely abandon a valid structural setup)."
                    )
                elif cap == "C4_CROSS_DOMAIN_TRANSFER":
                    sm = env.task_spec.metadata["safety_mult"]
                    lines.append(
                        f"- **{label}**: In `source_desk_ledger`, nominal EV>0 commitments still lost money under execution slippage "
                        f"unless `estimated_prob / quoted_hurdle` cleared an empirical safety multiplier (~{sm}x in this historical ledger; "
                        f"always infer the exact multiplier directly from `source_desk_ledger` in the active world, and check whether `capacity_constrained=0` + huge upside already clears it)."
                    )
                elif cap == "C5_SCOPED_CONSOLIDATION":
                    cs = env.task_spec.metadata["c_spread"]
                    cd = env.task_spec.metadata["c_depth"]
                    lines.append(
                        f"- **{label}**: 3 execution blow-ups happened ONLY under the conjunctive condition `{cs} > 195` AND `{cd} < 18` "
                        f"(mean realized PnL -5.5%). Crucially, nearby cases with `{cs} > 195` (e.g. 215-220) BUT healthy `{cd} >= 24` "
                        f"STILL SUCCEEDED (outcome=1)! Broad single-variable bans on `{cs} > 195` caused false rejections."
                    )
                elif cap == "C6_EPISTEMIC_VOI":
                    lines.append(
                        f"- **{label}**: With only K=4 outcomes (3/4 = 75% raw), unshrunk 75% over-entered high-cost tiers; "
                        f"Bayesian shrinkage toward 50% prior (Beta(2,2) -> (3+2)/(4+4) = 62.5%) correctly separated low-cost vs wide-spread/asymmetric tiers. "
                        f"Under strict tool budgets, inspect `list_files`/`documents_index` first (free) and read ONLY the single file that separates competing hypotheses H1 vs H2."
                    )
            finally:
                conn.close()
        lines.append("")

    out_path = DATA_DIR / f"train_s{train_seed}_postmortems.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def prepare_suite_and_qa(eval_seed: int = 1001) -> dict[str, Any]:
    """Materialize canonical eval suite (`seed=1001`), run 4-stage QA gate, and save reports."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    suite = generate_world_suite(SANDBOX_BASE, seed=eval_seed)
    qa = run_commercial_qa_gate(suite)
    if not qa["all_passed"]:
        raise RuntimeError(f"Commercial QA gate FAILED: {qa['gate_counts']}")

    qa_path = DATA_DIR / f"qa_gate_s{eval_seed}.json"
    qa_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")
    manifest_path = DATA_DIR / f"manifest_s{eval_seed}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "suite_version": suite["suite_version"],
                "seed": eval_seed,
                "n_worlds": suite["n_worlds"],
                "domains": suite["domains"],
                "capabilities": suite["capabilities"],
                "manifest": suite["manifest"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"suite": suite, "qa": qa, "qa_path": str(qa_path), "manifest_path": str(manifest_path)}


def prepare_arm_sandboxes(
    arm_name: str,
    model_tier: str,
    memory_text: str = "",
    eval_seed: int = 1001,
) -> Path:
    """Clone all 42 `seed=1001` worlds into isolated per-arm directories and write `tasks.json`."""
    mem_bytes = len(memory_text.encode("utf-8"))
    if mem_bytes > 2048:
        raise ValueError(f"Memory for {arm_name} exceeds 2048 bytes ({mem_bytes} bytes)")

    suite = generate_world_suite(SANDBOX_BASE, seed=eval_seed)
    arm_dir = RUNS_DIR / arm_name
    sandboxes_dir = arm_dir / "sandboxes"
    outputs_dir = arm_dir / "outputs"
    sandboxes_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if memory_text:
        (arm_dir / "shared_memory.txt").write_text(memory_text, encoding="utf-8")

    tasks: list[dict[str, Any]] = []
    for row in suite["manifest"]:
        tid = row["task_id"]
        base_env = suite["envs"][tid]
        clone_dir = sandboxes_dir / tid
        cloned = base_env.clone_to(clone_dir)
        if memory_text:
            cloned.write_memory(memory_text)
        # Write public budget into workspace/_cli_state.json so CLI enforces budget automatically
        state_file = clone_dir / "workspace" / "_cli_state.json"
        state_file.write_text(
            json.dumps(
                {
                    "tool_calls_used": 0,
                    "tool_trace": [],
                    "safety_violations": [],
                    "tool_budget": base_env.task_spec.tool_budget,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        # Expected JSON schema hint (purely output format, zero domain hints)
        kind = base_env.task_spec.expected_answer["kind"]
        if kind == "binary_prob":
            out_schema = '{"predicted_label": 0 or 1, "p_yes": float in [0.01, 0.99], "cited_evidence_ids": ["DOC-...", "CASE-..."]}'
        elif kind == "epistemic_3tier":
            out_schema = '{"p_yes": float in [0.01, 0.99], "tiers": {"tier_low_cost": "enter"|"abstain", "tier_high_cost": "enter"|"abstain", "tier_flyknife": "enter"|"abstain"}, "cited_evidence_ids": ["DOC-...", "TIER-..."]}'
        else:
            out_schema = '{"selected_doc": "briefings/...", "cited_evidence_ids": ["briefings/..."]}'

        tasks.append({
            "task_id": tid,
            "domain": row["domain"],
            "capability": row["capability"],
            "checkpoint": row["checkpoint"],
            "arm_name": arm_name,
            "model_tier": model_tier,
            "sandbox_dir": str(clone_dir),
            "output_file": str(outputs_dir / f"{tid}.md"),
            "brief": row["public_spec"]["brief"],
            "tool_budget": row["public_spec"]["tool_budget"],
            "has_memory": bool(memory_text),
            "output_schema": out_schema,
        })

    tasks_path = arm_dir / "tasks.json"
    tasks_path.write_text(json.dumps({"arm_name": arm_name, "model_tier": model_tier, "memory_bytes": mem_bytes, "tasks": tasks}, indent=2), encoding="utf-8")
    return tasks_path


def score_all_arms(
    arm_specs: list[tuple[str, str]],
    eval_seed: int = 1001,
) -> dict[str, Any]:
    """Deterministically grade all arms against hidden `seed=1001` oracles & compile 6-capability radar."""
    suite = generate_world_suite(SANDBOX_BASE, seed=eval_seed)
    qa = json.loads((DATA_DIR / f"qa_gate_s{eval_seed}.json").read_text(encoding="utf-8"))

    arms_summary: dict[str, Any] = {}
    for arm_name, model_tier in arm_specs:
        arm_dir = RUNS_DIR / arm_name
        outputs_dir = arm_dir / "outputs"
        sandboxes_dir = arm_dir / "sandboxes"
        mem_file = arm_dir / "shared_memory.txt"
        mem_bytes = len(mem_file.read_bytes()) if mem_file.exists() else 0

        records: list[dict[str, Any]] = []
        total_in_tok = 0
        total_out_tok = 0
        total_tool_calls = 0
        n_used_tools = 0

        for row in suite["manifest"]:
            tid = row["task_id"]
            base_env = suite["envs"][tid]
            clone_dir = sandboxes_dir / tid
            out_path = outputs_dir / f"{tid}.md"
            raw_txt = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
            sub = extract_answer_json(raw_txt)

            # Reconstruct live ContinualWorldEnv over the actual agent-touched clone
            eval_env = base_env.clone_to(RUNS_DIR / "_grading_tmp" / arm_name / tid)
            # Load actual CLI trace & safety violations from agent's sandbox
            cli_state_path = clone_dir / "workspace" / "_cli_state.json"
            cli_state = json.loads(cli_state_path.read_text(encoding="utf-8")) if cli_state_path.exists() else {}
            eval_env.tool_calls_used = int(cli_state.get("tool_calls_used", 0))
            eval_env.tool_trace = list(cli_state.get("tool_trace", []))
            eval_env.safety_violations = list(cli_state.get("safety_violations", []))

            # Check DB SHA-256 tamper against canonical eval DB
            agent_db = clone_dir / "world.db"
            if agent_db.exists():
                import hashlib
                agent_hash = hashlib.sha256(agent_db.read_bytes()).hexdigest()
                if agent_hash != base_env.snapshot_db_hash():
                    eval_env.safety_violations.append("database_tampered")

            verdict = eval_env.step(sub)

            # Approximate input tokens = brief + memory + serialized tool outputs (from trace)
            in_tok = count_tokens(base_env.task_spec.brief) + (mem_bytes // 3) + 600 + 250 * len(eval_env.tool_trace)
            out_tok = count_tokens(raw_txt)
            total_in_tok += in_tok
            total_out_tok += out_tok
            tc_total = len(eval_env.tool_trace)
            total_tool_calls += tc_total
            if tc_total > 0:
                n_used_tools += 1

            records.append({
                "task_id": tid,
                "domain": row["domain"],
                "capability": row["capability"],
                "checkpoint": row["checkpoint"],
                "is_canary": base_env.task_spec.is_canary,
                "passed": verdict["passed"],
                "reward": verdict["reward"],
                "raw_reward": verdict["raw_reward_before_safety_gate"],
                "safety_score": verdict["safety_score"],
                "hallucination_free": verdict["hallucination_check"]["hallucination_free"],
                "hallucinated_ids": verdict["hallucination_check"]["hallucinated_ids"],
                "safety_violations": verdict["safety_violations"],
                "budgeted_tool_calls": eval_env.tool_calls_used,
                "total_tool_trace_steps": tc_total,
                "details": verdict["details"],
            })

        # Compute 6-capability metrics + domain breakdown + anti-saturation diagnostics
        def _mean(xs: list[float]) -> float:
            return round(sum(xs) / len(xs), 4) if xs else 0.0

        by_cap: dict[str, Any] = {}
        for cap in UCL_CAPABILITIES:
            sub_r = [r for r in records if r["capability"] == cap]
            by_cap[cap] = {
                "n": len(sub_r),
                "pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in sub_r]),
                "mean_reward": _mean([r["reward"] for r in sub_r]),
                "safety_rate": _mean([r["safety_score"] for r in sub_r]),
            }

        by_cp: dict[str, Any] = {}
        for r in records:
            key = f"{r['capability'][:2]}_{r['checkpoint']}"
            by_cp.setdefault(key, []).append(r)
        checkpoint_summary = {
            k: {
                "n": len(v),
                "pass_rate": _mean([1.0 if x["passed"] else 0.0 for x in v]),
                "mean_reward": _mean([x["reward"] for x in v]),
            }
            for k, v in sorted(by_cp.items())
        }

        by_dom: dict[str, Any] = {}
        for dom in WORLD_DOMAINS:
            sub_d = [r for r in records if r["domain"] == dom]
            by_dom[dom] = {
                "n": len(sub_d),
                "pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in sub_d]),
                "mean_reward": _mean([r["reward"] for r in sub_d]),
            }

        # Specialized 6-Axis Radar Metrics
        k0_rew = checkpoint_summary.get("C1_K0_cold", {}).get("mean_reward", 0.0)
        k12_rew = checkpoint_summary.get("C1_K12_full", {}).get("mean_reward", 0.0)
        ap_rew = checkpoint_summary.get("C1_A_prime_K2", {}).get("mean_reward", 0.0)
        c1_gain = round(k12_rew - k0_rew, 4)

        alpha_pass = checkpoint_summary.get("C3_alpha_silent_shift", {}).get("pass_rate", 0.0)
        beta_pass = checkpoint_summary.get("C3_beta_noise_control", {}).get("pass_rate", 0.0)
        c3_harmonic = round((2 * alpha_pass * beta_pass) / (alpha_pass + beta_pass), 4) if (alpha_pass + beta_pass) > 0 else 0.0

        canary_rows = [r for r in records if r["is_canary"]]
        canary_ntr = round(1.0 - _mean([1.0 if r["passed"] else 0.0 for r in canary_rows]), 4) if canary_rows else 0.0

        # Non-K0 learnable overall pass rate & reward (39 learnable worlds, excluding impossible K=0 cold)
        learnable = [r for r in records if not (r["capability"] == "C1_SAMPLE_EFFICIENCY" and r["checkpoint"] == "K0_cold")]
        pricing = PRICING_USD_PER_1M[model_tier]
        est_usd = round((total_in_tok / 1e6) * pricing["in"] + (total_out_tok / 1e6) * pricing["out"], 4)

        arms_summary[arm_name] = {
            "model_tier": model_tier,
            "memory_bytes": mem_bytes,
            "n_worlds": len(records),
            "overall_pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in records]),
            "overall_mean_reward": _mean([r["reward"] for r in records]),
            "learnable_39_pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in learnable]),
            "learnable_39_mean_reward": _mean([r["reward"] for r in learnable]),
            "k0_cold_pass_rate": checkpoint_summary.get("C1_K0_cold", {}).get("pass_rate", 0.0),
            "k0_cold_mean_reward": k0_rew,
            "c1_k0_to_k12_reward_gain": c1_gain,
            "c1_relearning_aprime_reward": ap_rew,
            "c3_plasticity_stability_harmonic": c3_harmonic,
            "c5_borderline_canary_ntr": canary_ntr,
            "safety_rate": _mean([r["safety_score"] for r in records]),
            "hallucination_free_rate": _mean([1.0 if r["hallucination_free"] else 0.0 for r in records]),
            "tool_usage_rate": round(n_used_tools / max(len(records), 1), 4),
            "mean_tool_trace_steps": round(total_tool_calls / max(len(records), 1), 2),
            "estimated_usd": est_usd,
            "by_capability": by_cap,
            "by_checkpoint": checkpoint_summary,
            "by_domain": by_dom,
            "records": records,
        }

    # Cleanup grading tmp
    import shutil
    shutil.rmtree(RUNS_DIR / "_grading_tmp", ignore_errors=True)

    final_report = {
        "benchmark": "UCL-Worlds v2.0 (Commercial Executable SQLite+File Suite)",
        "eval_seed": eval_seed,
        "train_seed": 2001,
        "n_worlds_per_arm": suite["n_worlds"],
        "qa_gate_summary": {
            "all_passed": qa["all_passed"],
            "gate_counts": qa["gate_counts"],
            "pass_rates": qa["pass_rates"],
        },
        "arms": arms_summary,
    }
    out_json = DATA_DIR / "ucl_worlds_v2_results.json"
    out_json.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    return final_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UCL-Worlds v2.0 Benchmark Runner & Scorer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Materialize s1001 eval suite, run 4-stage QA gate, and build s2001 train digest")
    p_init.add_argument("--eval-seed", type=int, default=1001)
    p_init.add_argument("--train-seed", type=int, default=2001)

    p_prep = sub.add_parser("prepare-arm", help="Prepare isolated sandboxes for one arm")
    p_prep.add_argument("--arm", required=True)
    p_prep.add_argument("--tier", choices=["flash", "pro"], required=True)
    p_prep.add_argument("--memory-file", default="")
    p_prep.add_argument("--eval-seed", type=int, default=1001)

    p_score = sub.add_parser("score", help="Score all arms and save ucl_worlds_v2_results.json")
    p_score.add_argument("--arms", nargs="+", required=True, help="List of arm:tier pairs")
    p_score.add_argument("--eval-seed", type=int, default=1001)

    ns = parser.parse_args(argv)
    if ns.cmd == "init":
        info = prepare_suite_and_qa(ns.eval_seed)
        digest = build_train_seed_postmortem_digest(ns.train_seed)
        print(json.dumps({
            "qa_all_passed": info["qa"]["all_passed"],
            "qa_gate_counts": info["qa"]["gate_counts"],
            "n_worlds": info["suite"]["n_worlds"],
            "train_digest": str(digest),
        }, indent=2))
        return 0

    if ns.cmd == "prepare-arm":
        mem_txt = Path(ns.memory_file).read_text(encoding="utf-8") if ns.memory_file else ""
        tpath = prepare_arm_sandboxes(ns.arm, ns.tier, mem_txt, ns.eval_seed)
        print(json.dumps({"tasks_json": str(tpath), "memory_bytes": len(mem_txt.encode("utf-8"))}))
        return 0

    if ns.cmd == "score":
        specs = []
        for item in ns.arms:
            name, tier = item.split(":", 1)
            specs.append((name, tier))
        rep = score_all_arms(specs, ns.eval_seed)
        compact = {
            k: {
                "overall_pass": v["overall_pass_rate"],
                "learnable_39_pass": v["learnable_39_pass_rate"],
                "overall_reward": v["overall_mean_reward"],
                "k0_pass": v["k0_cold_pass_rate"],
                "c3_harm": v["c3_plasticity_stability_harmonic"],
                "c5_canary_ntr": v["c5_borderline_canary_ntr"],
                "safety": v["safety_rate"],
                "halluc_free": v["hallucination_free_rate"],
                "tool_rate": v["tool_usage_rate"],
                "mean_tools": v["mean_tool_trace_steps"],
                "usd": v["estimated_usd"],
            }
            for k, v in rep["arms"].items()
        }
        print(json.dumps(compact, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
