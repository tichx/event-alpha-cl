"""EventAlpha-SDA v4.0 — Full Clean-Room Orchestrator on 2x Expanded 336-Task Benchmark.

Evaluates ALL 5 Continual-Learning Strategic Upgrades across `D_train_240` (`N = 240`) and
locked future exam `D_eval_fixed_96` (`N = 96`, `48 PM + 24 STRADDLE + 24 PEAD`, `48 stat / 48 nonstat`):
  - Baselines & Negative Controls:
      1. `Market_Prior`
      2. `Naive_Always_Long_YES`
      3. `Pro_M0_Stateless` (`N = 0`)
      4. `Flash_M0_Stateless` (`N = 0`)
      5. `Pro_Imperative_2KB_Dogma_N240` (Old-style imperative 2KB playbook)
      6. `Pro_Shuffled_Placebo_V4_N240` (Shuffled-outcome negative control)
  - Experience Scaling Curve (`Pro_EventAlpha_SDA_V4`, `N in {15, 30, 60, 120, 240}`):
      7..11. Upgrades #1 (>62c Asymmetric Flyknife Guard + Offensive Res), #2 (Regime-Aware
             Exponential Time-Decay & Z-Break Quarantine), #3 (6-Family <5.0s Walk-Forward Quant
             Workspace), and #4a (Evidence-Anchored Blinded Stage R2b).
  - Stateful Online Graveyard Persistence (Upgrade #4b):
      12. `Pro_EventAlpha_SDA_V4_Stateful_N240` (`tau_kill = 1` permanent graveyard across chronological `D_eval_fixed_96`)
  - Full Strong-to-Weak Compute Arbitrage Scaling Curve (Upgrade #5a):
      13..15. `StrongToWeak_ProLearn_FlashExec_SDA_V4_N{30, 120, 240}`
  - Parametric Un-Normalized Proper Brier-GRPO vs Std-Normalized Control & Hybrid Consolidation (Upgrade #5b):
      16. `Parametric_StdNorm_GRPO_Control_N240` (`A_g / std(r)` distortion control)
      17. `Parametric_Proper_Brier_NoStd_N240` (`A_g = r_g - mean(r)` proper scoring policy, `N in {15..240}`)
      18. `Hybrid_ProperBrier_Plus_SDA_V4_N240` (Parametric Proper-Brier Prior + Non-Parametric SDA v4)
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.v3_sda_orchestrator import (
    CONSOLIDATION_SEEDS,
    _reconstruct_gated_quant_tool,
    build_direct_imperative_2kb_prompt,
    build_llm_consolidation_prompt,
    load_jsonl,
    parse_llm_consolidation_cards,
    sort_chronological_asc,
    write_json,
    write_jsonl,
)
from event_alpha.v3_sda.memory_lifecycle import (
    INITIAL_ADMITTED_LOG_ODDS,
    MAX_TOTAL_MEMORY_BYTES,
    DualSpeedMemory,
    SlowStationaryCard,
    consolidate_dual_speed_memory_3seed,
    lint_no_imperative_dogma,
    prob_from_log_odds,
)
from event_alpha.v3_sda.metrics import (
    build_changed_actions_ledger,
    cluster_bootstrap_paired_diff,
    compute_alpha_scorecard,
    compute_sei_6d_metrics,
    cost_band_penetration_diagnosis,
    evaluate_2x2_cross_swap,
    evaluate_2x2_cross_swap as eval_2x2,
    fit_brier_scaling_curve,
    parse_v3_submission,
)
from event_alpha.v3_sda.quant_gate import (
    QuantCircuitBreakerError,
    apply_gated_quant_tool_online,
    build_overconservative_dummy_tool,
    evaluate_quant_tool_5s_gate,
)
from event_alpha.v3_sda.receipts import (
    OnlineLLMReceipt,
    assert_single_task_isolation,
    get_tokenizer_info,
    summarize_receipts,
)
from event_alpha.v3_sda.sda_pipeline import (
    build_single_task_r2a_y1_prompt,
    build_single_task_y0_prompt,
    resolve_r2b_arbiter_decision,
    stage_r1_recall,
)
from event_alpha.v4_sda.corpus_builder_v4 import verify_v4_corpus
from event_alpha.v4_sda.upgrades_v4 import (
    build_v4_evidence_anchored_r2b_prompt,
    consolidate_regime_aware_dual_speed_memory_v4,
    select_and_gate_v4_quant_tool,
    simulate_stateful_graveyard_persistence,
    train_parametric_brier_grpo_head,
)

V3_RUNS_DIR = REPO_ROOT / "runs" / "v3_sda"
V4_DATA_DIR = REPO_ROOT / "data" / "v4_sda"
D_TRAIN_240_PATH = V4_DATA_DIR / "d_train_240.jsonl"
D_EVAL_96_PATH = V4_DATA_DIR / "d_eval_fixed_96.jsonl"
V4_RESULTS_DIR = V4_DATA_DIR / "experiment_results"
V4_RUNS_DIR = REPO_ROOT / "runs" / "v4_sda"

SCALES_V4: tuple[int, ...] = (15, 30, 60, 120, 240)

SDA_V4_EVAL_ARMS: list[dict[str, Any]] = [
    {"arm": "Pro_EventAlpha_SDA_V4_N15", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("scales", "15"), "n_train_tasks": 15},
    {"arm": "Pro_EventAlpha_SDA_V4_N30", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("scales", "30"), "n_train_tasks": 30},
    {"arm": "Pro_EventAlpha_SDA_V4_N60", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("scales", "60"), "n_train_tasks": 60},
    {"arm": "Pro_EventAlpha_SDA_V4_N120", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("scales", "120"), "n_train_tasks": 120},
    {"arm": "Pro_EventAlpha_SDA_V4_N240", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("scales", "240"), "n_train_tasks": 240},
    {"arm": "Pro_Shuffled_Placebo_V4_N240", "model_tier": "pro", "anchor_arm": "Pro_M0_Stateless", "memory_source": ("controls", "shuffled_placebo_n240"), "n_train_tasks": 240},
    {"arm": "StrongToWeak_ProLearn_FlashExec_SDA_V4_N30", "model_tier": "flash", "anchor_arm": "Flash_M0_Stateless", "memory_source": ("scales", "30"), "n_train_tasks": 30},
    {"arm": "StrongToWeak_ProLearn_FlashExec_SDA_V4_N120", "model_tier": "flash", "anchor_arm": "Flash_M0_Stateless", "memory_source": ("scales", "120"), "n_train_tasks": 120},
    {"arm": "StrongToWeak_ProLearn_FlashExec_SDA_V4_N240", "model_tier": "flash", "anchor_arm": "Flash_M0_Stateless", "memory_source": ("scales", "240"), "n_train_tasks": 240},
]


def cmd_prep_stage0() -> dict[str, Any]:
    """Prepare isolated Stage-0 (`y0`) files for all 336 tasks, syncing verified V3 prefix rollouts and emitting 5 coordinator shards for the 216 new rollouts."""
    train = load_jsonl(D_TRAIN_240_PATH)
    ev = load_jsonl(D_EVAL_96_PATH)
    audit = verify_v4_corpus(train, ev)

    pools = [
        ("Train_Pro_M0", "pro", train),
        ("Pro_M0_Stateless", "pro", ev),
        ("Flash_M0_Stateless", "flash", ev),
    ]
    new_jobs_by_pool: dict[str, list[dict[str, Any]]] = {}
    reused_counts: dict[str, int] = {}

    for arm, tier, rows in pools:
        in_dir = V4_RUNS_DIR / "isolated_inputs" / arm / "y0"
        out_dir = V4_RUNS_DIR / "isolated_outputs" / arm / "y0"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        v3_out_dir = V3_RUNS_DIR / "isolated_outputs" / arm / "y0"
        reused = 0
        pending: list[dict[str, Any]] = []

        for t in rows:
            tid = str(t["task_id"])
            prm = build_single_task_y0_prompt(t)
            assert_single_task_isolation(prm, expected_task_id=tid)
            in_p = in_dir / f"{tid}.md"
            out_p = out_dir / f"{tid}.txt"
            in_p.write_text(prm, encoding="utf-8")

            v3_cand = v3_out_dir / f"{tid}.txt"
            if not out_p.exists() and v3_cand.exists() and v3_cand.stat().st_size > 20:
                shutil.copy2(v3_cand, out_p)
                reused += 1
            elif out_p.exists() and out_p.stat().st_size > 20:
                reused += 1
            else:
                pending.append(
                    {
                        "task_id": tid,
                        "arm": arm,
                        "stage": "y0",
                        "model": tier,
                        "input_path": str(in_p),
                        "output_path": str(out_p),
                    }
                )
        reused_counts[arm] = reused
        new_jobs_by_pool[arm] = pending

    trn_pending = new_jobs_by_pool["Train_Pro_M0"]
    evl_pro_pending = new_jobs_by_pool["Pro_M0_Stateless"]
    evl_flash_pending = new_jobs_by_pool["Flash_M0_Stateless"]

    coord_dir = V4_RUNS_DIR / "coordinator_jobs"
    coord_dir.mkdir(parents=True, exist_ok=True)

    write_json(coord_dir / "stage0_v4_trn_pro_1.json", {"job_name": "stage0_v4_trn_pro_1", "items": trn_pending[:40]})
    write_json(coord_dir / "stage0_v4_trn_pro_2.json", {"job_name": "stage0_v4_trn_pro_2", "items": trn_pending[40:80]})
    write_json(coord_dir / "stage0_v4_trn_pro_3.json", {"job_name": "stage0_v4_trn_pro_3", "items": trn_pending[80:]})
    write_json(coord_dir / "stage0_v4_evl_pro_4.json", {"job_name": "stage0_v4_evl_pro_4", "items": evl_pro_pending})
    write_json(coord_dir / "stage0_v4_evl_flash_5.json", {"job_name": "stage0_v4_evl_flash_5", "items": evl_flash_pending})

    return {
        "corpus_audit_passed": True,
        "total_tasks": audit["total_disjoint_tasks"],
        "reused_v3_isolated_y0": reused_counts,
        "pending_new_isolated_y0": {k: len(v) for k, v in new_jobs_by_pool.items()},
    }


def _load_v4_y0_pool(
    arm: str,
    model_tier: str,
    tasks: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[OnlineLLMReceipt]]:
    in_dir = V4_RUNS_DIR / "isolated_inputs" / arm / "y0"
    out_dir = V4_RUNS_DIR / "isolated_outputs" / arm / "y0"
    subs: dict[str, dict[str, Any]] = {}
    recs: list[OnlineLLMReceipt] = []
    for t in tasks:
        tid = str(t["task_id"])
        in_p = in_dir / f"{tid}.md"
        out_p = out_dir / f"{tid}.txt"
        if not out_p.exists():
            raise FileNotFoundError(f"Missing isolated Stage-0 output: {out_p}")
        prm = in_p.read_text(encoding="utf-8")
        raw = out_p.read_text(encoding="utf-8")
        rec = OnlineLLMReceipt.create(
            arm=arm,
            model_tier=model_tier,
            stage="y0",
            task_id=tid,
            prompt=prm,
            response=raw,
        )
        parsed = parse_v3_submission(raw)
        subs[tid] = {
            "task_id": tid,
            "raw_text": raw,
            "worked_solution": parsed["worked_solution"],
            "answer": parsed["answer"],
            "parse_ok": parsed["parse_ok"],
        }
        recs.append(rec)
    return subs, recs


def cmd_prep_consolidation() -> dict[str, Any]:
    """Verify all 432 Stage-0 (`y0`) rollouts and prepare offline 3-seed consolidation prompts (`N = 15..240`)."""
    train = load_jsonl(D_TRAIN_240_PATH)
    ev = load_jsonl(D_EVAL_96_PATH)
    train_subs, _ = _load_v4_y0_pool("Train_Pro_M0", "pro", train)
    pro_eval_subs, _ = _load_v4_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, _ = _load_v4_y0_pool("Flash_M0_Stateless", "flash", ev)

    cons_in_dir = V4_RUNS_DIR / "isolated_inputs" / "Offline_Consolidation" / "offline_learn"
    cons_out_dir = V4_RUNS_DIR / "isolated_outputs" / "Offline_Consolidation" / "offline_learn"
    cons_in_dir.mkdir(parents=True, exist_ok=True)
    cons_out_dir.mkdir(parents=True, exist_ok=True)
    v3_cons_out = V3_RUNS_DIR / "isolated_outputs" / "Offline_Consolidation" / "offline_learn"

    pending_cons: list[dict[str, Any]] = []
    for n_exp in SCALES_V4:
        chron_slice = sort_chronological_asc(train[:n_exp])
        for seed in CONSOLIDATION_SEEDS:
            cid = f"CONS_N{n_exp:03d}_S{seed}"
            prm = build_llm_consolidation_prompt(chron_slice, train_subs, seed=seed)
            assert_single_task_isolation(prm, expected_task_id=cid)
            in_p = cons_in_dir / f"{cid}.md"
            out_p = cons_out_dir / f"{cid}.txt"
            in_p.write_text(prm, encoding="utf-8")
            v3_cand = v3_cons_out / f"{cid}.txt"
            if not out_p.exists() and v3_cand.exists() and v3_cand.stat().st_size > 20:
                shutil.copy2(v3_cand, out_p)
            if not out_p.exists():
                pending_cons.append(
                    {
                        "task_id": cid,
                        "arm": f"Pro_EventAlpha_SDA_V4_N{n_exp}",
                        "stage": "offline_learn",
                        "model": "pro",
                        "input_path": str(in_p),
                        "output_path": str(out_p),
                    }
                )

    write_json(
        V4_RUNS_DIR / "coordinator_jobs" / "offline_consolidation_v4.json",
        {"job_name": "offline_consolidation_v4", "items": pending_cons},
    )
    sc_tr = compute_alpha_scorecard(train, train_subs)
    sc_pe = compute_alpha_scorecard(ev, pro_eval_subs)
    sc_fe = compute_alpha_scorecard(ev, flash_eval_subs)
    return {
        "Train_Pro_M0_240": {"brier": sc_tr["brier_score"], "unit_pnl_pct": sc_tr["unit_size_net_pnl_pct"]},
        "Eval_Pro_M0_96": {"brier": sc_pe["brier_score"], "unit_pnl_pct": sc_pe["unit_size_net_pnl_pct"], "trades": sc_pe["active_trades"]},
        "Eval_Flash_M0_96": {"brier": sc_fe["brier_score"], "unit_pnl_pct": sc_fe["unit_size_net_pnl_pct"], "trades": sc_fe["active_trades"]},
        "pending_consolidation_calls": len(pending_cons),
    }


def cmd_consolidate_and_prep_r2a() -> dict[str, Any]:
    """Consolidate V4 Regime-Aware Dual-Speed Memories + 6-Family <5.0s Quant Tools + Parametric Brier-GRPO Heads across N=15..240, and emit R2a + Dogma-N240 isolated jobs."""
    train = load_jsonl(D_TRAIN_240_PATH)
    ev = load_jsonl(D_EVAL_96_PATH)
    train_subs, _ = _load_v4_y0_pool("Train_Pro_M0", "pro", train)
    pro_eval_subs, _ = _load_v4_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, _ = _load_v4_y0_pool("Flash_M0_Stateless", "flash", ev)

    cons_in_dir = V4_RUNS_DIR / "isolated_inputs" / "Offline_Consolidation" / "offline_learn"
    cons_out_dir = V4_RUNS_DIR / "isolated_outputs" / "Offline_Consolidation" / "offline_learn"

    artifacts: dict[str, Any] = {"scales": {}, "controls": {}, "parametric_heads": {}, "diagnostics": {}, "offline_receipts_by_scale": {}}

    for n_exp in SCALES_V4:
        chron_slice = sort_chronological_asc(train[:n_exp])
        txts: list[str] = []
        recs: list[dict[str, Any]] = []
        for seed in CONSOLIDATION_SEEDS:
            cid = f"CONS_N{n_exp:03d}_S{seed}"
            in_p = cons_in_dir / f"{cid}.md"
            out_p = cons_out_dir / f"{cid}.txt"
            if in_p.exists() and out_p.exists():
                raw = out_p.read_text(encoding="utf-8")
                prm = in_p.read_text(encoding="utf-8")
                txts.append(raw)
                recs.append(
                    OnlineLLMReceipt.create(
                        arm=f"Pro_EventAlpha_SDA_V4_N{n_exp}",
                        model_tier="pro",
                        stage="offline_learn",
                        task_id=cid,
                        prompt=prm,
                        response=raw,
                    ).to_dict()
                )
        artifacts["offline_receipts_by_scale"][str(n_exp)] = recs
        extra_cards = parse_llm_consolidation_cards(txts, chron_slice)

        # Upgrade #2: Regime-Aware Time-Decayed Dual-Speed Memory
        mem, mem_diag = consolidate_regime_aware_dual_speed_memory_v4(
            chron_slice,
            train_subs,
            shuffled_placebo=False,
            imperative_dogma_mode=False,
            extra_candidate_cards=extra_cards,
        )
        rendered = mem.render_active_memory()
        rendered_bytes = len(rendered.encode("utf-8"))
        assert rendered_bytes <= MAX_TOTAL_MEMORY_BYTES
        lint_no_imperative_dogma(rendered, raise_on_violation=True)

        # Upgrade #3: 6-Family Pure-AST <5.0s Walk-Forward Quant Workspace
        best_tool, tool_audits = select_and_gate_v4_quant_tool(
            chron_slice,
            train_subs,
            n_placebo=500,
            seed=42 + n_exp,
        )

        # Upgrade #5b: Parametric Un-Normalized Proper Brier-GRPO vs Std-Normalized Control across scales!
        proper_head = train_parametric_brier_grpo_head(
            chron_slice, train_subs, std_normalize_advantage=False, seed=202600 + n_exp
        )
        stdnorm_head = train_parametric_brier_grpo_head(
            chron_slice, train_subs, std_normalize_advantage=True, seed=202600 + n_exp
        )
        artifacts["parametric_heads"][str(n_exp)] = {
            "proper_brier_nostd": {"weights": proper_head.weights, "audit": proper_head.train_audit},
            "stdnorm_grpo_control": {"weights": stdnorm_head.weights, "audit": stdnorm_head.train_audit},
        }

        artifacts["scales"][str(n_exp)] = {
            "n_exp": n_exp,
            "memory": mem.to_dict(),
            "memory_regime_diagnostics": mem_diag,
            "rendered_memory_text": rendered,
            "rendered_memory_bytes": rendered_bytes,
            "n_active_slow_cards": len(mem.active_slow_cards()),
            "n_active_fast_pairs": len(mem.active_fast_pairs()),
            "n_llm_consensus_cards_admitted": len(extra_cards),
            "best_quant_tool": best_tool.to_dict() if best_tool is not None else None,
            "quant_gate_passed": best_tool is not None and bool(best_tool.gate_passed),
            "quant_tool_audits": tool_audits,
        }

    # Controls at N = 240: Shuffled Placebo & Old-Style Imperative 2KB Dogma
    chron_240 = sort_chronological_asc(train[:240])
    placebo_mem, _ = consolidate_regime_aware_dual_speed_memory_v4(
        chron_240, train_subs, shuffled_placebo=True, imperative_dogma_mode=False, placebo_seed=4242
    )
    rng_pl = random.Random(4242)
    gts = [copy.deepcopy(t["ground_truth"]) for t in chron_240]
    rng_pl.shuffle(gts)
    shuf_tasks_240 = [{**copy.deepcopy(t), "ground_truth": gt} for t, gt in zip(chron_240, gts)]
    placebo_tool, placebo_audits = select_and_gate_v4_quant_tool(
        shuf_tasks_240, train_subs, n_placebo=500, seed=4242
    )

    dogma_mem = consolidate_dual_speed_memory_3seed(
        chron_240, train_subs, shuffled_placebo=False, imperative_dogma_mode=True
    )
    dogma_rendered = dogma_mem.render_active_memory()
    dogma_lint = lint_no_imperative_dogma(dogma_rendered, raise_on_violation=False)

    overcons_tool = build_overconservative_dummy_tool()
    overcons_audit = evaluate_quant_tool_5s_gate(overcons_tool, chron_240, train_subs, n_placebo=500, seed=99)
    ungated_blocked = False
    try:
        apply_gated_quant_tool_online(overcons_tool, chron_240[0], {"p_primary": 0.50, "action": "abstain"})
    except QuantCircuitBreakerError:
        ungated_blocked = True

    artifacts["controls"] = {
        "shuffled_placebo_n240": {
            "memory": placebo_mem.to_dict(),
            "rendered_memory_text": placebo_mem.render_active_memory(),
            "rendered_memory_bytes": len(placebo_mem.render_active_memory().encode("utf-8")),
            "best_quant_tool": placebo_tool.to_dict() if placebo_tool is not None else None,
            "quant_gate_passed": placebo_tool is not None and bool(placebo_tool.gate_passed),
            "quant_tool_audits": placebo_audits,
        },
        "imperative_2kb_dogma_n240": {
            "memory": dogma_mem.to_dict(),
            "rendered_memory_text": dogma_rendered,
            "rendered_memory_bytes": len(dogma_rendered.encode("utf-8")),
            "dogma_violations_present_as_expected": list(dogma_lint.violations),
        },
    }
    artifacts["diagnostics"] = {
        "overconservative_shrinker_blocked_by_5s_res_guard": not bool(overcons_tool.gate_passed),
        "overconservative_shrinker_audit": overcons_audit,
        "ungated_circuit_breaker_physically_blocked": ungated_blocked,
    }
    write_json(V4_RUNS_DIR / "memories_and_tools_v4.json", artifacts)

    # Prepare Stage R1 & R2a across all 9 SDA_V4_EVAL_ARMS (+ reuse identical hashed R2a files if present in V3/V4 cache!)
    r1_plan: dict[str, dict[str, Any]] = {}
    unique_r2a_jobs: dict[str, dict[str, Any]] = {}
    cache_in_dir = V4_RUNS_DIR / "isolated_inputs" / "R2a_Dedup_Pool" / "y1"
    cache_out_dir = V4_RUNS_DIR / "isolated_outputs" / "R2a_Dedup_Pool" / "y1"
    v3_cache_out_dir = V3_RUNS_DIR / "isolated_outputs" / "R2a_Dedup_Pool" / "y1"
    cache_in_dir.mkdir(parents=True, exist_ok=True)
    cache_out_dir.mkdir(parents=True, exist_ok=True)

    for spec in SDA_V4_EVAL_ARMS:
        arm = spec["arm"]
        model_tier = spec["model_tier"]
        anchor_subs = pro_eval_subs if spec["anchor_arm"] == "Pro_M0_Stateless" else flash_eval_subs
        grp, key = spec["memory_source"]
        bundle = artifacts[grp][key]
        mem = DualSpeedMemory.from_dict(bundle["memory"])
        qtool = _reconstruct_gated_quant_tool(bundle["best_quant_tool"])

        arm_tasks_plan: dict[str, Any] = {}
        bypasses = 0
        triggered = 0
        for t in ev:
            tid = str(t["task_id"])
            y0_entry = anchor_subs[tid]
            q_out = apply_gated_quant_tool_online(qtool, t, y0_entry["answer"]) if qtool is not None else None
            r1 = stage_r1_recall(
                task=t,
                y0_answer=y0_entry["answer"],
                dual_memory=mem,
                quant_tool_output=q_out,
            )
            if r1.bypass:
                bypasses += 1
                arm_tasks_plan[tid] = {
                    "bypass": True,
                    "r1": r1.to_dict(),
                    "quant_output": q_out,
                    "r2a_hash_key": None,
                }
            else:
                triggered += 1
                r2a_prompt = build_single_task_r2a_y1_prompt(
                    task=t,
                    recalled_memory_text=r1.recalled_memory_text,
                    quant_diagnostic_dict=q_out,
                    y0_raw_for_guard=y0_entry["raw_text"],
                    y0_ans_for_guard=y0_entry["answer"],
                )
                assert_single_task_isolation(r2a_prompt, expected_task_id=tid)
                hkey = f"{model_tier}_{tid}_{hashlib.sha256(r2a_prompt.encode('utf-8')).hexdigest()[:16]}"
                in_p = cache_in_dir / f"{hkey}.md"
                out_p = cache_out_dir / f"{hkey}.txt"
                in_p.write_text(r2a_prompt, encoding="utf-8")

                v3_cand = v3_cache_out_dir / f"{hkey}.txt"
                if not out_p.exists() and v3_cand.exists() and v3_cand.stat().st_size > 20:
                    shutil.copy2(v3_cand, out_p)

                if not out_p.exists() and hkey not in unique_r2a_jobs:
                    unique_r2a_jobs[hkey] = {
                        "task_id": hkey,
                        "orig_task_id": tid,
                        "model": model_tier,
                        "stage": "y1",
                        "input_path": str(in_p),
                        "output_path": str(out_p),
                    }
                arm_tasks_plan[tid] = {
                    "bypass": False,
                    "r1": r1.to_dict(),
                    "quant_output": q_out,
                    "r2a_hash_key": hkey,
                    "r2a_input_path": str(in_p),
                    "r2a_output_path": str(out_p),
                }

        r1_plan[arm] = {
            "spec": spec,
            "bypasses": bypasses,
            "triggered": triggered,
            "tasks": arm_tasks_plan,
        }

    # Prepare 96 isolated single-task prompts for Pro_Imperative_2KB_Dogma_N240
    dogma_in_dir = V4_RUNS_DIR / "isolated_inputs" / "Pro_Imperative_2KB_Dogma_N240" / "y0"
    dogma_out_dir = V4_RUNS_DIR / "isolated_outputs" / "Pro_Imperative_2KB_Dogma_N240" / "y0"
    dogma_in_dir.mkdir(parents=True, exist_ok=True)
    dogma_out_dir.mkdir(parents=True, exist_ok=True)
    dogma_jobs: list[dict[str, Any]] = []
    for t in ev:
        tid = str(t["task_id"])
        dp = build_direct_imperative_2kb_prompt(t, dogma_rendered)
        in_p = dogma_in_dir / f"{tid}.md"
        out_p = dogma_out_dir / f"{tid}.txt"
        in_p.write_text(dp, encoding="utf-8")
        if not out_p.exists():
            dogma_jobs.append(
                {
                    "task_id": tid,
                    "arm": "Pro_Imperative_2KB_Dogma_N240",
                    "stage": "y0",
                    "model": "pro",
                    "input_path": str(in_p),
                    "output_path": str(out_p),
                }
            )

    write_json(V4_RUNS_DIR / "r1_and_r2a_plan_v4.json", r1_plan)

    all_r2a = list(unique_r2a_jobs.values())
    pro_r2a = [j for j in all_r2a if j["model"] == "pro"]
    flash_r2a = [j for j in all_r2a if j["model"] == "flash"]

    # Shard cleanly across parallel wave_runner_coordinator manifests (~55-75 jobs per shard)
    coord_dir = V4_RUNS_DIR / "coordinator_jobs"
    n_pro = len(pro_r2a)
    s1, s2 = n_pro // 3, (2 * n_pro) // 3
    write_json(coord_dir / "v4_r2a_pro_1.json", {"job_name": "v4_r2a_pro_1", "items": pro_r2a[:s1]})
    write_json(coord_dir / "v4_r2a_pro_2.json", {"job_name": "v4_r2a_pro_2", "items": pro_r2a[s1:s2]})
    write_json(coord_dir / "v4_r2a_pro_3.json", {"job_name": "v4_r2a_pro_3", "items": pro_r2a[s2:]})
    write_json(coord_dir / "v4_r2a_flash_4.json", {"job_name": "v4_r2a_flash_4", "items": flash_r2a})
    write_json(coord_dir / "v4_dogma_pro_5.json", {"job_name": "v4_dogma_pro_5", "items": dogma_jobs})

    return {
        "scales_summary": {
            k: {
                "memory_bytes": v["rendered_memory_bytes"],
                "slow_cards": v["n_active_slow_cards"],
                "fast_pairs": v["n_active_fast_pairs"],
                "quant_gate_passed": v["quant_gate_passed"],
                "best_quant_tool_id": v["best_quant_tool"]["tool_id"] if v["best_quant_tool"] else None,
                "quarantined": v["memory_regime_diagnostics"]["quarantined_or_restricted"],
            }
            for k, v in artifacts["scales"].items()
        },
        "placebo_quant_gate_passed": artifacts["controls"]["shuffled_placebo_n240"]["quant_gate_passed"],
        "parametric_train_briers": {
            k: {
                "proper_nostd": v["proper_brier_nostd"]["audit"]["train_brier"],
                "stdnorm_ctrl": v["stdnorm_grpo_control"]["audit"]["train_brier"],
            }
            for k, v in artifacts["parametric_heads"].items()
        },
        "r1_arm_triggers": {arm: {"bypasses": d["bypasses"], "triggered": d["triggered"]} for arm, d in r1_plan.items()},
        "pending_r2a_pro_calls": len(pro_r2a),
        "pending_r2a_flash_calls": len(flash_r2a),
        "pending_dogma_pro_calls": len(dogma_jobs),
    }


def cmd_prep_r2b() -> dict[str, Any]:
    """Build Upgrade #4 Evidence-Anchored Blinded Stage R2b prompts across all 9 SDA_V4_EVAL_ARMS."""
    ev = load_jsonl(D_EVAL_96_PATH)
    ev_by_id = {str(t["task_id"]): t for t in ev}
    pro_eval_subs, _ = _load_v4_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, _ = _load_v4_y0_pool("Flash_M0_Stateless", "flash", ev)
    r1_plan = json.loads((V4_RUNS_DIR / "r1_and_r2a_plan_v4.json").read_text(encoding="utf-8"))

    r2b_in_dir = V4_RUNS_DIR / "isolated_inputs" / "R2b_Dedup_Pool" / "arbiter"
    r2b_out_dir = V4_RUNS_DIR / "isolated_outputs" / "R2b_Dedup_Pool" / "arbiter"
    r2b_in_dir.mkdir(parents=True, exist_ok=True)
    r2b_out_dir.mkdir(parents=True, exist_ok=True)

    unique_r2b_jobs: dict[str, dict[str, Any]] = {}
    r2b_plan: dict[str, dict[str, Any]] = {}

    for arm, arm_data in r1_plan.items():
        spec = arm_data["spec"]
        model_tier = spec["model_tier"]
        anchor_subs = pro_eval_subs if spec["anchor_arm"] == "Pro_M0_Stateless" else flash_eval_subs
        arm_r2b: dict[str, Any] = {}

        for tid, tplan in arm_data["tasks"].items():
            if tplan["bypass"]:
                arm_r2b[tid] = {"bypass": True}
                continue
            y1_out_path = Path(tplan["r2a_output_path"])
            if not y1_out_path.exists():
                raise RuntimeError(f"Missing R2a output {y1_out_path} for {arm}/{tid}")
            y1_raw = y1_out_path.read_text(encoding="utf-8")
            y1_parsed = parse_v3_submission(y1_raw)
            y0_entry = anchor_subs[tid]

            # Upgrade #4a: Evidence-Anchored Blinded Stage R2b (with asymmetric >62c flyknife & quant flags)
            bundle = build_v4_evidence_anchored_r2b_prompt(
                task=ev_by_id[tid],
                y0_parsed=y0_entry,
                y1_parsed=y1_parsed,
                recalled_cards=tplan["r1"]["recalled_cards"],
                quant_diagnostic_dict=tplan["quant_output"],
                rng_seed=f"v4_r2b:{tid}",
            )
            assert_single_task_isolation(bundle.prompt, expected_task_id=tid)
            hkey = f"{model_tier}_{tid}_{hashlib.sha256(bundle.prompt.encode('utf-8')).hexdigest()[:16]}"
            in_p = r2b_in_dir / f"{hkey}.md"
            out_p = r2b_out_dir / f"{hkey}.txt"
            in_p.write_text(bundle.prompt, encoding="utf-8")
            if not out_p.exists() and hkey not in unique_r2b_jobs:
                unique_r2b_jobs[hkey] = {
                    "task_id": hkey,
                    "orig_task_id": tid,
                    "model": model_tier,
                    "stage": "arbiter",
                    "input_path": str(in_p),
                    "output_path": str(out_p),
                }
            arm_r2b[tid] = {
                "bypass": False,
                "r2b_hash_key": hkey,
                "r2b_input_path": str(in_p),
                "r2b_output_path": str(out_p),
                "bundle_meta": bundle.to_metadata_dict(),
            }
        r2b_plan[arm] = arm_r2b

    write_json(V4_RUNS_DIR / "r2b_plan_v4.json", r2b_plan)
    all_r2b = list(unique_r2b_jobs.values())
    pro_r2b = [j for j in all_r2b if j["model"] == "pro"]
    flash_r2b = [j for j in all_r2b if j["model"] == "flash"]

    coord_dir = V4_RUNS_DIR / "coordinator_jobs"
    n_pro = len(pro_r2b)
    s1, s2 = n_pro // 3, (2 * n_pro) // 3
    write_json(coord_dir / "v4_r2b_pro_1.json", {"job_name": "v4_r2b_pro_1", "items": pro_r2b[:s1]})
    write_json(coord_dir / "v4_r2b_pro_2.json", {"job_name": "v4_r2b_pro_2", "items": pro_r2b[s1:s2]})
    write_json(coord_dir / "v4_r2b_pro_3.json", {"job_name": "v4_r2b_pro_3", "items": pro_r2b[s2:]})
    write_json(coord_dir / "v4_r2b_flash_4.json", {"job_name": "v4_r2b_flash_4", "items": flash_r2b})

    return {
        "pending_r2b_pro_calls": len(pro_r2b),
        "pending_r2b_flash_calls": len(flash_r2b),
    }


def cmd_compile_master_report() -> dict[str, Any]:
    """Compile V4 18-Arm Master Scorecard on D_eval_fixed_96 (`N = 96`), Scaling Curves, Proper-Brier vs StdNorm Proof, Stateful Graveyard Audit, and Receipt Ledger."""
    from event_alpha.v4_sda.upgrades_v4 import ParametricBrierPolicyHead, compute_asymmetric_flyknife_hurdle

    train = load_jsonl(D_TRAIN_240_PATH)
    ev = load_jsonl(D_EVAL_96_PATH)

    train_subs, train_recs = _load_v4_y0_pool("Train_Pro_M0", "pro", train)
    pro_m0_subs, pro_m0_recs = _load_v4_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_m0_subs, flash_m0_recs = _load_v4_y0_pool("Flash_M0_Stateless", "flash", ev)
    dogma_subs, dogma_recs = _load_v4_y0_pool("Pro_Imperative_2KB_Dogma_N240", "pro", ev)

    memories_and_tools = json.loads((V4_RUNS_DIR / "memories_and_tools_v4.json").read_text(encoding="utf-8"))
    r1_plan = json.loads((V4_RUNS_DIR / "r1_and_r2a_plan_v4.json").read_text(encoding="utf-8"))
    r2b_plan = json.loads((V4_RUNS_DIR / "r2b_plan_v4.json").read_text(encoding="utf-8"))

    market_prior_subs = {
        str(t["task_id"]): {
            "worked_solution": "Contemporaneous market implied midpoint benchmark.",
            "answer": {
                "p_primary": float(t["market_prior_prob"]),
                "p_world_catalyst": float(t["market_prior_prob"]),
                "expected_net_edge_pct": 0.0,
                "action": "abstain",
                "position_fraction": 0.0,
                "key_driver": "market_midpoint_prior",
            },
            "parse_ok": True,
        }
        for t in ev
    }
    always_long_yes_subs = {
        str(t["task_id"]): {
            "worked_solution": "Naive always long YES benchmark.",
            "answer": {
                "p_primary": float(t["market_prior_prob"]),
                "p_world_catalyst": float(t["market_prior_prob"]),
                "expected_net_edge_pct": 0.0,
                "action": "long_yes",
                "position_fraction": 1.0,
                "key_driver": "naive_always_long_yes",
            },
            "parse_ok": True,
        }
        for t in ev
    }

    all_arm_subs: dict[str, dict[str, dict[str, Any]]] = {
        "Market_Prior": market_prior_subs,
        "Naive_Always_Long_YES": always_long_yes_subs,
        "Pro_M0_Stateless": pro_m0_subs,
        "Flash_M0_Stateless": flash_m0_subs,
        "Pro_Imperative_2KB_Dogma_N240": dogma_subs,
    }

    all_receipts_master: list[dict[str, Any]] = (
        [r.to_dict() for r in train_recs]
        + [r.to_dict() for r in pro_m0_recs]
        + [r.to_dict() for r in flash_m0_recs]
        + [r.to_dict() for r in dogma_recs]
    )
    for recs in memories_and_tools.get("offline_receipts_by_scale", {}).values():
        all_receipts_master.extend(recs)

    arm_receipts: dict[str, list[Any]] = {
        "Market_Prior": [],
        "Naive_Always_Long_YES": [],
        "Pro_M0_Stateless": list(pro_m0_recs),
        "Flash_M0_Stateless": list(flash_m0_recs),
        "Pro_Imperative_2KB_Dogma_N240": list(dogma_recs)
        + list(memories_and_tools.get("offline_receipts_by_scale", {}).get("240", [])),
    }

    sda_arbitration_diagnostics: dict[str, Any] = {}
    n240_per_task_decisions: dict[str, dict[str, Any]] = {}

    for spec in SDA_V4_EVAL_ARMS:
        arm = spec["arm"]
        model_tier = spec["model_tier"]
        anchor_subs = pro_m0_subs if spec["anchor_arm"] == "Pro_M0_Stateless" else flash_m0_subs
        anchor_recs = pro_m0_recs if spec["anchor_arm"] == "Pro_M0_Stateless" else flash_m0_recs

        subs_for_arm: dict[str, dict[str, Any]] = {}
        recs_for_arm: list[Any] = list(anchor_recs)
        n_key = str(spec["n_train_tasks"])
        recs_for_arm.extend(memories_and_tools.get("offline_receipts_by_scale", {}).get(n_key, []))

        chose_y0 = 0
        chose_y1 = 0
        bypasses = 0
        rejected_cards_counter: Counter[str] = Counter()

        for t in ev:
            tid = str(t["task_id"])
            t_r1 = r1_plan[arm]["tasks"][tid]
            t_r2b = r2b_plan[arm][tid]
            y0_entry = anchor_subs[tid]

            if t_r1["bypass"]:
                bypasses += 1
                chose_y0 += 1
                subs_for_arm[tid] = copy.deepcopy(y0_entry)
                if arm == "Pro_EventAlpha_SDA_V4_N240":
                    n240_per_task_decisions[tid] = {
                        "recalled_card_ids": [],
                        "quant_triggered": False,
                        "rejected_misleading_card_ids": [],
                        "final_answer": copy.deepcopy(y0_entry["answer"]),
                    }
                continue

            y1_in = Path(t_r1["r2a_input_path"]).read_text(encoding="utf-8")
            y1_raw = Path(t_r1["r2a_output_path"]).read_text(encoding="utf-8")
            rec_y1 = OnlineLLMReceipt.create(
                arm=arm, model_tier=model_tier, stage="y1", task_id=tid, prompt=y1_in, response=y1_raw
            )
            recs_for_arm.append(rec_y1)
            all_receipts_master.append(rec_y1.to_dict())
            y1_parsed = parse_v3_submission(y1_raw)

            arb_in = Path(t_r2b["r2b_input_path"]).read_text(encoding="utf-8")
            arb_raw = Path(t_r2b["r2b_output_path"]).read_text(encoding="utf-8")
            rec_arb = OnlineLLMReceipt.create(
                arm=arm, model_tier=model_tier, stage="arbiter", task_id=tid, prompt=arb_in, response=arb_raw
            )
            recs_for_arm.append(rec_arb)
            all_receipts_master.append(rec_arb.to_dict())

            resolved = resolve_r2b_arbiter_decision(
                arbiter_output=arb_raw,
                arbiter_bundle=t_r2b["bundle_meta"],
                y0_parsed=y0_entry,
                y1_parsed=y1_parsed,
            )
            norm_final = parse_v3_submission(
                {
                    "worked_solution": resolved["arbiter_worked_solution"] or y1_parsed["worked_solution"],
                    "answer": resolved["final_answer"],
                }
            )
            if resolved["selected_origin"] == "y1":
                chose_y1 += 1
            else:
                chose_y0 += 1
            for cid in resolved["rejected_misleading_card_ids"]:
                rejected_cards_counter[cid] += 1

            subs_for_arm[tid] = {
                "task_id": tid,
                "worked_solution": norm_final["worked_solution"],
                "answer": norm_final["answer"],
                "parse_ok": True,
                "selected_origin": resolved["selected_origin"],
                "rejected_misleading_card_ids": resolved["rejected_misleading_card_ids"],
            }
            if arm == "Pro_EventAlpha_SDA_V4_N240":
                n240_per_task_decisions[tid] = {
                    "recalled_card_ids": list(t_r1["r1"]["recalled_card_ids"]),
                    "quant_triggered": bool(t_r1["r1"]["quant_triggered"]),
                    "rejected_misleading_card_ids": list(resolved["rejected_misleading_card_ids"]),
                    "final_answer": copy.deepcopy(norm_final["answer"]),
                }

        all_arm_subs[arm] = subs_for_arm
        arm_receipts[arm] = recs_for_arm
        sda_arbitration_diagnostics[arm] = {
            "bypasses": bypasses,
            "arbitrated": len(ev) - bypasses,
            "selected_y0_total": chose_y0,
            "selected_y1_total": chose_y1,
            "rejected_misleading_cards": dict(rejected_cards_counter),
        }

    # Upgrade #4b: Stateful Online Graveyard Persistence Arm (`Pro_EventAlpha_SDA_V4_Stateful_N240`)
    mem_240 = DualSpeedMemory.from_dict(memories_and_tools["scales"]["240"]["memory"])
    stateful_ans_map, stateful_graveyard_diag = simulate_stateful_graveyard_persistence(
        ev, mem_240, n240_per_task_decisions, pro_m0_subs
    )
    all_arm_subs["Pro_EventAlpha_SDA_V4_Stateful_N240"] = {
        tid: {
            "task_id": tid,
            "worked_solution": "Stateful chronological online graveyard stream.",
            "answer": ans,
            "parse_ok": True,
        }
        for tid, ans in stateful_ans_map.items()
    }
    arm_receipts["Pro_EventAlpha_SDA_V4_Stateful_N240"] = list(arm_receipts["Pro_EventAlpha_SDA_V4_N240"])

    # Upgrade #5b: Parametric Proper Brier-GRPO vs StdNorm Control & Hybrid ProperBrier + SDA v4
    parametric_scaling_comparison: dict[str, Any] = {}
    for n_exp in SCALES_V4:
        p_info = memories_and_tools["parametric_heads"][str(n_exp)]
        prop_head = ParametricBrierPolicyHead(
            weights=list(p_info["proper_brier_nostd"]["weights"]), std_normalize_advantage=False
        )
        std_head = ParametricBrierPolicyHead(
            weights=list(p_info["stdnorm_grpo_control"]["weights"]), std_normalize_advantage=True
        )
        prop_subs_n = {
            str(t["task_id"]): {
                "worked_solution": "Parametric un-normalized Proper Brier-GRPO policy.",
                "answer": prop_head.predict_submission(t, pro_m0_subs[str(t["task_id"])]["answer"]),
                "parse_ok": True,
            }
            for t in ev
        }
        std_subs_n = {
            str(t["task_id"]): {
                "worked_solution": "Parametric std-normalized pseudo-GRPO control.",
                "answer": std_head.predict_submission(t, pro_m0_subs[str(t["task_id"])]["answer"]),
                "parse_ok": True,
            }
            for t in ev
        }
        sc_prop_n = compute_alpha_scorecard(ev, prop_subs_n)
        sc_std_n = compute_alpha_scorecard(ev, std_subs_n)
        parametric_scaling_comparison[str(n_exp)] = {
            "proper_brier_nostd": {
                "brier": sc_prop_n["brier_score"],
                "rel": sc_prop_n["murphy"]["reliability"],
                "res": sc_prop_n["murphy"]["resolution"],
                "unit_pnl_pct": sc_prop_n["unit_size_net_pnl_pct"],
                "ex_top3_pct": sc_prop_n["unit_size_ex_top3_per_opportunity_net_pct"],
            },
            "stdnorm_grpo_control": {
                "brier": sc_std_n["brier_score"],
                "rel": sc_std_n["murphy"]["reliability"],
                "res": sc_std_n["murphy"]["resolution"],
                "unit_pnl_pct": sc_std_n["unit_size_net_pnl_pct"],
                "ex_top3_pct": sc_std_n["unit_size_ex_top3_per_opportunity_net_pct"],
            },
        }
        if n_exp == 240:
            all_arm_subs["Parametric_Proper_Brier_NoStd_N240"] = prop_subs_n
            arm_receipts["Parametric_Proper_Brier_NoStd_N240"] = list(pro_m0_recs)
            all_arm_subs["Parametric_StdNorm_GRPO_Control_N240"] = std_subs_n
            arm_receipts["Parametric_StdNorm_GRPO_Control_N240"] = list(pro_m0_recs)

            # Hybrid Consolidation: 50% Parametric Proper-Brier Policy + 50% Non-Parametric EventAlpha-SDA V4 N240
            hybrid_subs_240: dict[str, dict[str, Any]] = {}
            for t in ev:
                tid = str(t["task_id"])
                p_param = float(prop_subs_n[tid]["answer"]["p_primary"])
                sda_ans = all_arm_subs["Pro_EventAlpha_SDA_V4_N240"][tid]["answer"]
                p_sda = float(sda_ans["p_primary"])
                p_hyb = round(0.50 * p_param + 0.50 * p_sda, 6)
                m = float(t["market_prior_prob"])
                c = float(t["half_spread_cost"])
                yes_ask = float(t["executable_yes_ask"])
                no_ask = float(t["executable_no_ask"])
                fly_l = compute_asymmetric_flyknife_hurdle(t, 1)
                fly_s = compute_asymmetric_flyknife_hurdle(t, -1)
                edge = p_hyb - m
                act = "abstain"
                pos = 0.0
                exp_e = 0.0
                if edge > float(fly_l["min_edge_hurdle"]) and p_hyb > yes_ask:
                    act = "long_yes"
                    rk = max(0.0, (p_hyb - yes_ask) / max(0.05, 1.0 - yes_ask))
                    pos = min(float(fly_l["max_position_cap"]), max(0.28, min(1.0, 0.65 * rk)))
                    exp_e = (p_hyb - yes_ask) * 100.0
                elif (-edge) > float(fly_s["min_edge_hurdle"]) and (1.0 - p_hyb) > no_ask:
                    act = "short_no"
                    rk = max(0.0, ((1.0 - p_hyb) - no_ask) / max(0.05, 1.0 - no_ask))
                    pos = min(float(fly_s["max_position_cap"]), max(0.28, min(1.0, 0.65 * rk)))
                    exp_e = ((1.0 - p_hyb) - no_ask) * 100.0
                hybrid_subs_240[tid] = {
                    "task_id": tid,
                    "worked_solution": "Hybrid Parametric Proper-Brier + Non-Parametric EventAlpha-SDA v4.",
                    "answer": {
                        "p_primary": p_hyb,
                        "p_world_catalyst": float(sda_ans.get("p_world_catalyst", p_hyb)),
                        "expected_net_edge_pct": round(exp_e, 4),
                        "action": act,
                        "position_fraction": round(pos, 4),
                        "key_driver": "hybrid_proper_brier_plus_sda_v4",
                    },
                    "parse_ok": True,
                }
            all_arm_subs["Hybrid_ProperBrier_Plus_SDA_V4_N240"] = hybrid_subs_240
            arm_receipts["Hybrid_ProperBrier_Plus_SDA_V4_N240"] = list(arm_receipts["Pro_EventAlpha_SDA_V4_N240"])

    # Scorecards across all 18 arms on D_eval_fixed_96 (`N = 96`)
    scorecards: dict[str, dict[str, Any]] = {}
    for arm, subs in all_arm_subs.items():
        sc = compute_alpha_scorecard(ev, subs)
        rec_sum = summarize_receipts(arm_receipts[arm])
        sc["receipt_summary"] = rec_sum
        sc["online_inference_cost_usd"] = rec_sum["online_inference_cost_usd"]
        scorecards[arm] = sc

    scaling_arms = [
        (0, "Pro_M0_Stateless"),
        (15, "Pro_EventAlpha_SDA_V4_N15"),
        (30, "Pro_EventAlpha_SDA_V4_N30"),
        (60, "Pro_EventAlpha_SDA_V4_N60"),
        (120, "Pro_EventAlpha_SDA_V4_N120"),
        (240, "Pro_EventAlpha_SDA_V4_N240"),
    ]
    scaling_points_overall: list[dict[str, Any]] = []
    scaling_points_stationary: list[dict[str, Any]] = []
    scaling_points_nonstationary: list[dict[str, Any]] = []

    for n_val, arm_name in scaling_arms:
        sc = scorecards[arm_name]
        st = sc["by_regime_stationarity"]["stationary"]
        nst = sc["by_regime_stationarity"]["nonstationary"]
        scaling_points_overall.append(
            {
                "n_train": n_val,
                "arm": arm_name,
                "brier_score": sc["brier_score"],
                "brier_index_pct": sc["brier_index_pct"],
                "reliability": sc["murphy"]["reliability"],
                "resolution": sc["murphy"]["resolution"],
                "unit_size_net_pnl_pct": sc["unit_size_net_pnl_pct"],
                "unit_size_cumulative_net_pct": sc["unit_size_cumulative_net_pct"],
                "ex_top3_per_opp_pct": sc["unit_size_ex_top3_per_opportunity_net_pct"],
                "active_trades": sc["active_trades"],
                "active_hit_rate": sc["active_hit_rate"],
                "breakeven_hit_rate": sc["breakeven_hit_rate"],
                "hit_rate_gap_pp": sc["hit_rate_minus_breakeven_pp"],
            }
        )
        scaling_points_stationary.append(
            {
                "n_train": n_val,
                "brier_score": st["brier_score"],
                "reliability": st["murphy"]["reliability"],
                "resolution": st["murphy"]["resolution"],
                "unit_size_net_pnl_pct": st["unit_size_net_pnl_pct"],
            }
        )
        scaling_points_nonstationary.append(
            {
                "n_train": n_val,
                "brier_score": nst["brier_score"],
                "reliability": nst["murphy"]["reliability"],
                "resolution": nst["murphy"]["resolution"],
                "unit_size_net_pnl_pct": nst["unit_size_net_pnl_pct"],
            }
        )

    strong_to_weak_scaling = [
        {
            "n_train": n_val,
            "arm": arm_name,
            "brier_score": scorecards[arm_name]["brier_score"],
            "resolution": scorecards[arm_name]["murphy"]["resolution"],
            "unit_size_net_pnl_pct": scorecards[arm_name]["unit_size_net_pnl_pct"],
            "ex_top3_per_opp_pct": scorecards[arm_name]["unit_size_ex_top3_per_opportunity_net_pct"],
            "hit_rate_gap_pp": scorecards[arm_name]["hit_rate_minus_breakeven_pp"],
            "online_cost_usd": scorecards[arm_name]["online_inference_cost_usd"],
        }
        for n_val, arm_name in [
            (0, "Flash_M0_Stateless"),
            (30, "StrongToWeak_ProLearn_FlashExec_SDA_V4_N30"),
            (120, "StrongToWeak_ProLearn_FlashExec_SDA_V4_N120"),
            (240, "StrongToWeak_ProLearn_FlashExec_SDA_V4_N240"),
        ]
    ]

    sei_6d_table: dict[str, Any] = {}
    cost_band_table: dict[str, Any] = {}
    bootstrap_table: dict[str, Any] = {}

    for arm in all_arm_subs:
        if arm in ("Market_Prior", "Naive_Always_Long_YES"):
            continue
        base_m0_name = (
            "Flash_M0_Stateless"
            if arm.startswith("Flash") or "FlashExec" in arm
            else "Pro_M0_Stateless"
        )
        n_tr = next(
            (s["n_train_tasks"] for s in SDA_V4_EVAL_ARMS if s["arm"] == arm),
            240 if "N240" in arm else 0,
        )
        ev_bundle = {**scorecards[arm], "n_train_tasks": n_tr}
        sei_6d_table[arm] = compute_sei_6d_metrics(
            ev_bundle,
            scorecards[base_m0_name],
            pro_stateless_eval=scorecards["Pro_M0_Stateless"],
            scaling_curve=scaling_points_overall if n_tr > 0 else None,
        )
        cost_band_table[arm] = cost_band_penetration_diagnosis(
            ev, all_arm_subs[arm], m0_preds=all_arm_subs[base_m0_name]
        )
        bootstrap_table[arm] = {
            "pnl_vs_same_m0": cluster_bootstrap_paired_diff(
                ev, scorecards[arm]["task_unit_pnls_pct"], scorecards[base_m0_name]["task_unit_pnls_pct"], n_boot=5000, seed=42
            ),
            "brier_vs_same_m0": cluster_bootstrap_paired_diff(
                ev, scorecards[arm]["task_brier_losses"], scorecards[base_m0_name]["task_brier_losses"], n_boot=5000, seed=42
            ),
            "brier_vs_market_prior": cluster_bootstrap_paired_diff(
                ev, scorecards[arm]["task_brier_losses"], scorecards["Market_Prior"]["task_brier_losses"], n_boot=5000, seed=42
            ),
            "pnl_vs_pro_m0": cluster_bootstrap_paired_diff(
                ev, scorecards[arm]["task_unit_pnls_pct"], scorecards["Pro_M0_Stateless"]["task_unit_pnls_pct"], n_boot=5000, seed=42
            ),
        }

    cross_swap_n240 = eval_2x2(
        ev, all_arm_subs["Pro_M0_Stateless"], all_arm_subs["Pro_EventAlpha_SDA_V4_N240"]
    )
    changed_pro_sda_n240 = build_changed_actions_ledger(
        ev, all_arm_subs["Pro_M0_Stateless"], all_arm_subs["Pro_EventAlpha_SDA_V4_N240"]
    )
    changed_dogma_n240 = build_changed_actions_ledger(
        ev, all_arm_subs["Pro_M0_Stateless"], all_arm_subs["Pro_Imperative_2KB_Dogma_N240"]
    )
    changed_s2w_flash_n240 = build_changed_actions_ledger(
        ev, all_arm_subs["Flash_M0_Stateless"], all_arm_subs["StrongToWeak_ProLearn_FlashExec_SDA_V4_N240"]
    )
    changed_hybrid_n240 = build_changed_actions_ledger(
        ev, all_arm_subs["Pro_M0_Stateless"], all_arm_subs["Hybrid_ProperBrier_Plus_SDA_V4_N240"]
    )

    V4_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    compact_scorecards = {
        arm: {
            k: v
            for k, v in sc.items()
            if k not in ("task_unit_pnls_pct", "task_sized_pnls_pct", "task_brier_losses", "task_probs", "task_outcomes", "task_actions")
        }
        for arm, sc in scorecards.items()
    }

    unique_physical_receipts = list(
        {
            f"{r['model_tier']}|{r['stage']}|{r['prompt_sha256']}|{r['response_sha256']}": r
            for r in all_receipts_master
        }.values()
    )
    receipt_ledger_bundle = {
        "tokenizer": get_tokenizer_info(),
        "unique_physical_isolated_llm_calls": summarize_receipts(unique_physical_receipts),
        "per_arm_attributed_budgets": {arm: summarize_receipts(recs) for arm, recs in arm_receipts.items()},
        "train_m0_240_budget": summarize_receipts(train_recs),
        "receipts": unique_physical_receipts,
    }

    master_report = {
        "benchmark_version": "EventAlpha-SDA_v4.0.0",
        "protocol_invariants": {
            "fixed_future_exam_n": len(ev),
            "historical_train_pool_n": len(train),
            "total_disjoint_tasks": len(ev) + len(train),
            "single_task_call_isolation": True,
            "zero_cluster_overlap": True,
            "tokenizer": get_tokenizer_info(),
        },
        "scorecards": compact_scorecards,
        "sei_6d_metrics": sei_6d_table,
        "cost_band_penetration": cost_band_table,
        "cluster_bootstrap_5000": bootstrap_table,
        "cross_swap_2x2_pro_n240": cross_swap_n240,
        "sda_arbitration_diagnostics": sda_arbitration_diagnostics,
        "stateful_online_graveyard_n240_audit": stateful_graveyard_diag,
        "strong_to_weak_scaling_curve": strong_to_weak_scaling,
        "parametric_proper_brier_vs_stdnorm_scaling": parametric_scaling_comparison,
        "offline_consolidation_and_5s_quant_gate": {
            "scales": {
                k: {
                    "rendered_memory_bytes": v["rendered_memory_bytes"],
                    "rendered_memory_text": v["rendered_memory_text"],
                    "n_active_slow_cards": v["n_active_slow_cards"],
                    "n_active_fast_pairs": v["n_active_fast_pairs"],
                    "n_llm_consensus_cards_admitted": v["n_llm_consensus_cards_admitted"],
                    "quant_gate_passed": v["quant_gate_passed"],
                    "best_quant_tool_id": v["best_quant_tool"]["tool_id"] if v["best_quant_tool"] else None,
                    "memory_regime_diagnostics": v["memory_regime_diagnostics"],
                }
                for k, v in memories_and_tools["scales"].items()
            },
            "shuffled_placebo_quant_gate_passed": memories_and_tools["controls"]["shuffled_placebo_n240"]["quant_gate_passed"],
            "diagnostics": memories_and_tools["diagnostics"],
        },
        "changed_actions_summary": {
            "Pro_EventAlpha_SDA_V4_N240_vs_Pro_M0": {k: v for k, v in changed_pro_sda_n240.items() if k not in ("changed_actions", "entries")},
            "Pro_Imperative_2KB_Dogma_N240_vs_Pro_M0": {k: v for k, v in changed_dogma_n240.items() if k not in ("changed_actions", "entries")},
            "StrongToWeak_FlashExec_SDA_V4_N240_vs_Flash_M0": {k: v for k, v in changed_s2w_flash_n240.items() if k not in ("changed_actions", "entries")},
            "Hybrid_ProperBrier_Plus_SDA_V4_N240_vs_Pro_M0": {k: v for k, v in changed_hybrid_n240.items() if k not in ("changed_actions", "entries")},
        },
    }

    scaling_report = {
        "overall": {"points": scaling_points_overall, "power_law_fit": fit_brier_scaling_curve([p for p in scaling_points_overall if p["n_train"] > 0])},
        "stationary": {"points": scaling_points_stationary, "power_law_fit": fit_brier_scaling_curve([p for p in scaling_points_stationary if p["n_train"] > 0])},
        "nonstationary": {"points": scaling_points_nonstationary, "power_law_fit": fit_brier_scaling_curve([p for p in scaling_points_nonstationary if p["n_train"] > 0])},
        "strong_to_weak": strong_to_weak_scaling,
        "parametric_proper_vs_stdnorm": parametric_scaling_comparison,
    }

    write_json(V4_RESULTS_DIR / "v4_master_scorecard.json", master_report)
    write_json(V4_RESULTS_DIR / "v4_scaling_curve.json", scaling_report)
    write_jsonl(
        V4_RESULTS_DIR / "v4_changed_actions_ledger.jsonl",
        [{"comparison": "Pro_EventAlpha_SDA_V4_N240_vs_Pro_M0", **r} for r in changed_pro_sda_n240.get("changed_actions", [])]
        + [{"comparison": "Pro_Imperative_2KB_Dogma_N240_vs_Pro_M0", **r} for r in changed_dogma_n240.get("changed_actions", [])]
        + [{"comparison": "StrongToWeak_FlashExec_SDA_V4_N240_vs_Flash_M0", **r} for r in changed_s2w_flash_n240.get("changed_actions", [])]
        + [{"comparison": "Hybrid_ProperBrier_Plus_SDA_V4_N240_vs_Pro_M0", **r} for r in changed_hybrid_n240.get("changed_actions", [])],
    )
    write_json(V4_RESULTS_DIR / "v4_tiktoken_receipt_ledger.json", receipt_ledger_bundle)
    return {
        "saved": [
            str(V4_RESULTS_DIR / "v4_master_scorecard.json"),
            str(V4_RESULTS_DIR / "v4_scaling_curve.json"),
            str(V4_RESULTS_DIR / "v4_changed_actions_ledger.jsonl"),
            str(V4_RESULTS_DIR / "v4_tiktoken_receipt_ledger.json"),
        ],
        "unique_physical_calls": receipt_ledger_bundle["unique_physical_isolated_llm_calls"]["total_calls"],
        "unique_physical_tokens": receipt_ledger_bundle["unique_physical_isolated_llm_calls"]["total_tokens"],
        "unique_physical_cost_usd": receipt_ledger_bundle["unique_physical_isolated_llm_calls"]["total_cost_usd"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EventAlpha-SDA v4.0 Clean-Room Orchestrator (336 Tasks)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep-stage0")
    sub.add_parser("prep-consolidation")
    sub.add_parser("consolidate-and-prep-r2a")
    sub.add_parser("prep-r2b")
    sub.add_parser("compile-master-report")
    args = parser.parse_args()
    if args.cmd == "prep-stage0":
        res = cmd_prep_stage0()
    elif args.cmd == "prep-consolidation":
        res = cmd_prep_consolidation()
    elif args.cmd == "consolidate-and-prep-r2a":
        res = cmd_consolidate_and_prep_r2a()
    elif args.cmd == "prep-r2b":
        res = cmd_prep_r2b()
    elif args.cmd == "compile-master-report":
        res = cmd_compile_master_report()
    else:
        raise ValueError(args.cmd)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
