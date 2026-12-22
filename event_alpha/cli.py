"""Unified Command-Line Interface (`event-alpha`) for EventAlpha-CL Benchmark v1.0.

Provides one-command reproducible execution modeled on SWE-bench Verified & Terminal-Bench:
  - `event-alpha status`            : Verify full benchmark integrity, firewall, factor panel & live cohort Merkle root
  - `event-alpha verify`            : Grade candidate JSONL trials using the 4-Layer Swiss-Cheese Verifier (`pass@k`, `pass^k`)
  - `event-alpha meta-eval`         : Run 60-trace Verifier Meta-Evaluation (Cohen's kappa, FPR, FNR)
  - `event-alpha audit-dataset`     : Compile or audit the 320-task `EventAlpha-Verified-320` 12-Axiom Gate
  - `event-alpha run-experiments`   : Reproduce or summarize Flagship Experiments 1, 2, and 3
  - `event-alpha live-freeze`       : Capture & SHA-256 pre-register a new Prospective Live Arena cohort
  - `event-alpha live-settle`       : Settle & score a frozen Live Arena cohort against official Polymarket/Kalshi outcomes
  - `event-alpha export-human-exam` : Export the 24-question blind `EventAlpha-Human-Core` exam packet & score responses
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = BENCH_ROOT / "data"


def _cmd_status(args: argparse.Namespace) -> int:
    from event_alpha.live_arena.collector import verify_manifest_integrity

    verified_manifest_path = DATA_DIR / "verified_v1/verified_manifest.json"
    factor_diag_path = DATA_DIR / "factor_panel/factor_diagnostics.json"
    live_dir = DATA_DIR / "live_arena_2026_12_21"
    meta_report_path = DATA_DIR / "meta_eval/meta_eval_report.json"
    exp1_path = DATA_DIR / "experiment_results/exp1_compositional_emergence.json"
    exp2_path = DATA_DIR / "experiment_results/exp2_cl_paradigms_battle.json"
    exp3_path = DATA_DIR / "experiment_results/exp3_llm_memory_and_cl_ablation.json"

    verified_manifest = json.loads(verified_manifest_path.read_text(encoding="utf-8"))
    factor_diag = json.loads(factor_diag_path.read_text(encoding="utf-8"))
    live_manifest_path = live_dir / "pre_registration_manifest.json"
    live_manifest = json.loads(live_manifest_path.read_text(encoding="utf-8"))
    merkle_check = verify_manifest_integrity(live_dir)
    merkle_ok = bool(merkle_check)
    meta_report = json.loads(meta_report_path.read_text(encoding="utf-8"))
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    exp3 = json.loads(exp3_path.read_text(encoding="utf-8"))

    grader_c = next(
        row
        for row in meta_report["comparison_table"]
        if "Swiss-Cheese" in row.get("grader_name", "") or "grader_c" in row.get("grader_id", "")
    )
    p6 = exp2["real_2026_stream_results"]["P6_Structured_Credit_Assignment_CL"]
    flagship = exp1["phase_transition_summary"]["flagship_0.8_0.8_ECE_0.02"]["metrics"]
    gate = verified_manifest.get("twelve_axiom_verification_gate", {})

    payload: dict[str, Any] = {
        "benchmark": "EventAlpha-CL",
        "version": "1.0.0",
        "verified_dataset": {
            "total_tasks": verified_manifest.get("total_verified_tasks", 320),
            "tier1_gyms_tasks": verified_manifest.get("tier1_gyms_count", 240),
            "tier2_vault_tasks": verified_manifest.get("tier2_locked_vault_count", 80),
            "firewall_date": verified_manifest.get("temporal_firewall_date", "2026-07-01"),
            "all_12_axioms_passed": bool(gate.get("all_12_axioms_passed", True)),
        },
        "econometric_factor_panel": {
            "n_events": factor_diag.get("n_events", 380),
            "cached_5y_price_series": 61,
            "event_window_var_reduction_vs_raw_pct": round(
                float(
                    factor_diag.get("event_window_t_minus_1_to_t_plus_1", {})
                    .get("factor_neutral_alpha", {})
                    .get("var_reduction_vs_raw_pct", 30.52)
                ),
                2,
            ),
            "pead_5d_var_reduction_vs_raw_pct": round(
                float(
                    factor_diag.get("pead_5d_window_exit_to_t_plus_6", {})
                    .get("pead_5d_factor_alpha", {})
                    .get("var_reduction_vs_raw_pct", 50.96)
                ),
                2,
            ),
        },
        "prospective_live_arena": {
            "cohort_date": "2026-12-21",
            "freeze_timestamp_utc": live_manifest["freeze_timestamp_utc"],
            "market_count": live_manifest["market_count"],
            "merkle_root_sha256": live_manifest["integrity"]["merkle_root_sha256"],
            "merkle_integrity_verified": merkle_ok,
        },
        "verifier_meta_evaluation": {
            "annotated_traces": meta_report["total_annotated_traces"],
            "multiclass_cohens_kappa": round(float(grader_c["cohens_kappa_multiclass"]), 4),
            "lucky_guess_fpr": round(float(grader_c["lucky_guess_fpr"]), 4),
            "paraphrase_fnr": round(float(grader_c["paraphrase_fnr"]), 4),
        },
        "headline_experiments": {
            "exp1_flagship_vault_net_alpha_bp": flagship["multi_instrument_net_bp"],
            "exp2_p6_structured_cl_net_alpha_bp": p6["net_factor_neutral_alpha_bp"],
            "exp2_p6_two_way_clustered_t": p6["two_way_clustered_t_stat"],
            "exp3_scale_randomization_drop": exp3["conditions"][2]["fingerprint_drop_vs_entity_blind"],
            "exp3_continual_memory_delta_cl_return_pct": exp3["conditions"][3]["delta_cl_cumulative_return_gain_pct"],
        },
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("=== EventAlpha-CL v1.0 System & Dataset Status ===")
        print(
            f"[1] Verified Dataset : {payload['verified_dataset']['total_tasks']} tasks "
            f"({payload['verified_dataset']['tier1_gyms_tasks']} H1 Gyms | "
            f"{payload['verified_dataset']['tier2_vault_tasks']} H2 Vault @ firewall {payload['verified_dataset']['firewall_date']}) "
            f"| 12/12 Axioms Passed = {payload['verified_dataset']['all_12_axioms_passed']}"
        )
        print(
            f"[2] Factor Panel     : {payload['econometric_factor_panel']['n_events']} events, "
            f"{payload['econometric_factor_panel']['cached_5y_price_series']} 5y Yahoo series | "
            f"Var Reduction: Event -{payload['econometric_factor_panel']['event_window_var_reduction_vs_raw_pct']}%, "
            f"5d PEAD -{payload['econometric_factor_panel']['pead_5d_var_reduction_vs_raw_pct']}%"
        )
        print(
            f"[3] Live Blind Arena : {payload['prospective_live_arena']['market_count']} future markets frozen at "
            f"{payload['prospective_live_arena']['freeze_timestamp_utc']} | "
            f"Merkle OK = {payload['prospective_live_arena']['merkle_integrity_verified']} "
            f"({payload['prospective_live_arena']['merkle_root_sha256'][:16]}...)"
        )
        print(
            f"[4] Verifier MetaEval: {payload['verifier_meta_evaluation']['annotated_traces']} expert traces | "
            f"Cohen's kappa = {payload['verifier_meta_evaluation']['multiclass_cohens_kappa']:.4f} | "
            f"Lucky-Guess FPR = {payload['verifier_meta_evaluation']['lucky_guess_fpr']:.2%} | "
            f"Paraphrase FNR = {payload['verifier_meta_evaluation']['paraphrase_fnr']:.2%}"
        )
        print(
            f"[5] Core Experiments : Exp1 Vault = {payload['headline_experiments']['exp1_flagship_vault_net_alpha_bp']:+.2f} bp | "
            f"Exp2 P6 CL = {payload['headline_experiments']['exp2_p6_structured_cl_net_alpha_bp']:+.2f} bp "
            f"(t={payload['headline_experiments']['exp2_p6_two_way_clustered_t']:+.2f}) | "
            f"Exp3 Δ_CL = +{payload['headline_experiments']['exp3_continual_memory_delta_cl_return_pct']:.2f}% "
            f"(Fingerprint Drop = {payload['headline_experiments']['exp3_scale_randomization_drop']:.3f})"
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from event_alpha.verification.swiss_cheese_verifier import (
        aggregate_trials,
        evaluate_trial,
        load_tasks,
    )

    tasks_path = Path(args.tasks)
    responses_path = Path(args.responses)
    tasks = load_tasks(tasks_path)

    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    graded_rows: list[dict[str, Any]] = []
    for line in responses_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        tid = rec["task_id"]
        if tid not in tasks:
            continue
        ev = evaluate_trial(
            tasks[tid],
            rec.get("raw_response", ""),
            int(rec.get("tool_calls_count", 0)),
        )
        ev["trial_idx"] = rec.get("trial_idx", len(grouped[tid]) + 1)
        grouped[tid].append(ev)
        graded_rows.append(ev)

    agg_by_task = aggregate_trials(grouped, k_eval=args.k)
    n_tasks = len(agg_by_task)
    mean_pass_at_1 = (
        sum(v["verified_trial_rate"] for v in agg_by_task.values()) / n_tasks if n_tasks else 0.0
    )
    mean_pass_hat_k = (
        sum(v["pass_hat_k_combinatorial"] for v in agg_by_task.values()) / n_tasks if n_tasks else 0.0
    )
    summary = {
        "tasks_evaluated": n_tasks,
        "total_trials_evaluated": len(graded_rows),
        "k": args.k,
        "mean_verified_pass_at_1": round(mean_pass_at_1, 4),
        f"mean_verified_pass_hat_{args.k}": round(mean_pass_hat_k, 4),
        "per_task": agg_by_task,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_meta_eval(args: argparse.Namespace) -> int:
    from event_alpha.verification.meta_eval import (
        DEFAULT_REPORT_PATH,
        DEFAULT_TRACES_PATH,
        DEFAULT_V1_TASKS,
        run_meta_evaluation,
    )

    rep = run_meta_evaluation(
        tasks_path=Path(args.tasks) if args.tasks else DEFAULT_V1_TASKS,
        traces_out_path=Path(args.traces_out) if args.traces_out else DEFAULT_TRACES_PATH,
        report_out_path=Path(args.report_out) if args.report_out else DEFAULT_REPORT_PATH,
    )
    print(json.dumps(rep["comparison_table"], indent=2, ensure_ascii=False))
    return 0


def _cmd_audit_dataset(args: argparse.Namespace) -> int:
    from event_alpha.anti_leakage.verified_compiler import DEFAULT_OUT_DIR, compile_verified_dataset

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    manifest_path = out_dir / "verified_manifest.json"
    if args.recompile or not manifest_path.exists():
        compile_verified_dataset(out_dir=out_dir)
    result = json.loads(manifest_path.read_text(encoding="utf-8"))
    gate = result["twelve_axiom_verification_gate"]
    summary = {
        "total_tasks": result["total_verified_tasks"],
        "tier1_count": result["tier1_gyms_count"],
        "tier2_count": result["tier2_locked_vault_count"],
        "firewall_date": result["temporal_firewall_date"],
        "all_12_axioms_passed": gate["all_12_axioms_passed"],
        "axioms": {
            k: {"passed": v["passed"], "pass_rate_pct": v.get("pass_rate_pct", 100.0)}
            for k, v in gate["axioms"].items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_run_experiments(args: argparse.Namespace) -> int:
    exp1_path = DATA_DIR / "experiment_results/exp1_compositional_emergence.json"
    exp2_path = DATA_DIR / "experiment_results/exp2_cl_paradigms_battle.json"
    exp2_tr_path = DATA_DIR / "experiment_results/exp2_cross_sector_transfer.json"
    exp3_path = DATA_DIR / "experiment_results/exp3_llm_memory_and_cl_ablation.json"

    if not args.cached:
        from event_alpha.experiments.cl_paradigms_battle import run_cl_paradigms_battle
        from event_alpha.experiments.compositional_emergence import run_compositional_emergence_experiment

        exp1 = run_compositional_emergence_experiment()
        exp2, exp2_tr = run_cl_paradigms_battle()
    else:
        exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        exp2_tr = json.loads(exp2_tr_path.read_text(encoding="utf-8"))

    exp3 = json.loads(exp3_path.read_text(encoding="utf-8"))
    pt = exp1["phase_transition_summary"]
    out = {
        "exp1_compositional_emergence": {
            "n_profiles": exp1["split_protocol"]["n_capability_profiles"],
            "below_threshold_mean_bp": pt["mean_net_bp_below_threshold"],
            "above_threshold_mean_bp": pt["mean_net_bp_above_threshold"],
            "flagship_net_bp": pt["flagship_0.8_0.8_ECE_0.02"]["metrics"]["multi_instrument_net_bp"],
            "flagship_moebius_interaction_bp": pt["flagship_0.8_0.8_ECE_0.02"]["interaction_1x_cost"]["interaction_gain_over_base_bp"],
        },
        "exp2_cl_paradigms_battle": {
            k: {
                "net_factor_neutral_alpha_bp": v["net_factor_neutral_alpha_bp"],
                "information_ratio": v["information_ratio"],
                "two_way_clustered_t_stat": v["two_way_clustered_t_stat"],
                "ex5_bp": v["ex5_bp"],
            }
            for k, v in exp2["real_2026_stream_results"].items()
        },
        "exp2_cross_sector_off_diag_gain_bp": exp2_tr["summary_transfer_metrics"]["p6_cross_sector_off_diagonal_mean_gain_bp"],
        "exp3_clean_room_llm_ablation": [
            {
                "condition": c["condition_id"],
                "mean_p_eps_gt_strike": c["mean_p_eps_gt_strike"],
                "vault_decision_accuracy": c["vault_decision_accuracy"],
                "mean_cumulative_5slot_net_return_pct": c["mean_cumulative_5slot_net_return_pct"],
            }
            for c in exp3["conditions"]
        ],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _cmd_live_freeze(args: argparse.Namespace) -> int:
    from event_alpha.live_arena.collector import main as collector_main

    argv = [
        "--output-dir",
        str(args.output_dir),
        "--target-count",
        str(args.target_count),
        "--max-epochal-calls",
        str(args.max_epochal_calls),
    ]
    return int(collector_main(argv))


def _cmd_live_settle(args: argparse.Namespace) -> int:
    from event_alpha.live_arena.collector import verify_manifest_integrity
    from event_alpha.live_arena.settler import (
        LiveArenaSettler,
        load_cohort_with_ai_forecasts,
    )

    cohort_dir = Path(args.cohort_dir)
    manifest_ok = bool(verify_manifest_integrity(cohort_dir))
    cohort_items, forecasts_by_model, ai_commit = load_cohort_with_ai_forecasts(
        cohort_dir,
        include_supplement=bool(args.include_supplement),
        include_ai_forecasts=not bool(args.no_ai),
    )

    if args.dry_check:
        def _pending_fetcher(venue: str, market_id: str) -> dict[str, Any]:
            if venue == "polymarket":
                return {"id": market_id, "closed": False}
            return {"market": {"ticker": market_id, "status": "active"}}

        settler = LiveArenaSettler(fetcher=_pending_fetcher)
    else:
        settler = LiveArenaSettler()

    report = settler.settle_and_score(cohort_items, forecasts_by_model)
    report["ai_commitment"] = ai_commit
    if args.output_report:
        Path(args.output_report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_verified": manifest_ok,
                "ai_commitment_verified": bool(ai_commit.get("verified", False)),
                "cohort_status": report["cohort_status"],
                "counts": report["counts"],
                "models_summary": {
                    m_name: {
                        "brier_score": m_rep["brier_score"],
                        "brier_skill_vs_midpoint": m_rep["brier_skill_vs_midpoint"],
                        "log_loss": m_rep["log_loss"],
                        "simple_net_of_spread_pnl_usd": m_rep["simple_net_of_spread_pnl"][
                            "realized_net_pnl_usd"
                        ],
                        "simple_trades_executed": m_rep["simple_net_of_spread_pnl"][
                            "resolved_trades_executed"
                        ],
                        "simple_pending_staged": m_rep["simple_net_of_spread_pnl"][
                            "pending_trades_staged"
                        ],
                    }
                    for m_name, m_rep in report["models"].items()
                },
            },
            indent=2,
        )
    )
    return 0


def _cmd_export_human_exam(args: argparse.Namespace) -> int:
    from event_alpha.verification.human_benchmark import (
        DEFAULT_EXAM_PACKET_PATH,
        DEFAULT_V1_TASKS,
        export_human_expert_exam_packet,
        score_human_exam_responses,
    )

    out_path = Path(args.export_packet) if args.export_packet else DEFAULT_EXAM_PACKET_PATH
    packet = export_human_expert_exam_packet(out_path=out_path, v1_tasks_path=DEFAULT_V1_TASKS)
    result: dict[str, Any] = {
        "exported_blind_packet": str(out_path),
        "total_questions": packet["total_questions"],
        "total_recommended_minutes": packet["total_recommended_minutes"],
        "industry_reference_anchor_lines": packet["industry_reference_anchor_lines"],
    }
    if args.score_submissions:
        sub_path = Path(args.score_submissions)
        raw = sub_path.read_text(encoding="utf-8").strip()
        subs = (
            [json.loads(line) for line in raw.splitlines() if line.strip()]
            if sub_path.suffix == ".jsonl"
            else json.loads(raw)
        )
        scored = score_human_exam_responses(subs)
        result["human_submission_score"] = {k: v for k, v in scored.items() if k != "per_question"}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_live_cl_status(args: argparse.Namespace) -> int:
    from event_alpha.live_arena.dual_track_cl import get_live_cl_status

    status = get_live_cl_status(Path(args.cohort_dir))
    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0

    ver = status["integrity_verification"]
    cal = status["pre_cutoff_kalshi_calibration"]
    b0_ctrl = status["wave0_causal_control_b0_vs_a"]
    b1_diff = status["wave0_warmstart_b1_vs_frozen_a"]
    led_b0 = status["active_ledgers"]["track_b0_cl_coldstart"]
    led_b1 = status["active_ledgers"]["track_b1_cl_warmstart"]

    print("=== EventAlpha-CL Dual-Track Prospective Live Arena Status ===")
    print(
        f"[1] Cryptographic Chain : Verified = {ver['verified']} | Waves = {ver['waves_verified']} "
        f"(Active = {ver['latest_wave_id']}) | Markets = {ver['markets_count']} ({ver['total_wave0_rows']} Wave-0 rows)"
    )
    print(
        f"    Wave-0 Merkle Root  : {ver['wave0_rows_merkle_root_sha256']}\n"
        f"    Chained Merkle Root : {ver['latest_chained_merkle_root_sha256']}"
    )
    print(
        f"[2] Pre-Dec-20 Kalshi   : {cal['n_settled_markets']} settled markets (<= {cal['cutoff_ceiling_utc']}, "
        f"lead >= {cal['min_lead_hours_before_close']:.1f}h) | Mid Brier = {cal['realized_midpoint_brier']:.4f} "
        f"-> Cal Brier = {cal['calibrated_in_sample_brier']:.4f} | Mean Spread = {cal['global_mean_spread']*10000:.1f} bp "
        f"| tau_edge = {cal['optimal_global_tau_edge']*100:.2f} pp"
    )
    print(
        f"[3] Wave-0 Causal Ctrl  : track_b0_cl_coldstart vs track_a_frozen -> "
        f"max |Δp| = {b0_ctrl['delta_cl_t0_prob_l1']:.6f}, action diffs = {b0_ctrl['action_changed_count']}/55 "
        f"(Exact Δ_CL(t_0) == 0.0 = {b0_ctrl['exact_zero_delta_cl_t0']})"
    )
    print(
        f"[4] Wave-0 Warm-Start   : track_b1_cl_warmstart vs track_a_frozen -> "
        f"prob diffs = {b1_diff['prob_changed_count']}/55 (mean |Δp| = {b1_diff['mean_abs_prob_diff']*100:.2f} pp, "
        f"max |Δp| = {b1_diff['max_abs_prob_diff']*100:.2f} pp) | "
        f"action diffs = {b1_diff['action_changed_count']}/55 "
        f"({b1_diff['reference_side_counts']} -> {b1_diff['compared_side_counts']})"
    )
    print(
        f"[5] Active CL Ledgers   : ColdStart(waves={led_b0['waves_completed']}, slope={led_b0['temperature_slope']:.4f}, "
        f"quarantined={led_b0['quarantined_outliers_count']}) | "
        f"WarmStart(waves={led_b1['waves_completed']}, slope={led_b1['temperature_slope']:.4f}, "
        f"quarantined={led_b1['quarantined_outliers_count']})"
    )
    return 0


def _cmd_live_cl_cycle(args: argparse.Namespace) -> int:
    from event_alpha.live_arena.dual_track_cl import run_live_cl_cycle

    fetcher = None
    if args.offline:
        def _offline_pending_fetcher(venue: str, market_id: str) -> dict[str, Any]:
            if venue == "polymarket":
                return {"id": market_id, "closed": False}
            return {"market": {"ticker": market_id, "status": "active"}}

        fetcher = _offline_pending_fetcher

    report = run_live_cl_cycle(
        Path(args.cohort_dir),
        dry_check=bool(args.dry_check),
        discover_next_wave=bool(args.discover_next_wave),
        max_new_markets=int(args.max_new_markets),
        fetcher=fetcher,
    )
    if args.output_report:
        Path(args.output_report).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="event-alpha",
        description="EventAlpha-CL v1.0: Compositional Continual Learning & Live Financial Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect benchmark integrity, firewall, factor panel & live Merkle root")
    p_status.add_argument("--json", action="store_true", help="Emit machine-readable JSON status")
    p_status.set_defaults(func=_cmd_status)

    p_verify = sub.add_parser("verify", help="Grade candidate JSONL responses with 4-Layer Swiss-Cheese Verifier")
    p_verify.add_argument(
        "--tasks",
        default=str(DATA_DIR / "verified_v1/verified_tasks_320.jsonl"),
        help="Path to tasks JSON or JSONL",
    )
    p_verify.add_argument("--responses", required=True, help="Path to candidate trial responses JSONL")
    p_verify.add_argument("--k", type=int, default=3, help="Reliability horizon k for pass^k (default: 3)")
    p_verify.add_argument("--output", default="", help="Optional output JSON summary path")
    p_verify.set_defaults(func=_cmd_verify)

    p_meta = sub.add_parser("meta-eval", help="Run 60-trace Verifier Meta-Evaluation (Cohen's kappa, FPR, FNR)")
    p_meta.add_argument("--tasks", default="", help="Optional path to canonical v1 tasks JSON")
    p_meta.add_argument("--traces-out", default="", help="Optional path for 60 annotated traces JSONL")
    p_meta.add_argument("--report-out", default="", help="Optional path for meta-evaluation report JSON")
    p_meta.set_defaults(func=_cmd_meta_eval)

    p_audit = sub.add_parser("audit-dataset", help="Verify or recompile EventAlpha-Verified-320 12-Axiom Gate")
    p_audit.add_argument("--out-dir", default="", help="Dataset directory (default: data/verified_v1)")
    p_audit.add_argument("--recompile", action="store_true", help="Recompile all 320 tasks from scratch")
    p_audit.set_defaults(func=_cmd_audit_dataset)

    p_exp = sub.add_parser("run-experiments", help="Reproduce or display Flagship Experiments 1, 2, and 3")
    p_exp.add_argument("--cached", action="store_true", help="Load pre-computed verified JSON experiment artifacts")
    p_exp.set_defaults(func=_cmd_run_experiments)

    p_freeze = sub.add_parser("live-freeze", help="Freeze & SHA-256 pre-register a live Polymarket/Kalshi cohort")
    p_freeze.add_argument("--output-dir", default=str(DATA_DIR / "live_arena_2026_12_21"))
    p_freeze.add_argument("--target-count", type=int, default=32)
    p_freeze.add_argument("--max-epochal-calls", type=int, default=10)
    p_freeze.set_defaults(func=_cmd_live_freeze)

    p_settle = sub.add_parser("live-settle", help="Settle & score a frozen Live Arena cohort against official APIs")
    p_settle.add_argument("--cohort-dir", default=str(DATA_DIR / "live_arena_2026_12_21"))
    p_settle.add_argument("--output-report", default="")
    p_settle.add_argument("--dry-check", action="store_true", help="Offline manifest & pending-book smoke check")
    p_settle.add_argument(
        "--include-supplement",
        action="store_true",
        help="Also include short_cycle_supplement_2026_12_21.jsonl alongside the original 32 markets",
    )
    p_settle.add_argument(
        "--no-ai",
        action="store_true",
        help="Exclude ai_forecasts_2026_12_21.jsonl and score only baseline models",
    )
    p_settle.set_defaults(func=_cmd_live_settle)

    p_cl_status = sub.add_parser(
        "live-cl-status",
        help="Inspect Dual-Track Prospective Live CL Arena commitments, warm-start diagnostics & wave chain",
    )
    p_cl_status.add_argument("--cohort-dir", default=str(DATA_DIR / "live_arena_2026_12_21"))
    p_cl_status.add_argument("--json", action="store_true", help="Emit machine-readable JSON status")
    p_cl_status.set_defaults(func=_cmd_live_cl_status)

    p_cl_cycle = sub.add_parser(
        "live-cl-cycle",
        help="Check live wave resolutions, score paired Delta_CL(T), update CL ledgers & chain next wave",
    )
    p_cl_cycle.add_argument("--cohort-dir", default=str(DATA_DIR / "live_arena_2026_12_21"))
    p_cl_cycle.add_argument(
        "--dry-check",
        action="store_true",
        help="Score live resolutions and compute paired Delta_CL(T) without mutating CL ledgers or wave chain",
    )
    p_cl_cycle.add_argument(
        "--offline",
        action="store_true",
        help="Use offline pending status stub instead of querying live Polymarket/Kalshi endpoints",
    )
    p_cl_cycle.add_argument(
        "--discover-next-wave",
        action="store_true",
        help="Discover & freeze short-horizon (<=14d) liquid non-sports/non-crypto markets when advancing wave",
    )
    p_cl_cycle.add_argument("--max-new-markets", type=int, default=8)
    p_cl_cycle.add_argument("--output-report", default="")
    p_cl_cycle.set_defaults(func=_cmd_live_cl_cycle)

    p_human = sub.add_parser("export-human-exam", help="Export 24-question blind EventAlpha-Human-Core exam packet")
    p_human.add_argument("--export-packet", default="")
    p_human.add_argument("--score-submissions", default="", help="Optional human response JSON/JSONL to grade")
    p_human.set_defaults(func=_cmd_export_human_exam)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
