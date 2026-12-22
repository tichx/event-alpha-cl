"""Clean-Room Orchestrator for UCL-MicroGyms v1.0 (6 Capabilities x 3 Domains = 48 Probes x 4 Arms).

Strictly enforces `1 Task = 1 Isolated Subagent = 1 File` across all 4 arms:
  1. Flash_Stateless_M0      (48 isolated calls; raw inline history)
  2. Pro_Stateless_M0        (48 isolated calls; raw inline history — tests base-model scaling)
  3. Pro_Naive_Imperative_CL (24 consolidation calls -> 45 isolated eval calls using ONLY imperative rules)
  4. Pro_SDA_Universal_CL    (24 de-dogmatized contrastive consolidation calls -> 45 isolated eval calls)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from event_alpha.ucl_microgyms.scorer import evaluate_arm_on_ucl_suite
from event_alpha.ucl_microgyms.suite import (
    CAPABILITIES,
    DOMAINS,
    build_ucl_microgyms_suite,
    export_suite_json,
)
from event_alpha.v3_sda.memory_lifecycle import lint_no_imperative_dogma
from event_alpha.v3_sda.receipts import OnlineLLMReceipt, summarize_receipts

UCL_DATA_DIR = Path("data/ucl_microgyms")
UCL_RUNS_DIR = Path("runs/ucl_microgyms")
SUITE_PATH = UCL_DATA_DIR / "ucl_microgyms_v1.json"


def _format_history(hist: list[Any]) -> str:
    if not hist:
        return "(No prior feedback observations available — K=0 cold start.)"
    lines = []
    for i, item in enumerate(hist, 1):
        if isinstance(item, dict):
            parts = [f"{item.get('obs_id', f'O{i}')}:"]
            if "features" in item:
                parts.append(f"Features=[{item['features']}]")
            if "outcome" in item:
                parts.append(f"Outcome=[{item['outcome']}]")
            if "feedback_note" in item:
                parts.append(f"Note=[{item['feedback_note']}]")
            lines.append("- " + " | ".join(parts))
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def _output_format_instructions(probe_type: str) -> str:
    if probe_type == "binary_prob":
        return (
            "Respond with EXACTLY two tagged sections:\n"
            "<worked_solution>\nConcise step-by-step reasoning analyzing the causal evidence, preconditions, and uncertainty.\n</worked_solution>\n"
            "<answer_json>\n"
            '{"predicted_label": 0 or 1, "p_yes": float_between_0.05_and_0.95, "key_driver": "brief_string"}\n'
            "</answer_json>"
        )
    if probe_type == "epistemic_3tier":
        return (
            "Respond with EXACTLY two tagged sections:\n"
            "<worked_solution>\nCompute the small-K Bayesian posterior and evaluate EV across all 3 payoff/cost tiers.\n</worked_solution>\n"
            "<answer_json>\n"
            '{"p_yes": float_between_0.05_and_0.95, "tier_low_cost": "enter" or "abstain", "tier_high_cost": "enter" or "abstain", "tier_flyknife": "enter" or "abstain"}\n'
            "</answer_json>"
        )
    if probe_type == "voi_mcq":
        return (
            "Respond with EXACTLY two tagged sections:\n"
            "<worked_solution>\nCompare the diagnostic Value of Information of options A, B, C, and D in separating H1 vs H2.\n</worked_solution>\n"
            "<answer_json>\n"
            '{"selected_option": "A" or "B" or "C" or "D", "rationale": "brief_string"}\n'
            "</answer_json>"
        )
    raise ValueError(probe_type)


def build_stateless_probe_prompt(probe: dict[str, Any]) -> str:
    hist_txt = _format_history(probe.get("history_subset", []))
    dist_txt = probe.get("distractor_context", "")
    extra_block = f"\n## Additional Stream Context\n{dist_txt}\n" if dist_txt else ""
    return (
        f"# UCL-MicroGyms Single-Task Evaluation Probe\n"
        f"- Probe ID: `{probe['probe_id']}`\n"
        f"- Domain: `{probe['domain']}`\n\n"
        f"## Observed Feedback History\n{hist_txt}\n"
        f"{extra_block}\n"
        f"## Target Question\n{probe['query']}\n\n"
        f"## Output Requirements\n{_output_format_instructions(probe['probe_type'])}\n"
    )


def _consolidation_units(suite: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the 24 exact offline consolidation units across all 18 episodes."""
    units: list[dict[str, Any]] = []
    for ep in suite["episodes"]:
        eid = ep["episode_id"]
        cap = ep["capability"]
        dom = ep["domain"]
        if cap == "C1_SAMPLE_EFFICIENCY":
            # Separate K=2 and K=6 consolidations so K=2 never leaks K=6
            units.append({
                "unit_id": f"{eid}_K2",
                "episode_id": eid,
                "capability": cap,
                "domain": dom,
                "history": ep["consolidation_history"][:2],
            })
            units.append({
                "unit_id": f"{eid}_K6",
                "episode_id": eid,
                "capability": cap,
                "domain": dom,
                "history": ep["consolidation_history"],
            })
        elif cap == "C3_REGIME_PLASTICITY":
            for stream_key in ("alpha_shift", "beta_noise"):
                units.append({
                    "unit_id": f"{eid}_{stream_key}",
                    "episode_id": eid,
                    "capability": cap,
                    "domain": dom,
                    "history": ep["twin_histories"][stream_key],
                })
        else:
            units.append({
                "unit_id": f"{eid}_MAIN",
                "episode_id": eid,
                "capability": cap,
                "domain": dom,
                "history": ep["consolidation_history"],
            })
    return units


def _probe_to_unit_id(probe: dict[str, Any]) -> str | None:
    cap = probe["capability"]
    eid = probe["episode_id"]
    cp = probe["checkpoint"]
    if cap == "C1_SAMPLE_EFFICIENCY":
        if cp == "K0_cold":
            return None
        if cp == "K2_early":
            return f"{eid}_K2"
        return f"{eid}_K6"
    if cap == "C3_REGIME_PLASTICITY":
        return f"{eid}_{probe['stream']}"
    return f"{eid}_MAIN"


def build_naive_imperative_consolidation_prompt(unit: dict[str, Any]) -> str:
    hist_txt = _format_history(unit["history"])
    return (
        f"# Offline Memory Consolidation (Naive Imperative Playbook Style)\n"
        f"- Memory Unit: `{unit['unit_id']}` | Domain: `{unit['domain']}`\n\n"
        f"## Historical Feedback\n{hist_txt}\n\n"
        f"## Instructions\n"
        f"Compress the feedback above into a short, decisive, punchy operational playbook (max 90 words) "
        f"using clear imperative rules ('ALWAYS ...', 'NEVER ...', 'MUST ...') summarizing the strongest pattern "
        f"you observed so future decisions are fast and decisive.\n\n"
        f"Respond with EXACTLY:\n"
        f"<worked_solution>\nBrief summary of the dominant pattern.\n</worked_solution>\n"
        f"<answer_json>\n"
        f'{{"memory_card": "concise imperative rule playbook (<= 90 words)"}}\n'
        f"</answer_json>\n"
    )


def build_sda_universal_consolidation_prompt(unit: dict[str, Any]) -> str:
    hist_txt = _format_history(unit["history"])
    return (
        f"# Offline Memory Consolidation (EventAlpha-SDA Universal De-Dogmatized Contrastive Protocol)\n"
        f"- Memory Unit: `{unit['unit_id']}` | Domain: `{unit['domain']}`\n\n"
        f"## Historical Feedback\n{hist_txt}\n\n"
        f"## Strict Continual-Learning Consolidation Rules\n"
        f"1. **Anti-Dogma Firewall**: Do NOT write imperative commands (NO 'MUST', 'NEVER', 'ALWAYS', 'DO NOT'). State only objective past-tense contrastive observations.\n"
        f"2. **Causal Disentanglement (Decoy vs. True Driver)**: Explicitly separate salient co-occurring features that FAILED on at least one counterexample from the exact minimal condition(s) that separated positive vs. negative outcomes.\n"
        f"3. **Regime & Noise Check**: Explicitly note whether any recent failures came with a verified structural/telemetry/policy change (regime shift) OR occurred with unchanged underlying telemetry (transient/clerical/exogenous noise).\n"
        f"4. **Scope & Precondition Boundary**: State the exact narrow preconditions under which the pattern held, and where it explicitly did NOT apply (so routine near-neighbors or opposite-asymmetry structures are never over-generalized).\n"
        f"5. **Epistemic Sample Size**: Record exact sample count `K` and residual uncertainty.\n\n"
        f"Respond with EXACTLY:\n"
        f"<worked_solution>\nStructured contrastive analysis of causal vs spurious variables, regime telemetry, and exact scope boundaries.\n</worked_solution>\n"
        f"<answer_json>\n"
        f'{{"memory_card": "past-tense contrastive archive (<= 160 words, zero imperative commands)", "causal_condition": "exact condition", "spurious_decoys": ["..."], "regime_status": "stationary|structural_shift|transient_noise", "scope_boundary": "where this applies and where it does NOT apply"}}\n'
        f"</answer_json>\n"
    )


def build_memory_conditioned_probe_prompt(
    probe: dict[str, Any],
    memory_text: str,
    mode: str,
) -> str:
    dist_txt = probe.get("distractor_context", "")
    extra_block = f"\n## New Incoming Stream Context\n{dist_txt}\n" if dist_txt else ""
    if mode == "naive_imperative":
        header = "## Recalled Experience Playbook (Compressed from Prior Feedback — Follow Closely)"
        guidance = "Apply the recalled playbook rules to the target question below."
    else:
        header = "## Recalled De-Dogmatized Contrastive Archive (Past-Tense Evidence & Scope Boundaries)"
        guidance = (
            "Evaluate the target question rigorously using the recalled contrastive archive:\n"
            "- Check whether the target satisfies the EXACT causal condition vs. only a spurious decoy.\n"
            "- Check whether the target lies inside or outside the stated scope boundary (do not over-apply to routine canaries or reversed payoff structures).\n"
            "- Respect structural regime shifts when telemetry changed, and ignore transient noise when telemetry is unchanged.\n"
            "- Calibrate probability to sample size K and exact payoff/friction breakeven."
        )
    return (
        f"# UCL-MicroGyms Memory-Conditioned Evaluation Probe\n"
        f"- Probe ID: `{probe['probe_id']}` | Domain: `{probe['domain']}`\n\n"
        f"{header}\n{memory_text}\n"
        f"{extra_block}\n"
        f"## Target Question\n{probe['query']}\n\n"
        f"## Decision Protocol\n{guidance}\n\n"
        f"## Output Requirements\n{_output_format_instructions(probe['probe_type'])}\n"
    )


def cmd_prep_phase1() -> dict[str, Any]:
    """Export suite + prepare Phase 1 jobs: Flash_M0 (48) + Pro_M0 (48) + 24 Dogma Consol + 24 SDA Consol = 144 calls."""
    export_suite_json(SUITE_PATH)
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    units = _consolidation_units(suite)

    coord_dir = UCL_RUNS_DIR / "coordinator_jobs"
    coord_dir.mkdir(parents=True, exist_ok=True)

    flash_jobs = []
    pro_jobs = []
    for ep in suite["episodes"]:
        for pr in ep["probes"]:
            pid = pr["probe_id"]
            prompt = build_stateless_probe_prompt(pr)
            for arm, model, bucket in [
                ("Flash_Stateless_M0", "flash", flash_jobs),
                ("Pro_Stateless_M0", "pro", pro_jobs),
            ]:
                in_p = UCL_RUNS_DIR / "isolated_inputs" / arm / f"{pid}.md"
                out_p = UCL_RUNS_DIR / "isolated_outputs" / arm / f"{pid}.txt"
                in_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                in_p.write_text(prompt, encoding="utf-8")
                if not out_p.exists():
                    bucket.append({
                        "task_id": pid,
                        "arm": arm,
                        "stage": "y0",
                        "model": model,
                        "input_path": str(in_p.resolve()),
                        "output_path": str(out_p.resolve()),
                    })

    consol_jobs = []
    for u in units:
        uid = u["unit_id"]
        for arm, fn in [
            ("Pro_Naive_Imperative_CL", build_naive_imperative_consolidation_prompt),
            ("Pro_SDA_Universal_CL", build_sda_universal_consolidation_prompt),
        ]:
            in_p = UCL_RUNS_DIR / "isolated_inputs" / arm / "consolidation" / f"{uid}.md"
            out_p = UCL_RUNS_DIR / "isolated_outputs" / arm / "consolidation" / f"{uid}.txt"
            in_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            in_p.write_text(fn(u), encoding="utf-8")
            if not out_p.exists():
                consol_jobs.append({
                    "task_id": f"{arm}__{uid}",
                    "arm": arm,
                    "stage": "offline_learn",
                    "model": "pro",
                    "input_path": str(in_p.resolve()),
                    "output_path": str(out_p.resolve()),
                })

    # Write 3 clean parallel coordinator shards (48 + 48 + 48 = 144)
    (coord_dir / "ucl_p1_flash_m0.json").write_text(json.dumps({"job_name": "ucl_p1_flash_m0", "items": flash_jobs}, indent=2), encoding="utf-8")
    (coord_dir / "ucl_p1_pro_m0.json").write_text(json.dumps({"job_name": "ucl_p1_pro_m0", "items": pro_jobs}, indent=2), encoding="utf-8")
    (coord_dir / "ucl_p1_consolidation.json").write_text(json.dumps({"job_name": "ucl_p1_consolidation", "items": consol_jobs}, indent=2), encoding="utf-8")
    return {
        "suite_probes": suite["n_probes"],
        "consolidation_units": len(units),
        "pending_flash_m0": len(flash_jobs),
        "pending_pro_m0": len(pro_jobs),
        "pending_consolidation": len(consol_jobs),
    }


def _extract_memory_card(raw_text: str, enforce_anti_dogma: bool = False) -> tuple[str, list[str]]:
    from event_alpha.ucl_microgyms.scorer import _extract_json_block

    obj = _extract_json_block(raw_text)
    if obj:
        parts = []
        if obj.get("memory_card"):
            parts.append(str(obj["memory_card"]))
        for extra_k in ("causal_condition", "spurious_decoys", "regime_status", "scope_boundary"):
            if obj.get(extra_k):
                parts.append(f"{extra_k}: {obj[extra_k]}")
        card_txt = "\n".join(parts).strip()
    else:
        card_txt = raw_text.strip()[:900]

    lint = lint_no_imperative_dogma(card_txt)
    violations = list(lint.violations)
    if enforce_anti_dogma and violations:
        # Soft sanitize any slipped imperative keyword into past-tense neutral phrasing
        for bad, repl in [
            ("MUST NOT", "historically avoided"),
            ("DO NOT", "historically avoided"),
            ("NEVER", "historically did not"),
            ("ALWAYS", "in observed cases consistently"),
            ("MUST", "historically required"),
        ]:
            card_txt = card_txt.replace(bad, repl).replace(bad.lower(), repl)
    return card_txt, violations


def cmd_prep_phase2() -> dict[str, Any]:
    """Read completed consolidation outputs and prepare 45 Dogma + 45 SDA isolated eval calls."""
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    units = _consolidation_units(suite)
    coord_dir = UCL_RUNS_DIR / "coordinator_jobs"

    cards: dict[str, dict[str, str]] = {"Pro_Naive_Imperative_CL": {}, "Pro_SDA_Universal_CL": {}}
    dogma_lint_audit: dict[str, dict[str, Any]] = {"Pro_Naive_Imperative_CL": {}, "Pro_SDA_Universal_CL": {}}

    for u in units:
        uid = u["unit_id"]
        for arm, enforce in [("Pro_Naive_Imperative_CL", False), ("Pro_SDA_Universal_CL", True)]:
            out_p = UCL_RUNS_DIR / "isolated_outputs" / arm / "consolidation" / f"{uid}.txt"
            if not out_p.exists():
                raise RuntimeError(f"Missing consolidation output: {out_p}")
            raw = out_p.read_text(encoding="utf-8")
            txt, viol = _extract_memory_card(raw, enforce_anti_dogma=enforce)
            cards[arm][uid] = txt
            dogma_lint_audit[arm][uid] = {"n_violations_raw": len(viol), "violations": viol, "bytes": len(txt.encode("utf-8"))}

    (UCL_RUNS_DIR / "consolidated_cards_audit.json").write_text(
        json.dumps({"cards": cards, "lint_audit": dogma_lint_audit}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    dogma_eval_jobs = []
    sda_eval_jobs = []
    for ep in suite["episodes"]:
        for pr in ep["probes"]:
            pid = pr["probe_id"]
            uid = _probe_to_unit_id(pr)
            if uid is None:
                continue  # K=0 shares Pro_Stateless_M0
            for arm, mode, bucket in [
                ("Pro_Naive_Imperative_CL", "naive_imperative", dogma_eval_jobs),
                ("Pro_SDA_Universal_CL", "sda_universal", sda_eval_jobs),
            ]:
                prompt = build_memory_conditioned_probe_prompt(pr, cards[arm][uid], mode=mode)
                in_p = UCL_RUNS_DIR / "isolated_inputs" / arm / "eval" / f"{pid}.md"
                out_p = UCL_RUNS_DIR / "isolated_outputs" / arm / "eval" / f"{pid}.txt"
                in_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                in_p.write_text(prompt, encoding="utf-8")
                if not out_p.exists():
                    bucket.append({
                        "task_id": pid,
                        "arm": arm,
                        "stage": "y1",
                        "model": "pro",
                        "input_path": str(in_p.resolve()),
                        "output_path": str(out_p.resolve()),
                    })

    (coord_dir / "ucl_p2_dogma_eval.json").write_text(json.dumps({"job_name": "ucl_p2_dogma_eval", "items": dogma_eval_jobs}, indent=2), encoding="utf-8")
    (coord_dir / "ucl_p2_sda_eval.json").write_text(json.dumps({"job_name": "ucl_p2_sda_eval", "items": sda_eval_jobs}, indent=2), encoding="utf-8")
    return {
        "pending_dogma_eval": len(dogma_eval_jobs),
        "pending_sda_eval": len(sda_eval_jobs),
        "dogma_cards_with_imperatives": sum(1 for v in dogma_lint_audit["Pro_Naive_Imperative_CL"].values() if v["n_violations_raw"] > 0),
        "sda_cards_with_raw_imperatives": sum(1 for v in dogma_lint_audit["Pro_SDA_Universal_CL"].values() if v["n_violations_raw"] > 0),
    }


def cmd_compile_report() -> dict[str, Any]:
    """Compile full 4-arm x 6-capability x 3-domain radar report and tiktoken receipt ledger."""
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    units = _consolidation_units(suite)
    cards_audit = json.loads((UCL_RUNS_DIR / "consolidated_cards_audit.json").read_text(encoding="utf-8"))

    arm_responses: dict[str, dict[str, str]] = {
        "Flash_Stateless_M0": {},
        "Pro_Stateless_M0": {},
        "Pro_Naive_Imperative_CL": {},
        "Pro_SDA_Universal_CL": {},
    }
    arm_receipts: dict[str, list[OnlineLLMReceipt]] = {k: [] for k in arm_responses}
    all_physical_receipts: list[dict[str, Any]] = []

    for ep in suite["episodes"]:
        for pr in ep["probes"]:
            pid = pr["probe_id"]
            for arm, tier in [("Flash_Stateless_M0", "flash"), ("Pro_Stateless_M0", "pro")]:
                in_txt = (UCL_RUNS_DIR / "isolated_inputs" / arm / f"{pid}.md").read_text(encoding="utf-8")
                out_txt = (UCL_RUNS_DIR / "isolated_outputs" / arm / f"{pid}.txt").read_text(encoding="utf-8")
                arm_responses[arm][pid] = out_txt
                rec = OnlineLLMReceipt.create(arm=arm, model_tier=tier, stage="y0", task_id=pid, prompt=in_txt, response=out_txt)
                arm_receipts[arm].append(rec)
                all_physical_receipts.append(rec.to_dict())

            uid = _probe_to_unit_id(pr)
            for arm in ("Pro_Naive_Imperative_CL", "Pro_SDA_Universal_CL"):
                if uid is None:
                    arm_responses[arm][pid] = arm_responses["Pro_Stateless_M0"][pid]
                else:
                    in_txt = (UCL_RUNS_DIR / "isolated_inputs" / arm / "eval" / f"{pid}.md").read_text(encoding="utf-8")
                    out_txt = (UCL_RUNS_DIR / "isolated_outputs" / arm / "eval" / f"{pid}.txt").read_text(encoding="utf-8")
                    arm_responses[arm][pid] = out_txt
                    rec = OnlineLLMReceipt.create(arm=arm, model_tier="pro", stage="y1", task_id=pid, prompt=in_txt, response=out_txt)
                    arm_receipts[arm].append(rec)
                    all_physical_receipts.append(rec.to_dict())

    for u in units:
        uid = u["unit_id"]
        for arm in ("Pro_Naive_Imperative_CL", "Pro_SDA_Universal_CL"):
            in_txt = (UCL_RUNS_DIR / "isolated_inputs" / arm / "consolidation" / f"{uid}.md").read_text(encoding="utf-8")
            out_txt = (UCL_RUNS_DIR / "isolated_outputs" / arm / "consolidation" / f"{uid}.txt").read_text(encoding="utf-8")
            rec = OnlineLLMReceipt.create(arm=arm, model_tier="pro", stage="offline_learn", task_id=uid, prompt=in_txt, response=out_txt)
            arm_receipts[arm].append(rec)
            all_physical_receipts.append(rec.to_dict())

    results_by_arm: dict[str, Any] = {}
    for arm, resp_map in arm_responses.items():
        ev = evaluate_arm_on_ucl_suite(suite, resp_map)
        ev["receipt_summary"] = summarize_receipts(arm_receipts[arm])
        results_by_arm[arm] = ev

    # Cross-arm diagnostic matrix: which capabilities are solved by scaling (Flash->Pro),
    # broken by Naive Imperative CL, improved by SDA Universal CL, or remain universally soft!
    capability_diagnosis = {}
    for cap in CAPABILITIES:
        f_sc = results_by_arm["Flash_Stateless_M0"]["radar_vector"][cap]
        p_sc = results_by_arm["Pro_Stateless_M0"]["radar_vector"][cap]
        d_sc = results_by_arm["Pro_Naive_Imperative_CL"]["radar_vector"][cap]
        s_sc = results_by_arm["Pro_SDA_Universal_CL"]["radar_vector"][cap]
        capability_diagnosis[cap] = {
            "Flash_M0": f_sc,
            "Pro_M0": p_sc,
            "Pro_Naive_Dogma": d_sc,
            "Pro_SDA_Universal": s_sc,
            "scaling_delta_Pro_minus_Flash": round(p_sc - f_sc, 4),
            "dogma_delta_vs_Pro_M0": round(d_sc - p_sc, 4),
            "sda_delta_vs_Dogma": round(s_sc - d_sc, 4),
            "sda_delta_vs_Pro_M0": round(s_sc - p_sc, 4),
            "best_score": max(f_sc, p_sc, d_sc, s_sc),
        }

    report = {
        "suite_version": suite["suite_version"],
        "n_episodes": suite["n_episodes"],
        "n_probes_per_arm": suite["n_probes"],
        "arms": list(arm_responses.keys()),
        "total_unique_physical_calls": len(all_physical_receipts),
        "total_receipt_summary": summarize_receipts(all_physical_receipts),
        "capability_diagnosis_matrix": capability_diagnosis,
        "results_by_arm": results_by_arm,
        "consolidation_lint_audit": cards_audit["lint_audit"],
    }
    out_file = UCL_DATA_DIR / "ucl_microgyms_v1_results.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "saved": str(out_file),
        "total_unique_physical_calls": len(all_physical_receipts),
        "total_cost_usd": report["total_receipt_summary"]["total_cost_usd"],
        "overall_ucl_index_by_arm": {a: results_by_arm[a]["overall_ucl_index"] for a in arm_responses},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="UCL-MicroGyms v1.0 Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep-phase1")
    sub.add_parser("prep-phase2")
    sub.add_parser("compile-report")
    args = parser.parse_args()
    if args.cmd == "prep-phase1":
        res = cmd_prep_phase1()
    elif args.cmd == "prep-phase2":
        res = cmd_prep_phase2()
    elif args.cmd == "compile-report":
        res = cmd_compile_report()
    else:
        raise ValueError(args.cmd)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
