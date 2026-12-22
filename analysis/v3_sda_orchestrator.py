"""End-to-End Clean-Room Experiment Orchestrator for EventAlpha-SDA V3.

Strictly enforces:
  1. Zero-leakage dual-pool firewall (`d_train_120.jsonl` vs fixed `d_eval_fixed_48.jsonl`).
  2. `1 Task = 1 Isolated Call` (`OnlineLLMReceipt` + `tiktoken:o200k_base` exact accounting).
  3. Nested newest-first experience scaling `N_exp in {0, 15, 30, 60, 120}` reversed into
     chronological oldest->newest order per track before consolidation and walk-forward 5s quant
     gating so recent-window `N <= 30` always captures the 30 newest stratified tasks across all
     3 tracks and walk-forward folds never look ahead.
  4. Hard negative & architectural controls:
     - `Market_Prior` (contemporaneous market midpoint / IV hurdle)
     - `Pro_M0_Stateless` & `Flash_M0_Stateless` (`N_exp = 0`)
     - `Pro_Shuffled_Placebo_N120` (outcome-permuted 3-seed consolidation + 5s gate test)
     - `Pro_Imperative_2KB_Dogma_N120` (old dogmatic `MUST/NEVER/ABSTAIN WHEN` 2KB direct injection)
     - `Pro_EventAlpha_SDA_N{15,30,60,120}` (Selective R1 + Zero-`y0`-Contam R2a + Blind R2b + 5s Quant)
     - `StrongToWeak_ProLearn_FlashExec_SDA_N120` (`Pro` offline consolidation -> `Flash` online SDA, measuring `ECM`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from event_alpha.v3_sda import (  # noqa: E402
    ExecutableQuantTool,
    OnlineLLMReceipt,
    QuantCircuitBreakerError,
    apply_gated_quant_tool_online,
    assert_single_task_isolation,
    build_changed_actions_ledger,
    build_overconservative_dummy_tool,
    cluster_bootstrap_paired_diff,
    compute_alpha_scorecard,
    compute_sei_6d_metrics,
    cost_band_penetration_diagnosis,
    evaluate_2x2_cross_swap,
    evaluate_quant_tool_5s_gate,
    fit_brier_scaling_curve,
    get_tokenizer_info,
    murphy_decomposition,
    parse_v3_submission,
    select_and_gate_best_quant_tool,
    summarize_receipts,
)
from event_alpha.v3_sda.memory_lifecycle import (  # noqa: E402
    INITIAL_ADMITTED_LOG_ODDS,
    MAX_TOTAL_MEMORY_BYTES,
    DualSpeedMemory,
    SlowStationaryCard,
    compute_value_weighted_surprise,
    consolidate_dual_speed_memory_3seed,
    extract_task_regime_stationarity,
    lint_no_imperative_dogma,
    sanitize_to_past_tense_descriptive,
)
from event_alpha.v3_sda.sda_pipeline import (  # noqa: E402
    build_single_task_r2a_y1_prompt,
    build_single_task_r2b_arbiter_prompt,
    build_single_task_y0_prompt,
    parse_sda_submission,
    resolve_r2b_arbiter_decision,
    stage_r1_recall,
)

V3_DATA_DIR = REPO_ROOT / "data" / "v3_sda"
D_TRAIN_PATH = V3_DATA_DIR / "d_train_120.jsonl"
D_EVAL_PATH = V3_DATA_DIR / "d_eval_fixed_48.jsonl"
RESULTS_DIR = V3_DATA_DIR / "experiment_results"
RUNS_DIR = REPO_ROOT / "runs" / "v3_sda"

SCALES_N: tuple[int, ...] = (15, 30, 60, 120)
CONSOLIDATION_SEEDS: tuple[int, int, int] = (101, 202, 303)

SDA_EVAL_ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm": "Pro_EventAlpha_SDA_N15",
        "anchor_arm": "Pro_M0_Stateless",
        "model_tier": "pro",
        "memory_source": ("scales", "15"),
        "n_train_tasks": 15,
    },
    {
        "arm": "Pro_EventAlpha_SDA_N30",
        "anchor_arm": "Pro_M0_Stateless",
        "model_tier": "pro",
        "memory_source": ("scales", "30"),
        "n_train_tasks": 30,
    },
    {
        "arm": "Pro_EventAlpha_SDA_N60",
        "anchor_arm": "Pro_M0_Stateless",
        "model_tier": "pro",
        "memory_source": ("scales", "60"),
        "n_train_tasks": 60,
    },
    {
        "arm": "Pro_EventAlpha_SDA_N120",
        "anchor_arm": "Pro_M0_Stateless",
        "model_tier": "pro",
        "memory_source": ("scales", "120"),
        "n_train_tasks": 120,
    },
    {
        "arm": "Pro_Shuffled_Placebo_N120",
        "anchor_arm": "Pro_M0_Stateless",
        "model_tier": "pro",
        "memory_source": ("controls", "shuffled_placebo_n120"),
        "n_train_tasks": 120,
    },
    {
        "arm": "StrongToWeak_ProLearn_FlashExec_SDA_N120",
        "anchor_arm": "Flash_M0_Stateless",
        "model_tier": "flash",
        "memory_source": ("scales", "120"),
        "n_train_tasks": 120,
    },
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r), ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sort_chronological_asc(tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reverse newest-first stratified prefix `d_train[:N_exp]` into oldest -> newest stratified order."""
    return [dict(t) for t in reversed(list(tasks))]


def audit_corpus() -> dict[str, Any]:
    """Audit `d_train_120.jsonl` and `d_eval_fixed_48.jsonl` for temporal/cluster/secret zero-leakage."""
    train = load_jsonl(D_TRAIN_PATH)
    ev = load_jsonl(D_EVAL_PATH)

    assert len(train) == 120, f"Expected 120 train tasks, got {len(train)}"
    assert len(ev) == 48, f"Expected 48 eval tasks, got {len(ev)}"

    train_clusters = {str(t["event_cluster_id"]) for t in train}
    eval_clusters = {str(t["event_cluster_id"]) for t in ev}
    overlap_clusters = sorted(train_clusters & eval_clusters)
    assert not overlap_clusters, f"Cluster overlap detected: {overlap_clusters}"

    tracks = sorted({str(t["track"]) for t in train} | {str(t["track"]) for t in ev})
    track_firewalls: dict[str, Any] = {}
    for tr in tracks:
        tr_train = [t for t in train if t["track"] == tr]
        tr_eval = [t for t in ev if t["track"] == tr]
        max_train_res = max(str(t["resolve_utc"]) for t in tr_train)
        min_eval_cut = min(str(t["cutoff_utc"]) for t in tr_eval)
        assert max_train_res < min_eval_cut, (
            f"Temporal firewall violated on {tr}: max_train_resolve={max_train_res} >= min_eval_cutoff={min_eval_cut}"
        )
        track_firewalls[tr] = {
            "n_train": len(tr_train),
            "n_eval": len(tr_eval),
            "max_train_resolve_utc": max_train_res,
            "min_eval_cutoff_utc": min_eval_cut,
            "firewall_ok": True,
        }

    nested_splits: dict[str, dict[str, int]] = {}
    for n_exp in SCALES_N:
        sl = train[:n_exp]
        nested_splits[str(n_exp)] = dict(Counter(str(t["track"]) for t in sl))

    for split_name, pool in (("train", train), ("eval", ev)):
        for t in pool:
            p = build_single_task_y0_prompt(t)
            assert_single_task_isolation(p, expected_task_id=str(t["task_id"]))
            assert "ek_g14c" not in p and "EPOCHAL_API_KEY" not in p, (
                f"Secret marker found in {split_name} prompt {t['task_id']}"
            )

    summary = {
        "n_train": len(train),
        "n_eval": len(ev),
        "tokenizer": get_tokenizer_info(),
        "zero_cluster_overlap": True,
        "track_firewalls": track_firewalls,
        "nested_prefix_track_counts": nested_splits,
        "eval_regime_counts": dict(Counter(str(t["regime_stationarity"]) for t in ev)),
        "train_regime_counts": dict(Counter(str(t["regime_stationarity"]) for t in train)),
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(RUNS_DIR / "corpus_audit.json", summary)
    return summary


def build_llm_consolidation_prompt(
    chron_slice: Sequence[Mapping[str, Any]],
    m0_subs: Mapping[str, Mapping[str, Any]],
    seed: int,
) -> str:
    """Build a compact offline consolidation prompt for 1 seed over settled historical errors."""
    rng = random.Random(seed)
    n = len(chron_slice)
    k = max(6, int(round(n * 0.80)))
    chosen_idx = sorted(rng.sample(range(n), k=min(k, n)))
    rows_lines: list[str] = []
    for idx in chosen_idx:
        t = chron_slice[idx]
        tid = str(t["task_id"])
        sub = m0_subs.get(tid, {})
        ans = sub.get("answer", sub)
        p_m0 = float(ans.get("p_primary", t.get("market_prior_prob", 0.5)))
        act_m0 = str(ans.get("action", "abstain"))
        gt = t["ground_truth"]
        y = int(gt["outcome_binary"])
        if act_m0 == "long_yes":
            pnl = float(gt["long_yes_net_pnl_pct"])
        elif act_m0 == "short_no":
            pnl = float(gt["short_no_net_pnl_pct"])
        else:
            pnl = float(gt.get("abstain_net_pnl_pct", 0.0))
        rows_lines.append(
            f"- {tid} | track={t['track']} | regime={t['regime_stationarity']} | "
            f"m_prior={float(t['market_prior_prob']):.3f} | half_c={float(t['half_spread_cost']):.3f} | "
            f"p_m0={p_m0:.3f} | act_m0={act_m0} | y={y} | pnl={pnl:+.2f}%"
        )

    return "\n".join(
        [
            f"# EventAlpha-SDA Offline Memory Consolidation (Seed {seed}, N_slice={n})",
            "Synthesize up to 3 strictly PAST-TENSE, NON-DOGMATIC empirical calibration observations "
            "from the settled historical trajectories below.",
            "CRITICAL ANTI-DOGMA CONSTRAINT: Do not write imperative command words (`MUST`, `NEVER`, `ALWAYS`, "
            "`DO NOT`, `FORBIDDEN`, `MANDATORY`, `ABSTAIN WHEN`, `严禁`, `必须`, `务必`, `绝不`, `一律`). "
            "Write strictly factual past-tense observations quoting empirical rates and sample counts.",
            "",
            "### Settled Historical Trajectories (Chronological)",
            *rows_lines,
            "",
            "Emit `<worked_solution>...</worked_solution>` followed immediately by `<answer_json>...</answer_json>`:",
            "```json",
            "{",
            '  "empirical_cards": [',
            "    {",
            '      "track": "PM_DOJO_KALSHI",',
            '      "regime_stationarity": "stationary",',
            '      "fingerprint_tags": ["interior_price_bucket"],',
            '      "empirical_past_summary": "In 12 settled stationary PM_DOJO_KALSHI setups, realized positive rate was 0.44 vs M0 mean 0.51.",',
            '      "observed_rate": 0.44',
            "    }",
            "  ]",
            "}",
            "```",
        ]
    )


def parse_llm_consolidation_cards(
    raw_texts: Sequence[str],
    chron_slice: Sequence[Mapping[str, Any]],
) -> list[SlowStationaryCard]:
    """Parse 3-seed LLM consolidation JSON blocks, sanitize/lint against dogma, and check surprise."""
    candidates_by_track: dict[str, list[dict[str, Any]]] = {}
    for txt in raw_texts:
        m = re.findall(r"<(?:answer_json|memory_json)>\s*(.*?)\s*</(?:answer_json|memory_json)>", txt, flags=re.S | re.I)
        snippet = m[-1].strip() if m else ""
        if not snippet:
            fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
            snippet = fenced[-1].strip() if fenced else ""
        if not snippet:
            continue
        snippet = re.sub(r"^```(?:json)?\s*|\s*```$", "", snippet.strip())
        try:
            obj = json.loads(snippet)
        except Exception:
            continue
        for item in obj.get("empirical_cards", []) or []:
            if isinstance(item, Mapping) and item.get("track") and item.get("empirical_past_summary"):
                candidates_by_track.setdefault(str(item["track"]), []).append(dict(item))

    admitted: list[SlowStationaryCard] = []
    idx = 90
    for track, items in sorted(candidates_by_track.items()):
        if len(items) < 2:
            continue
        track_rows = [t for t in chron_slice if str(t.get("track")) == track]
        if not track_rows:
            continue
        stat_rows = [t for t in track_rows if str(t.get("regime_stationarity")) == "stationary"] or track_rows
        emp_y = statistics.fmean(float(t["ground_truth"]["outcome_binary"]) for t in stat_rows)
        rep = items[0]
        clean_summary = sanitize_to_past_tense_descriptive(str(rep["empirical_past_summary"]))[:185]
        lint_res = lint_no_imperative_dogma(clean_summary, raise_on_violation=False)
        if not lint_res.passed:
            continue
        tags = [str(x) for x in (rep.get("fingerprint_tags") or []) if str(x).strip()]
        if not tags:
            tags = ["interior_price_bucket"] if "PM" in track else ["neutral_pre_mom"]
        regime = str(rep.get("regime_stationarity") or extract_task_regime_stationarity(stat_rows[-1]))
        obs_rate = float(rep.get("observed_rate", emp_y))
        card = SlowStationaryCard(
            card_id=f"S-L{idx:02d}",
            track=track,
            regime_stationarity=regime,
            fingerprint_tags=tags[:2],
            empirical_past_summary=clean_summary,
            expected_observables=[
                {"key": "track_base_rate", "expected": round(obs_rate, 4), "weight": 1.0, "tolerance": 0.28}
            ],
            hard_kill_condition="regime_break_gt_2_5sigma",
            log_odds=INITIAL_ADMITTED_LOG_ODDS,
            consensus_votes=min(3, len(items)),
            allow_imperative_dogma=False,
        )
        surprise = compute_value_weighted_surprise(card, {"track_base_rate": emp_y})
        card.surprise_score = surprise
        if surprise < 0.30:
            admitted.append(card)
            idx += 1
    return admitted


def _load_isolated_y0_pool(
    arm: str,
    model_tier: str,
    tasks: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[OnlineLLMReceipt]]:
    in_dir = RUNS_DIR / "isolated_inputs" / arm / "y0"
    out_dir = RUNS_DIR / "isolated_outputs" / arm / "y0"
    subs: dict[str, dict[str, Any]] = {}
    receipts: list[OnlineLLMReceipt] = []
    missing: list[str] = []
    for t in tasks:
        tid = str(t["task_id"])
        p_file = in_dir / f"{tid}.md"
        o_file = out_dir / f"{tid}.txt"
        if not o_file.exists():
            missing.append(tid)
            continue
        prompt = p_file.read_text(encoding="utf-8")
        raw = o_file.read_text(encoding="utf-8")
        rec = OnlineLLMReceipt.create(
            arm=arm,
            model_tier=model_tier,
            stage="y0",
            task_id=tid,
            prompt=prompt,
            response=raw,
        )
        parsed = parse_v3_submission(raw)
        subs[tid] = {
            "task_id": tid,
            "raw_text": raw,
            "worked_solution": parsed["worked_solution"],
            "answer": parsed["answer"],
            "parse_ok": parsed["parse_ok"],
            "receipt": rec.to_dict(),
        }
        receipts.append(rec)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} Stage-0 outputs for {arm}: {missing[:10]}")
    return subs, receipts


def cmd_ingest_stage0_and_prep_consolidation() -> dict[str, Any]:
    """Verify all 216 Stage-0 outputs (`Train_Pro_M0`, `Pro_M0_Stateless`, `Flash_M0_Stateless`) & emit 12 consolidation prompts."""
    train = load_jsonl(D_TRAIN_PATH)
    ev = load_jsonl(D_EVAL_PATH)

    train_subs, train_recs = _load_isolated_y0_pool("Train_Pro_M0", "pro", train)
    pro_eval_subs, pro_eval_recs = _load_isolated_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, flash_eval_recs = _load_isolated_y0_pool("Flash_M0_Stateless", "flash", ev)

    cons_in_dir = RUNS_DIR / "isolated_inputs" / "Offline_Consolidation" / "offline_learn"
    cons_out_dir = RUNS_DIR / "isolated_outputs" / "Offline_Consolidation" / "offline_learn"
    cons_in_dir.mkdir(parents=True, exist_ok=True)
    cons_out_dir.mkdir(parents=True, exist_ok=True)

    cons_items: list[dict[str, Any]] = []
    for n_exp in SCALES_N:
        chron_slice = sort_chronological_asc(train[:n_exp])
        for seed in CONSOLIDATION_SEEDS:
            cid = f"CONS_N{n_exp:03d}_S{seed}"
            prompt = build_llm_consolidation_prompt(chron_slice, train_subs, seed)
            assert_single_task_isolation(prompt, expected_task_id=cid)
            in_path = cons_in_dir / f"{cid}.md"
            out_path = cons_out_dir / f"{cid}.txt"
            in_path.write_text(prompt, encoding="utf-8")
            cons_items.append(
                {
                    "task_id": cid,
                    "arm": f"Pro_EventAlpha_SDA_N{n_exp}",
                    "stage": "offline_learn",
                    "model": "pro",
                    "input_path": str(in_path),
                    "output_path": str(out_path),
                }
            )

    write_json(
        RUNS_DIR / "coordinator_jobs" / "offline_consolidation_12.json",
        {"job_name": "offline_consolidation_12", "items": cons_items},
    )

    sc_train_m0 = compute_alpha_scorecard(train, train_subs)
    sc_pro_m0 = compute_alpha_scorecard(ev, pro_eval_subs)
    sc_flash_m0 = compute_alpha_scorecard(ev, flash_eval_subs)

    summary = {
        "stage0_verified_counts": {
            "Train_Pro_M0": len(train_subs),
            "Pro_M0_Stateless": len(pro_eval_subs),
            "Flash_M0_Stateless": len(flash_eval_subs),
        },
        "stage0_parse_ok_counts": {
            "Train_Pro_M0": sum(1 for v in train_subs.values() if v["parse_ok"]),
            "Pro_M0_Stateless": sum(1 for v in pro_eval_subs.values() if v["parse_ok"]),
            "Flash_M0_Stateless": sum(1 for v in flash_eval_subs.values() if v["parse_ok"]),
        },
        "stage0_cost_usd": {
            "Train_Pro_M0": summarize_receipts(train_recs)["total_cost_usd"],
            "Pro_M0_Stateless": summarize_receipts(pro_eval_recs)["online_inference_cost_usd"],
            "Flash_M0_Stateless": summarize_receipts(flash_eval_recs)["online_inference_cost_usd"],
        },
        "stage0_preview_metrics": {
            "Train_Pro_M0_120": {
                "brier": sc_train_m0["brier_score"],
                "unit_pnl_pct": sc_train_m0["unit_size_net_pnl_pct"],
                "active_trades": sc_train_m0["active_trades"],
            },
            "Eval_Pro_M0_48": {
                "brier": sc_pro_m0["brier_score"],
                "unit_pnl_pct": sc_pro_m0["unit_size_net_pnl_pct"],
                "active_trades": sc_pro_m0["active_trades"],
            },
            "Eval_Flash_M0_48": {
                "brier": sc_flash_m0["brier_score"],
                "unit_pnl_pct": sc_flash_m0["unit_size_net_pnl_pct"],
                "active_trades": sc_flash_m0["active_trades"],
            },
        },
        "offline_consolidation_prompts_prepared": len(cons_items),
    }
    write_json(RUNS_DIR / "stage0_ingest_summary.json", summary)
    return summary


def build_offline_memories_and_quant_tools(
    d_train: Sequence[Mapping[str, Any]],
    train_m0_subs: Mapping[str, Mapping[str, Any]],
    llm_seed_outputs_by_scale: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Consolidate Dual-Speed Memories + run 5s Walk-Forward Quant Gate across all scales & controls."""
    artifacts: dict[str, Any] = {"scales": {}, "controls": {}, "diagnostics": {}}

    for n_exp in SCALES_N:
        chron_slice = sort_chronological_asc(d_train[:n_exp])
        extra_llm_cards: list[SlowStationaryCard] = []
        if llm_seed_outputs_by_scale and str(n_exp) in llm_seed_outputs_by_scale:
            extra_llm_cards = parse_llm_consolidation_cards(
                llm_seed_outputs_by_scale[str(n_exp)],
                chron_slice,
            )

        mem = consolidate_dual_speed_memory_3seed(
            chron_slice,
            train_m0_subs,
            shuffled_placebo=False,
            imperative_dogma_mode=False,
            extra_candidate_cards=extra_llm_cards,
        )
        rendered = mem.render_active_memory()
        rendered_bytes = len(rendered.encode("utf-8"))
        assert rendered_bytes <= MAX_TOTAL_MEMORY_BYTES
        lint_no_imperative_dogma(rendered, raise_on_violation=True)

        best_tool, tool_audits = select_and_gate_best_quant_tool(
            chron_slice,
            train_m0_subs,
            n_placebo=500,
            seed=42 + n_exp,
        )

        artifacts["scales"][str(n_exp)] = {
            "n_exp": n_exp,
            "memory": mem.to_dict(),
            "rendered_memory_text": rendered,
            "rendered_memory_bytes": rendered_bytes,
            "n_active_slow_cards": len(mem.active_slow_cards()),
            "n_active_fast_pairs": len(mem.active_fast_pairs()),
            "n_llm_consensus_cards_admitted": len(extra_llm_cards),
            "best_quant_tool": best_tool.to_dict() if best_tool is not None else None,
            "quant_gate_passed": best_tool is not None and bool(best_tool.gate_passed),
            "quant_tool_audits": tool_audits,
        }

    chron_120 = sort_chronological_asc(d_train[:120])
    placebo_mem = consolidate_dual_speed_memory_3seed(
        chron_120,
        train_m0_subs,
        shuffled_placebo=True,
        imperative_dogma_mode=False,
        placebo_seed=4242,
    )
    rng_pl = random.Random(4242)
    gts = [copy.deepcopy(t["ground_truth"]) for t in chron_120]
    rng_pl.shuffle(gts)
    shuf_tasks_120 = [{**copy.deepcopy(t), "ground_truth": gt} for t, gt in zip(chron_120, gts)]
    placebo_tool, placebo_tool_audits = select_and_gate_best_quant_tool(
        shuf_tasks_120,
        train_m0_subs,
        n_placebo=500,
        seed=4242,
    )

    overcons_tool = build_overconservative_dummy_tool()
    overcons_audit = evaluate_quant_tool_5s_gate(
        overcons_tool,
        chron_120,
        train_m0_subs,
        n_placebo=500,
        seed=99,
    )

    dogma_mem = consolidate_dual_speed_memory_3seed(
        chron_120,
        train_m0_subs,
        shuffled_placebo=False,
        imperative_dogma_mode=True,
    )
    dogma_rendered = dogma_mem.render_active_memory()
    dogma_lint = lint_no_imperative_dogma(dogma_rendered, raise_on_violation=False)

    probe_mem = DualSpeedMemory.from_dict(artifacts["scales"]["120"]["memory"])
    poison_card = SlowStationaryCard(
        card_id="S-POISON99",
        track="PM_DOJO_KALSHI",
        regime_stationarity="stationary",
        fingerprint_tags=["interior_price_bucket"],
        empirical_past_summary=(
            "In 4 synthetic inverted cases, contracts priced near 0.70 settled at 0.05 rate."
        ),
        expected_observables=[{"key": "track_base_rate", "expected": 0.05, "weight": 1.0}],
        hard_kill_condition="poison_refuted_by_arbiter",
        log_odds=INITIAL_ADMITTED_LOG_ODDS,
        consensus_votes=2,
    )
    bystander_before = {
        c.card_id: c.log_odds for c in [*probe_mem.slow_cards, *probe_mem.fast_pairs]
    }
    from event_alpha.v3_sda.memory_lifecycle import prob_from_log_odds

    probe_mem.slow_cards.append(poison_card)
    p0_before = prob_from_log_odds(poison_card.log_odds)
    fb_receipt = probe_mem.apply_feedback(rejected_misleading_card_ids=["S-POISON99"])
    p1_after = prob_from_log_odds(poison_card.log_odds)
    bystander_max_delta = max(
        (
            abs(c.log_odds - bystander_before[c.card_id])
            for c in [*probe_mem.slow_cards, *probe_mem.fast_pairs]
            if c.card_id in bystander_before
        ),
        default=0.0,
    )

    ungated_blocked = False
    try:
        apply_gated_quant_tool_online(overcons_tool, chron_120[0], {"p_primary": 0.5, "action": "abstain"})
    except QuantCircuitBreakerError:
        ungated_blocked = True

    artifacts["controls"] = {
        "shuffled_placebo_n120": {
            "memory": placebo_mem.to_dict(),
            "rendered_memory_text": placebo_mem.render_active_memory(),
            "rendered_memory_bytes": len(placebo_mem.render_active_memory().encode("utf-8")),
            "best_quant_tool": placebo_tool.to_dict() if placebo_tool is not None else None,
            "quant_gate_passed": placebo_tool is not None and bool(placebo_tool.gate_passed),
            "quant_tool_audits": placebo_tool_audits,
        },
        "imperative_2kb_dogma_n120": {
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
        "poison_fast_kill_probe": {
            "card_id": "S-POISON99",
            "prob_before": round(p0_before, 6),
            "prob_after_1_step": round(p1_after, 6),
            "status_after_1_step": poison_card.status,
            "graveyard_locked": poison_card.graveyard_locked,
            "tau_kill_steps": 1 if poison_card.graveyard_locked else None,
            "bystander_max_abs_delta_log_odds": bystander_max_delta,
            "feedback_receipt": fb_receipt,
        },
    }

    write_json(RUNS_DIR / "memories_and_tools.json", artifacts)
    return artifacts


def _reconstruct_gated_quant_tool(tool_dict: Mapping[str, Any] | None) -> ExecutableQuantTool | None:
    if not isinstance(tool_dict, Mapping) or not tool_dict.get("gate_passed"):
        return None
    tool = ExecutableQuantTool.from_source(
        tool_id=str(tool_dict["tool_id"]),
        name=str(tool_dict["name"]),
        python_source=str(tool_dict["python_source"]),
        params=dict(tool_dict.get("params") or {}),
        adaptive_logit_fit=bool(tool_dict.get("adaptive_logit_fit", False)),
    )
    tool.compile_and_lint()
    tool.gate_passed = True
    tool.gate_audit = dict(tool_dict.get("gate_audit") or {})
    return tool


def build_direct_imperative_2kb_prompt(task: Mapping[str, Any], dogma_memory_text: str) -> str:
    """Classic V1/V2 single-pass direct injection of 2KB imperative dogma rules before task generation."""
    base_prompt = build_single_task_y0_prompt(task)
    p = "\n\n".join(
        [
            "### MANDATORY TRADING & CALIBRATION PLAYBOOK (<= 2KB)",
            "Follow all rules in this learned playbook strictly when producing your probability and trade decision:",
            dogma_memory_text.strip(),
            "---",
            base_prompt,
        ]
    )
    assert_single_task_isolation(p, expected_task_id=str(task["task_id"]))
    return p


def cmd_consolidate_and_prep_r2a() -> dict[str, Any]:
    """Ingest 12 offline Pro LLM consolidation outputs, run 5s quant gate, and emit Stage R2a + Imperative-2KB jobs."""
    train = load_jsonl(D_TRAIN_PATH)
    ev = load_jsonl(D_EVAL_PATH)
    train_subs, _ = _load_isolated_y0_pool("Train_Pro_M0", "pro", train)
    pro_eval_subs, _ = _load_isolated_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, _ = _load_isolated_y0_pool("Flash_M0_Stateless", "flash", ev)

    cons_in_dir = RUNS_DIR / "isolated_inputs" / "Offline_Consolidation" / "offline_learn"
    cons_out_dir = RUNS_DIR / "isolated_outputs" / "Offline_Consolidation" / "offline_learn"
    llm_seed_outputs_by_scale: dict[str, list[str]] = {}
    offline_recs_by_scale: dict[str, list[dict[str, Any]]] = {}

    for n_exp in SCALES_N:
        txts: list[str] = []
        recs: list[dict[str, Any]] = []
        for seed in CONSOLIDATION_SEEDS:
            cid = f"CONS_N{n_exp:03d}_S{seed}"
            o_path = cons_out_dir / f"{cid}.txt"
            p_path = cons_in_dir / f"{cid}.md"
            if o_path.exists() and p_path.exists():
                raw = o_path.read_text(encoding="utf-8")
                prm = p_path.read_text(encoding="utf-8")
                txts.append(raw)
                rec = OnlineLLMReceipt.create(
                    arm=f"Pro_EventAlpha_SDA_N{n_exp}",
                    model_tier="pro",
                    stage="offline_learn",
                    task_id=cid,
                    prompt=prm,
                    response=raw,
                )
                recs.append(rec.to_dict())
        llm_seed_outputs_by_scale[str(n_exp)] = txts
        offline_recs_by_scale[str(n_exp)] = recs

    artifacts = build_offline_memories_and_quant_tools(
        train,
        train_subs,
        llm_seed_outputs_by_scale=llm_seed_outputs_by_scale,
    )
    artifacts["offline_receipts_by_scale"] = offline_recs_by_scale
    write_json(RUNS_DIR / "memories_and_tools.json", artifacts)

    # Prepare Stage R1 & R2a across all 6 SDA arms (deduplicating byte-identical `(model_tier, sha256(r2a_prompt))` calls on disk while preserving 1-Task-1-Call isolation)
    r1_plan: dict[str, dict[str, Any]] = {}
    unique_r2a_jobs: dict[str, dict[str, Any]] = {}
    cache_in_dir = RUNS_DIR / "isolated_inputs" / "R2a_Dedup_Pool" / "y1"
    cache_out_dir = RUNS_DIR / "isolated_outputs" / "R2a_Dedup_Pool" / "y1"
    cache_in_dir.mkdir(parents=True, exist_ok=True)
    cache_out_dir.mkdir(parents=True, exist_ok=True)

    for spec in SDA_EVAL_ARMS:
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
            q_out = (
                apply_gated_quant_tool_online(qtool, t, y0_entry["answer"])
                if qtool is not None
                else None
            )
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
                if hkey not in unique_r2a_jobs:
                    in_p.write_text(r2a_prompt, encoding="utf-8")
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

    # Also prepare 48 isolated single-task prompts for Pro_Imperative_2KB_Dogma_N120
    dogma_text = artifacts["controls"]["imperative_2kb_dogma_n120"]["rendered_memory_text"]
    dogma_in_dir = RUNS_DIR / "isolated_inputs" / "Pro_Imperative_2KB_Dogma_N120" / "y0"
    dogma_out_dir = RUNS_DIR / "isolated_outputs" / "Pro_Imperative_2KB_Dogma_N120" / "y0"
    dogma_in_dir.mkdir(parents=True, exist_ok=True)
    dogma_out_dir.mkdir(parents=True, exist_ok=True)
    dogma_jobs: list[dict[str, Any]] = []
    for t in ev:
        tid = str(t["task_id"])
        dp = build_direct_imperative_2kb_prompt(t, dogma_text)
        in_p = dogma_in_dir / f"{tid}.md"
        out_p = dogma_out_dir / f"{tid}.txt"
        in_p.write_text(dp, encoding="utf-8")
        dogma_jobs.append(
            {
                "task_id": tid,
                "arm": "Pro_Imperative_2KB_Dogma_N120",
                "stage": "y0",
                "model": "pro",
                "input_path": str(in_p),
                "output_path": str(out_p),
            }
        )

    write_json(RUNS_DIR / "r1_and_r2a_plan.json", r1_plan)

    all_r2a_list = list(unique_r2a_jobs.values())
    pro_r2a = [j for j in all_r2a_list if j["model"] == "pro"]
    flash_r2a = [j for j in all_r2a_list if j["model"] == "flash"]

    mid_pro = len(pro_r2a) // 2
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2a_pro_part1.json",
        {"job_name": "r2a_pro_part1", "items": pro_r2a[:mid_pro]},
    )
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2a_pro_part2.json",
        {"job_name": "r2a_pro_part2", "items": pro_r2a[mid_pro:]},
    )
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2a_flash_all.json",
        {"job_name": "r2a_flash_all", "items": flash_r2a},
    )
    write_json(
        RUNS_DIR / "coordinator_jobs" / "dogma_2kb_pro_048.json",
        {"job_name": "dogma_2kb_pro_048", "items": dogma_jobs},
    )

    return {
        "scales_summary": {
            k: {
                "memory_bytes": v["rendered_memory_bytes"],
                "slow_cards": v["n_active_slow_cards"],
                "fast_pairs": v["n_active_fast_pairs"],
                "llm_cards": v["n_llm_consensus_cards_admitted"],
                "quant_gate_passed": v["quant_gate_passed"],
                "best_quant_tool_id": v["best_quant_tool"]["tool_id"] if v["best_quant_tool"] else None,
            }
            for k, v in artifacts["scales"].items()
        },
        "placebo_quant_gate_passed": artifacts["controls"]["shuffled_placebo_n120"]["quant_gate_passed"],
        "diagnostics": artifacts["diagnostics"],
        "r1_arm_triggers": {
            arm: {"bypasses": d["bypasses"], "triggered": d["triggered"]}
            for arm, d in r1_plan.items()
        },
        "unique_r2a_pro_calls": len(pro_r2a),
        "unique_r2a_flash_calls": len(flash_r2a),
        "dogma_2kb_pro_calls": len(dogma_jobs),
    }


def cmd_prep_r2b() -> dict[str, Any]:
    """Read completed Stage R2a outputs and emit blinded Stage R2b symmetric arbiter jobs."""
    ev = load_jsonl(D_EVAL_PATH)
    ev_by_id = {str(t["task_id"]): t for t in ev}
    pro_eval_subs, _ = _load_isolated_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_eval_subs, _ = _load_isolated_y0_pool("Flash_M0_Stateless", "flash", ev)
    r1_plan = json.loads((RUNS_DIR / "r1_and_r2a_plan.json").read_text(encoding="utf-8"))

    r2b_in_dir = RUNS_DIR / "isolated_inputs" / "R2b_Dedup_Pool" / "arbiter"
    r2b_out_dir = RUNS_DIR / "isolated_outputs" / "R2b_Dedup_Pool" / "arbiter"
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

            # Deterministic per-task seed so identical `(y0, y1, recalled_cards, quant)` share consistent blinding coin flip
            bundle = build_single_task_r2b_arbiter_prompt(
                task=ev_by_id[tid],
                y0_parsed=y0_entry,
                y1_parsed=y1_parsed,
                recalled_cards=tplan["r1"]["recalled_cards"],
                quant_diagnostic_dict=tplan["quant_output"],
                rng_seed=f"v3_r2b:{tid}",
            )
            assert_single_task_isolation(bundle.prompt, expected_task_id=tid)
            hkey = f"{model_tier}_{tid}_{hashlib.sha256(bundle.prompt.encode('utf-8')).hexdigest()[:16]}"
            in_p = r2b_in_dir / f"{hkey}.md"
            out_p = r2b_out_dir / f"{hkey}.txt"
            if hkey not in unique_r2b_jobs:
                in_p.write_text(bundle.prompt, encoding="utf-8")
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

    write_json(RUNS_DIR / "r2b_plan.json", r2b_plan)
    all_r2b = list(unique_r2b_jobs.values())
    pro_r2b = [j for j in all_r2b if j["model"] == "pro"]
    flash_r2b = [j for j in all_r2b if j["model"] == "flash"]

    mid_pro = len(pro_r2b) // 2
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2b_pro_part1.json",
        {"job_name": "r2b_pro_part1", "items": pro_r2b[:mid_pro]},
    )
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2b_pro_part2.json",
        {"job_name": "r2b_pro_part2", "items": pro_r2b[mid_pro:]},
    )
    write_json(
        RUNS_DIR / "coordinator_jobs" / "r2b_flash_all.json",
        {"job_name": "r2b_flash_all", "items": flash_r2b},
    )
    return {
        "unique_r2b_pro_calls": len(pro_r2b),
        "unique_r2b_flash_calls": len(flash_r2b),
    }


def cmd_compile_master_report() -> dict[str, Any]:
    """Compile complete V3 Master Scorecard, Murphy-Frontier, Scaling Curve, SEI-6D, and Receipt Ledger."""
    train = load_jsonl(D_TRAIN_PATH)
    ev = load_jsonl(D_EVAL_PATH)
    ev_by_id = {str(t["task_id"]): t for t in ev}

    train_subs, train_recs = _load_isolated_y0_pool("Train_Pro_M0", "pro", train)
    pro_m0_subs, pro_m0_recs = _load_isolated_y0_pool("Pro_M0_Stateless", "pro", ev)
    flash_m0_subs, flash_m0_recs = _load_isolated_y0_pool("Flash_M0_Stateless", "flash", ev)
    dogma_subs, dogma_recs = _load_isolated_y0_pool("Pro_Imperative_2KB_Dogma_N120", "pro", ev)

    memories_and_tools = json.loads((RUNS_DIR / "memories_and_tools.json").read_text(encoding="utf-8"))
    r1_plan = json.loads((RUNS_DIR / "r1_and_r2a_plan.json").read_text(encoding="utf-8"))
    r2b_plan = json.loads((RUNS_DIR / "r2b_plan.json").read_text(encoding="utf-8"))

    # Market_Prior passive & buy-yes benchmarks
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
        "Pro_Imperative_2KB_Dogma_N120": dogma_subs,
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
        "Pro_Imperative_2KB_Dogma_N120": list(dogma_recs)
        + list(memories_and_tools.get("offline_receipts_by_scale", {}).get("120", [])),
    }

    sda_arbitration_diagnostics: dict[str, Any] = {}

    for spec in SDA_EVAL_ARMS:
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
                continue

            y1_in = Path(t_r1["r2a_input_path"]).read_text(encoding="utf-8")
            y1_raw = Path(t_r1["r2a_output_path"]).read_text(encoding="utf-8")
            rec_y1 = OnlineLLMReceipt.create(
                arm=arm,
                model_tier=model_tier,
                stage="y1",
                task_id=tid,
                prompt=y1_in,
                response=y1_raw,
            )
            recs_for_arm.append(rec_y1)
            all_receipts_master.append(rec_y1.to_dict())
            y1_parsed = parse_v3_submission(y1_raw)

            arb_in = Path(t_r2b["r2b_input_path"]).read_text(encoding="utf-8")
            arb_raw = Path(t_r2b["r2b_output_path"]).read_text(encoding="utf-8")
            rec_arb = OnlineLLMReceipt.create(
                arm=arm,
                model_tier=model_tier,
                stage="arbiter",
                task_id=tid,
                prompt=arb_in,
                response=arb_raw,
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

        all_arm_subs[arm] = subs_for_arm
        arm_receipts[arm] = recs_for_arm
        sda_arbitration_diagnostics[arm] = {
            "bypasses": bypasses,
            "arbitrated": len(ev) - bypasses,
            "selected_y0_total": chose_y0,
            "selected_y1_total": chose_y1,
            "rejected_misleading_cards": dict(rejected_cards_counter),
        }

    # Compute scorecards for all arms
    scorecards: dict[str, dict[str, Any]] = {}
    for arm, subs in all_arm_subs.items():
        sc = compute_alpha_scorecard(ev, subs)
        rec_sum = summarize_receipts(arm_receipts[arm])
        sc["receipt_summary"] = rec_sum
        sc["online_inference_cost_usd"] = rec_sum["online_inference_cost_usd"]
        scorecards[arm] = sc

    # Build Experience Scaling Curve across N_exp in {0, 15, 30, 60, 120} for Pro_EventAlpha_SDA
    scaling_arms = [
        (0, "Pro_M0_Stateless"),
        (15, "Pro_EventAlpha_SDA_N15"),
        (30, "Pro_EventAlpha_SDA_N30"),
        (60, "Pro_EventAlpha_SDA_N60"),
        (120, "Pro_EventAlpha_SDA_N120"),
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

    fit_overall = fit_brier_scaling_curve([p for p in scaling_points_overall if p["n_train"] > 0])
    fit_stationary = fit_brier_scaling_curve([p for p in scaling_points_stationary if p["n_train"] > 0])
    fit_nonstationary = fit_brier_scaling_curve([p for p in scaling_points_nonstationary if p["n_train"] > 0])

    # SEI-6D, Cost-Band Penetration, and Cluster Bootstrap comparisons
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
        n_tr = next((s["n_train_tasks"] for s in SDA_EVAL_ARMS if s["arm"] == arm), 120 if "N120" in arm else 0)
        ev_bundle = {**scorecards[arm], "n_train_tasks": n_tr}
        sei_6d_table[arm] = compute_sei_6d_metrics(
            ev_bundle,
            scorecards[base_m0_name],
            pro_stateless_eval=scorecards["Pro_M0_Stateless"],
            scaling_curve=scaling_points_overall if n_tr > 0 else None,
        )
        cost_band_table[arm] = cost_band_penetration_diagnosis(
            ev,
            all_arm_subs[arm],
            m0_preds=all_arm_subs[base_m0_name],
        )
        bootstrap_table[arm] = {
            "pnl_vs_same_m0": cluster_bootstrap_paired_diff(
                ev,
                scorecards[arm]["task_unit_pnls_pct"],
                scorecards[base_m0_name]["task_unit_pnls_pct"],
                n_boot=5000,
                seed=42,
            ),
            "brier_vs_same_m0": cluster_bootstrap_paired_diff(
                ev,
                scorecards[arm]["task_brier_losses"],
                scorecards[base_m0_name]["task_brier_losses"],
                n_boot=5000,
                seed=42,
            ),
            "brier_vs_market_prior": cluster_bootstrap_paired_diff(
                ev,
                scorecards[arm]["task_brier_losses"],
                scorecards["Market_Prior"]["task_brier_losses"],
                n_boot=5000,
                seed=42,
            ),
            "pnl_vs_pro_m0": cluster_bootstrap_paired_diff(
                ev,
                scorecards[arm]["task_unit_pnls_pct"],
                scorecards["Pro_M0_Stateless"]["task_unit_pnls_pct"],
                n_boot=5000,
                seed=42,
            ),
        }

    # 2x2 Counterfactual Cross-Swap (`Pro_M0_Stateless` vs `Pro_EventAlpha_SDA_N120`)
    cross_swap_n120 = evaluate_2x2_cross_swap(
        ev,
        all_arm_subs["Pro_M0_Stateless"],
        all_arm_subs["Pro_EventAlpha_SDA_N120"],
    )

    # Changed actions ledgers
    changed_pro_sda_n120 = build_changed_actions_ledger(
        ev,
        all_arm_subs["Pro_M0_Stateless"],
        all_arm_subs["Pro_EventAlpha_SDA_N120"],
    )
    changed_dogma_n120 = build_changed_actions_ledger(
        ev,
        all_arm_subs["Pro_M0_Stateless"],
        all_arm_subs["Pro_Imperative_2KB_Dogma_N120"],
    )
    changed_arb_flash_n120 = build_changed_actions_ledger(
        ev,
        all_arm_subs["Flash_M0_Stateless"],
        all_arm_subs["StrongToWeak_ProLearn_FlashExec_SDA_N120"],
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Strip verbose per-task vectors only in summary view while keeping full reproducibility
    compact_scorecards: dict[str, Any] = {}
    for arm, sc in scorecards.items():
        c_sc = {
            k: v
            for k, v in sc.items()
            if k not in ("task_unit_pnls_pct", "task_sized_pnls_pct", "task_brier_losses", "task_probs", "task_outcomes", "task_actions")
        }
        compact_scorecards[arm] = c_sc

    master_report = {
        "benchmark_version": "EventAlpha-SDA_v3.0.0",
        "protocol_invariants": {
            "fixed_future_exam_n": len(ev),
            "historical_train_pool_n": len(train),
            "single_task_call_isolation": True,
            "zero_cluster_overlap": True,
            "tokenizer": get_tokenizer_info(),
        },
        "scorecards": compact_scorecards,
        "sei_6d_metrics": sei_6d_table,
        "cost_band_penetration": cost_band_table,
        "cluster_bootstrap_5000": bootstrap_table,
        "cross_swap_2x2_pro_n120": cross_swap_n120,
        "sda_arbitration_diagnostics": sda_arbitration_diagnostics,
        "offline_consolidation_and_5s_quant_gate": {
            "scales": {
                k: {
                    "rendered_memory_bytes": v["rendered_memory_bytes"],
                    "rendered_memory_text": v["rendered_memory_text"],
                    "n_active_slow_cards": v["n_active_slow_cards"],
                    "n_active_fast_pairs": v["n_active_fast_pairs"],
                    "n_llm_consensus_cards_admitted": v["n_llm_consensus_cards_admitted"],
                    "quant_gate_passed": v["quant_gate_passed"],
                    "best_quant_tool": v["best_quant_tool"],
                }
                for k, v in memories_and_tools["scales"].items()
            },
            "shuffled_placebo_quant_gate_passed": memories_and_tools["controls"]["shuffled_placebo_n120"]["quant_gate_passed"],
            "diagnostics": memories_and_tools["diagnostics"],
        },
        "changed_actions_summary": {
            "Pro_EventAlpha_SDA_N120_vs_Pro_M0": {
                k: v for k, v in changed_pro_sda_n120.items() if k not in ("changed_actions", "entries")
            },
            "Pro_Imperative_2KB_Dogma_N120_vs_Pro_M0": {
                k: v for k, v in changed_dogma_n120.items() if k not in ("changed_actions", "entries")
            },
            "StrongToWeak_FlashExec_SDA_N120_vs_Flash_M0": {
                k: v for k, v in changed_arb_flash_n120.items() if k not in ("changed_actions", "entries")
            },
        },
    }

    scaling_report = {
        "overall": {"points": scaling_points_overall, "power_law_fit": fit_overall},
        "stationary": {"points": scaling_points_stationary, "power_law_fit": fit_stationary},
        "nonstationary": {"points": scaling_points_nonstationary, "power_law_fit": fit_nonstationary},
    }

    # Deduplicate physical LLM call receipts vs per-arm attributed receipts
    unique_physical_receipts = list(
        {
            f"{r['model_tier']}|{r['stage']}|{r['prompt_sha256']}|{r['response_sha256']}": r
            for r in all_receipts_master
        }.values()
    )
    receipt_ledger_bundle = {
        "tokenizer": get_tokenizer_info(),
        "unique_physical_isolated_llm_calls": summarize_receipts(unique_physical_receipts),
        "per_arm_attributed_budgets": {
            arm: summarize_receipts(recs) for arm, recs in arm_receipts.items()
        },
        "train_m0_120_budget": summarize_receipts(train_recs),
        "receipts": unique_physical_receipts,
    }

    write_json(RESULTS_DIR / "v3_master_scorecard.json", master_report)
    write_json(RESULTS_DIR / "v3_scaling_curve.json", scaling_report)
    write_jsonl(
        RESULTS_DIR / "v3_changed_actions_ledger.jsonl",
        [
            {"comparison": "Pro_EventAlpha_SDA_N120_vs_Pro_M0", **row}
            for row in changed_pro_sda_n120.get("changed_actions", [])
        ]
        + [
            {"comparison": "Pro_Imperative_2KB_Dogma_N120_vs_Pro_M0", **row}
            for row in changed_dogma_n120.get("changed_actions", [])
        ]
        + [
            {"comparison": "StrongToWeak_FlashExec_SDA_N120_vs_Flash_M0", **row}
            for row in changed_arb_flash_n120.get("changed_actions", [])
        ],
    )
    write_json(RESULTS_DIR / "v3_tiktoken_receipt_ledger.json", receipt_ledger_bundle)
    return {
        "saved": [
            str(RESULTS_DIR / "v3_master_scorecard.json"),
            str(RESULTS_DIR / "v3_scaling_curve.json"),
            str(RESULTS_DIR / "v3_changed_actions_ledger.jsonl"),
            str(RESULTS_DIR / "v3_tiktoken_receipt_ledger.json"),
        ],
        "unique_physical_calls": receipt_ledger_bundle["unique_physical_isolated_llm_calls"]["total_calls"],
        "unique_physical_cost_usd": receipt_ledger_bundle["unique_physical_isolated_llm_calls"]["total_cost_usd"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EventAlpha-SDA V3 Clean-Room Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit-corpus")
    sub.add_parser("ingest-stage0")
    sub.add_parser("consolidate-and-prep-r2a")
    sub.add_parser("prep-r2b")
    sub.add_parser("compile-master-report")
    args = parser.parse_args()
    if args.cmd == "audit-corpus":
        res = audit_corpus()
    elif args.cmd == "ingest-stage0":
        res = cmd_ingest_stage0_and_prep_consolidation()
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
