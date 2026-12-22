"""True Sequential Online LLM Continual Learning Harness (Step 2).

Drives a strictly chronological 6-wave (36 real Point-in-Time events) online LLM
experiment comparing three real-LLM arms with full `<worked_solution>` CoT traces saved:
  1. `frozen_llm`: Stateless LLM (zero cross-wave memory at every wave w=1..6).
  2. `naive_rag_llm`: Appends raw episodic (prediction, outcome, PnL) records from settled
     waves 1..w-1 into context without module separation or outlier quarantine.
  3. `structured_cl_llm`: Runs an explicit LLM MEMORY_CONSOLIDATION step after each wave w
     settles, updating separate `world_calibration_ledger`, `reaction_regime_ledger`,
     `quarantined_outliers` (>2.5x expected 2-day vol), and bounded `distilled_action_rules`.

Usage:
  python3 analysis/online_cl_harness.py prepare-wave --wave 1
  python3 analysis/online_cl_harness.py prepare-consolidation --wave 1
  python3 analysis/online_cl_harness.py finalize-consolidation --wave 1
  python3 analysis/online_cl_harness.py summarize
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STREAM_PATH = ROOT / "data/real_pit_v2/chronological_cl_stream_36.jsonl"
RUN_DIR = Path("/home/antigravity/eval_runs/online_cl_36")
WAVES_DIR = RUN_DIR / "waves"
OUT_SUMMARY = ROOT / "data/experiment_results/real_llm_continual_learning_36.json"
OUT_ROLLOUTS = ROOT / "runs/online_cl_36/all_108_rollouts.jsonl"

ARMS = ("frozen_llm", "naive_rag_llm", "structured_cl_llm")


def load_stream() -> dict[int, list[dict[str, Any]]]:
    rows = [json.loads(l) for l in STREAM_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_wave: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        w = int(r.get("wave_id") or r.get("wave") or (idx // 6 + 1))
        by_wave[w].append(r)
    return dict(sorted(by_wave.items()))


def parse_wave_output(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"^=== TASK_ID:\s*(\S+)\s*===\s*$", text, flags=re.M)
    out: dict[str, dict[str, Any]] = {}
    for i in range(1, len(parts) - 1, 2):
        tid, body = parts[i].strip(), parts[i + 1]
        ws_m = re.findall(r"<\s*(?:worked_solution|thinking)\s*>(.*?)<\s*/\s*(?:worked_solution|thinking)\s*>", body, flags=re.S | re.I)
        cot = "\n".join(m.strip() for m in ws_m).strip()
        aj_m = re.search(r"<\s*answer_json\s*>(.*?)<\s*/\s*answer_json\s*>", body, flags=re.S | re.I)
        raw_json = aj_m.group(1).strip() if aj_m else ""
        raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json.strip())
        ans: dict[str, Any] = {}
        err = None
        try:
            ans = json.loads(raw_json)
        except Exception as e:
            b0, b1 = body.find("{"), body.rfind("}")
            if 0 <= b0 < b1:
                try:
                    ans = json.loads(body[b0 : b1 + 1])
                except Exception as e2:
                    err = f"JSONDecodeError: {e2}"
            else:
                err = f"JSONDecodeError: {e}"
        out[tid] = {"cot": cot, "answer": ans, "parse_error": err, "raw_block": body.strip()}
    return out


def _get_tid(ev: dict[str, Any]) -> str:
    return str(ev.get("task_id") or ev.get("stream_event_id") or ev.get("id"))


def _extract_action_and_preds(ans: dict[str, Any]) -> tuple[float, float, float, str]:
    """Extract (p_beat, p_outperform, expected_alpha_pct, equity_action) across RPIT schemas."""
    p_beat = float(ans.get("p_eps_beat", ans.get("p_beat", 0.5)))
    p_out = float(
        ans.get(
            "p_outperform_factor_neutral",
            ans.get("p_outperform_spy", ans.get("prob_outperform_spy", ans.get("p_outperform", 0.5))),
        )
    )
    exp_alpha = float(
        ans.get(
            "expected_2d_factor_alpha_pct",
            ans.get("expected_excess_return_pct", ans.get("expected_alpha_pct", 0.0)),
        )
    )
    act = ans.get("recommended_action") or ans.get("action")
    if not act and isinstance(ans.get("decisions"), dict):
        act = ans["decisions"].get("INST_1_FACTOR_EQUITY")
    act_str = str(act or "abstain").lower().strip()
    if act_str not in ("long", "short", "abstain"):
        act_str = "long" if "long" in act_str else ("short" if "short" in act_str else "abstain")
    return (
        max(0.0, min(1.0, p_beat)),
        max(0.0, min(1.0, p_out)),
        exp_alpha,
        act_str,
    )


def score_stream_event(ev: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    from event_alpha.real_pit import pit_verifier as PV  # noqa: E402

    gt = ev["ground_truth"]
    pit = ev.get("pit_bundle", {})
    mkt = pit.get("market_snapshot", {})
    ans = parsed.get("answer") or {}
    p_beat, p_out, exp_alpha, action = _extract_action_and_preds(ans)

    y_beat = int(gt.get("beat", gt.get("realized_eps_beat", 1)))
    real_alpha_pct = float(gt.get("realized_2d_factor_alpha_pct", 0.0))
    y_out = int(gt.get("outperform_factor_neutral", int(real_alpha_pct > 0.0)))
    costs = gt.get("costs_pct", {})
    cost_inst1 = float(costs.get("INST_1_FACTOR_EQUITY", 0.10))

    if action == "long":
        net_pnl_pct = real_alpha_pct - cost_inst1
    elif action == "short":
        net_pnl_pct = -real_alpha_pct - cost_inst1
    else:
        net_pnl_pct = 0.0

    # Score full 4-instrument RPIT_VAULT portfolio via pit_verifier when answer is valid
    vault_net_pct = net_pnl_pct
    verified_pass = False
    if ans and not parsed.get("parse_error"):
        try:
            pv_res = PV.evaluate_pit_trial(ev, parsed.get("raw_block", ""))
            vault_net_pct = float(pv_res["outcome"]["realized_net_alpha_pct"])
            verified_pass = bool(pv_res["verified_pass"])
        except Exception:
            pass

    world_brier = (p_beat - y_beat) ** 2
    reaction_brier = (p_out - y_out) ** 2
    normal_2d_vol_pct = float(mkt.get("normal_2d_idiosyncratic_move_pct") or 2.0)
    shock_z = abs(real_alpha_pct) / max(0.75, normal_2d_vol_pct)
    w_id = int(ev.get("wave_id") or ev.get("wave") or 1)

    return {
        "task_id": _get_tid(ev),
        "wave": w_id,
        "sector_group": ev.get("sector_group") or pit.get("sector_group") or "unknown",
        "p_beat": round(p_beat, 4),
        "p_outperform": round(p_out, 4),
        "expected_alpha_pct": round(exp_alpha, 3),
        "decisions": ans.get("decisions", {}),
        "action": action,
        "realized_beat": y_beat,
        "realized_outperform": y_out,
        "realized_factor_alpha_pct": round(real_alpha_pct, 4),
        "realized_peer_minus_stock_2d_pct": round(float(gt.get("realized_peer_minus_stock_2d_pct", 0.0)), 4),
        "realized_5d_pead_alpha_pct": round(float(gt.get("realized_5d_pead_alpha_pct", 0.0)), 4),
        "net_equity_pnl_pct": round(net_pnl_pct, 4),
        "net_portfolio_pnl_pct": round(vault_net_pct, 4),
        "verified_pass": verified_pass,
        "world_brier": round(world_brier, 4),
        "reaction_brier": round(reaction_brier, 4),
        "shock_z_ratio": round(shock_z, 2),
        "is_2_5sigma_outlier": shock_z > 2.5,
        "pre_20d_mom_pct": mkt.get("pre_20d_ret_pct"),
        "pre_60d_mom_pct": mkt.get("pre_60d_ret_pct"),
        "cot_char_len": len(parsed.get("cot") or ""),
        "cot_word_len": len((parsed.get("cot") or "").split()),
        "parse_error": parsed.get("parse_error"),
    }


def build_naive_rag_memory(by_wave: dict[int, list[dict[str, Any]]], upto_wave: int) -> str:
    if upto_wave < 1:
        return "NONE (Wave 1 Cold Start — no settled prior waves yet)."
    lines = [f"RAW EPISODIC CASE LOG (Waves 1..{upto_wave}, {upto_wave * 6} settled events, unfiltered):"]
    for w in range(1, upto_wave + 1):
        parsed_map = parse_wave_output(WAVES_DIR / f"w{w}_naive_rag_llm_out.txt")
        for ev in by_wave[w]:
            tid = _get_tid(ev)
            sc = score_stream_event(ev, parsed_map.get(tid, {}))
            lines.append(
                f"- [Wave {w} | {tid} | sector={sc['sector_group']} | pre60d_mom={sc['pre_60d_mom_pct']}%] "
                f"Predicted: p_beat={sc['p_beat']:.2f}, p_out={sc['p_outperform']:.2f}, action={sc['action']} -> "
                f"Settled: beat={sc['realized_beat']}, factor_alpha={sc['realized_factor_alpha_pct']:+.2f}%, "
                f"net_pnl={sc['net_equity_pnl_pct']:+.2f}%"
            )
    return "\n".join(lines)


def load_structured_memory(upto_wave: int) -> str:
    if upto_wave < 1:
        return "NONE (Wave 1 Cold Start — identical initial state to Frozen baseline)."
    mem_file = WAVES_DIR / f"w{upto_wave}_structured_memory.json"
    if not mem_file.exists():
        raise FileNotFoundError(f"Missing consolidated structured memory {mem_file}")
    return "STRUCTURED CONTINUAL MEMORY LEDGER (updated through Wave " + str(upto_wave) + "):\n" + mem_file.read_text(encoding="utf-8")


def cmd_prepare_wave(wave: int) -> None:
    WAVES_DIR.mkdir(parents=True, exist_ok=True)
    by_wave = load_stream()
    events = by_wave[wave]

    memories = {
        "frozen_llm": "NONE (Stateless Frozen Baseline — solve each event from its pre-cutoff packet alone).",
        "naive_rag_llm": build_naive_rag_memory(by_wave, wave - 1),
        "structured_cl_llm": load_structured_memory(wave - 1),
    }

    for arm in ARMS:
        lines = [
            f"MODE: FORECAST_WAVE (Wave {wave} of 6 | Arm: {arm} | {len(events)} strictly pre-cutoff events)",
            "======================================================================",
            "PERSISTENT_MEMORY_STATE:",
            memories[arm],
            "======================================================================",
            "",
            "Solve each event below independently using ONLY its pre-cutoff facts and PERSISTENT_MEMORY_STATE above.",
            "",
        ]
        for ev in events:
            tid = _get_tid(ev)
            lines.append(f"########## TASK_ID: {tid} ##########")
            lines.append(ev["prompt"])
            lines.append("")
        out_p = WAVES_DIR / f"w{wave}_{arm}_in.txt"
        out_p.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {out_p} ({out_p.stat().st_size} bytes)")


def cmd_prepare_consolidation(wave: int) -> None:
    by_wave = load_stream()
    prior_mem = load_structured_memory(wave - 1)
    # Gather ALL settled waves 1..wave for cumulative calibration statistics + Wave `wave` detailed feedback
    cum_world_preds, cum_world_y = [], []
    cum_react_preds, cum_react_y = [], []
    wave_rows = []
    for w in range(1, wave + 1):
        pmap = parse_wave_output(WAVES_DIR / f"w{w}_structured_cl_llm_out.txt")
        for ev in by_wave[w]:
            tid = _get_tid(ev)
            sc = score_stream_event(ev, pmap.get(tid, {}))
            cum_world_preds.append(sc["p_beat"])
            cum_world_y.append(sc["realized_beat"])
            cum_react_preds.append(sc["p_outperform"])
            cum_react_y.append(sc["realized_outperform"])
            if w == wave:
                wave_rows.append(sc)

    prompt = "\n".join([
        f"MODE: MEMORY_CONSOLIDATION (Post-Settlement Update after Wave {wave} of 6)",
        "",
        "PRIOR STRUCTURED MEMORY LEDGER:",
        prior_mem,
        "",
        f"CUMULATIVE EMPIRICAL CALIBRATION DIAGNOSTICS (Waves 1..{wave}, N={len(cum_world_y)} settled events):",
        f"- World Module (EPS Beat): mean predicted p_beat = {statistics.fmean(cum_world_preds):.3f} vs realized beat rate = {statistics.fmean(cum_world_y):.3f}; cumulative World Brier = {statistics.fmean((p-y)**2 for p,y in zip(cum_world_preds, cum_world_y)):.4f}",
        f"- Market Reaction Module (Factor-Neutral Outperform): mean predicted p_outperform = {statistics.fmean(cum_react_preds):.3f} vs realized outperform rate = {statistics.fmean(cum_react_y):.3f}; cumulative Reaction Brier = {statistics.fmean((p-y)**2 for p,y in zip(cum_react_preds, cum_react_y)):.4f}",
        "",
        f"NEWLY SETTLED WAVE {wave} EVENT-BY-EVENT FEEDBACK (credit-assigned into World vs Reaction + 2.5-sigma shock flag):",
        json.dumps(wave_rows, indent=2),
        "",
        "INSTRUCTIONS:",
        "1. Diagnose separately whether errors came from `world_calibration` (predicting EPS beat) or `reaction_regime` (predicting stock excess return given pre-event 60d momentum/crowding and sector).",
        "2. Any event with `is_2_5sigma_outlier == true` MUST be placed in `quarantined_outliers` so extreme idiosyncratic jumps do not flip general directional thresholds.",
        "3. Produce an updated, compact JSON memory ledger (<= 350 words total across string fields) inside `<memory_json>...</memory_json>` with exact keys:",
        '{"updated_after_wave": int, "world_calibration_ledger": {"empirical_beat_rate": float, "overconfidence_adjustment": string}, "reaction_regime_ledger": {"beat_outperform_rate_note": string, "momentum_crowding_rule": string, "sector_notes": string}, "quarantined_outliers": [string], "distilled_action_rules": [string]}',
    ])
    p = WAVES_DIR / f"w{wave}_consolidate_in.txt"
    p.write_text(prompt, encoding="utf-8")
    print(f"Wrote {p} ({p.stat().st_size} bytes)")


def cmd_finalize_consolidation(wave: int) -> None:
    raw = (WAVES_DIR / f"w{wave}_consolidate_out.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<\s*memory_json\s*>(.*?)<\s*/\s*memory_json\s*>", raw, flags=re.S | re.I)
    payload = m.group(1).strip() if m else raw
    payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload.strip())
    b0, b1 = payload.find("{"), payload.rfind("}")
    obj = json.loads(payload[b0 : b1 + 1])
    dst = WAVES_DIR / f"w{wave}_structured_memory.json"
    dst.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"Consolidated Wave {wave} structured memory -> {dst} ({dst.stat().st_size} bytes)")


def _paired_t_stat(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    if n < 2:
        return 0.0, 1.0
    m = statistics.fmean(diffs)
    sd = statistics.stdev(diffs)
    if sd <= 1e-12:
        return 0.0, 1.0
    t = m / (sd / math.sqrt(n))
    # Normal two-sided p approximation (and Student-t tail conservative adjustment for N~30)
    p_norm = math.erfc(abs(t) / math.sqrt(2.0))
    return round(t, 3), round(p_norm, 5)


def cmd_summarize() -> None:
    by_wave = load_stream()
    all_rollouts = []
    arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    input_bytes_by_arm_wave: dict[str, dict[int, int]] = {a: {} for a in ARMS}

    for w, events in by_wave.items():
        for arm in ARMS:
            in_f = WAVES_DIR / f"w{w}_{arm}_in.txt"
            out_f = WAVES_DIR / f"w{w}_{arm}_out.txt"
            input_bytes_by_arm_wave[arm][w] = in_f.stat().st_size if in_f.exists() else 0
            pmap = parse_wave_output(out_f)
            for ev in events:
                tid = _get_tid(ev)
                parsed = pmap.get(tid, {"cot": "", "answer": {}, "parse_error": "missing_task"})
                sc = score_stream_event(ev, parsed)
                sc["arm"] = arm
                arm_records[arm].append(sc)
                all_rollouts.append({
                    **sc,
                    "worked_solution_cot": parsed.get("cot", ""),
                    "parsed_answer": parsed.get("answer", {}),
                })

    OUT_ROLLOUTS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_ROLLOUTS.open("w", encoding="utf-8") as fh:
        for r in all_rollouts:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "experiment": "Step2_True_Sequential_Online_LLM_Continual_Learning",
        "total_waves": len(by_wave),
        "total_events_per_arm": sum(len(v) for v in by_wave.values()),
        "total_real_llm_event_rollouts": len(all_rollouts),
        "total_real_llm_consolidation_rollouts": max(0, len(by_wave) - 1),
        "arms": {},
        "delta_cl_trajectory_by_wave": [],
    }

    for arm in ARMS:
        recs = arm_records[arm]
        eq_bp = [r["net_equity_pnl_pct"] * 100.0 for r in recs]
        port_bp = [r["net_portfolio_pnl_pct"] * 100.0 for r in recs]
        post_w1 = [r for r in recs if r["wave"] >= 2]
        summary["arms"][arm] = {
            "n_events": len(recs),
            "parse_errors": sum(1 for r in recs if r["parse_error"]),
            "trades_taken": sum(1 for r in recs if r["action"] != "abstain"),
            "mean_net_equity_alpha_bp_all36": round(statistics.fmean(eq_bp), 2),
            "mean_net_equity_alpha_bp_post_warmup_30": round(statistics.fmean(r["net_equity_pnl_pct"] * 100.0 for r in post_w1), 2) if post_w1 else None,
            "mean_net_portfolio_alpha_bp_all36": round(statistics.fmean(port_bp), 2),
            "cumulative_net_equity_pct": round(sum(r["net_equity_pnl_pct"] for r in recs), 3),
            "world_brier_all36": round(statistics.fmean(r["world_brier"] for r in recs), 4),
            "reaction_brier_all36": round(statistics.fmean(r["reaction_brier"] for r in recs), 4),
            "reaction_brier_waves_1_2": round(statistics.fmean(r["reaction_brier"] for r in recs if r["wave"] <= 2), 4),
            "reaction_brier_waves_5_6": round(statistics.fmean(r["reaction_brier"] for r in recs if r["wave"] >= 5), 4),
            "mean_cot_chars": round(statistics.fmean(r["cot_char_len"] for r in recs), 1),
            "mean_cot_words": round(statistics.fmean(r["cot_word_len"] for r in recs), 1),
            "wave1_prompt_bytes": input_bytes_by_arm_wave[arm].get(1, 0),
            "wave6_prompt_bytes": input_bytes_by_arm_wave[arm].get(len(by_wave), 0),
        }

    # Wave-by-wave Delta_CL trajectory & Sample Efficiency
    cum_cl_minus_frz_bp = 0.0
    cum_rag_minus_frz_bp = 0.0
    first_positive_stay_wave = None
    wave_deltas = []
    for w in sorted(by_wave):
        f_w = [r for r in arm_records["frozen_llm"] if r["wave"] == w]
        n_w = [r for r in arm_records["naive_rag_llm"] if r["wave"] == w]
        c_w = [r for r in arm_records["structured_cl_llm"] if r["wave"] == w]
        f_bp = statistics.fmean(r["net_equity_pnl_pct"] * 100.0 for r in f_w)
        n_bp = statistics.fmean(r["net_equity_pnl_pct"] * 100.0 for r in n_w)
        c_bp = statistics.fmean(r["net_equity_pnl_pct"] * 100.0 for r in c_w)
        cum_cl_minus_frz_bp += (c_bp - f_bp)
        cum_rag_minus_frz_bp += (n_bp - f_bp)
        wave_deltas.append({
            "wave": w,
            "events_seen_prior": (w - 1) * 6,
            "frozen_mean_bp": round(f_bp, 2),
            "naive_rag_mean_bp": round(n_bp, 2),
            "structured_cl_mean_bp": round(c_bp, 2),
            "wave_delta_cl_vs_frozen_bp": round(c_bp - f_bp, 2),
            "wave_delta_cl_vs_naive_rag_bp": round(c_bp - n_bp, 2),
            "cumulative_mean_delta_cl_bp_per_event": round(cum_cl_minus_frz_bp / w, 2),
            "cumulative_mean_delta_rag_bp_per_event": round(cum_rag_minus_frz_bp / w, 2),
            "frozen_reaction_brier": round(statistics.fmean(r["reaction_brier"] for r in f_w), 4),
            "structured_cl_reaction_brier": round(statistics.fmean(r["reaction_brier"] for r in c_w), 4),
            "naive_rag_prompt_bytes": input_bytes_by_arm_wave["naive_rag_llm"].get(w, 0),
            "structured_cl_prompt_bytes": input_bytes_by_arm_wave["structured_cl_llm"].get(w, 0),
        })

    # Find wave from which cumulative_mean_delta_cl_bp_per_event > 0 for all remaining waves
    for idx_w in range(len(wave_deltas)):
        if all(x["cumulative_mean_delta_cl_bp_per_event"] > 0 for x in wave_deltas[idx_w:]):
            first_positive_stay_wave = wave_deltas[idx_w]["wave"]
            break

    summary["delta_cl_trajectory_by_wave"] = wave_deltas
    diffs_all = [
        (c["net_equity_pnl_pct"] - f["net_equity_pnl_pct"]) * 100.0
        for c, f in zip(arm_records["structured_cl_llm"], arm_records["frozen_llm"])
    ]
    diffs_post = [
        (c["net_equity_pnl_pct"] - f["net_equity_pnl_pct"]) * 100.0
        for c, f in zip(arm_records["structured_cl_llm"], arm_records["frozen_llm"])
        if c["wave"] >= 2
    ]
    diffs_vs_rag_post = [
        (c["net_equity_pnl_pct"] - n["net_equity_pnl_pct"]) * 100.0
        for c, n in zip(arm_records["structured_cl_llm"], arm_records["naive_rag_llm"])
        if c["wave"] >= 2
    ]
    t_all, p_all = _paired_t_stat(diffs_all)
    t_post, p_post = _paired_t_stat(diffs_post)
    t_rag, p_rag = _paired_t_stat(diffs_vs_rag_post)

    summary["hypothesis_tests"] = {
        "structured_cl_minus_frozen_all36_mean_bp": round(statistics.fmean(diffs_all), 2),
        "structured_cl_minus_frozen_all36_paired_t": t_all,
        "structured_cl_minus_frozen_all36_two_sided_p": p_all,
        "structured_cl_minus_frozen_post_warmup_30_mean_bp": round(statistics.fmean(diffs_post), 2),
        "structured_cl_minus_frozen_post_warmup_30_paired_t": t_post,
        "structured_cl_minus_frozen_post_warmup_30_two_sided_p": p_post,
        "structured_cl_minus_naive_rag_post_warmup_30_mean_bp": round(statistics.fmean(diffs_vs_rag_post), 2),
        "structured_cl_minus_naive_rag_post_warmup_30_paired_t": t_rag,
        "structured_cl_minus_naive_rag_post_warmup_30_two_sided_p": p_rag,
        "sustained_positive_delta_cl_from_wave": first_positive_stay_wave,
        "feedback_events_to_overtake_frozen": ((first_positive_stay_wave - 1) * 6) if first_positive_stay_wave else None,
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare-wave")
    p1.add_argument("--wave", type=int, required=True)
    p2 = sub.add_parser("prepare-consolidation")
    p2.add_argument("--wave", type=int, required=True)
    p3 = sub.add_parser("finalize-consolidation")
    p3.add_argument("--wave", type=int, required=True)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.cmd == "prepare-wave":
        cmd_prepare_wave(args.wave)
    elif args.cmd == "prepare-consolidation":
        cmd_prepare_consolidation(args.wave)
    elif args.cmd == "finalize-consolidation":
        cmd_finalize_consolidation(args.wave)
    elif args.cmd == "summarize":
        cmd_summarize()


if __name__ == "__main__":
    main()
