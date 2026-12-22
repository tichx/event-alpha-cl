"""Step 4: Multi-Model (`pro/inherit`, `flash`, `flash_lite`) Blind Evaluation on `Real-PIT-100`.

Supports:
  1. `prepare-batches`:
     - Full 100-task Trial 1 (`k=1`) batches across all 100 tasks (`10` batches of `10` tasks)
       for each of the 3 models (`pro`, `flash`, `flash_lite`) = 300 blind rollouts;
     - Additional Trials 2 & 3 (`k=2, 3`) on the stratified 36-task `Real-PIT-Core-36`
       (`4` batches of `9` tasks per trial) for all 3 models = 216 blind rollouts;
       Total = 516 genuine blind CoT rollouts across 3 distinct LLM tiers!
  2. `grade`:
     - Parses `<worked_solution>` + `<answer_json>` from every response file,
     - Grades each trial with `event_alpha.real_pit.pit_verifier.evaluate_pit_trial`,
     - Computes per-model, per-capability `outcome_pass_rate`, `verified_pass_rate`,
       `mean_outcome_score`, `mean_cot_score`, realized net-of-cost PnL, combinatorial &
       empirical `pass@3` and `pass^3` on `Real-PIT-Core-36`, and epistemic prediction std,
     - Writes `runs/real_pit_multimodel/graded_rollouts.jsonl` and
       `data/experiment_results/real_pit_100_multimodel_leaderboard.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASKS_PATH = ROOT / "data/real_pit_v2/real_pit_100.jsonl"
CORE36_PATH = ROOT / "data/real_pit_v2/real_pit_core_36_ids.json"
RUN_ROOT = Path("/home/antigravity/eval_runs/real_pit_multimodel")
BATCH_DIR = RUN_ROOT / "batches"
RESP_DIR = RUN_ROOT / "responses"
OUT_GRADED = ROOT / "runs/real_pit_multimodel/graded_rollouts.jsonl"
OUT_LEADERBOARD = ROOT / "data/experiment_results/real_pit_100_multimodel_leaderboard.json"

MODELS = ("pro", "flash", "flash_lite")


def prepare_batches() -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    RESP_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {t["task_id"]: t for t in tasks}
    core_raw = json.loads(CORE36_PATH.read_text(encoding="utf-8"))
    core_ids = core_raw["task_ids"] if isinstance(core_raw, dict) and "task_ids" in core_raw else list(core_raw)

    # Trial 1: all 100 tasks in 10 shuffled batches of 10
    t1_list = list(tasks)
    random.Random(202601).shuffle(t1_list)
    for b in range(10):
        chunk = t1_list[b * 10 : (b + 1) * 10]
        p = BATCH_DIR / f"full100_t1_b{b:02d}.txt"
        lines = [f"BATCH full100_t1_b{b:02d} — {len(chunk)} independent clean-room Real-PIT financial cases.\n"]
        for t in chunk:
            lines.append(f"########## TASK_ID: {t['task_id']} ##########\n{t['prompt']}\n")
        p.write_text("\n".join(lines), encoding="utf-8")

    # Trials 2 & 3 on Core-36: 4 shuffled batches of 9 per trial
    for trial in (2, 3):
        c_list = [by_id[tid] for tid in core_ids]
        random.Random(202600 + trial * 17).shuffle(c_list)
        for b in range(4):
            chunk = c_list[b * 9 : (b + 1) * 9]
            p = BATCH_DIR / f"core36_t{trial}_b{b:02d}.txt"
            lines = [f"BATCH core36_t{trial}_b{b:02d} — {len(chunk)} independent clean-room Real-PIT financial cases.\n"]
            for t in chunk:
                lines.append(f"########## TASK_ID: {t['task_id']} ##########\n{t['prompt']}\n")
            p.write_text("\n".join(lines), encoding="utf-8")

    print(f"Prepared 10 full100_t1 batches + 8 core36_t2/t3 batches in {BATCH_DIR}")


def parse_response_file(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"^=== TASK_ID:\s*(\S+)\s*===\s*$", text, flags=re.M)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].strip()] = parts[i + 1].strip()
    return out


def grade_all() -> None:
    from event_alpha.real_pit import pit_verifier as PV  # noqa: E402

    tasks = {t["task_id"]: t for t in (json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip())}
    core_raw = json.loads(CORE36_PATH.read_text(encoding="utf-8"))
    core_ids = set(core_raw["task_ids"] if isinstance(core_raw, dict) and "task_ids" in core_raw else list(core_raw))

    graded_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    for f in sorted(RESP_DIR.glob("*.txt")):
        # expected filename: {model}__{batch_stem}.txt e.g. pro__full100_t1_b00.txt or flash__core36_t2_b01.txt
        if "__" not in f.stem:
            continue
        model, batch_stem = f.stem.split("__", 1)
        m_tr = re.search(r"_t([123])_", batch_stem)
        if not m_tr:
            continue
        trial = int(m_tr.group(1))
        for tid, raw_block in parse_response_file(f).items():
            if tid not in tasks or (model, trial, tid) in seen:
                continue
            seen.add((model, trial, tid))
            t = tasks[tid]
            try:
                parsed_sub = PV.parse_pit_submission(raw_block)
                cot_txt = parsed_sub.get("reasoning") or parsed_sub.get("thinking") or ""
                res = PV.evaluate_pit_trial(t, raw_block)
                err = None
            except Exception as e:
                cot_txt = ""
                res = {
                    "verdict": "CAPABILITY_FAILURE",
                    "verified_pass": False,
                    "outcome": {"outcome_pass": False, "outcome_score": 0.0, "realized_net_alpha_pct": 0.0, "metrics": {}},
                    "algebraic": {"algebraic_pass": False, "failures": [f"exception:{type(e).__name__}"]},
                    "cot": {"cot_pass": False, "cot_score": 0.0},
                    "parsed_answer": {},
                }
                err = f"{type(e).__name__}: {e}"
            cap_id = t.get("capability_id") or t["task_family"]
            graded_rows.append({
                "model": model,
                "trial": trial,
                "task_id": tid,
                "in_core_36": tid in core_ids,
                "tier": t.get("tier", ""),
                "capability_id": cap_id,
                "verdict": res["verdict"],
                "verified_pass": bool(res["verified_pass"]),
                "outcome_pass": bool(res["outcome"]["outcome_pass"]),
                "outcome_score": float(res["outcome"].get("outcome_score", 0.0)),
                "net_alpha_pct": res["outcome"].get("realized_net_alpha_pct"),
                "naive_long_net_alpha_pct": res["outcome"].get("naive_long_net_alpha_pct"),
                "metrics": res["outcome"].get("metrics", {}),
                "hidden_pass": bool(res["algebraic"].get("algebraic_pass")),
                "hidden_failures": res["algebraic"].get("failures", []),
                "cot_pass": bool(res["cot"].get("cot_pass")),
                "cot_score": float(res["cot"].get("cot_score", 0.0)),
                "cot": cot_txt,
                "cot_chars": len(cot_txt),
                "parsed_answer": res.get("parsed_answer", {}),
                "primary_scalar": PV.extract_primary_pit_scalar(cap_id, res.get("parsed_answer", {})),
                "error": err,
            })

    OUT_GRADED.parent.mkdir(parents=True, exist_ok=True)
    with OUT_GRADED.open("w", encoding="utf-8") as fh:
        for r in graded_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    leaderboard: dict[str, Any] = {
        "benchmark": "EventAlpha Real-PIT-100 (Zero-Hindsight Point-in-Time Corpus)",
        "total_real_blind_rollouts": len(graded_rows),
        "models": {},
    }

    for model in MODELS:
        m_rows = [r for r in graded_rows if r["model"] == model]
        if not m_rows:
            continue
        t1_rows = [r for r in m_rows if r["trial"] == 1]
        tier1_t1 = [r for r in t1_rows if "VAULT" not in r["capability_id"]]
        tier2_t1 = [r for r in t1_rows if "VAULT" in r["capability_id"]]

        per_cap = {}
        for cap in sorted({r["capability_id"] for r in t1_rows}):
            sub = [r for r in t1_rows if r["capability_id"] == cap]
            pnls = [float(r["net_alpha_pct"]) for r in sub if isinstance(r["net_alpha_pct"], (int, float))]
            per_cap[cap] = {
                "n_tasks_t1": len(sub),
                "outcome_pass_rate": round(statistics.fmean(r["outcome_pass"] for r in sub), 4),
                "verified_pass_rate": round(statistics.fmean(r["verified_pass"] for r in sub), 4),
                "mean_outcome_score": round(statistics.fmean(r["outcome_score"] for r in sub), 4),
                "mean_cot_score": round(statistics.fmean(r["cot_score"] for r in sub), 4),
                "mean_net_alpha_pct": round(statistics.fmean(pnls), 3) if pnls else None,
                "quadrants": dict(collections.Counter(r["verdict"] for r in sub)),
            }

        # k=3 reliability on Core-36
        by_core_tid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in m_rows:
            if r["in_core_36"]:
                by_core_tid[r["task_id"]].append(r)
        k3_tasks = {tid: rs for tid, rs in by_core_tid.items() if len(rs) >= 3}
        pass_at_3 = statistics.fmean(any(x["verified_pass"] for x in rs[:3]) for rs in k3_tasks.values()) if k3_tasks else None
        pass_hat_3 = statistics.fmean(all(x["verified_pass"] for x in rs[:3]) for rs in k3_tasks.values()) if k3_tasks else None
        pass_1_core = statistics.fmean(
            statistics.fmean(x["verified_pass"] for x in rs[:3]) for rs in k3_tasks.values()
        ) if k3_tasks else None
        epistemic_stds = [
            statistics.pstdev(float(x["primary_scalar"]) for x in rs[:3])
            for rs in k3_tasks.values()
        ] if k3_tasks else []

        vault_pnls = [float(r["net_alpha_pct"]) for r in tier2_t1 if isinstance(r["net_alpha_pct"], (int, float))]
        leaderboard["models"][model] = {
            "total_rollouts": len(m_rows),
            "t1_tasks_completed": len(t1_rows),
            "parse_errors": sum(1 for r in m_rows if r["error"]),
            "overall_100_verified_pass_rate": round(statistics.fmean(r["verified_pass"] for r in t1_rows), 4) if t1_rows else None,
            "overall_100_outcome_pass_rate": round(statistics.fmean(r["outcome_pass"] for r in t1_rows), 4) if t1_rows else None,
            "overall_100_mean_outcome_score": round(statistics.fmean(r["outcome_score"] for r in t1_rows), 4) if t1_rows else None,
            "tier1_60_verified_pass_rate": round(statistics.fmean(r["verified_pass"] for r in tier1_t1), 4) if tier1_t1 else None,
            "tier2_vault_40_verified_pass_rate": round(statistics.fmean(r["verified_pass"] for r in tier2_t1), 4) if tier2_t1 else None,
            "tier2_vault_40_mean_net_alpha_pct": round(statistics.fmean(vault_pnls), 3) if vault_pnls else None,
            "core36_k3_tasks_evaluated": len(k3_tasks),
            "core36_trial_verified_rate": round(pass_1_core, 4) if pass_1_core is not None else None,
            "core36_pass_at_3": round(pass_at_3, 4) if pass_at_3 is not None else None,
            "core36_pass_hat_3_consistency": round(pass_hat_3, 4) if pass_hat_3 is not None else None,
            "core36_consistency_drop_pass1_to_pass_hat_3": round(pass_1_core - pass_hat_3, 4) if (pass_1_core is not None and pass_hat_3 is not None) else None,
            "core36_mean_epistemic_std": round(statistics.fmean(epistemic_stds), 4) if epistemic_stds else None,
            "mean_cot_chars": round(statistics.fmean(r["cot_chars"] for r in m_rows), 1),
            "per_capability_t1": per_cap,
        }

    OUT_LEADERBOARD.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    print(json.dumps({k: {mk: mv for mk, mv in v.items() if mk != "per_capability_t1"} for k, v in leaderboard["models"].items()}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-batches")
    sub.add_parser("grade")
    args = ap.parse_args()
    if args.cmd == "prepare-batches":
        prepare_batches()
    elif args.cmd == "grade":
        grade_all()


if __name__ == "__main__":
    main()
