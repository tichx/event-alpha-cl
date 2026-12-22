"""Grade the real-model Verified-320 run.

Parses /home/antigravity/eval_runs/real_320/responses/t{trial}_b{xx}.txt
(format: '=== TASK_ID: X ===' + <worked_solution> + <answer_json>), maps <worked_solution>
onto the verifier's reasoning channel, runs the Swiss-Cheese verifier per trial, and
aggregates per capability.
Outputs data/experiment_results/real_model_320_results.json and runs/real_320/graded_trials.jsonl
"""
from __future__ import annotations

import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from event_alpha.verification import swiss_cheese_verifier as V  # noqa: E402

RESP_DIR = Path("/home/antigravity/eval_runs/real_320/responses")
OUT_TRIALS = ROOT / "runs/real_320/graded_trials.jsonl"
OUT_SUMMARY = ROOT / "data/experiment_results/real_model_320_results.json"

PNL_KEYS = ("net_alpha_pct", "realized_net_alpha_pct", "realized_long_short_basket_net_pct",
            "cl_agent_mean_net_pct", "agent_portfolio_mean_net_pct")


def parse_file(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"^=== TASK_ID:\s*(\S+)\s*===\s*$", text, flags=re.M)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        tid, body = parts[i].strip(), parts[i + 1]
        body = re.sub(r"<\s*worked_solution\s*>", "<thinking>", body, flags=re.I)
        body = re.sub(r"<\s*/\s*worked_solution\s*>", "</thinking>", body, flags=re.I)
        out[tid] = body
    return out


def pnl_of(outcome: dict) -> float | None:
    m = outcome.get("metrics", {})
    for k in PNL_KEYS:
        if k in m and isinstance(m[k], (int, float)):
            return float(m[k])
    return None


def main():
    tasks = V.load_tasks(ROOT / "data/verified_v1/verified_tasks_320.jsonl")
    graded = []
    coverage = collections.Counter()
    for f in sorted(RESP_DIR.glob("t[0-9]_b[0-9][0-9].txt")):
        trial = int(f.name[1])
        for tid, body in parse_file(f).items():
            if tid not in tasks:
                continue
            coverage[trial] += 1
            try:
                res = V.evaluate_trial(tasks[tid], body)
                err = None
            except Exception as e:  # malformed answer => capability failure
                res = {"task_id": tid, "verdict": V.VERDICT_CAPABILITY_FAILURE, "verified_pass": False,
                       "outcome": {"outcome_pass": False, "outcome_score": 0.0, "metrics": {}},
                       "hidden_checks": {"hidden_pass": False}, "cot_verification": {"cot_pass": False, "cot_process_score": 0.0},
                       "parsed_answer": {}}
                err = f"{type(e).__name__}: {e}"
            graded.append({"trial": trial, "task_id": tid, "capability_id": tasks[tid]["capability_id"],
                           "verdict": res["verdict"], "verified_pass": res["verified_pass"],
                           "outcome_pass": res["outcome"]["outcome_pass"],
                           "outcome_score": res["outcome"].get("outcome_score"),
                           "hidden_pass": res["hidden_checks"].get("hidden_pass"),
                           "hidden_failures": res["hidden_checks"].get("failures"),
                           "cot_pass": res["cot_verification"].get("cot_pass"),
                           "cot_score": res["cot_verification"].get("cot_process_score"),
                           "pnl_pct": pnl_of(res["outcome"]), "metrics": res["outcome"].get("metrics"),
                           "parsed_answer": res.get("parsed_answer"), "error": err})
    OUT_TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TRIALS, "w") as fh:
        for g in graded:
            fh.write(json.dumps(g) + "\n")

    by_cap = collections.defaultdict(list)
    for g in graded:
        by_cap[g["capability_id"]].append(g)
    summary = {"n_graded_trials": len(graded), "tasks_answered_per_trial": dict(coverage),
               "unique_tasks_answered": len({g["task_id"] for g in graded}), "per_capability": {}}
    for cap, gs in sorted(by_cap.items()):
        pn = [g["pnl_pct"] for g in gs if g["pnl_pct"] is not None]
        summary["per_capability"][cap] = {
            "n_trials": len(gs), "n_tasks": len({g["task_id"] for g in gs}),
            "outcome_pass_rate": round(statistics.fmean(g["outcome_pass"] for g in gs), 4),
            "verified_pass_rate": round(statistics.fmean(g["verified_pass"] for g in gs), 4),
            "mean_outcome_score": round(statistics.fmean((g["outcome_score"] or 0) for g in gs), 4),
            "mean_cot_score": round(statistics.fmean((g["cot_score"] or 0) for g in gs), 4),
            "quadrants": dict(collections.Counter(g["verdict"] for g in gs)),
            "parse_or_schema_errors": sum(1 for g in gs if g["error"]),
            "mean_pnl_pct": round(statistics.fmean(pn), 3) if pn else None,
            "pnl_n": len(pn),
        }
    # pass^k across trials (tasks with >=2 trials)
    per_task = collections.defaultdict(list)
    for g in graded:
        per_task[g["task_id"]].append(g["verified_pass"])
    multi = {t: v for t, v in per_task.items() if len(v) >= 2}
    if multi:
        summary["pass_hat_k_all_trials_verified"] = round(statistics.fmean(all(v) for v in multi.values()), 4)
        summary["pass_at_k_any_trial_verified"] = round(statistics.fmean(any(v) for v in multi.values()), 4)
        summary["n_tasks_multi_trial"] = len(multi)
    allv = [g["verified_pass"] for g in graded]
    summary["overall_verified_pass_rate"] = round(statistics.fmean(allv), 4) if allv else None
    summary["overall_outcome_pass_rate"] = round(statistics.fmean(g["outcome_pass"] for g in graded), 4) if graded else None
    errs = collections.Counter((g["error"] or "").split(":")[0] for g in graded if g["error"])
    summary["error_types"] = dict(errs)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
