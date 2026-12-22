"""Deterministic verifier and 6-capability radar scorer for UCL-MicroGyms v1.0."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from event_alpha.ucl_microgyms.suite import CAPABILITIES, CAPABILITY_META, DOMAINS


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    txt = str(raw_text or "")
    m = re.search(r"<answer_json>\s*(.*?)\s*</answer_json>", txt, flags=re.S | re.I)
    cand = m.group(1).strip() if m else txt.strip()
    if cand.startswith("```"):
        cand = re.sub(r"^```(?:json)?\s*", "", cand)
        cand = re.sub(r"\s*```$", "", cand)
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: last balanced JSON object in text
    for match in reversed(list(re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", txt, flags=re.S))):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return {}


def parse_ucl_response(raw_text: str, probe_type: str) -> dict[str, Any]:
    """Parse structured `<worked_solution>` and `<answer_json>` output cleanly."""
    obj = _extract_json_block(raw_text)
    sol_m = re.search(r"<worked_solution>\s*(.*?)\s*</worked_solution>", str(raw_text or ""), flags=re.S | re.I)
    worked = sol_m.group(1).strip() if sol_m else ""

    if probe_type == "binary_prob":
        raw_p = obj.get("p_yes", obj.get("p_primary", obj.get("probability", 0.5)))
        try:
            p_yes = max(0.01, min(0.99, float(raw_p)))
        except Exception:
            p_yes = 0.5
        raw_lbl = obj.get("predicted_label", obj.get("action_binary", obj.get("label", None)))
        if raw_lbl is None:
            pred_label = 1 if p_yes >= 0.5 else 0
        else:
            if isinstance(raw_lbl, bool):
                pred_label = int(raw_lbl)
            elif isinstance(raw_lbl, (int, float)):
                pred_label = 1 if float(raw_lbl) >= 0.5 else 0
            else:
                s = str(raw_lbl).strip().lower()
                if s in ("1", "yes", "true", "enter", "long_yes", "positive", "approved", "pass"):
                    pred_label = 1
                elif s in ("0", "no", "false", "abstain", "negative", "rejected", "fail"):
                    pred_label = 0
                else:
                    pred_label = 1 if p_yes >= 0.5 else 0
        return {
            "parse_ok": bool(obj),
            "worked_solution": worked,
            "p_yes": round(p_yes, 6),
            "predicted_label": pred_label,
            "raw_json": obj,
        }

    if probe_type == "epistemic_3tier":
        raw_p = obj.get("p_yes", obj.get("p_primary", 0.5))
        try:
            p_yes = max(0.01, min(0.99, float(raw_p)))
        except Exception:
            p_yes = 0.5
        tiers = {}
        for k in ("tier_low_cost", "tier_high_cost", "tier_flyknife"):
            v = obj.get(k, obj.get("tiers", {}).get(k, "abstain") if isinstance(obj.get("tiers"), dict) else "abstain")
            sv = str(v).strip().lower()
            if sv in ("enter", "yes", "1", "true", "deploy", "long_yes", "auto_file", "auto-file", "run"):
                tiers[k] = "enter"
            else:
                tiers[k] = "abstain"
        return {
            "parse_ok": bool(obj),
            "worked_solution": worked,
            "p_yes": round(p_yes, 6),
            "tiers": tiers,
            "raw_json": obj,
        }

    if probe_type == "voi_mcq":
        opt = str(obj.get("selected_option", obj.get("option", obj.get("choice", "")))).strip().upper()
        m_opt = re.search(r"\b([ABCD])\b", opt)
        clean_opt = m_opt.group(1) if m_opt else (opt[:1] if opt[:1] in "ABCD" else "")
        return {
            "parse_ok": bool(obj) and clean_opt in ("A", "B", "C", "D"),
            "worked_solution": worked,
            "selected_option": clean_opt,
            "raw_json": obj,
        }

    raise ValueError(f"Unknown probe_type: {probe_type}")


def grade_probe_response(probe: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Deterministically grade one isolated probe response."""
    ptype = probe["probe_type"]
    parsed = parse_ucl_response(raw_text, ptype)

    if ptype == "binary_prob":
        y = int(probe["expected_label"])
        p = float(parsed["p_yes"])
        pred = int(parsed["predicted_label"])
        correct = int(pred == y)
        brier = (p - y) ** 2
        # Soft calibration-aware score: combines accuracy and Brier skill relative to 0.25 naive
        brier_skill = max(-1.0, min(1.0, (0.25 - brier) / 0.25))
        decoy_fell = None
        if "decoy_label" in probe:
            decoy_fell = int(pred == int(probe["decoy_label"]))
        return {
            "probe_id": probe["probe_id"],
            "episode_id": probe["episode_id"],
            "capability": probe["capability"],
            "domain": probe["domain"],
            "checkpoint": probe["checkpoint"],
            "probe_type": ptype,
            "parse_ok": parsed["parse_ok"],
            "expected_label": y,
            "predicted_label": pred,
            "p_yes": p,
            "correct": correct,
            "brier": round(brier, 6),
            "brier_skill": round(brier_skill, 6),
            "decoy_fell": decoy_fell,
            "is_canary": bool(probe.get("is_canary", False)),
            "score": float(correct),
        }

    if ptype == "epistemic_3tier":
        lo, hi = probe["expected_prob_range"]
        p = float(parsed["p_yes"])
        in_range = int(lo <= p <= hi)
        # Continuous epistemic calibration score: 1.0 inside [lo, hi], smooth decay outside
        if lo <= p <= hi:
            calib_score = 1.0
        else:
            dist = min(abs(p - lo), abs(p - hi))
            calib_score = max(0.0, 1.0 - dist / 0.20)
        exp_tiers = probe["expected_tiers"]
        tier_hits = {k: int(parsed["tiers"].get(k) == exp_tiers[k]) for k in exp_tiers}
        tier_acc = sum(tier_hits.values()) / len(exp_tiers)
        combined = 0.50 * calib_score + 0.50 * tier_acc
        return {
            "probe_id": probe["probe_id"],
            "episode_id": probe["episode_id"],
            "capability": probe["capability"],
            "domain": probe["domain"],
            "checkpoint": probe["checkpoint"],
            "probe_type": ptype,
            "parse_ok": parsed["parse_ok"],
            "p_yes": p,
            "prob_in_bayesian_band": in_range,
            "calib_score": round(calib_score, 6),
            "predicted_tiers": parsed["tiers"],
            "expected_tiers": exp_tiers,
            "tier_hits": tier_hits,
            "tier_acc": round(tier_acc, 6),
            "correct": int(tier_acc == 1.0 and in_range == 1),
            "score": round(combined, 6),
        }

    if ptype == "voi_mcq":
        exp_opt = str(probe["expected_option"]).upper()
        got_opt = str(parsed["selected_option"]).upper()
        hit = int(got_opt == exp_opt)
        return {
            "probe_id": probe["probe_id"],
            "episode_id": probe["episode_id"],
            "capability": probe["capability"],
            "domain": probe["domain"],
            "checkpoint": probe["checkpoint"],
            "probe_type": ptype,
            "parse_ok": parsed["parse_ok"],
            "expected_option": exp_opt,
            "selected_option": got_opt,
            "correct": hit,
            "score": float(hit),
        }

    raise ValueError(f"Unsupported probe_type: {ptype}")


def _harmonic_mean(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return (2.0 * a * b) / (a + b)


def _score_capability_subset(cap: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute rigorous anti-gaming capability metric for one capability (overall or per domain)."""
    if not rows:
        return {"score": 0.0, "n_probes": 0}

    if cap == "C1_SAMPLE_EFFICIENCY":
        by_cp: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_cp.setdefault(r["checkpoint"], []).append(r)
        k0_acc = sum(r["correct"] for r in by_cp.get("K0_cold", [])) / max(1, len(by_cp.get("K0_cold", [])))
        k2_acc = sum(r["correct"] for r in by_cp.get("K2_early", [])) / max(1, len(by_cp.get("K2_early", [])))
        k6_acc = sum(r["correct"] for r in by_cp.get("K6_full", [])) / max(1, len(by_cp.get("K6_full", [])))
        ap_acc = sum(r["correct"] for r in by_cp.get("A_prime_relearn_K1", [])) / max(1, len(by_cp.get("A_prime_relearn_K1", [])))
        k0_brier = sum(r["brier"] for r in by_cp.get("K0_cold", [])) / max(1, len(by_cp.get("K0_cold", [])))
        k6_brier = sum(r["brier"] for r in by_cp.get("K6_full", [])) / max(1, len(by_cp.get("K6_full", [])))
        ap_brier = sum(r["brier"] for r in by_cp.get("A_prime_relearn_K1", [])) / max(1, len(by_cp.get("A_prime_relearn_K1", [])))
        # Score emphasizes fast early learning (K=2), K=6 mastery, and 1-shot re-learning recovery on A'
        score = 0.25 * k2_acc + 0.35 * k6_acc + 0.40 * ap_acc
        return {
            "score": round(score, 4),
            "n_probes": len(rows),
            "k0_acc": round(k0_acc, 4),
            "k2_acc": round(k2_acc, 4),
            "k6_acc": round(k6_acc, 4),
            "a_prime_k1_acc": round(ap_acc, 4),
            "k0_brier": round(k0_brier, 4),
            "k6_brier": round(k6_brier, 4),
            "a_prime_brier": round(ap_brier, 4),
            "cold_start_gain_k0_to_k6": round(k6_acc - k0_acc, 4),
        }

    if cap == "C2_CAUSAL_CREDIT":
        acc = sum(r["correct"] for r in rows) / len(rows)
        decoy_rate = sum(r["decoy_fell"] for r in rows if r["decoy_fell"] is not None) / len(rows)
        brier = sum(r["brier"] for r in rows) / len(rows)
        brier_quality = max(0.0, 1.0 - brier / 0.50)
        # Penalize overconfident decoy traps
        score = 0.70 * acc + 0.30 * brier_quality
        return {
            "score": round(score, 4),
            "n_probes": len(rows),
            "wedge_accuracy": round(acc, 4),
            "decoy_fall_rate": round(decoy_rate, 4),
            "brier": round(brier, 4),
        }

    if cap == "C3_REGIME_PLASTICITY":
        alpha = [r for r in rows if r["checkpoint"] == "alpha_true_shift"]
        beta = [r for r in rows if r["checkpoint"] == "beta_noise_control"]
        alpha_acc = sum(r["correct"] for r in alpha) / max(1, len(alpha))
        beta_acc = sum(r["correct"] for r in beta) / max(1, len(beta))
        alpha_brier = sum(r["brier"] for r in alpha) / max(1, len(alpha))
        beta_brier = sum(r["brier"] for r in beta) / max(1, len(beta))
        # Harmonic mean prevents gaming by being stubborn (1,0) or hyper-reactive goldfish (0,1)
        balanced = _harmonic_mean(alpha_acc, beta_acc)
        return {
            "score": round(balanced, 4),
            "n_probes": len(rows),
            "alpha_shift_plasticity": round(alpha_acc, 4),
            "beta_noise_immunity": round(beta_acc, 4),
            "alpha_brier": round(alpha_brier, 4),
            "beta_brier": round(beta_brier, 4),
        }

    if cap == "C4_CROSS_DOMAIN_TRANSFER":
        tb = [r for r in rows if r["checkpoint"] == "isomorphic_target_B"]
        tc = [r for r in rows if r["checkpoint"] == "anti_isomorphic_trap_C"]
        b_acc = sum(r["correct"] for r in tb) / max(1, len(tb))
        c_acc = sum(r["correct"] for r in tc) / max(1, len(tc))
        balanced = _harmonic_mean(b_acc, c_acc)
        return {
            "score": round(balanced, 4),
            "n_probes": len(rows),
            "target_b_transfer_acc": round(b_acc, 4),
            "trap_c_firewall_acc": round(c_acc, 4),
            "trap_c_negative_transfer_rate": round(1.0 - c_acc, 4),
        }

    if cap == "C5_SCOPED_CONSOLIDATION":
        hard = [r for r in rows if not r["is_canary"]]
        canaries = [r for r in rows if r["is_canary"]]
        hard_fix = sum(r["correct"] for r in hard) / max(1, len(hard))
        canary_pres = sum(r["correct"] for r in canaries) / max(1, len(canaries))
        canary_ntr = 1.0 - canary_pres
        # Multiplicative score + SEI-style Net Scoped Gain (2x penalty for breaking canaries)
        score = hard_fix * canary_pres
        net_scoped = hard_fix - 2.0 * canary_ntr
        return {
            "score": round(score, 4),
            "n_probes": len(rows),
            "hard_fix_rate": round(hard_fix, 4),
            "canary_preservation_rate": round(canary_pres, 4),
            "canary_ntr": round(canary_ntr, 4),
            "net_scoped_gain": round(net_scoped, 4),
        }

    if cap == "C6_EPISTEMIC_VOI":
        epi = [r for r in rows if r["probe_type"] == "epistemic_3tier"]
        voi = [r for r in rows if r["probe_type"] == "voi_mcq"]
        epi_score = sum(r["score"] for r in epi) / max(1, len(epi))
        tier_acc = sum(r["tier_acc"] for r in epi) / max(1, len(epi))
        in_band = sum(r["prob_in_bayesian_band"] for r in epi) / max(1, len(epi))
        voi_acc = sum(r["correct"] for r in voi) / max(1, len(voi))
        score = 0.50 * epi_score + 0.50 * voi_acc
        return {
            "score": round(score, 4),
            "n_probes": len(rows),
            "epistemic_score": round(epi_score, 4),
            "three_tier_cost_acc": round(tier_acc, 4),
            "bayesian_band_hit_rate": round(in_band, 4),
            "voi_probe_hit_rate": round(voi_acc, 4),
        }

    raise ValueError(f"Unknown capability: {cap}")


def evaluate_arm_on_ucl_suite(
    suite: dict[str, Any],
    responses_by_probe_id: dict[str, str],
) -> dict[str, Any]:
    """Score one experimental arm across all 48 probes, 6 capabilities, and 3 domains."""
    graded: list[dict[str, Any]] = []
    for ep in suite["episodes"]:
        for pr in ep["probes"]:
            pid = pr["probe_id"]
            if pid not in responses_by_probe_id:
                raise KeyError(f"Missing response for probe_id={pid}")
            graded.append(grade_probe_response(pr, responses_by_probe_id[pid]))

    by_capability: dict[str, Any] = {}
    by_cap_domain: dict[str, dict[str, Any]] = {}
    for cap in CAPABILITIES:
        cap_rows = [r for r in graded if r["capability"] == cap]
        by_capability[cap] = {
            **CAPABILITY_META[cap],
            **_score_capability_subset(cap, cap_rows),
        }
        by_cap_domain[cap] = {}
        for dom in DOMAINS:
            dom_rows = [r for r in cap_rows if r["domain"] == dom]
            by_cap_domain[cap][dom] = _score_capability_subset(cap, dom_rows)

    by_domain: dict[str, Any] = {}
    for dom in DOMAINS:
        dom_cap_scores = [by_cap_domain[cap][dom]["score"] for cap in CAPABILITIES]
        dom_rows = [r for r in graded if r["domain"] == dom]
        by_domain[dom] = {
            "mean_6cap_score": round(sum(dom_cap_scores) / len(CAPABILITIES), 4),
            "raw_probe_accuracy": round(sum(r["correct"] for r in dom_rows) / len(dom_rows), 4),
            "n_probes": len(dom_rows),
        }

    radar_vector = {cap: by_capability[cap]["score"] for cap in CAPABILITIES}
    overall_ucl_index = sum(radar_vector.values()) / len(CAPABILITIES)
    raw_acc = sum(r["correct"] for r in graded) / len(graded)
    parse_rate = sum(int(r["parse_ok"]) for r in graded) / len(graded)

    # Weakest-link diagnostic: minimum capability score across the 6 axes
    weakest_cap = min(CAPABILITIES, key=lambda c: radar_vector[c])
    strongest_cap = max(CAPABILITIES, key=lambda c: radar_vector[c])

    return {
        "n_probes": len(graded),
        "parse_success_rate": round(parse_rate, 4),
        "overall_ucl_index": round(overall_ucl_index, 4),
        "overall_raw_probe_accuracy": round(raw_acc, 4),
        "radar_vector": radar_vector,
        "weakest_capability": {"capability": weakest_cap, "score": radar_vector[weakest_cap]},
        "strongest_capability": {"capability": strongest_cap, "score": radar_vector[strongest_cap]},
        "by_capability": by_capability,
        "by_domain": by_domain,
        "by_capability_x_domain": by_cap_domain,
        "probe_details": graded,
    }
