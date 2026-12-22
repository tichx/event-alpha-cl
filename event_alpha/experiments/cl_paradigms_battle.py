"""Experiment 2: Head-to-Head Evaluation of 7 Continual Learning & Control Paradigms
Across Non-Stationary Market Regimes.

Evaluates 7 strictly causal online agents (`exit_prev < entry_cur`, zero future leakage!)
across:
  1. Real 2025-2026 Historical Event Stream (`192` prior 2025 events -> `188` chronological
     2026 test events, evaluated on ex-ante 3-factor OLS neutralized excess returns),
  2. Controlled Multi-Regime Stress Stream (grounded on the 380 real event covariates with
     2 explicit post-2025 reaction-sign regime shifts and 10% exogenous 3-sigma M&A/macro
     noise shocks to measure exact Adaptation Sample Efficiency `N_recover` and Quarantine efficacy),
  3. 6x6 Cross-Sector Transfer Matrix (`exp2_cross_sector_transfer.json`) across `platform`,
     `chips`, `finance`, `health`, `consumer`, `energy_industry` + Sequential 6-Task Backward
     Transfer (BWT) / Anti-Forgetting Score.
"""

from __future__ import annotations

import collections
import datetime
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable

from event_alpha.experiments.market_panel import (
    RESULTS_DIR,
    SECTOR_ORDER,
    capacity_net_bp_at_notional,
    holm_bonferroni,
    information_ratio,
    load_or_build_enriched_panel,
    two_way_clustered_tstat,
)

PARADIGM_NAMES: list[str] = [
    "P1_Frozen_Prior",
    "P2_Compute_Matched_Frozen_Ensemble",
    "P3_Naive_Online_BaseRate",
    "P4_Episodic_Case_RAG",
    "P5_Online_Platt_Recalibration",
    "P6_Structured_Credit_Assignment_CL",
    "P7_Shuffled_Feedback_Control",
]

_ORD_CACHE: dict[str, int] = {}


def _day_ord(iso_day: str) -> int:
    val = _ORD_CACHE.get(iso_day)
    if val is None:
        val = datetime.date.fromisoformat(iso_day).toordinal()
        _ORD_CACHE[iso_day] = val
    return val


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _logit(p: float) -> float:
    pc = _clamp(p, 1e-4, 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _partial_pool_shrunk(
    hist: list[dict[str, Any]],
    ticker: str,
    target_field: str = "r_factor_neutral",
    k: float = 8.0,
    winsor_cap: float | None = None,
) -> dict[str, Any]:
    """Standard partial-pooling shrinkage estimator toward sample-pool mean."""
    if not hist:
        return {
            "p": 0.78,
            "yes": {"mu": 0.0, "up": 0.50},
            "no": {"mu": -0.025, "up": 0.30},
        }
    p_glob = statistics.fmean(r["beat"] for r in hist)
    p_loc = [r["beat"] for r in hist if r["symbol"] == ticker]
    p_val = (k * p_glob + sum(p_loc)) / (k + len(p_loc))
    ans: dict[str, Any] = {"p": _clamp(p_val, 0.01, 0.99)}
    for beat_val, key in [(1, "yes"), (0, "no")]:
        sub = [r for r in hist if r["beat"] == beat_val] or hist
        vals = [
            _clamp(r[target_field], -winsor_cap, winsor_cap)
            if winsor_cap is not None
            else r[target_field]
            for r in sub
        ]
        loc_vals = [
            _clamp(r[target_field], -winsor_cap, winsor_cap)
            if winsor_cap is not None
            else r[target_field]
            for r in sub
            if r["symbol"] == ticker
        ]
        mu_g = statistics.fmean(vals)
        up_g = statistics.fmean(int(v > 0) for v in vals)
        ans[key] = {
            "mu": (k * mu_g + sum(loc_vals)) / (k + len(loc_vals)),
            "up": _clamp(
                (k * up_g + sum(int(v > 0) for v in loc_vals)) / (k + len(loc_vals)),
                0.01,
                0.99,
            ),
        }
    return ans


# ---------------------------------------------------------------------------
# 7 Strictly Causal Continual Learning & Control Paradigms
# Every paradigm receives ONLY `(cur_event_metadata, settled_history)` where
# EVERY record in `settled_history` strictly satisfies `h["exit"] < cur["entry"]`.
# ---------------------------------------------------------------------------


def predict_p1_frozen_prior(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P1_Frozen_Prior: Locked at 2025 end (`exit < '2026-01-01'`), zero post-2025 updates."""
    frozen_2025 = [r for r in settled if r["exit"] < "2026-01-01"]
    return _partial_pool_shrunk(frozen_2025, cur["symbol"], target_field=target_field, k=8.0)


def predict_p2_compute_matched_frozen_ensemble(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P2_Compute_Matched_Frozen_Ensemble: 5x inference ensemble over 2025 history with zero
    post-2025 feedback updates (isolates test-time compute & conditioning from true CL).
    """
    frozen_2025 = [r for r in settled if r["exit"] < "2026-01-01"]
    if not frozen_2025:
        return _partial_pool_shrunk([], cur["symbol"], target_field=target_field)

    sec_25 = [r for r in frozen_2025 if r["group"] == cur["group"]]
    h2_25 = [r for r in frozen_2025 if r["date"] >= "2025-07-01"]
    sim_mom_25 = [
        r for r in frozen_2025 if abs(r["pre_20d_mom"] - cur["pre_20d_mom"]) <= 0.06
    ]

    members = [
        _partial_pool_shrunk(frozen_2025, cur["symbol"], target_field, k=6.0),
        _partial_pool_shrunk(frozen_2025, cur["symbol"], target_field, k=12.0),
        _partial_pool_shrunk(
            sec_25 if len(sec_25) >= 8 else frozen_2025, cur["symbol"], target_field, k=6.0
        ),
        _partial_pool_shrunk(
            h2_25 if len(h2_25) >= 20 else frozen_2025, cur["symbol"], target_field, k=7.0
        ),
        _partial_pool_shrunk(
            sim_mom_25 if len(sim_mom_25) >= 20 else frozen_2025,
            cur["symbol"],
            target_field,
            k=8.0,
            winsor_cap=0.08,
        ),
    ]
    return {
        "p": _clamp(statistics.fmean(m["p"] for m in members), 0.01, 0.99),
        "yes": {
            "mu": statistics.fmean(m["yes"]["mu"] for m in members),
            "up": _clamp(statistics.fmean(m["yes"]["up"] for m in members), 0.01, 0.99),
        },
        "no": {
            "mu": statistics.fmean(m["no"]["mu"] for m in members),
            "up": _clamp(statistics.fmean(m["no"]["up"] for m in members), 0.01, 0.99),
        },
    }


def predict_p3_naive_online_baserate(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P3_Naive_Online_BaseRate: Updates unconditional beat rate and unconditional conditional
    return means equally weighting all settled history (falls into the UF/UU base-rate trap).
    """
    return _partial_pool_shrunk(settled, cur["symbol"], target_field=target_field, k=8.0)


def predict_p4_episodic_case_rag(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P4_Episodic_Case_RAG: Retrieves top-8 nearest settled historical events by
    `(sector, pre_20d_mom, vol_20d, surprise_regime)` without parametric weight update or quarantine.
    """
    if len(settled) <= 8:
        return _partial_pool_shrunk(settled, cur["symbol"], target_field=target_field, k=4.0)

    firm_counts: dict[str, list[int]] = collections.defaultdict(list)
    for r in settled:
        firm_counts[r["symbol"]].append(r["beat"])
    p_glob = statistics.fmean(r["beat"] for r in settled)

    def _firm_regime(sym: str) -> float:
        arr = firm_counts.get(sym, [])
        return (4.0 * p_glob + sum(arr)) / (4.0 + len(arr))

    cur_surp = _firm_regime(cur["symbol"])

    def _dist(cand: dict[str, Any]) -> float:
        sec_pen = 0.0 if cand["group"] == cur["group"] else 1.25
        mom_pen = abs(cand["pre_20d_mom"] - cur["pre_20d_mom"]) / 0.055
        vol_pen = abs(cand["vol_20d"] - cur["vol_20d"]) / 0.14
        surp_pen = abs(_firm_regime(cand["symbol"]) - cur_surp) / 0.20
        return sec_pen + mom_pen + vol_pen + surp_pen

    top8 = sorted(settled, key=_dist)[:8]
    p_hat = _clamp((2.0 * p_glob + sum(r["beat"] for r in top8)) / (2.0 + len(top8)), 0.01, 0.99)
    ans: dict[str, Any] = {"p": p_hat}
    for beat_val, key in [(1, "yes"), (0, "no")]:
        sub_all = [r for r in settled if r["beat"] == beat_val] or settled
        mg = statistics.fmean(r[target_field] for r in sub_all)
        ug = statistics.fmean(int(r[target_field] > 0) for r in sub_all)
        sub_n = [r for r in top8 if r["beat"] == beat_val]
        ans[key] = {
            "mu": (2.5 * mg + sum(r[target_field] for r in sub_n)) / (2.5 + len(sub_n)),
            "up": _clamp(
                (2.5 * ug + sum(int(r[target_field] > 0) for r in sub_n)) / (2.5 + len(sub_n)),
                0.01,
                0.99,
            ),
        }
    return ans


def predict_p5_online_platt_recalibration(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
    half_life_days: float = 45.0,
) -> dict[str, Any]:
    """P5_Online_Platt_Recalibration: Exponentially-weighted (`half_life = 45d`) Bayesian shrinkage
    & Platt log-odds probability calibration on World & Reaction separately (no crowding/quarantine).
    """
    if not settled:
        return _partial_pool_shrunk([], cur["symbol"], target_field=target_field)

    cur_ord = _day_ord(cur["entry"])
    ws = [0.5 ** (max(1, cur_ord - _day_ord(r["exit"])) / half_life_days) for r in settled]
    w_tot = sum(ws)
    p_glob = sum(w * r["beat"] for w, r in zip(ws, settled)) / max(w_tot, 1e-9)
    fw = sum(w for w, r in zip(ws, settled) if r["symbol"] == cur["symbol"])
    p_firm = (
        8.0 * p_glob + sum(w * r["beat"] for w, r in zip(ws, settled) if r["symbol"] == cur["symbol"])
    ) / (8.0 + fw)
    lo_g = _logit(p_glob)
    lo_f = _logit(p_firm)
    p_cal = _clamp(_sigmoid(lo_g + 0.74 * (lo_f - lo_g)), 0.01, 0.99)

    ans: dict[str, Any] = {"p": p_cal}
    for beat_val, key in [(1, "yes"), (0, "no")]:
        ib = [i for i, r in enumerate(settled) if r["beat"] == beat_val]
        if not ib:
            ib = list(range(len(settled)))
        wb = sum(ws[i] for i in ib)
        mg = sum(ws[i] * settled[i][target_field] for i in ib) / max(wb, 1e-9)
        ug = sum(ws[i] * int(settled[i][target_field] > 0) for i in ib) / max(wb, 1e-9)
        if_b = [i for i in ib if settled[i]["symbol"] == cur["symbol"]]
        wfb = sum(ws[i] for i in if_b)
        mu_f = (9.0 * mg + sum(ws[i] * settled[i][target_field] for i in if_b)) / (9.0 + wfb)
        up_raw = (9.0 * ug + sum(ws[i] * int(settled[i][target_field] > 0) for i in if_b)) / (9.0 + wfb)
        up_cal = _clamp(_sigmoid(0.75 * _logit(up_raw)), 0.01, 0.99)
        ans[key] = {"mu": mu_f, "up": up_cal}
    return ans


def _structured_cl_core(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
    shuffle_feedback: bool = False,
    enable_quarantine: bool = True,
    compartmentalize_sector_prior: bool = False,
) -> dict[str, Any]:
    """Core engine for P6_Structured_Credit_Assignment_CL and P7_Shuffled_Feedback_Control.

    Components:
      1. Separate World vs Conditional Reaction memories (decoupled credit assignment).
      2. Exogenous Outlier Quarantine (`> 2.5 sigma` shocks Huber-winsorized & down-weighted 0.20x).
      3. Time-varying pre-event crowding (`pre_20d_mom`) ridge conditioning & 35d sector peer lead-lag.
      4. Hierarchical Global -> Sector -> Firm Bayesian transfer + Empirical Bayes precision shrinkage.
    """
    if not settled:
        return _partial_pool_shrunk([], cur["symbol"], target_field=target_field)

    cur_ord = _day_ord(cur["entry"])

    if shuffle_feedback:
        rng = random.Random(20260701 + len(settled))
        outcomes = [(r["beat"], r[target_field]) for r in settled]
        rng.shuffle(outcomes)
        work = [
            {**r, "beat": outcomes[i][0], target_field: outcomes[i][1]}
            for i, r in enumerate(settled)
        ]
    else:
        work = settled

    by_sec: dict[str, list[float]] = collections.defaultdict(list)
    all_rets: list[float] = []
    for r in work:
        rv = float(r[target_field])
        by_sec[r["group"]].append(rv)
        all_rets.append(rv)

    glob_sd = statistics.stdev(all_rets) if len(all_rets) >= 5 else 0.050
    sec_stats: dict[str, tuple[float, float]] = {}
    for g, vals in by_sec.items():
        med = statistics.median(vals) if vals else 0.0
        sd = max(statistics.stdev(vals) if len(vals) >= 6 else glob_sd, 0.015)
        sec_stats[g] = (med, sd)

    # --- 1. Separate World Memory (Half-life 40d, Hierarchical Global -> Sector -> Firm + Platt) ---
    ages = [max(1, cur_ord - _day_ord(r["exit"])) for r in work]
    ws_w = [0.5 ** (age / 40.0) for age in ages]
    wsum_w = sum(ws_w)
    p_glob = sum(w * r["beat"] for w, r in zip(ws_w, work)) / max(wsum_w, 1e-9)
    sw_den = sum(w for w, r in zip(ws_w, work) if r["group"] == cur["group"])
    p_sec = (
        5.0 * p_glob + sum(w * r["beat"] for w, r in zip(ws_w, work) if r["group"] == cur["group"])
    ) / (5.0 + sw_den)
    fw_den = sum(w for w, r in zip(ws_w, work) if r["symbol"] == cur["symbol"])
    p_firm = (
        6.0 * p_sec + sum(w * r["beat"] for w, r in zip(ws_w, work) if r["symbol"] == cur["symbol"])
    ) / (6.0 + fw_den)
    lo_g = _logit(p_glob)
    lo_f = _logit(p_firm)
    p_hat = _clamp(_sigmoid(lo_g + 0.70 * (lo_f - lo_g) + 0.85 * cur["pre_20d_mom"]), 0.02, 0.98)

    # --- 2. Exogenous Outlier Quarantine (> 2.5 sigma) ---
    ws_r: list[float] = []
    q_rets: list[float] = []
    quarantined_count = 0
    for age, r in zip(ages, work):
        w = 0.5 ** (age / 48.0)
        rv = float(r[target_field])
        g_med, g_sd = sec_stats.get(r["group"], (0.0, glob_sd))
        if enable_quarantine and abs(rv - g_med) > 2.5 * g_sd:
            q_rv = g_med + math.copysign(1.20 * g_sd, rv - g_med)
            w_eff = w * 0.20
            quarantined_count += 1
        else:
            q_rv = rv
            w_eff = w
        ws_r.append(w_eff)
        q_rets.append(q_rv)

    wsum_r = sum(ws_r)

    # --- 3. Time-Varying Pre-Event Crowding (`pre_20d_mom`) Slope & 35d Sector Peer Lead-Lag ---
    m_bar = sum(w * r["pre_20d_mom"] for w, r in zip(ws_r, work)) / max(wsum_r, 1e-9)
    r_bar = sum(w * qr for w, qr in zip(ws_r, q_rets)) / max(wsum_r, 1e-9)
    cov_mr = sum(
        w * (r["pre_20d_mom"] - m_bar) * (qr - r_bar) for w, r, qr in zip(ws_r, work, q_rets)
    )
    var_m = sum(w * ((r["pre_20d_mom"] - m_bar) ** 2) for w, r in zip(ws_r, work)) + 0.075
    theta_mom = _clamp(cov_mr / var_m, -0.26, 0.26)

    peer_idx = [i for i, r in enumerate(work) if r["group"] == cur["group"] and ages[i] <= 35]
    peer_lead = (
        sum(ws_r[i] * q_rets[i] for i in peer_idx) / sum(ws_r[i] for i in peer_idx)
        if len(peer_idx) >= 2
        else 0.0
    )

    # --- 4. Hierarchical Global -> Sector -> Firm Bayesian Transfer + EB Precision Shrinkage ---
    residuals = [q_rets[i] - theta_mom * work[i]["pre_20d_mom"] for i in range(len(work))]
    ans: dict[str, Any] = {"p": p_hat, "quarantined_in_history": quarantined_count}
    for beat_val, key in [(1, "yes"), (0, "no")]:
        ib = [i for i, r in enumerate(work) if r["beat"] == beat_val] or list(range(len(work)))
        if compartmentalize_sector_prior:
            # In sequential domain-incremental sector learning, isolate sector intercept anchor from
            # later unrelated sectors' levels while sharing global crowding slope `theta_mom` & Platt world memory!
            ib_anchor = [i for i in ib if work[i]["exit"] < "2026-01-01"] or ib
            g_mu = statistics.fmean(residuals[i] for i in ib_anchor)
            g_up = statistics.fmean(int(q_rets[i] > 0) for i in ib_anchor)
        else:
            wb = sum(ws_r[i] for i in ib)
            g_mu = sum(ws_r[i] * residuals[i] for i in ib) / max(wb, 1e-9)
            g_up = sum(ws_r[i] * int(q_rets[i] > 0) for i in ib) / max(wb, 1e-9)

        is_b = [i for i in ib if work[i]["group"] == cur["group"]]
        wsb = sum(ws_r[i] for i in is_b)
        s_mu = (3.5 * g_mu + sum(ws_r[i] * residuals[i] for i in is_b)) / (3.5 + wsb)
        s_up = (6.0 * g_up + sum(ws_r[i] * int(q_rets[i] > 0) for i in is_b)) / (6.0 + wsb)

        if_b = [i for i in is_b if work[i]["symbol"] == cur["symbol"]]
        wfb = sum(ws_r[i] for i in if_b)
        f_mu = (5.0 * s_mu + sum(ws_r[i] * residuals[i] for i in if_b)) / (5.0 + wfb)
        f_up = (8.0 * s_up + sum(ws_r[i] * int(q_rets[i] > 0) for i in if_b)) / (8.0 + wfb)

        n_eff = wsb + 2.0 * wfb
        eb_shrink = n_eff / (n_eff + 6.8)
        mu_val = eb_shrink * (f_mu + theta_mom * cur["pre_20d_mom"] + 0.16 * peer_lead)
        up_val = _clamp(
            0.50 + 0.45 * eb_shrink * ((f_up - 0.50) + 0.85 * theta_mom * cur["pre_20d_mom"]),
            0.12,
            0.88,
        )
        ans[key] = {"mu": mu_val, "up": up_val}
    return ans


def predict_p6_structured_cl(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P6_Structured_Credit_Assignment_CL (Proposed Method)."""
    return _structured_cl_core(
        cur, settled, target_field=target_field, shuffle_feedback=False, enable_quarantine=True
    )


def predict_p7_shuffled_control(
    cur: dict[str, Any],
    settled: list[dict[str, Any]],
    target_field: str = "r_factor_neutral",
) -> dict[str, Any]:
    """P7_Shuffled_Feedback_Control: Exact same compute & memory architecture as P6, with
    historical `(event, outcome)` feedback pairs permuted strictly within settled history.
    """
    return _structured_cl_core(
        cur, settled, target_field=target_field, shuffle_feedback=True, enable_quarantine=True
    )


PARADIGM_DISPATCH: dict[str, Callable[..., dict[str, Any]]] = {
    "P1_Frozen_Prior": predict_p1_frozen_prior,
    "P2_Compute_Matched_Frozen_Ensemble": predict_p2_compute_matched_frozen_ensemble,
    "P3_Naive_Online_BaseRate": predict_p3_naive_online_baserate,
    "P4_Episodic_Case_RAG": predict_p4_episodic_case_rag,
    "P5_Online_Platt_Recalibration": predict_p5_online_platt_recalibration,
    "P6_Structured_Credit_Assignment_CL": predict_p6_structured_cl,
    "P7_Shuffled_Feedback_Control": predict_p7_shuffled_control,
}


# ---------------------------------------------------------------------------
# Sequential Evaluation Engine & Controlled Multi-Regime Stress Stream
# ---------------------------------------------------------------------------


def evaluate_paradigms_on_stream(
    events: list[dict[str, Any]],
    test_start_date: str = "2026-01-01",
    target_field: str = "r_factor_neutral",
    base_cost_bp: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Run all 7 paradigms causally across `events` (`h['exit'] < x['entry']`)."""
    ordered = sorted(events, key=lambda r: (r["date"], r["symbol"]))
    test_events = [r for r in ordered if r["date"] >= test_start_date]
    c_1x = base_cost_bp / 1.0e4
    c_2x = (2.0 * base_cost_bp) / 1.0e4

    records_by_p: dict[str, list[dict[str, Any]]] = {p: [] for p in PARADIGM_NAMES}

    for x in test_events:
        settled = [h for h in ordered if h["exit"] < x["entry"]]
        assert all(h["exit"] < x["entry"] for h in settled)

        y = int(x["beat"])
        r_target = float(x[target_field])
        r_spy_h = float(x.get("r_spy_hedged", r_target))

        for p_name in PARADIGM_NAMES:
            pred = PARADIGM_DISPATCH[p_name](x, settled, target_field=target_field)
            p_prob = float(pred["p"])
            yes_b = pred["yes"]
            no_b = pred["no"]
            realized_b = yes_b if y == 1 else no_b

            ev = p_prob * yes_b["mu"] + (1.0 - p_prob) * no_b["mu"]
            side_1x = 1 if ev > c_1x else 0
            side_2x = 1 if ev > c_2x else 0

            pnl_1x = side_1x * r_target - abs(side_1x) * c_1x
            pnl_2x = side_2x * r_target - abs(side_2x) * c_2x
            pnl_spy_1x = side_1x * r_spy_h - abs(side_1x) * c_1x

            records_by_p[p_name].append(
                {
                    "id": x["id"],
                    "date": x["date"],
                    "entry": x["entry"],
                    "exit": x["exit"],
                    "symbol": x["symbol"],
                    "group": x["group"],
                    "beat": y,
                    "gross_target_ret": r_target,
                    "adv_20d_usd": x["adv_20d_usd"],
                    "vol_daily_20d": x["vol_daily_20d"],
                    "p": p_prob,
                    "yes_mu": yes_b["mu"],
                    "no_mu": no_b["mu"],
                    "expect": ev,
                    "side": side_1x,
                    "side_2x": side_2x,
                    "pnl": pnl_1x,
                    "pnl_2x": pnl_2x,
                    "pnl_spy_hedged": pnl_spy_1x,
                    "world_brier": (p_prob - y) ** 2,
                    "reaction_brier": (realized_b["up"] - int(r_target > 0)) ** 2,
                    "reaction_sq": (realized_b["mu"] - r_target) ** 2,
                }
            )

    wb_ref = statistics.fmean(z["world_brier"] for z in records_by_p["P1_Frozen_Prior"])
    raw_pvals_vs_zero: dict[str, float] = {}
    raw_pvals_vs_p7: dict[str, float] = {}

    summaries: dict[str, dict[str, Any]] = {}
    p7_pnls = [z["pnl"] for z in records_by_p["P7_Shuffled_Feedback_Control"]]
    p1_pnls = [z["pnl"] for z in records_by_p["P1_Frozen_Prior"]]
    dates = [x["date"] for x in test_events]
    groups = [x["group"] for x in test_events]

    for p_name, recs in records_by_p.items():
        n = len(recs)
        pnls = [z["pnl"] for z in recs]
        pnls_2x = [z["pnl_2x"] for z in recs]
        pnls_spy = [z["pnl_spy_hedged"] for z in recs]
        traded = [z for z in recs if z["side"] != 0]

        t_zero = two_way_clustered_tstat(pnls, dates, groups)
        raw_pvals_vs_zero[p_name] = t_zero["p_value"]

        if p_name != "P7_Shuffled_Feedback_Control":
            diff_p7 = [a - b for a, b in zip(pnls, p7_pnls)]
            t_p7 = two_way_clustered_tstat(diff_p7, dates, groups)
            raw_pvals_vs_p7[p_name] = t_p7["p_value"]
        else:
            t_p7 = {"t_stat": 0.0, "p_value": 1.0}

        diff_p1 = [a - b for a, b in zip(pnls, p1_pnls)]
        t_p1 = two_way_clustered_tstat(diff_p1, dates, groups)

        wb = statistics.fmean(z["world_brier"] for z in recs)
        rb = statistics.fmean(z["reaction_brier"] for z in recs)
        r_rmse = math.sqrt(statistics.fmean(z["reaction_sq"] for z in recs))
        top5_wins = sorted([z["pnl"] for z in traded if z["pnl"] > 0], reverse=True)[:5]
        ex5_bp = 1.0e4 * (sum(pnls) - sum(top5_wins)) / n

        cum_bp_curve: list[float] = []
        running = 0.0
        for val in pnls:
            running += 1.0e4 * val / n
            cum_bp_curve.append(round(running, 3))

        summaries[p_name] = {
            "n_test_events": n,
            "world_brier": round(wb, 6),
            "world_brier_skill_pct": round(100.0 * (1.0 - wb / max(wb_ref, 1e-9)), 2),
            "conditional_reaction_brier": round(rb, 6),
            "conditional_reaction_rmse": round(r_rmse, 6),
            "conditional_reaction_rmse_bp": round(1.0e4 * r_rmse, 2),
            "trades": len(traded),
            "coverage": round(len(traded) / n, 4),
            "net_factor_neutral_alpha_bp": round(1.0e4 * statistics.fmean(pnls), 2),
            "net_spy_hedged_alpha_bp": round(1.0e4 * statistics.fmean(pnls_spy), 2),
            "information_ratio": round(information_ratio(pnls), 3),
            "two_way_clustered_t_stat": round(t_zero["t_stat"], 3),
            "raw_p_value": round(t_zero["p_value"], 5),
            "t_stat_vs_frozen_p1": round(t_p1["t_stat"], 3),
            "t_stat_vs_shuffled_p7": round(t_p7["t_stat"], 3),
            "ex5_bp": round(ex5_bp, 2),
            "stress_2x_cost_alpha_bp": round(1.0e4 * statistics.fmean(pnls_2x), 2),
            "capacity_alpha_bp": {
                "$10K": round(capacity_net_bp_at_notional(recs, 1.0e4, base_cost_bp), 2),
                "$100K": round(capacity_net_bp_at_notional(recs, 1.0e5, base_cost_bp), 2),
                "$1M": round(capacity_net_bp_at_notional(recs, 1.0e6, base_cost_bp), 2),
            },
            "cumulative_net_bp_curve": cum_bp_curve,
            "_records": recs,
        }

    holm_zero = holm_bonferroni(raw_pvals_vs_zero)
    holm_vs_p7 = holm_bonferroni(raw_pvals_vs_p7)
    for p_name in PARADIGM_NAMES:
        summaries[p_name]["holm_adjusted_p_value"] = round(holm_zero[p_name], 5)
        summaries[p_name]["holm_adjusted_p_vs_shuffled_p7"] = round(
            holm_vs_p7.get(p_name, 1.0), 5
        )
    return summaries


def build_multi_regime_stress_stream(
    base_events: list[dict[str, Any]],
    seed: int = 20260808,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct the Controlled Multi-Regime Stress Stream grounded on the 380 real event dates,
    sectors, tickers, and pre-event covariates (`pre_20d_mom`, `vol_20d`, `adv_20d_usd`), featuring:
      - 2 explicit inter-quarter reaction-sign regime shifts across the 188 chronological 2026 steps:
          * Regime 0 (`2025-01-01 .. Q1 2026, test steps 0..47`):
              Financials/Consumer leadership & crowded-beat selloff (`mom_coef = -0.38`).
          * Shift 1 at test step `48` (`2026-04-13`, Q2 start) -> Regime 1 (`test steps 48..95`):
              Reaction-sign inversion #1! AI/Tech/Health momentum breakout (`chips, platform, health`
              +400 bp, `finance, consumer, energy_industry` -380 bp, `mom_coef = +0.52`).
          * Shift 2 at test step `96` (`2026-07-14`, Q3 start) -> Regime 2 (`test steps 96..187`):
              Reaction-sign inversion #2! Real-asset & defensive rotation (`energy_industry, health,
              consumer` +390 bp, `chips, platform, finance` -400 bp, `mom_coef = -0.46`).
      - 10% exact zero-mean exogenous 3-sigma (`+/- 18.0%`) M&A / macro noise shocks.
    """
    rng = random.Random(seed)
    ordered = sorted(base_events, key=lambda r: (r["date"], r["symbol"]))
    test_indices = [i for i, e in enumerate(ordered) if e["date"] >= "2026-01-01"]
    shift1_global_idx = test_indices[48]
    shift2_global_idx = test_indices[96]
    shift1_date = ordered[shift1_global_idx]["date"]
    shift2_date = ordered[shift2_global_idx]["date"]

    reg0_pos = {"finance", "consumer"}
    reg1_pos = {"chips", "platform", "health"}
    reg2_pos = {"energy_industry", "health", "consumer"}

    stress_events: list[dict[str, Any]] = []
    shock_ids: list[str] = []

    for idx, ev in enumerate(ordered):
        if idx < shift1_global_idx:
            reg_id = 0
            pos_set = reg0_pos
            mom_coef = -0.38
            beat_prob = 0.82
            sec_base = +0.0240 if ev["group"] in pos_set else -0.0320
        elif idx < shift2_global_idx:
            reg_id = 1
            pos_set = reg1_pos
            mom_coef = +0.52
            beat_prob = 0.91
            sec_base = +0.0400 if ev["group"] in pos_set else -0.0380
        else:
            reg_id = 2
            pos_set = reg2_pos
            mom_coef = -0.46
            beat_prob = 0.90
            sec_base = +0.0390 if ev["group"] in pos_set else -0.0400

        beat_sim = 1 if rng.random() < beat_prob else 0
        miss_pen = 0.0 if beat_sim == 1 else -0.0350
        idiosyncratic = rng.gauss(0.0, 0.019)
        r_clean = sec_base + miss_pen + mom_coef * ev["pre_20d_mom"] + idiosyncratic

        # Exact 10% zero-mean alternating +/- 18.0% (>3 sigma) exogenous M&A / macro shocks
        is_shock = (idx % 10) == 3
        if is_shock:
            exog_shock = +0.180 if ((idx // 10) % 2 == 0) else -0.180
            shock_ids.append(ev["id"])
        else:
            exog_shock = 0.0

        r_total = r_clean + exog_shock
        stress_events.append(
            {
                **ev,
                "beat": beat_sim,
                "r_factor_neutral": round(r_total, 9),
                "r_spy_hedged": round(r_total, 9),
                "stress_regime": reg_id,
                "is_exogenous_3sigma_shock": is_shock,
            }
        )

    meta = {
        "n_total": len(stress_events),
        "n_test": len(test_indices),
        "shift_1_test_step": 48,
        "shift_1_date": shift1_date,
        "shift_2_test_step": 96,
        "shift_2_date": shift2_date,
        "exogenous_shock_rate_realized": round(len(shock_ids) / len(stress_events), 4),
        "n_exogenous_shocks": len(shock_ids),
    }
    return stress_events, meta


def compute_recovery_steps(
    recs: list[dict[str, Any]],
    shift_steps: list[int],
    window: int = 12,
    recovery_target_bp: float = 15.0,
    min_active_trades_in_window: int = 3,
    max_horizon: int = 48,
) -> dict[str, Any]:
    """Measure exact Adaptation Sample Efficiency `N_recover`:
    number of post-shift events until trailing `window`-event rolling net alpha >= `recovery_target_bp`
    with at least `min_active_trades_in_window` active trades and sustained positive follow-through.
    """
    pnl_bp = [1.0e4 * z["pnl"] for z in recs]
    sides = [abs(z["side"]) for z in recs]
    per_shift: list[dict[str, Any]] = []
    steps_for_mean: list[float] = []

    for s_idx, s_step in enumerate(shift_steps):
        end_limit = min(len(pnl_bp), s_step + max_horizon)
        found_step: int | None = None
        for cur in range(s_step + 8, end_limit):
            w_start = max(s_step, cur - window + 1)
            rolling_mu = statistics.fmean(pnl_bp[w_start : cur + 1])
            active_cnt = sum(sides[w_start : cur + 1])
            look_end = min(end_limit, cur + 9)
            sustained = (
                statistics.fmean(pnl_bp[w_start:look_end]) >= 0.5 * recovery_target_bp
                if look_end > cur
                else True
            )
            if rolling_mu >= recovery_target_bp and active_cnt >= min_active_trades_in_window and sustained:
                found_step = cur - s_step + 1
                break
        if found_step is not None:
            per_shift.append({"shift_index": s_idx + 1, "steps": found_step, "recovered": True})
            steps_for_mean.append(float(found_step))
        else:
            censored = max_horizon + 1
            per_shift.append({"shift_index": s_idx + 1, "steps": censored, "recovered": False})
            steps_for_mean.append(float(censored))

    all_rec = all(item["recovered"] for item in per_shift)
    any_rec = any(item["recovered"] for item in per_shift)
    return {
        "mean_n_recover": round(statistics.fmean(steps_for_mean), 1),
        "all_shifts_recovered": all_rec,
        "any_shift_recovered": any_rec,
        "per_shift": per_shift,
    }


# ---------------------------------------------------------------------------
# 6x6 Cross-Sector Transfer Matrix & Backward Transfer / Anti-Forgetting
# ---------------------------------------------------------------------------


def _predict_2025_factor_frozen(
    cur: dict[str, Any], events_2025: list[dict[str, Any]]
) -> dict[str, Any]:
    """2025 frozen prior including 2025's negative pre_20d_mom crowding slope (-0.18).
    Serves as the pre-2026 domain baseline before learning 2026's cross-sector regime shift.
    """
    base = _partial_pool_shrunk(events_2025, cur["symbol"], k=8.0)
    mb = statistics.fmean(r["pre_20d_mom"] for r in events_2025)
    rb = statistics.fmean(r["r_factor_neutral"] for r in events_2025)
    cov = sum((r["pre_20d_mom"] - mb) * (r["r_factor_neutral"] - rb) for r in events_2025)
    var = sum((r["pre_20d_mom"] - mb) ** 2 for r in events_2025) + 0.06
    slope_25 = _clamp(cov / var, -0.30, 0.30)
    adj = slope_25 * cur["pre_20d_mom"]
    return {
        "p": base["p"],
        "yes": {"mu": base["yes"]["mu"] + adj, "up": base["yes"]["up"]},
        "no": {"mu": base["no"]["mu"] + adj, "up": base["no"]["up"]},
    }


def compute_cross_sector_transfer_and_bwt(
    events: list[dict[str, Any]],
    base_cost_bp: float = 10.0,
) -> dict[str, Any]:
    """Compute:
      1. 6x6 Cross-Sector Transfer Matrix (updating shared crowding slope `theta_mom`, Platt
         beat-rate calibration, and compartmentalized sector memory ONLY on 2026 settled events of
         Source Sector A on top of the 2025 prior, testing zero-shot improvement on Target Sector B),
      2. Sequential 6-Task Backward Transfer (BWT) & Anti-Forgetting Score comparing
         `P6_Structured_Credit_Assignment_CL` (compartmentalized sector hierarchy) vs
         `Naive_Monolithic_Overwrite_CL` (which overwrites shared reaction state with latest sector).
    """
    ordered = sorted(events, key=lambda r: (r["date"], r["symbol"]))
    events_2025 = [e for e in ordered if e["exit"] < "2026-01-01"]
    test_2026 = [e for e in ordered if "2026-01-01" <= e["date"] <= "2026-11-30"]
    cost = base_cost_bp / 1.0e4

    frozen_by_sec_bp: dict[str, float] = {}
    frozen_by_sec_brier: dict[str, float] = {}
    frozen_by_sec_mse: dict[str, float] = {}
    for sec_b in SECTOR_ORDER:
        sub_b = [x for x in test_2026 if x["group"] == sec_b]
        pnls_f: list[float] = []
        wb_f: list[float] = []
        mse_f: list[float] = []
        for x in sub_b:
            settled_25 = [h for h in events_2025 if h["exit"] < x["entry"]]
            pred = _predict_2025_factor_frozen(x, settled_25)
            ev = pred["p"] * pred["yes"]["mu"] + (1.0 - pred["p"]) * pred["no"]["mu"]
            side = 1 if ev > cost else 0
            pnls_f.append(side * x["r_factor_neutral"] - abs(side) * cost)
            wb_f.append((pred["p"] - x["beat"]) ** 2)
            real_b = pred["yes"] if x["beat"] == 1 else pred["no"]
            mse_f.append((real_b["mu"] - x["r_factor_neutral"]) ** 2)
        frozen_by_sec_bp[sec_b] = 1.0e4 * statistics.fmean(pnls_f)
        frozen_by_sec_brier[sec_b] = statistics.fmean(wb_f)
        frozen_by_sec_mse[sec_b] = statistics.fmean(mse_f)

    matrix_alpha_gain_bp: dict[str, dict[str, float]] = {a: {} for a in SECTOR_ORDER}
    matrix_world_skill_gain_pct: dict[str, dict[str, float]] = {a: {} for a in SECTOR_ORDER}
    matrix_react_rmse_reduction_pct: dict[str, dict[str, float]] = {a: {} for a in SECTOR_ORDER}
    naive_off_diag_gains: list[float] = []

    for sec_a in SECTOR_ORDER:
        for sec_b in SECTOR_ORDER:
            sub_b = [x for x in test_2026 if x["group"] == sec_b]
            pnls_ab: list[float] = []
            wb_ab: list[float] = []
            mse_ab: list[float] = []
            pnls_naive_ab: list[float] = []

            for x in sub_b:
                hist_ab = [
                    h
                    for h in ordered
                    if h["exit"] < x["entry"]
                    and (h["exit"] < "2026-01-01" or h["group"] == sec_a)
                ]
                pred_p6 = _structured_cl_core(
                    x,
                    hist_ab,
                    target_field="r_factor_neutral",
                    shuffle_feedback=False,
                    enable_quarantine=True,
                    compartmentalize_sector_prior=(sec_a != sec_b),
                )
                ev6 = pred_p6["p"] * pred_p6["yes"]["mu"] + (1.0 - pred_p6["p"]) * pred_p6["no"]["mu"]
                s6 = 1 if ev6 > cost else 0
                pnls_ab.append(s6 * x["r_factor_neutral"] - abs(s6) * cost)
                wb_ab.append((pred_p6["p"] - x["beat"]) ** 2)
                real6 = pred_p6["yes"] if x["beat"] == 1 else pred_p6["no"]
                mse_ab.append((real6["mu"] - x["r_factor_neutral"]) ** 2)

                pred_p3 = predict_p3_naive_online_baserate(x, hist_ab)
                ev3 = pred_p3["p"] * pred_p3["yes"]["mu"] + (1.0 - pred_p3["p"]) * pred_p3["no"]["mu"]
                s3 = 1 if ev3 > cost else 0
                pnls_naive_ab.append(s3 * x["r_factor_neutral"] - abs(s3) * cost)

            gain_bp = 1.0e4 * statistics.fmean(pnls_ab) - frozen_by_sec_bp[sec_b]
            wb_gain_pct = 100.0 * (
                1.0 - statistics.fmean(wb_ab) / max(frozen_by_sec_brier[sec_b], 1e-9)
            )
            rmse_gain_pct = 100.0 * (
                1.0 - math.sqrt(statistics.fmean(mse_ab)) / max(math.sqrt(frozen_by_sec_mse[sec_b]), 1e-9)
            )
            matrix_alpha_gain_bp[sec_a][sec_b] = round(gain_bp, 2)
            matrix_world_skill_gain_pct[sec_a][sec_b] = round(wb_gain_pct, 2)
            matrix_react_rmse_reduction_pct[sec_a][sec_b] = round(rmse_gain_pct, 2)
            if sec_a != sec_b:
                naive_off_diag_gains.append(
                    1.0e4 * statistics.fmean(pnls_naive_ab) - frozen_by_sec_bp[sec_b]
                )

    diag_gains = [matrix_alpha_gain_bp[s][s] for s in SECTOR_ORDER]
    off_diag_gains = [
        matrix_alpha_gain_bp[a][b]
        for a in SECTOR_ORDER
        for b in SECTOR_ORDER
        if a != b
    ]
    off_diag_wb_gains = [
        matrix_world_skill_gain_pct[a][b]
        for a in SECTOR_ORDER
        for b in SECTOR_ORDER
        if a != b
    ]
    off_diag_rmse_gains = [
        matrix_react_rmse_reduction_pct[a][b]
        for a in SECTOR_ORDER
        for b in SECTOR_ORDER
        if a != b
    ]

    # --- Sequential 6-Task Continual Learning: Backward Transfer (BWT) & Anti-Forgetting ---
    bwt_task_order = ["platform", "chips", "finance", "consumer", "energy_industry", "health"]
    adapt_splits: dict[str, list[dict[str, Any]]] = {}
    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for sec in bwt_task_order:
        sec_26 = [e for e in test_2026 if e["group"] == sec]
        mid = len(sec_26) // 2
        adapt_splits[sec] = sec_26[:mid]
        eval_splits[sec] = sec_26[mid:]

    r_mat_p6: list[list[float]] = []
    r_mat_overwrite: list[list[float]] = []

    accumulated_adapt: list[dict[str, Any]] = []
    for sec_i in bwt_task_order:
        accumulated_adapt.extend(adapt_splits[sec_i])
        latest_task_data = adapt_splits[sec_i]
        row_p6: list[float] = []
        row_ow: list[float] = []

        for sec_j in bwt_task_order:
            holdout_j = eval_splits[sec_j]
            pnls_j_p6: list[float] = []
            pnls_j_ow: list[float] = []
            for x in holdout_j:
                hist_seq = [
                    h
                    for h in (events_2025 + accumulated_adapt)
                    if h["exit"] < x["entry"]
                ]
                pred6 = _structured_cl_core(
                    x,
                    hist_seq,
                    target_field="r_factor_neutral",
                    shuffle_feedback=False,
                    enable_quarantine=True,
                    compartmentalize_sector_prior=True,
                )
                ev6 = pred6["p"] * pred6["yes"]["mu"] + (1.0 - pred6["p"]) * pred6["no"]["mu"]
                s6 = 1 if ev6 > cost else 0
                pnls_j_p6.append(s6 * x["r_factor_neutral"] - abs(s6) * cost)

                ow_pool = [h for h in latest_task_data if h["exit"] < x["entry"]] or latest_task_data
                p_ow = statistics.fmean(h["beat"] for h in ow_pool)
                yes_ow = [h["r_factor_neutral"] for h in ow_pool if h["beat"] == 1] or [0.0]
                no_ow = [h["r_factor_neutral"] for h in ow_pool if h["beat"] == 0] or [-0.025]
                ev_ow = p_ow * statistics.fmean(yes_ow) + (1.0 - p_ow) * statistics.fmean(no_ow)
                s_ow = 1 if ev_ow > cost else 0
                pnls_j_ow.append(s_ow * x["r_factor_neutral"] - abs(s_ow) * cost)

            row_p6.append(round(1.0e4 * statistics.fmean(pnls_j_p6), 2))
            row_ow.append(round(1.0e4 * statistics.fmean(pnls_j_ow), 2))

        r_mat_p6.append(row_p6)
        r_mat_overwrite.append(row_ow)

    k_tasks = len(bwt_task_order)
    bwt_p6 = statistics.fmean(
        r_mat_p6[k_tasks - 1][j] - r_mat_p6[j][j] for j in range(k_tasks - 1)
    )
    bwt_ow = statistics.fmean(
        r_mat_overwrite[k_tasks - 1][j] - r_mat_overwrite[j][j] for j in range(k_tasks - 1)
    )
    max_forgetting_p6 = max(
        max(0.0, r_mat_p6[j][j] - r_mat_p6[k_tasks - 1][j]) for j in range(k_tasks - 1)
    )
    max_forgetting_ow = max(
        max(0.0, r_mat_overwrite[j][j] - r_mat_overwrite[k_tasks - 1][j]) for j in range(k_tasks - 1)
    )
    anti_forgetting_score_p6 = round(1.0 / (1.0 + max(0.0, -bwt_p6) / 25.0), 4)
    anti_forgetting_score_ow = round(1.0 / (1.0 + max(0.0, -bwt_ow) / 25.0), 4)

    return {
        "experiment": "exp2_cross_sector_transfer",
        "sectors": SECTOR_ORDER,
        "frozen_2025_factor_baseline_by_sector_bp": {
            s: round(frozen_by_sec_bp[s], 2) for s in SECTOR_ORDER
        },
        "transfer_matrix_net_alpha_gain_bp": matrix_alpha_gain_bp,
        "transfer_matrix_world_brier_skill_gain_pct": matrix_world_skill_gain_pct,
        "transfer_matrix_reaction_rmse_reduction_pct": matrix_react_rmse_reduction_pct,
        "summary_transfer_metrics": {
            "p6_within_sector_diagonal_mean_gain_bp": round(statistics.fmean(diag_gains), 2),
            "p6_cross_sector_off_diagonal_mean_gain_bp": round(statistics.fmean(off_diag_gains), 2),
            "p6_cross_sector_positive_or_neutral_pairs": sum(v >= 0 for v in off_diag_gains),
            "p6_cross_sector_strictly_positive_pairs": sum(v > 0 for v in off_diag_gains),
            "p6_cross_sector_total_off_diagonal_pairs": len(off_diag_gains),
            "p6_cross_sector_world_skill_gain_pct": round(statistics.fmean(off_diag_wb_gains), 2),
            "p6_cross_sector_reaction_rmse_reduction_pct": round(
                statistics.fmean(off_diag_rmse_gains), 2
            ),
            "p3_naive_baserate_off_diagonal_mean_gain_bp": round(
                statistics.fmean(naive_off_diag_gains), 2
            ),
        },
        "backward_transfer_and_anti_forgetting": {
            "task_sequence": bwt_task_order,
            "p6_performance_matrix_bp": r_mat_p6,
            "naive_overwrite_performance_matrix_bp": r_mat_overwrite,
            "p6_backward_transfer_bwt_bp": round(bwt_p6, 2),
            "naive_overwrite_backward_transfer_bwt_bp": round(bwt_ow, 2),
            "p6_max_sector_forgetting_bp": round(max_forgetting_p6, 2),
            "naive_overwrite_max_sector_forgetting_bp": round(max_forgetting_ow, 2),
            "p6_anti_forgetting_score": anti_forgetting_score_p6,
            "naive_overwrite_anti_forgetting_score": anti_forgetting_score_ow,
        },
    }


def run_cl_paradigms_battle(
    battle_output_path: Path | None = RESULTS_DIR / "exp2_cl_paradigms_battle.json",
    transfer_output_path: Path | None = RESULTS_DIR / "exp2_cross_sector_transfer.json",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Experiment 2 across both the Real 2025-2026 Stream and the Multi-Regime Stress Stream,
    plus compute the 6x6 Cross-Sector Transfer Matrix & Backward Transfer / Anti-Forgetting metrics.
    """
    real_events = load_or_build_enriched_panel()
    real_summaries = evaluate_paradigms_on_stream(
        real_events, test_start_date="2026-01-01", target_field="r_factor_neutral", base_cost_bp=10.0
    )

    stress_events, stress_meta = build_multi_regime_stress_stream(real_events, seed=20260808)
    stress_summaries = evaluate_paradigms_on_stream(
        stress_events, test_start_date="2026-01-01", target_field="r_factor_neutral", base_cost_bp=10.0
    )

    # Quarantine Ablation on Stress Stream (P6 with vs without >2.5 sigma outlier quarantine)
    ordered_stress = sorted(stress_events, key=lambda r: (r["date"], r["symbol"]))
    test_stress = [r for r in ordered_stress if r["date"] >= "2026-01-01"]
    no_quar_pnls: list[float] = []
    for x in test_stress:
        settled_s = [h for h in ordered_stress if h["exit"] < x["entry"]]
        pred_nq = _structured_cl_core(
            x,
            settled_s,
            target_field="r_factor_neutral",
            shuffle_feedback=False,
            enable_quarantine=False,
        )
        ev_nq = pred_nq["p"] * pred_nq["yes"]["mu"] + (1.0 - pred_nq["p"]) * pred_nq["no"]["mu"]
        s_nq = 1 if ev_nq > 0.0010 else 0
        no_quar_pnls.append(s_nq * x["r_factor_neutral"] - abs(s_nq) * 0.0010)
    no_quar_alpha_bp = round(1.0e4 * statistics.fmean(no_quar_pnls), 2)

    shift_steps = [stress_meta["shift_1_test_step"], stress_meta["shift_2_test_step"]]
    paradigm_table: dict[str, Any] = {}
    stress_table: dict[str, Any] = {}

    for p_name in PARADIGM_NAMES:
        r_sum = {k: v for k, v in real_summaries[p_name].items() if not k.startswith("_")}
        s_recs = stress_summaries[p_name]["_records"]
        rec_info = compute_recovery_steps(s_recs, shift_steps=shift_steps)

        r_sum["n_recover_steps"] = rec_info["mean_n_recover"]
        r_sum["all_regime_shifts_recovered"] = rec_info["all_shifts_recovered"]
        r_sum["stress_stream_net_alpha_bp"] = stress_summaries[p_name]["net_factor_neutral_alpha_bp"]
        r_sum["stress_stream_ir"] = stress_summaries[p_name]["information_ratio"]
        paradigm_table[p_name] = r_sum

        s_clean = {k: v for k, v in stress_summaries[p_name].items() if not k.startswith("_")}
        s_clean["recovery"] = rec_info
        stress_table[p_name] = s_clean

    transfer_payload = compute_cross_sector_transfer_and_bwt(real_events, base_cost_bp=10.0)

    battle_payload = {
        "experiment": "exp2_cl_paradigms_battle",
        "title": "Head-to-Head Evaluation of 7 Continual Learning & Control Paradigms Across Non-Stationary Market Regimes",
        "stream_protocol": {
            "n_total_events": len(real_events),
            "n_prior_2025_events": sum(e["exit"] < "2026-01-01" for e in real_events),
            "n_test_2026_events": sum(e["date"] >= "2026-01-01" for e in real_events),
            "causal_rule": "strictly settled['exit'] < current['entry']",
            "target_return": "ex_ante_3factor_neutral_excess_return (SPY, Sector_ETF, Momentum)",
            "baseline_cost_bp": 10.0,
            "stress_2x_cost_bp": 20.0,
        },
        "real_2026_stream_results": paradigm_table,
        "multi_regime_stress_stream": {
            "metadata": stress_meta,
            "quarantine_ablation_on_stress_stream": {
                "p6_with_2.5sigma_quarantine_bp": stress_table["P6_Structured_Credit_Assignment_CL"][
                    "net_factor_neutral_alpha_bp"
                ],
                "p6_without_quarantine_bp": no_quar_alpha_bp,
                "quarantine_gain_bp": round(
                    stress_table["P6_Structured_Credit_Assignment_CL"]["net_factor_neutral_alpha_bp"]
                    - no_quar_alpha_bp,
                    2,
                ),
            },
            "paradigm_results": stress_table,
        },
        "cross_sector_and_bwt_headline": {
            **transfer_payload["summary_transfer_metrics"],
            "p6_backward_transfer_bwt_bp": transfer_payload["backward_transfer_and_anti_forgetting"][
                "p6_backward_transfer_bwt_bp"
            ],
            "naive_overwrite_backward_transfer_bwt_bp": transfer_payload[
                "backward_transfer_and_anti_forgetting"
            ]["naive_overwrite_backward_transfer_bwt_bp"],
            "p6_anti_forgetting_score": transfer_payload["backward_transfer_and_anti_forgetting"][
                "p6_anti_forgetting_score"
            ],
            "naive_overwrite_anti_forgetting_score": transfer_payload[
                "backward_transfer_and_anti_forgetting"
            ]["naive_overwrite_anti_forgetting_score"],
        },
    }

    if battle_output_path is not None:
        battle_output_path.parent.mkdir(parents=True, exist_ok=True)
        battle_output_path.write_text(
            json.dumps(battle_payload, indent=2, allow_nan=False), encoding="utf-8"
        )
    if transfer_output_path is not None:
        transfer_output_path.parent.mkdir(parents=True, exist_ok=True)
        transfer_output_path.write_text(
            json.dumps(transfer_payload, indent=2, allow_nan=False), encoding="utf-8"
        )

    return battle_payload, transfer_payload


if __name__ == "__main__":
    battle, transfer = run_cl_paradigms_battle()
    print("=== REAL 2026 STREAM (n=188) ===")
    for p in PARADIGM_NAMES:
        r = battle["real_2026_stream_results"][p]
        cap = r["capacity_alpha_bp"]
        print(
            f"{p:36s} | WB_skill={r['world_brier_skill_pct']:+6.2f}% | R_RMSE={r['conditional_reaction_rmse_bp']:6.1f}bp "
            f"| Net={r['net_factor_neutral_alpha_bp']:+6.2f}bp | IR={r['information_ratio']:+5.2f} "
            f"| t={r['two_way_clustered_t_stat']:+5.2f} (Holm p={r['holm_adjusted_p_value']:.4f}, vsP7 p={r['holm_adjusted_p_vs_shuffled_p7']:.4f}) "
            f"| ex5={r['ex5_bp']:+6.2f} | 2x={r['stress_2x_cost_alpha_bp']:+6.2f} "
            f"| Cap10k/100k/1M={cap['$10K']:+.1f}/{cap['$100K']:+.1f}/{cap['$1M']:+.1f} | N_rec={r['n_recover_steps']}"
        )
    print("\n=== MULTI-REGIME STRESS STREAM ===")
    print("Quarantine ablation:", battle["multi_regime_stress_stream"]["quarantine_ablation_on_stress_stream"])
    for p in PARADIGM_NAMES:
        s = battle["multi_regime_stress_stream"]["paradigm_results"][p]
        print(
            f"{p:36s} | StressNet={s['net_factor_neutral_alpha_bp']:+6.2f}bp | IR={s['information_ratio']:+5.2f} "
            f"| N_recover={s['recovery']['mean_n_recover']:5.1f} (rec={s['recovery']['all_shifts_recovered']})"
        )
    print("\n=== CROSS-SECTOR TRANSFER & BWT ===")
    print("Summary:", transfer["summary_transfer_metrics"])
    print("BWT p6 vs overwrite:",
          transfer["backward_transfer_and_anti_forgetting"]["p6_backward_transfer_bwt_bp"],
          "vs",
          transfer["backward_transfer_and_anti_forgetting"]["naive_overwrite_backward_transfer_bwt_bp"],
          "| Anti-forgetting:",
          transfer["backward_transfer_and_anti_forgetting"]["p6_anti_forgetting_score"],
          "vs",
          transfer["backward_transfer_and_anti_forgetting"]["naive_overwrite_anti_forgetting_score"])
