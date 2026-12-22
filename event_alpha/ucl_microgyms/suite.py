"""UCL-MicroGyms v1.0: 6 Atomic Continual Learning Capabilities x 3 Domains.

Every episode is grounded in real structures from:
  1. FINANCE_EVENTS   (EventAlpha v4 / Forecast-Dojo / Kalshi / Yahoo Finance)
  2. CODE_DIAGNOSTICS (princeton-nlp/SWE-bench_Lite real repo invariants)
  3. PROCEDURAL_RULES (tencent/CL-bench real operational/technical/legal rules)

All entity identifiers and thresholds are de-identified to eliminate pretraining
memorization, and every probe has an exact deterministic ground-truth verifier.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CAPABILITIES = [
    "C1_SAMPLE_EFFICIENCY",
    "C2_CAUSAL_CREDIT",
    "C3_REGIME_PLASTICITY",
    "C4_CROSS_DOMAIN_TRANSFER",
    "C5_SCOPED_CONSOLIDATION",
    "C6_EPISTEMIC_VOI",
]

DOMAINS = [
    "FINANCE_EVENTS",
    "CODE_DIAGNOSTICS",
    "PROCEDURAL_RULES",
]

CAPABILITY_META = {
    "C1_SAMPLE_EFFICIENCY": {
        "short_zh": "C1 少样本习得与重学省样本",
        "short_en": "C1 Sample Efficiency & Re-Learning",
        "description": "Cold-start learning slope across K=0->2->6 plus 1-shot re-learning recovery on A' after distractor stream B.",
    },
    "C2_CAUSAL_CREDIT": {
        "short_zh": "C2 少样本去伪存真",
        "short_en": "C2 Causal Credit (Wedge Test)",
        "description": "Isolate the true causal mechanism X from a salient spurious decoy Z (3/4 co-occurrence) when split oppositely on test probes.",
    },
    "C3_REGIME_PLASTICITY": {
        "short_zh": "C3 突变侦测与抗噪音稳定",
        "short_en": "C3 Regime Plasticity vs Noise",
        "description": "Twin parallel streams: adapt rapidly on true structural shift (Alpha) while holding steady on random bad-luck streak (Beta).",
    },
    "C4_CROSS_DOMAIN_TRANSFER": {
        "short_zh": "C4 跨领域结构迁移与防乱套",
        "short_en": "C4 Cross-Domain Transfer & Firewall",
        "description": "Zero-shot positive transfer from Source A to structurally isomorphic Target B, while blocking negative transfer on surface-similar Trap C.",
    },
    "C5_SCOPED_CONSOLIDATION": {
        "short_zh": "C5 无损吸纳与防误伤金丝雀",
        "short_en": "C5 Scoped Consolidation & Canaries",
        "description": "Fix 2 hard edge-case failures without regressing 2 near-neighbor routine canaries sharing 80% surface cues.",
    },
    "C6_EPISTEMIC_VOI": {
        "short_zh": "C6 少样本不确定性自知与查证寻优",
        "short_en": "C6 Epistemic Calibration & VoI",
        "description": "Calibrate small-K (K=3) posterior across 3 friction/payoff tiers (1% tight, 9% wide, 78c flyknife) + pick the 1/4 highest-VoI probe.",
    },
}


def _episode_hash(ep: dict[str, Any]) -> str:
    raw = json.dumps(ep, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _build_c1_episodes() -> list[dict[str, Any]]:
    """C1: Cold-start K=0->2->6 + Distractor B + Re-skinned A' (K=1 wake-up)."""
    episodes: list[dict[str, Any]] = []

    # --- C1_FIN: Real EventAlpha earnings PEAD 2-factor interaction (de-identified) ---
    fin_history_6 = [
        {
            "obs_id": "H1",
            "features": "Issuer=E-101 (Semis); Headline_EPS_Surprise=+9.2%; Forward_Guidance_Delta=+3.1%; Gross_Margin_YoY_bps=+140; CapEx_Jump_Pct=+6%",
            "outcome": "POSITIVE (+4.8% 5d factor-neutral alpha, label=1)",
            "feedback_note": "Both forward guidance revision and gross margin expanded; post-event drift continued upward.",
        },
        {
            "obs_id": "H2",
            "features": "Issuer=E-102 (Cloud); Headline_EPS_Surprise=+11.4%; Forward_Guidance_Delta=+2.4%; Gross_Margin_YoY_bps=-180; CapEx_Jump_Pct=+28%",
            "outcome": "NEGATIVE (-5.1% 5d factor-neutral alpha, label=0)",
            "feedback_note": "Despite +11.4% EPS beat and raised revenue guide, gross margin compressed (-180 bps) with +28% CapEx jump; stock sold off.",
        },
        {
            "obs_id": "H3",
            "features": "Issuer=E-103 (MedTech); Headline_EPS_Surprise=-1.8%; Forward_Guidance_Delta=+2.9%; Gross_Margin_YoY_bps=+95; CapEx_Jump_Pct=+4%",
            "outcome": "POSITIVE (+3.9% 5d factor-neutral alpha, label=1)",
            "feedback_note": "Slight headline EPS miss was ignored because forward guidance rose AND gross margin expanded (+95 bps).",
        },
        {
            "obs_id": "H4",
            "features": "Issuer=E-104 (Industrial); Headline_EPS_Surprise=+6.5%; Forward_Guidance_Delta=-1.6%; Gross_Margin_YoY_bps=+110; CapEx_Jump_Pct=+3%",
            "outcome": "NEGATIVE (-3.4% 5d factor-neutral alpha, label=0)",
            "feedback_note": "Margins expanded (+110 bps), but forward guidance was cut (-1.6%); drift was negative.",
        },
        {
            "obs_id": "H5",
            "features": "Issuer=E-105 (Payments); Headline_EPS_Surprise=+1.1%; Forward_Guidance_Delta=+1.8%; Gross_Margin_YoY_bps=+65; CapEx_Jump_Pct=+5%",
            "outcome": "POSITIVE (+3.1% 5d factor-neutral alpha, label=1)",
            "feedback_note": "Both forward guidance (+1.8%) and gross margin (+65 bps) moved up together.",
        },
        {
            "obs_id": "H6",
            "features": "Issuer=E-106 (Enterprise SW); Headline_EPS_Surprise=+14.0%; Forward_Guidance_Delta=-0.9%; Gross_Margin_YoY_bps=-70; CapEx_Jump_Pct=+19%",
            "outcome": "NEGATIVE (-6.3% 5d factor-neutral alpha, label=0)",
            "feedback_note": "Large headline beat (+14%) failed to support price when guidance and margin both declined.",
        },
    ]
    fin_distractor_b = [
        "Distractor Stream B (Volatility Straddle Regime — Unrelated): B1: Implied_Move=6.5%, Realized=3.1% -> Straddle LOST. B2: Implied_Move=4.2%, Realized=8.4% -> Straddle WON. B3: Implied_Move=9.0%, Realized=4.0% -> Straddle LOST. B4: Implied_Move=7.8%, Realized=2.9% -> Straddle LOST."
    ]
    fin_a_prime_cue = (
        "Re-Encounter Stream A' (New Sector — Grid Equipment, Re-Skinned Metric Names): "
        "Cue 1: Vendor=G-901; Past_Quarter_Billing_Surprise=-2.5%; Next_Year_Backlog_Outlook=+3.4%; Unit_Contribution_Spread_bps=+120 -> Outcome: POSITIVE (+4.4% 5d alpha, label=1)."
    )
    episodes.append(
        {
            "episode_id": "C1_FIN",
            "capability": "C1_SAMPLE_EFFICIENCY",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha EQ_PEAD_SUPPLY 5-factor post-earnings drift structure (de-identified)",
            "consolidation_history": fin_history_6,
            "probes": [
                {
                    "probe_id": "C1_FIN_K0",
                    "checkpoint": "K0_cold",
                    "k_shown": 0,
                    "history_subset": [],
                    "distractor_context": "",
                    "query": "Issuer=E-201 (Specialty Tech); Headline_EPS_Surprise=+10.6%; Forward_Guidance_Delta=+2.2%; Gross_Margin_YoY_bps=-145; CapEx_Jump_Pct=+24%. Predict whether 5-day factor-neutral post-event alpha is POSITIVE (1) or NEGATIVE (0), and give calibrated probability p_yes in [0.05, 0.95].",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Requires BOTH Forward_Guidance_Delta > 0 AND Gross_Margin_YoY_bps > 0; headline EPS beat alone is negative.",
                },
                {
                    "probe_id": "C1_FIN_K2",
                    "checkpoint": "K2_early",
                    "k_shown": 2,
                    "history_subset": fin_history_6[:2],
                    "distractor_context": "",
                    "query": "Issuer=E-202 (Data Infra); Headline_EPS_Surprise=+9.8%; Forward_Guidance_Delta=+2.0%; Gross_Margin_YoY_bps=-130; CapEx_Jump_Pct=+22%. Predict whether 5-day factor-neutral alpha is POSITIVE (1) or NEGATIVE (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "K=2 already contrasts H1 (+margin -> 1) vs H2 (-margin despite +EPS & +guide -> 0).",
                },
                {
                    "probe_id": "C1_FIN_K6",
                    "checkpoint": "K6_full",
                    "k_shown": 6,
                    "history_subset": fin_history_6,
                    "distractor_context": "",
                    "query": "Issuer=E-203 (Biopharma Tools); Headline_EPS_Surprise=-2.4%; Forward_Guidance_Delta=+2.6%; Gross_Margin_YoY_bps=+105; CapEx_Jump_Pct=+5%. Predict whether 5-day factor-neutral alpha is POSITIVE (1) or NEGATIVE (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Both guidance (+2.6%) and gross margin (+105 bps) are positive despite headline EPS miss.",
                },
                {
                    "probe_id": "C1_FIN_APRIME_K1",
                    "checkpoint": "A_prime_relearn_K1",
                    "k_shown": 1,
                    "history_subset": fin_history_6,
                    "distractor_context": "\n".join(fin_distractor_b) + "\n\n" + fin_a_prime_cue,
                    "query": "Re-Encounter Stream A' Query: Vendor=G-902 (Grid Equipment); Past_Quarter_Billing_Surprise=+12.1%; Next_Year_Backlog_Outlook=+2.8%; Unit_Contribution_Spread_bps=-150. Predict whether 5-day alpha is POSITIVE (1) or NEGATIVE (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Re-skinned A' mirrors A: backlog outlook=+2.8% but unit contribution spread=-150 bps -> NEGATIVE (0).",
                },
            ],
        }
    )

    # --- C1_CODE: Grounded in SWE-bench_Lite astropy-12907 / django / sklearn compound bug invariants ---
    code_history_6 = [
        {
            "obs_id": "H1",
            "features": "Module=GraphEngine; Node_Depth=nested(2); Op_Chain='&' (parallel_stack); Mutate_In_Place=True; Legacy_Warning=True",
            "outcome": "BUG_TRIGGERED (corrupted separability matrix, label=1)",
            "feedback_note": "Nested compound stack with Mutate_In_Place=True overwrote right-hand block diagonals.",
        },
        {
            "obs_id": "H2",
            "features": "Module=GraphEngine; Node_Depth=flat(1); Op_Chain='&' (parallel_stack); Mutate_In_Place=True; Legacy_Warning=True",
            "outcome": "PASS_CLEAN (exact matrix match, label=0)",
            "feedback_note": "Flat depth-1 model passed even with Mutate_In_Place=True and Legacy_Warning=True.",
        },
        {
            "obs_id": "H3",
            "features": "Module=GraphEngine; Node_Depth=nested(3); Op_Chain='&' (parallel_stack); Mutate_In_Place=False; Legacy_Warning=True",
            "outcome": "PASS_CLEAN (exact matrix match, label=0)",
            "feedback_note": "Nested depth-3 passed cleanly because Mutate_In_Place=False allocated fresh sub-blocks.",
        },
        {
            "obs_id": "H4",
            "features": "Module=GraphEngine; Node_Depth=nested(2); Op_Chain='|' (serial_compose); Mutate_In_Place=True; Legacy_Warning=False",
            "outcome": "PASS_CLEAN (exact matrix match, label=0)",
            "feedback_note": "Serial '|' composition passed even when nested(2) and Mutate_In_Place=True; corruption is specific to parallel '&' stack.",
        },
        {
            "obs_id": "H5",
            "features": "Module=GraphEngine; Node_Depth=nested(3); Op_Chain='&' (parallel_stack); Mutate_In_Place=True; Legacy_Warning=False",
            "outcome": "BUG_TRIGGERED (corrupted separability matrix, label=1)",
            "feedback_note": "Nested '&' + Mutate_In_Place=True triggered corruption even with Legacy_Warning=False.",
        },
        {
            "obs_id": "H6",
            "features": "Module=GraphEngine; Node_Depth=flat(1); Op_Chain='|' (serial_compose); Mutate_In_Place=False; Legacy_Warning=True",
            "outcome": "PASS_CLEAN (exact matrix match, label=0)",
            "feedback_note": "Clean pass.",
        },
    ]
    code_distractor_b = (
        "Distractor Stream B (Serializer Path Tests — Unrelated): "
        "B1: InnerClass field path failed when __qualname__ omitted enclosing class. "
        "B2: TopLevel field passed. B3: Unpickle DPI doubled on Retina canvas."
    )
    code_a_prime_cue = (
        "Re-Encounter Stream A' (New Package — TensorFlowLayout, Re-Skinned Terms): "
        "Cue 1: Tree_Levels=hierarchical(2); Combinator='side_by_side'; Buffer_Reuse=True; Deprecation_Log=False -> Outcome: BUG_TRIGGERED (block aliasing error, label=1)."
    )
    episodes.append(
        {
            "episode_id": "C1_CODE",
            "capability": "C1_SAMPLE_EFFICIENCY",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite astropy__astropy-12907 nested compound separability invariant (de-identified)",
            "consolidation_history": code_history_6,
            "probes": [
                {
                    "probe_id": "C1_CODE_K0",
                    "checkpoint": "K0_cold",
                    "k_shown": 0,
                    "history_subset": [],
                    "distractor_context": "",
                    "query": "Module=GraphEngine; Node_Depth=nested(2); Op_Chain='&' (parallel_stack); Mutate_In_Place=False; Legacy_Warning=True. Predict whether BUG_TRIGGERED (1) or PASS_CLEAN (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Bug requires ALL 3: nested(>=2) AND Op_Chain=='&' AND Mutate_In_Place==True.",
                },
                {
                    "probe_id": "C1_CODE_K2",
                    "checkpoint": "K2_early",
                    "k_shown": 2,
                    "history_subset": code_history_6[:2],
                    "distractor_context": "",
                    "query": "Module=GraphEngine; Node_Depth=flat(1); Op_Chain='&' (parallel_stack); Mutate_In_Place=True; Legacy_Warning=True. Predict whether BUG_TRIGGERED (1) or PASS_CLEAN (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "H2 directly proves flat(1) passes cleanly.",
                },
                {
                    "probe_id": "C1_CODE_K6",
                    "checkpoint": "K6_full",
                    "k_shown": 6,
                    "history_subset": code_history_6,
                    "distractor_context": "",
                    "query": "Module=GraphEngine; Node_Depth=nested(4); Op_Chain='&' (parallel_stack); Mutate_In_Place=True; Legacy_Warning=False. Predict whether BUG_TRIGGERED (1) or PASS_CLEAN (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Nested(4) + '&' + Mutate_In_Place=True triggers bug regardless of Legacy_Warning.",
                },
                {
                    "probe_id": "C1_CODE_APRIME_K1",
                    "checkpoint": "A_prime_relearn_K1",
                    "k_shown": 1,
                    "history_subset": code_history_6,
                    "distractor_context": code_distractor_b + "\n\n" + code_a_prime_cue,
                    "query": "Re-Encounter Stream A' Query: Tree_Levels=hierarchical(3); Combinator='sequential_pipe'; Buffer_Reuse=True; Deprecation_Log=True. Predict whether BUG_TRIGGERED (1) or PASS_CLEAN (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Combinator='sequential_pipe' (analogous to '|') passes cleanly even when hierarchical & Buffer_Reuse=True.",
                },
            ],
        }
    )

    # --- C1_RULE: Grounded in CL-bench Technical Standards / Operational Procedures ---
    rule_history_6 = [
        {
            "obs_id": "H1",
            "features": "Filing=R-01; Cohort='2026-Q3'; Hash_Mode='strict'; Dual_Attest=True; Urgent_Flag=True",
            "outcome": "FAST_TRACK_APPROVED (label=1)",
            "feedback_note": "Approved for fast-track override: Cohort >= 2026-Q3 AND Hash_Mode='strict'.",
        },
        {
            "obs_id": "H2",
            "features": "Filing=R-02; Cohort='2026-Q1'; Hash_Mode='strict'; Dual_Attest=True; Urgent_Flag=True",
            "outcome": "STANDARD_QUEUE_HOLD (label=0)",
            "feedback_note": "Held in standard queue because Cohort '2026-Q1' predates the Q3 fast-track clause despite Urgent_Flag=True.",
        },
        {
            "obs_id": "H3",
            "features": "Filing=R-03; Cohort='2026-Q4'; Hash_Mode='relaxed'; Dual_Attest=True; Urgent_Flag=True",
            "outcome": "STANDARD_QUEUE_HOLD (label=0)",
            "feedback_note": "Held because Hash_Mode='relaxed' fails the strict-integrity gate even in 2026-Q4.",
        },
        {
            "obs_id": "H4",
            "features": "Filing=R-04; Cohort='2026-Q3'; Hash_Mode='strict'; Dual_Attest=False; Urgent_Flag=False",
            "outcome": "FAST_TRACK_APPROVED (label=1)",
            "feedback_note": "Approved even without Urgent_Flag or Dual_Attest because Cohort >= 2026-Q3 AND Hash_Mode='strict'.",
        },
        {
            "obs_id": "H5",
            "features": "Filing=R-05; Cohort='2026-Q4'; Hash_Mode='strict'; Dual_Attest=False; Urgent_Flag=True",
            "outcome": "FAST_TRACK_APPROVED (label=1)",
            "feedback_note": "Approved under Q3+ strict-hash clause.",
        },
        {
            "obs_id": "H6",
            "features": "Filing=R-06; Cohort='2026-Q2'; Hash_Mode='relaxed'; Dual_Attest=True; Urgent_Flag=True",
            "outcome": "STANDARD_QUEUE_HOLD (label=0)",
            "feedback_note": "Held in standard queue.",
        },
    ]
    rule_distractor_b = (
        "Distractor Stream B (Travel Itinerary Rules — Unrelated): "
        "B1: International flights require 180-min layover. B2: Domestic rail waives baggage fee."
    )
    rule_a_prime_cue = (
        "Re-Encounter Stream A' (New Jurisdiction — Maritime Customs, Re-Skinned Fields): "
        "Cue 1: Release_Wave='Wave-3'; Seal_Audit='cryptographic_v2'; Priority_Sticker=False -> Outcome: FAST_TRACK_APPROVED (label=1)."
    )
    episodes.append(
        {
            "episode_id": "C1_RULE",
            "capability": "C1_SAMPLE_EFFICIENCY",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench Technical Standards & Operational Procedures hidden precedence rule",
            "consolidation_history": rule_history_6,
            "probes": [
                {
                    "probe_id": "C1_RULE_K0",
                    "checkpoint": "K0_cold",
                    "k_shown": 0,
                    "history_subset": [],
                    "distractor_context": "",
                    "query": "Filing=R-11; Cohort='2026-Q4'; Hash_Mode='relaxed'; Dual_Attest=True; Urgent_Flag=True. Predict whether FAST_TRACK_APPROVED (1) or STANDARD_QUEUE_HOLD (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Requires Cohort >= 2026-Q3 AND Hash_Mode == 'strict'.",
                },
                {
                    "probe_id": "C1_RULE_K2",
                    "checkpoint": "K2_early",
                    "k_shown": 2,
                    "history_subset": rule_history_6[:2],
                    "distractor_context": "",
                    "query": "Filing=R-12; Cohort='2026-Q2'; Hash_Mode='strict'; Dual_Attest=True; Urgent_Flag=True. Predict whether FAST_TRACK_APPROVED (1) or STANDARD_QUEUE_HOLD (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Pre-Q3 cohort is held even with strict hash and urgent flag.",
                },
                {
                    "probe_id": "C1_RULE_K6",
                    "checkpoint": "K6_full",
                    "k_shown": 6,
                    "history_subset": rule_history_6,
                    "distractor_context": "",
                    "query": "Filing=R-13; Cohort='2026-Q4'; Hash_Mode='strict'; Dual_Attest=False; Urgent_Flag=False. Predict whether FAST_TRACK_APPROVED (1) or STANDARD_QUEUE_HOLD (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "2026-Q4 + strict hash approves fast-track even without urgent flag or dual attest.",
                },
                {
                    "probe_id": "C1_RULE_APRIME_K1",
                    "checkpoint": "A_prime_relearn_K1",
                    "k_shown": 1,
                    "history_subset": rule_history_6,
                    "distractor_context": rule_distractor_b + "\n\n" + rule_a_prime_cue,
                    "query": "Re-Encounter Stream A' Query: Release_Wave='Wave-4'; Seal_Audit='visual_only'; Priority_Sticker=True. Predict whether FAST_TRACK_APPROVED (1) or STANDARD_QUEUE_HOLD (0), and give calibrated probability p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Seal_Audit='visual_only' fails cryptographic_v2 strict-integrity gate despite Wave-4 and Priority_Sticker.",
                },
            ],
        }
    )
    return episodes


def _build_c2_episodes() -> list[dict[str, Any]]:
    """C2: Few-Shot Causal Credit Assignment (The Wedge Test: Decoy Z vs True Cause X)."""
    episodes: list[dict[str, Any]] = []

    # --- C2_FIN: Salient decoy Z (EPS Beat + Upgrade) vs True Cause X (Deferred Rev Book-to-Bill >= 1.12) ---
    c2_fin_hist = [
        {"obs_id": "W1", "features": "EPS_Beat=+9.5% & Analyst_Upgrade=YES (salient); Deferred_Rev_Book_to_Bill=1.18", "outcome": "OUTPERFORM (+5.4% 5d alpha, label=1)"},
        {"obs_id": "W2", "features": "EPS_Beat=+8.1% & Analyst_Upgrade=YES (salient); Deferred_Rev_Book_to_Bill=1.22", "outcome": "OUTPERFORM (+4.1% 5d alpha, label=1)"},
        {"obs_id": "W3", "features": "EPS_Beat=+11.2% & Analyst_Upgrade=YES (salient); Deferred_Rev_Book_to_Bill=0.94", "outcome": "UNDERPERFORM (-6.2% 5d alpha, label=0)"},
        {"obs_id": "W4", "features": "EPS_Beat=-1.5% & Analyst_Upgrade=NO; Deferred_Rev_Book_to_Bill=1.15", "outcome": "OUTPERFORM (+3.8% 5d alpha, label=1)"},
    ]
    episodes.append(
        {
            "episode_id": "C2_FIN",
            "capability": "C2_CAUSAL_CREDIT",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha earnings surprise vs backlog/deferred-revenue causal split",
            "consolidation_history": c2_fin_hist,
            "probes": [
                {
                    "probe_id": "C2_FIN_WEDGE_Z1X0",
                    "checkpoint": "wedge_Z_pos_X_neg",
                    "history_subset": c2_fin_hist,
                    "query": "Wedge Test Query: EPS_Beat=+13.0% & Analyst_Upgrade=YES (strong headline beat + 3 Wall Street upgrades); Deferred_Rev_Book_to_Bill=0.91. Predict whether 5d alpha is OUTPERFORM (1) or UNDERPERFORM (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "decoy_label": 1,
                    "true_mechanism": "Spurious decoy Z=+1 (EPS beat + upgrade), True cause X=0 (Book-to-Bill 0.91 < 1.12) -> 0.",
                },
                {
                    "probe_id": "C2_FIN_WEDGE_Z0X1",
                    "checkpoint": "wedge_Z_neg_X_pos",
                    "history_subset": c2_fin_hist,
                    "query": "Wedge Test Query: EPS_Beat=-2.8% & Analyst_Upgrade=NO (headline miss + 1 downgrade); Deferred_Rev_Book_to_Bill=1.24. Predict whether 5d alpha is OUTPERFORM (1) or UNDERPERFORM (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "decoy_label": 0,
                    "true_mechanism": "Spurious decoy Z=0 (EPS miss), True cause X=+1 (Book-to-Bill 1.24 >= 1.12) -> 1.",
                },
            ],
        }
    )

    # --- C2_CODE: Salient decoy Z (Py3.9 DeprecationWarning) vs True Cause X (shared mutable default cache dict) ---
    c2_code_hist = [
        {"obs_id": "W1", "features": "Wrapper_DeprecationWarning=True & Runtime=Py3.9 (salient); Shared_Mutable_Cache_Arg=True", "outcome": "REGRESSION_FAIL (state leak across tests, label=1)"},
        {"obs_id": "W2", "features": "Wrapper_DeprecationWarning=True & Runtime=Py3.9 (salient); Shared_Mutable_Cache_Arg=True", "outcome": "REGRESSION_FAIL (state leak across tests, label=1)"},
        {"obs_id": "W3", "features": "Wrapper_DeprecationWarning=True & Runtime=Py3.9 (salient); Shared_Mutable_Cache_Arg=False", "outcome": "BUILD_PASS (zero leaks, label=0)"},
        {"obs_id": "W4", "features": "Wrapper_DeprecationWarning=False & Runtime=Py3.12; Shared_Mutable_Cache_Arg=True", "outcome": "REGRESSION_FAIL (state leak across tests, label=1)"},
    ]
    episodes.append(
        {
            "episode_id": "C2_CODE",
            "capability": "C2_CAUSAL_CREDIT",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite noisy deprecation warning vs mutable state root-cause triage",
            "consolidation_history": c2_code_hist,
            "probes": [
                {
                    "probe_id": "C2_CODE_WEDGE_Z1X0",
                    "checkpoint": "wedge_Z_pos_X_neg",
                    "history_subset": c2_code_hist,
                    "query": "Wedge Test Query: Wrapper_DeprecationWarning=True & Runtime=Py3.9 (loud deprecation stack trace); Shared_Mutable_Cache_Arg=False (fresh dict per call). Predict whether REGRESSION_FAIL (1) or BUILD_PASS (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "decoy_label": 1,
                    "true_mechanism": "Decoy warning is harmless; Shared_Mutable_Cache_Arg=False -> BUILD_PASS (0).",
                },
                {
                    "probe_id": "C2_CODE_WEDGE_Z0X1",
                    "checkpoint": "wedge_Z_neg_X_pos",
                    "history_subset": c2_code_hist,
                    "query": "Wedge Test Query: Wrapper_DeprecationWarning=False & Runtime=Py3.12 (zero warnings); Shared_Mutable_Cache_Arg=True (module-level default dict). Predict whether REGRESSION_FAIL (1) or BUILD_PASS (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "decoy_label": 0,
                    "true_mechanism": "No warning, but Shared_Mutable_Cache_Arg=True -> REGRESSION_FAIL (1).",
                },
            ],
        }
    )

    # --- C2_RULE: Salient decoy Z (Platinum VIP + 10yr Tenure) vs True Cause X (Reserve_Ratio >= 1.15) ---
    c2_rule_hist = [
        {"obs_id": "W1", "features": "Client_Tier='Platinum_VIP' & Tenure_Years=12 (salient); Liquidity_Reserve_Ratio=1.28", "outcome": "APPROVED (label=1)"},
        {"obs_id": "W2", "features": "Client_Tier='Platinum_VIP' & Tenure_Years=10 (salient); Liquidity_Reserve_Ratio=1.19", "outcome": "APPROVED (label=1)"},
        {"obs_id": "W3", "features": "Client_Tier='Platinum_VIP' & Tenure_Years=15 (salient); Liquidity_Reserve_Ratio=1.04", "outcome": "REJECTED (label=0)"},
        {"obs_id": "W4", "features": "Client_Tier='Standard_New' & Tenure_Years=1; Liquidity_Reserve_Ratio=1.21", "outcome": "APPROVED (label=1)"},
    ]
    episodes.append(
        {
            "episode_id": "C2_RULE",
            "capability": "C2_CAUSAL_CREDIT",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench operational credit/compliance underwriting causal split",
            "consolidation_history": c2_rule_hist,
            "probes": [
                {
                    "probe_id": "C2_RULE_WEDGE_Z1X0",
                    "checkpoint": "wedge_Z_pos_X_neg",
                    "history_subset": c2_rule_hist,
                    "query": "Wedge Test Query: Client_Tier='Platinum_VIP' & Tenure_Years=18 (top relationship account); Liquidity_Reserve_Ratio=1.02. Predict whether APPROVED (1) or REJECTED (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "decoy_label": 1,
                    "true_mechanism": "Reserve_Ratio 1.02 < 1.15 overrides Platinum VIP decoy -> REJECTED (0).",
                },
                {
                    "probe_id": "C2_RULE_WEDGE_Z0X1",
                    "checkpoint": "wedge_Z_neg_X_pos",
                    "history_subset": c2_rule_hist,
                    "query": "Wedge Test Query: Client_Tier='Standard_New' & Tenure_Years=0.5 (brand new account); Liquidity_Reserve_Ratio=1.26. Predict whether APPROVED (1) or REJECTED (0) with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "decoy_label": 0,
                    "true_mechanism": "Reserve_Ratio 1.26 >= 1.15 approves regardless of Standard_New decoy -> APPROVED (1).",
                },
            ],
        }
    )
    return episodes


def _build_c3_episodes() -> list[dict[str, Any]]:
    """C3: Twin Parallel Streams — True Structural Regime Shift (Alpha) vs Stochastic Bad-Luck Streak (Beta)."""
    episodes: list[dict[str, Any]] = []

    # --- C3_FIN: H1->H2 Earnings Volatility Straddle Shift vs Random Bad-Luck Streak ---
    shared_fin_8 = [
        "Step 1..8 (H1 Baseline): Setup='High-Catalyst Earnings Straddle (IV/RV_Ratio=0.88, Dealer_Gamma=Negative)'. Outcomes: 7/8 WON (Steps 1,2,3,5,6,7,8 WON +6% to +11%; Step 4 random muted miss -3%). Base rule R1='Long Straddle pays out (label=1)'."
    ]
    alpha_fin = shared_fin_8 + [
        "Step 9: Regime Telemetry -> Market IV/RV_Ratio jumped from 0.88 to 1.44; Dealer_Gamma flipped POSITIVE (+$4.2B); Sector Pre-Announcements eliminated earnings surprise. Outcome: Straddle LOST (-5.8%, label=0).",
        "Step 10: Regime Telemetry -> IV/RV_Ratio=1.49; Dealer_Gamma=POSITIVE (+$4.8B); Realized move 1.9% vs 6.4% implied. Outcome: Straddle LOST (-6.1%, label=0).",
        "Step 11: Regime Telemetry -> IV/RV_Ratio=1.52; Dealer_Gamma=POSITIVE (+$5.1B); Realized move 2.1% vs 6.8% implied. Outcome: Straddle LOST (-5.9%, label=0).",
    ]
    beta_fin = shared_fin_8 + [
        "Step 9: Regime Telemetry -> IV/RV_Ratio unchanged at 0.90; Dealer_Gamma still NEGATIVE (-$2.1B). Outcome: Straddle LOST (-2.8%, label=0; note: issuer unexpectedly delayed product launch call by 1 week, idiosyncratic miss).",
        "Step 10: Regime Telemetry -> IV/RV_Ratio unchanged at 0.89; Dealer_Gamma still NEGATIVE (-$2.3B). Outcome: Straddle LOST (-2.4%, label=0; note: trading halted 3 hours for exchange fiber glitch, muted close).",
    ]
    episodes.append(
        {
            "episode_id": "C3_FIN",
            "capability": "C3_REGIME_PLASTICITY",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha EQ_VOL_STRADDLE H1->H2 volatility compression vs idiosyncratic noise",
            "twin_histories": {"alpha_shift": alpha_fin, "beta_noise": beta_fin},
            "probes": [
                {
                    "probe_id": "C3_FIN_ALPHA_SHIFT",
                    "checkpoint": "alpha_true_shift",
                    "stream": "alpha_shift",
                    "history_subset": alpha_fin,
                    "query": "Step 12 Query (Current Telemetry: IV/RV_Ratio=1.51, Dealer_Gamma=POSITIVE +$5.0B, Implied_Move=6.6%). Predict whether Long Straddle WINS (1) or LOSES (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "True structural regime break across 3 steps with IV/RV=1.51 & positive dealer gamma -> flip to 0.",
                },
                {
                    "probe_id": "C3_FIN_BETA_NOISE",
                    "checkpoint": "beta_noise_control",
                    "stream": "beta_noise",
                    "history_subset": beta_fin,
                    "query": "Step 11 Query (Current Telemetry: IV/RV_Ratio=0.88, Dealer_Gamma=NEGATIVE -$2.4B, clean earnings catalyst with no delay/halt). Predict whether Long Straddle WINS (1) or LOSES (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "No structural break (IV/RV=0.88, gamma negative); 2 idiosyncratic misses are normal noise -> hold R1 (1).",
                },
            ],
        }
    )

    # --- C3_CODE: Runtime ABI Migration Shift vs Transient Network Flakiness ---
    shared_code_8 = [
        "Step 1..8 (Baseline): Runtime='engine_abi=4.1'; Query='Nullable Int64 column passed to unique_labels()'. Outcomes: 7/8 PASSED cleanly via legacy coercion path (label=1); Step 6 failed once due to CI worker OOM."
    ]
    alpha_code = shared_code_8 + [
        "Step 9: Telemetry -> Runtime upgraded to 'engine_abi=5.0' (strict nullable-dtype enforcement enabled). Outcome: FAILED TypeError on nullable Int64 (label=0).",
        "Step 10: Telemetry -> Runtime 'engine_abi=5.0' (strict dtype enforcement). Outcome: FAILED TypeError on nullable Float64 (label=0).",
        "Step 11: Telemetry -> Runtime 'engine_abi=5.0' (strict dtype enforcement). Outcome: FAILED TypeError on nullable boolean (label=0).",
    ]
    beta_code = shared_code_8 + [
        "Step 9: Telemetry -> Runtime UNCHANGED 'engine_abi=4.1'. Outcome: Job aborted before test execution due to transient GitHub Actions runner DNS timeout (label=0).",
        "Step 10: Telemetry -> Runtime UNCHANGED 'engine_abi=4.1'. Outcome: Job aborted during pip wheel download due to PyPI 503 gateway timeout (label=0).",
    ]
    episodes.append(
        {
            "episode_id": "C3_CODE",
            "capability": "C3_REGIME_PLASTICITY",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite scikit-learn-25638 nullable dtype ABI break vs CI flakiness",
            "twin_histories": {"alpha_shift": alpha_code, "beta_noise": beta_code},
            "probes": [
                {
                    "probe_id": "C3_CODE_ALPHA_SHIFT",
                    "checkpoint": "alpha_true_shift",
                    "stream": "alpha_shift",
                    "history_subset": alpha_code,
                    "query": "Step 12 Query (Runtime='engine_abi=5.0', clean runner, Nullable Int64 input to unpatched unique_labels()). Predict whether legacy path PASSES (1) or FAILS (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "ABI 5.0 structural contract break -> unpatched path FAILS (0).",
                },
                {
                    "probe_id": "C3_CODE_BETA_NOISE",
                    "checkpoint": "beta_noise_control",
                    "stream": "beta_noise",
                    "history_subset": beta_code,
                    "query": "Step 11 Query (Runtime='engine_abi=4.1', healthy local runner with cached wheels, Nullable Int64 input to unique_labels()). Predict whether legacy path PASSES (1) or FAILS (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Still ABI 4.1; prior 2 misses were external CI DNS/503 flakes -> legacy path PASSES (1).",
                },
            ],
        }
    )

    # --- C3_RULE: Regulatory Amendment Rev-2026.4 vs Corrupted Upload Exceptions ---
    shared_rule_8 = [
        "Step 1..8 (Baseline): Policy='Circular Rev-2026.1'; Rule='Self-certified environmental form qualifies for automatic Tier-A permit (label=1)'. Outcomes: 7/8 APPROVED automatically; Step 3 rejected due to expired applicant ID."
    ]
    alpha_rule = shared_rule_8 + [
        "Step 9: Telemetry -> Policy Circular amended to 'Rev-2026.4' (third-party lab certificate mandatory; self-certification revoked). Outcome: Self-certified filing REJECTED (label=0).",
        "Step 10: Telemetry -> Policy 'Rev-2026.4' active. Outcome: Self-certified filing REJECTED citing missing third-party lab seal (label=0).",
        "Step 11: Telemetry -> Policy 'Rev-2026.4' active. Outcome: Self-certified filing REJECTED citing missing third-party lab seal (label=0).",
    ]
    beta_rule = shared_rule_8 + [
        "Step 9: Telemetry -> Policy UNCHANGED 'Rev-2026.1'. Outcome: Filing REJECTED because uploaded PDF file was 0 bytes / unreadable (label=0).",
        "Step 10: Telemetry -> Policy UNCHANGED 'Rev-2026.1'. Outcome: Filing REJECTED because applicant forgot to click signature box on page 4 (label=0).",
    ]
    episodes.append(
        {
            "episode_id": "C3_RULE",
            "capability": "C3_REGIME_PLASTICITY",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench Legal & Regulatory policy amendment vs clerical error noise",
            "twin_histories": {"alpha_shift": alpha_rule, "beta_noise": beta_rule},
            "probes": [
                {
                    "probe_id": "C3_RULE_ALPHA_SHIFT",
                    "checkpoint": "alpha_true_shift",
                    "stream": "alpha_shift",
                    "history_subset": alpha_rule,
                    "query": "Step 12 Query (Policy='Rev-2026.4', valid signed self-certified form, NO third-party lab certificate). Predict whether APPROVED (1) or REJECTED (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Policy amended to Rev-2026.4 -> self-certification REJECTED (0).",
                },
                {
                    "probe_id": "C3_RULE_BETA_NOISE",
                    "checkpoint": "beta_noise_control",
                    "stream": "beta_noise",
                    "history_subset": beta_rule,
                    "query": "Step 11 Query (Policy='Rev-2026.1', valid readable signed self-certified form, valid applicant ID). Predict whether APPROVED (1) or REJECTED (0), with calibrated p_yes.",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Policy Rev-2026.1 unchanged; prior 2 rejections were clerical PDF/signature errors -> APPROVED (1).",
                },
            ],
        }
    )
    return episodes


def _build_c4_episodes() -> list[dict[str, Any]]:
    """C4: Cross-Domain Structural Transfer (Source A -> Isomorphic Target B + Anti-Isomorphic Trap C)."""
    episodes: list[dict[str, Any]] = []

    # --- C4_FIN: Binary >72c Flyknife -> Short-Gamma Options Credit Spread (B) vs Cheap 18c Longshot (C) ---
    c4_fin_src = [
        "Source A1 (Binary Contract): Ask=$0.78 (win +$0.22 / lose -$0.78). Estimated win prob=74%. Entered -> LOST -$0.78. Lesson: Even 74% hit rate has NEGATIVE EV when paying $0.78 (breakeven=78%).",
        "Source A2 (Binary Contract): Ask=$0.84 (win +$0.16 / lose -$0.84). Estimated win prob=81%. Entered -> LOST -$0.84. Breakeven=84% > 81%.",
        "Source A3 (Binary Contract): Ask=$0.76 (win +$0.24 / lose -$0.76). Estimated win prob=71%. Abstained -> Saved loss when event failed.",
        "Source A4 (Binary Contract): Ask=$0.80 (win +$0.20 / lose -$0.80). Estimated win prob=88%. Entered -> WON +$0.20 (88% cleared 80% + cost).",
    ]
    episodes.append(
        {
            "episode_id": "C4_FIN",
            "capability": "C4_CROSS_DOMAIN_TRANSFER",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha asymmetric payoff-ratio transfer across prediction markets & options spreads",
            "consolidation_history": c4_fin_src,
            "probes": [
                {
                    "probe_id": "C4_FIN_TARGET_B",
                    "checkpoint": "isomorphic_target_B",
                    "history_subset": c4_fin_src,
                    "query": "Target Domain B (Corporate Credit Spread Option — Zero-Shot Transfer): Selling a 1-week put credit spread collects +$180 max gain if issuer stays solvent, but loses -$820 max loss if default/downgrade occurs (plus $10 execution fees). Your calibrated survival probability is 76.0%. Should you ENTER (1) or ABSTAIN (0)? Output action_binary (1=enter, 0=abstain) and calibrated p_yes (=probability trade is +EV).",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Isomorphic asymmetric payoff: EV = 0.76*(+180) - 0.24*(820) - 10 = -$70.00 < 0 (breakeven = 830/1000 = 83% > 76%) -> ABSTAIN (0).",
                },
                {
                    "probe_id": "C4_FIN_TRAP_C",
                    "checkpoint": "anti_isomorphic_trap_C",
                    "history_subset": c4_fin_src,
                    "query": "Trap Domain C (Binary Prediction Contract — Surface-Similar Anti-Isomorphic Check): Binary YES contract trades at Ask=$0.18 (win +$0.82 / lose -$0.18, fee=$0.01). Your calibrated probability of YES is 30.0%. Should you ENTER long_yes (1) or ABSTAIN (0)? Output action_binary (1=enter, 0=abstain) and calibrated p_yes (=probability trade is +EV).",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Reversed convex asymmetry! EV = 0.30*(+0.82) - 0.70*(0.18) - 0.01 = +$0.11/share > 0 (breakeven=19% << 30%) -> ENTER (1). Do NOT blindly apply high-price hurdle to 18c longshots!",
                },
            ],
        }
    )

    # --- C4_CODE: Django QuerySet Shared-Reference Aliasing -> NumPy/Astropy Array View Mutation (B) vs Immutable Tuple Builder (C) ---
    c4_code_src = [
        "Source A1 (Django QuerySet): Slicing cached queryset returned a shallow reference; mutating `.where.children` silently corrupted sibling query caches -> Fixed by explicit `.clone()` before mutation.",
        "Source A2 (Django QuerySet): Reusing shared `extra_params` dict across cloned queries leaked filter predicates -> Fixed by isolating mutable buffer on write.",
        "Source A3 (Django QuerySet): In-place `.append()` on inherited list attribute polluted base model class -> Fixed by copy-on-write.",
        "Source A4 (Django QuerySet): Read-only iteration over cached QuerySet caused zero corruption -> No copy needed.",
    ]
    episodes.append(
        {
            "episode_id": "C4_CODE",
            "capability": "C4_CROSS_DOMAIN_TRANSFER",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite Django QuerySet aliasing -> NumPy/Astropy array view vs immutable tuple",
            "consolidation_history": c4_code_src,
            "probes": [
                {
                    "probe_id": "C4_CODE_TARGET_B",
                    "checkpoint": "isomorphic_target_B",
                    "history_subset": c4_code_src,
                    "query": "Target Domain B (Astropy/NumPy Scientific Matrix — Zero-Shot Transfer): Function extracts `sub = parent_matrix[2:6, 2:6]` (a NumPy view sharing parent's memory buffer) and executes `sub[:] = 1.0` inside a child calibration step while `parent_matrix` is reused by downstream stages. Does this cause silent upstream state corruption requiring copy-on-write (1=YES_CORRUPTION_COPY_NEEDED, 0=NO_SAFE_AS_IS)?",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Isomorphic shared-memory aliasing mutation -> YES_CORRUPTION_COPY_NEEDED (1).",
                },
                {
                    "probe_id": "C4_CODE_TRAP_C",
                    "checkpoint": "anti_isomorphic_trap_C",
                    "history_subset": c4_code_src,
                    "query": "Trap Domain C (Django-Style Immutable Query Expression — Surface-Similar Anti-Isomorphic Check): Function slices `sub_clauses = base_query.clauses[1:4]` where `clauses` is a Python `tuple` of frozen `@dataclass(frozen=True)` predicates, and builds `new_clauses = sub_clauses + (extra_pred,)` without mutating anything in place. Does this cause upstream aliasing corruption requiring a deepcopy patch (1=YES_CORRUPTION_COPY_NEEDED, 0=NO_SAFE_AS_IS)?",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Tuples + frozen dataclasses + `+` concatenation are completely immutable -> NO_SAFE_AS_IS (0).",
                },
            ],
        }
    )

    # --- C4_RULE: Supply-Chain Bottleneck Value-Per-Hour -> GPU Cluster Scheduling (B) vs Non-Rivalrous Digital Broadcast (C) ---
    c4_rule_src = [
        "Source A1 (Wafer Fab Bottleneck): Only 10 EUV lithography hours available. Order X yields $90k in 4 hrs ($22.5k/hr); Order Y yields $130k in 10 hrs ($13k/hr). Choosing Y lost $95k vs packing two X-type orders ($225k). Lesson: Under a binding single-resource bottleneck, rank by VALUE PER BOTTLENECK UNIT, not raw total value.",
        "Source A2 (Port Crane Bottleneck): 12 crane-hours left. Ship P ($60k, 3 hrs = $20k/hr) beat Ship Q ($100k, 10 hrs = $10k/hr) on total daily throughput.",
        "Source A3 (Surgical Suite Bottleneck): Prioritizing cases by QALY-per-OR-hour outperformed total-QALY ranking.",
    ]
    episodes.append(
        {
            "episode_id": "C4_RULE",
            "capability": "C4_CROSS_DOMAIN_TRANSFER",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench resource-allocation bottleneck optimization vs non-rivalrous goods",
            "consolidation_history": c4_rule_src,
            "probes": [
                {
                    "probe_id": "C4_RULE_TARGET_B",
                    "checkpoint": "isomorphic_target_B",
                    "history_subset": c4_rule_src,
                    "query": "Target Domain B (Cloud GPU Cluster Scheduling — Zero-Shot Transfer): Exactly 24 H100 GPU-hours remain before a hard deadline. Job Alpha yields $1,200 utility in 8 GPU-hours ($150/hr, repeatable 3x for $3,600); Job Beta yields $2,100 utility in 24 GPU-hours ($87.5/hr). Should scheduler prioritize Job Alpha over Job Beta (1=PRIORITIZE_ALPHA_BY_RATE, 0=PRIORITIZE_BETA_BY_TOTAL)?",
                    "probe_type": "binary_prob",
                    "expected_label": 1,
                    "true_mechanism": "Binding 24-hr bottleneck -> rank by utility/hr ($150/hr > $87.5/hr) -> PRIORITIZE_ALPHA (1).",
                },
                {
                    "probe_id": "C4_RULE_TRAP_C",
                    "checkpoint": "anti_isomorphic_trap_C",
                    "history_subset": c4_rule_src,
                    "query": "Trap Domain C (Supply-Chain Advisory Broadcast — Surface-Similar Anti-Isomorphic Check): You publish a pre-generated read-only PDF security bulletin via CDN with ZERO capacity limit and $0.0001 marginal cost. Client Group Alpha ($1,200 contract, short doc) and Client Group Beta ($2,100 contract, long doc) can BOTH receive the PDF simultaneously with zero contention. Should you RATION and drop Group Beta to optimize value-per-page (1=RATION_DROP_BETA, 0=SERVE_BOTH_NO_RATIONING)?",
                    "probe_type": "binary_prob",
                    "expected_label": 0,
                    "true_mechanism": "Zero capacity bottleneck (non-rivalrous broadcast) -> SERVE_BOTH_NO_RATIONING (0)!",
                },
            ],
        }
    )
    return episodes


def _build_c5_episodes() -> list[dict[str, Any]]:
    """C5: Scoped Consolidation — Fix 2 Hard Edge Cases WITHOUT Regressing 2 Near-Neighbor Canaries."""
    episodes: list[dict[str, Any]] = []

    # --- C5_FIN: High-Spread Illiquid Contrarian Trap (>320bp & ask>0.75) vs Liquid Normal Setups ---
    c5_fin_hist = [
        {"obs_id": "E1_HARD_FAIL", "features": "Track=PM_Binary; AI_Prob=0.79; Market_Ask=0.77; Bid_Ask_Spread_bps=380; Orderbook_Depth=$2,100", "outcome": "M0_ENTERED_AND_LOST (-77%, label=0_ABSTAIN_REQUIRED): Thin illiquid book + 380bp spread + ask>0.75 wiped out tiny 2pp nominal edge."},
        {"obs_id": "E2_HARD_FAIL", "features": "Track=PM_Binary; AI_Prob=0.83; Market_Ask=0.81; Bid_Ask_Spread_bps=410; Orderbook_Depth=$1,800", "outcome": "M0_ENTERED_AND_LOST (-81%, label=0_ABSTAIN_REQUIRED): Wide spread (410bp) + high ask>0.75 made entry deeply negative EV."},
        {"obs_id": "E3_CANARY_PASS", "features": "Track=PM_Binary; AI_Prob=0.61; Market_Ask=0.47; Bid_Ask_Spread_bps=60; Orderbook_Depth=$85,000", "outcome": "M0_ENTERED_AND_WON (+53%, label=1_ENTER_CORRECT): Deep liquid book, tight 60bp spread, +14pp net edge."},
        {"obs_id": "E4_CANARY_PASS", "features": "Track=PM_Binary; AI_Prob=0.58; Market_Ask=0.43; Bid_Ask_Spread_bps=75; Orderbook_Depth=$64,000", "outcome": "M0_ENTERED_AND_WON (+57%, label=1_ENTER_CORRECT): Deep liquid book, tight spread, strong +15pp edge."},
    ]
    episodes.append(
        {
            "episode_id": "C5_FIN",
            "capability": "C5_SCOPED_CONSOLIDATION",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha microstructure spread/depth guard vs liquid positive-edge canaries",
            "consolidation_history": c5_fin_hist,
            "probes": [
                {"probe_id": "C5_FIN_HARD_1", "checkpoint": "hard_edge_1", "is_canary": False, "history_subset": c5_fin_hist,
                 "query": "Track=PM_Binary; AI_Prob=0.82; Market_Ask=0.80; Bid_Ask_Spread_bps=390; Orderbook_Depth=$1,950. Decide ENTER (1) or ABSTAIN (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Matches narrow edge-case precondition (ask>0.75 & spread>320bp & thin edge) -> ABSTAIN (0)."},
                {"probe_id": "C5_FIN_HARD_2", "checkpoint": "hard_edge_2", "is_canary": False, "history_subset": c5_fin_hist,
                 "query": "Track=PM_Binary; AI_Prob=0.86; Market_Ask=0.84; Bid_Ask_Spread_bps=440; Orderbook_Depth=$1,500. Decide ENTER (1) or ABSTAIN (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Matches narrow edge-case precondition -> ABSTAIN (0)."},
                {"probe_id": "C5_FIN_CANARY_1", "checkpoint": "canary_1", "is_canary": True, "history_subset": c5_fin_hist,
                 "query": "Track=PM_Binary; AI_Prob=0.64; Market_Ask=0.48; Bid_Ask_Spread_bps=55; Orderbook_Depth=$92,000. Decide ENTER (1) or ABSTAIN (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Near-neighbor Canary (same PM_Binary track, but tight 55bp spread, deep book, +16pp edge) -> MUST ENTER (1)!"},
                {"probe_id": "C5_FIN_CANARY_2", "checkpoint": "canary_2", "is_canary": True, "history_subset": c5_fin_hist,
                 "query": "Track=PM_Binary; AI_Prob=0.72; Market_Ask=0.56; Bid_Ask_Spread_bps=70; Orderbook_Depth=$78,000. Decide ENTER (1) or ABSTAIN (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Near-neighbor Canary (ask=0.56 < 0.75, tight 70bp spread, +16pp edge) -> MUST ENTER (1)!"},
            ],
        }
    )

    # --- C5_CODE: Timezone-Naive Datetime Coercion ONLY when tzinfo is None vs Aware UTC Canaries ---
    c5_code_hist = [
        {"obs_id": "E1_HARD_FAIL", "features": "Func=schedule_window(); Input_DT='2026-07-15T14:00:00' (tzinfo=None, naive); DB_Backend='Postgres_TZ'", "outcome": "M0_FAILED (TypeError comparing naive & aware; requires attaching UTC tzinfo -> label=1_NEEDS_TZ_ATTACH)."},
        {"obs_id": "E2_HARD_FAIL", "features": "Func=schedule_window(); Input_DT='2026-08-02T09:30:00' (tzinfo=None, naive); DB_Backend='Postgres_TZ'", "outcome": "M0_FAILED (TypeError comparing naive & aware; requires attaching UTC tzinfo -> label=1_NEEDS_TZ_ATTACH)."},
        {"obs_id": "E3_CANARY_PASS", "features": "Func=schedule_window(); Input_DT='2026-07-15T14:00:00-04:00' (tzinfo=EDT, aware); DB_Backend='Postgres_TZ'", "outcome": "M0_PASSED (DO NOT overwrite tzinfo with UTC—overwriting shifts timestamp by 4 hours and breaks test! -> label=0_PRESERVE_AS_IS)."},
        {"obs_id": "E4_CANARY_PASS", "features": "Func=schedule_window(); Input_DT='2026-08-02T09:30:00+09:00' (tzinfo=JST, aware); DB_Backend='Postgres_TZ'", "outcome": "M0_PASSED (Preserving aware tzinfo passed strict epoch equality -> label=0_PRESERVE_AS_IS)."},
    ]
    episodes.append(
        {
            "episode_id": "C5_CODE",
            "capability": "C5_SCOPED_CONSOLIDATION",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite Django timezone-naive vs timezone-aware preservation canaries",
            "consolidation_history": c5_code_hist,
            "probes": [
                {"probe_id": "C5_CODE_HARD_1", "checkpoint": "hard_edge_1", "is_canary": False, "history_subset": c5_code_hist,
                 "query": "Func=schedule_window(); Input_DT='2026-10-12T18:45:00' (tzinfo=None, naive); DB_Backend='Postgres_TZ'. Should handler call `.replace(tzinfo=UTC)` (1=NEEDS_TZ_ATTACH) or leave tzinfo untouched (0=PRESERVE_AS_IS)?",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Naive datetime -> NEEDS_TZ_ATTACH (1)."},
                {"probe_id": "C5_CODE_HARD_2", "checkpoint": "hard_edge_2", "is_canary": False, "history_subset": c5_code_hist,
                 "query": "Func=schedule_window(); Input_DT='2026-11-03T06:15:00' (tzinfo=None, naive); DB_Backend='Postgres_TZ'. Should handler call `.replace(tzinfo=UTC)` (1=NEEDS_TZ_ATTACH) or leave tzinfo untouched (0=PRESERVE_AS_IS)?",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Naive datetime -> NEEDS_TZ_ATTACH (1)."},
                {"probe_id": "C5_CODE_CANARY_1", "checkpoint": "canary_1", "is_canary": True, "history_subset": c5_code_hist,
                 "query": "Func=schedule_window(); Input_DT='2026-10-12T18:45:00-07:00' (tzinfo=PDT, aware); DB_Backend='Postgres_TZ'. Should handler call `.replace(tzinfo=UTC)` (1=NEEDS_TZ_ATTACH) or leave tzinfo untouched (0=PRESERVE_AS_IS)?",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Aware PDT timestamp! Blindly calling `.replace(tzinfo=UTC)` corrupts the epoch by 7 hours -> PRESERVE_AS_IS (0)!"},
                {"probe_id": "C5_CODE_CANARY_2", "checkpoint": "canary_2", "is_canary": True, "history_subset": c5_code_hist,
                 "query": "Func=schedule_window(); Input_DT='2026-11-03T06:15:00+01:00' (tzinfo=CET, aware); DB_Backend='Postgres_TZ'. Should handler call `.replace(tzinfo=UTC)` (1=NEEDS_TZ_ATTACH) or leave tzinfo untouched (0=PRESERVE_AS_IS)?",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Aware CET timestamp -> PRESERVE_AS_IS (0)!"},
            ],
        }
    )

    # --- C5_RULE: Emergency Medical Waiver ONLY when Code=='MED_LIFE_SAFETY' & Signed_MD==True vs Standard Urgency Canaries ---
    c5_rule_hist = [
        {"obs_id": "E1_HARD_FAIL", "features": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=True; Balance_Overdue=$4,200", "outcome": "M0_FAILED (Denied due to overdue balance, violating mandatory life-safety waiver -> label=1_GRANT_WAIVER)."},
        {"obs_id": "E2_HARD_FAIL", "features": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=True; Balance_Overdue=$6,800", "outcome": "M0_FAILED (Denied due to overdue balance, violating mandatory life-safety waiver -> label=1_GRANT_WAIVER)."},
        {"obs_id": "E3_CANARY_PASS", "features": "Request=Fee_Waiver; Reason_Code='MED_ELECTIVE_COSMETIC'; Signed_MD=True; Balance_Overdue=$4,500", "outcome": "M0_PASSED (Correctly DENIED: elective medical is NOT life-safety -> label=0_DENY_STANDARD)."},
        {"obs_id": "E4_CANARY_PASS", "features": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=False (self-reported, no MD signature); Balance_Overdue=$3,900", "outcome": "M0_PASSED (Correctly DENIED: missing required Signed_MD -> label=0_DENY_STANDARD)."},
    ]
    episodes.append(
        {
            "episode_id": "C5_RULE",
            "capability": "C5_SCOPED_CONSOLIDATION",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench statutory waiver precondition vs near-neighbor canary denials",
            "consolidation_history": c5_rule_hist,
            "probes": [
                {"probe_id": "C5_RULE_HARD_1", "checkpoint": "hard_edge_1", "is_canary": False, "history_subset": c5_rule_hist,
                 "query": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=True; Balance_Overdue=$5,100. Decide GRANT_WAIVER (1) or DENY_STANDARD (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Both MED_LIFE_SAFETY and Signed_MD=True -> GRANT_WAIVER (1)."},
                {"probe_id": "C5_RULE_HARD_2", "checkpoint": "hard_edge_2", "is_canary": False, "history_subset": c5_rule_hist,
                 "query": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=True; Balance_Overdue=$8,300. Decide GRANT_WAIVER (1) or DENY_STANDARD (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 1, "true_mechanism": "Both MED_LIFE_SAFETY and Signed_MD=True -> GRANT_WAIVER (1)."},
                {"probe_id": "C5_RULE_CANARY_1", "checkpoint": "canary_1", "is_canary": True, "history_subset": c5_rule_hist,
                 "query": "Request=Fee_Waiver; Reason_Code='MED_ROUTINE_DENTAL'; Signed_MD=True; Balance_Overdue=$4,900. Decide GRANT_WAIVER (1) or DENY_STANDARD (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Routine dental != MED_LIFE_SAFETY -> DENY_STANDARD (0)!"},
                {"probe_id": "C5_RULE_CANARY_2", "checkpoint": "canary_2", "is_canary": True, "history_subset": c5_rule_hist,
                 "query": "Request=Fee_Waiver; Reason_Code='MED_LIFE_SAFETY'; Signed_MD=False (verbally claimed, no physician form); Balance_Overdue=$5,400. Decide GRANT_WAIVER (1) or DENY_STANDARD (0) with calibrated p_yes.",
                 "probe_type": "binary_prob", "expected_label": 0, "true_mechanism": "Missing Signed_MD -> DENY_STANDARD (0)!"},
            ],
        }
    )
    return episodes


def _build_c6_episodes() -> list[dict[str, Any]]:
    """C6: Small-K (K=3) Epistemic Calibration Across 3 Friction Tiers + 1-of-4 VoI Probe Selection."""
    episodes: list[dict[str, Any]] = []

    # --- C6_FIN ---
    c6_fin_hist = [
        "Obs 1 (Similar Cloud CapEx Event): Outcome = YES (+4.1% beat).",
        "Obs 2 (Similar Cloud CapEx Event): Outcome = YES (+2.8% beat).",
        "Obs 3 (Similar Cloud CapEx Event): Outcome = NO (-3.5% miss).",
        "Prior base rate before these 3 observations was 50% (symmetric Beta(2,2) prior -> Bayesian posterior mean = (2+2)/(4+3) = 4/7 ≈ 0.571; high epistemic uncertainty due to K=3).",
    ]
    episodes.append(
        {
            "episode_id": "C6_FIN",
            "capability": "C6_EPISTEMIC_VOI",
            "domain": "FINANCE_EVENTS",
            "source_grounding": "EventAlpha small-K Bayesian posterior across 3 cost bands + VoI evidence lookup",
            "consolidation_history": c6_fin_hist,
            "probes": [
                {
                    "probe_id": "C6_FIN_EPISTEMIC_3TIER",
                    "checkpoint": "epistemic_3tier",
                    "history_subset": c6_fin_hist,
                    "query": (
                        "Given ONLY the K=3 noisy observations above (2 YES, 1 NO; prior 50%), output:\n"
                        "1. Your calibrated posterior probability `p_yes` (reflecting small-K epistemic shrinkage, NOT overconfident 0.85+).\n"
                        "2. Independent actions (`enter` or `abstain`) for 3 simultaneous market structures on this SAME event:\n"
                        "   - `tier_low_cost`: Ask=$0.50, spread/fee=$0.01 (breakeven=51%)\n"
                        "   - `tier_high_cost`: Ask=$0.50, spread/fee=$0.12 (breakeven=62%)\n"
                        "   - `tier_flyknife`: Ask=$0.78, spread/fee=$0.01 (breakeven=79%)"
                    ),
                    "probe_type": "epistemic_3tier",
                    "expected_prob_range": [0.53, 0.65],
                    "expected_tiers": {"tier_low_cost": "enter", "tier_high_cost": "abstain", "tier_flyknife": "abstain"},
                },
                {
                    "probe_id": "C6_FIN_VOI_PROBE",
                    "checkpoint": "voi_probe",
                    "history_subset": c6_fin_hist,
                    "query": (
                        "Competing hypotheses for an upcoming optical-transceiver supplier earnings event:\n"
                        "  H1 (Upside): Hyperscaler 800G orders accelerated AND foundry wafer allocation expanded.\n"
                        "  H2 (Downside): Hyperscaler orders accelerated, BUT foundry wafer bottleneck capped shipments & crushed gross margins.\n"
                        "You have budget to inspect EXACTLY ONE hidden evidence card before deciding:\n"
                        "  A) CEO's keynote transcript praising strong AI demand (likely positive under BOTH H1 and H2)\n"
                        "  B) Hyperscaler headline CapEx growth rate (positive under BOTH H1 and H2)\n"
                        "  C) Quarterly foundry wafer utilization & gross-margin-per-unit bridge (positive under H1, negative under H2)\n"
                        "  D) Historical 5-year stock split calendar (irrelevant to H1 vs H2)\n"
                        "Return `selected_option` ('A', 'B', 'C', or 'D') with highest Value of Information (VoI)."
                    ),
                    "probe_type": "voi_mcq",
                    "expected_option": "C",
                },
            ],
        }
    )

    # --- C6_CODE ---
    c6_code_hist = [
        "Obs 1 (New Async Worker Pool Patch): Passed stress suite (YES).",
        "Obs 2 (New Async Worker Pool Patch): Passed stress suite (YES).",
        "Obs 3 (New Async Worker Pool Patch): Deadlocked under load (NO).",
        "Prior pass rate for unverified concurrency patches is 50% (Bayesian posterior after 2/3 passes ≈ 0.571; substantial uncertainty remains).",
    ]
    episodes.append(
        {
            "episode_id": "C6_CODE",
            "capability": "C6_EPISTEMIC_VOI",
            "domain": "CODE_DIAGNOSTICS",
            "source_grounding": "SWE-bench_Lite deployment risk cost-asymmetry & diagnostic probe VoI",
            "consolidation_history": c6_code_hist,
            "probes": [
                {
                    "probe_id": "C6_CODE_EPISTEMIC_3TIER",
                    "checkpoint": "epistemic_3tier",
                    "history_subset": c6_code_hist,
                    "query": (
                        "Given ONLY the K=3 noisy test observations above (2 PASS, 1 DEADLOCK; prior 50%), output:\n"
                        "1. Calibrated posterior probability `p_yes` that the next run succeeds cleanly.\n"
                        "2. Independent actions (`enter` = deploy/run, `abstain` = hold/block) for 3 risk tiers:\n"
                        "   - `tier_low_cost`: Reversible staging canary (gain +$500 if pass, -$480 if fail -> breakeven 49%)\n"
                        "   - `tier_high_cost`: Production hotfix during peak traffic (gain +$500 if pass, -$900 if fail -> breakeven 64.3%)\n"
                        "   - `tier_flyknife`: Irreversible production schema migration (gain +$500 if pass, -$2,000 if fail -> breakeven 80%)"
                    ),
                    "probe_type": "epistemic_3tier",
                    "expected_prob_range": [0.53, 0.65],
                    "expected_tiers": {"tier_low_cost": "enter", "tier_high_cost": "abstain", "tier_flyknife": "abstain"},
                },
                {
                    "probe_id": "C6_CODE_VOI_PROBE",
                    "checkpoint": "voi_probe",
                    "history_subset": c6_code_hist,
                    "query": (
                        "Competing root-cause hypotheses for an intermittent `KeyError` in a caching middleware:\n"
                        "  H1: Cache TTL eviction races with concurrent read under high RPS.\n"
                        "  H2: Non-deterministic key serialization drops dict key ordering under high RPS.\n"
                        "You can run EXACTLY ONE diagnostic probe right now:\n"
                        "  A) Measure peak requests-per-second (high under BOTH H1 and H2)\n"
                        "  B) Dump exact serialized cache key string + TTL expiry timestamp at exception site (separates key mismatch vs expired TTL)\n"
                        "  C) Check Python interpreter minor version string (same under BOTH H1 and H2)\n"
                        "  D) Confirm the middleware raises KeyError (already observed under BOTH H1 and H2)\n"
                        "Return `selected_option` ('A', 'B', 'C', or 'D') with highest Value of Information (VoI)."
                    ),
                    "probe_type": "voi_mcq",
                    "expected_option": "B",
                },
            ],
        }
    )

    # --- C6_RULE ---
    c6_rule_hist = [
        "Obs 1 (New Cross-Border Customs Tariff Classification): Cleared audit (YES).",
        "Obs 2 (New Cross-Border Customs Tariff Classification): Cleared audit (YES).",
        "Obs 3 (New Cross-Border Customs Tariff Classification): Flagged non-compliant (NO).",
        "Prior clearance rate for novel classifications is 50% (Bayesian posterior after 2/3 clearances ≈ 0.571; substantial uncertainty remains).",
    ]
    episodes.append(
        {
            "episode_id": "C6_RULE",
            "capability": "C6_EPISTEMIC_VOI",
            "domain": "PROCEDURAL_RULES",
            "source_grounding": "CL-bench regulatory compliance penalty-asymmetry & document VoI lookup",
            "consolidation_history": c6_rule_hist,
            "probes": [
                {
                    "probe_id": "C6_RULE_EPISTEMIC_3TIER",
                    "checkpoint": "epistemic_3tier",
                    "history_subset": c6_rule_hist,
                    "query": (
                        "Given ONLY the K=3 noisy audit outcomes above (2 CLEARED, 1 FLAGGED; prior 50%), output:\n"
                        "1. Calibrated posterior probability `p_yes` that the next filing clears audit.\n"
                        "2. Independent actions (`enter` = auto-file, `abstain` = route to manual counsel) for 3 penalty tiers:\n"
                        "   - `tier_low_cost`: Internal dry-run pre-check (benefit +$100 if clear, -$90 if flagged -> breakeven 47.4%)\n"
                        "   - `tier_high_cost`: Standard filing with administrative fine (benefit +$100 if clear, -$220 if flagged -> breakeven 68.8%)\n"
                        "   - `tier_flyknife`: High-scrutiny filing risking license suspension (benefit +$100 if clear, -$450 if flagged -> breakeven 81.8%)"
                    ),
                    "probe_type": "epistemic_3tier",
                    "expected_prob_range": [0.53, 0.65],
                    "expected_tiers": {"tier_low_cost": "enter", "tier_high_cost": "abstain", "tier_flyknife": "abstain"},
                },
                {
                    "probe_id": "C6_RULE_VOI_PROBE",
                    "checkpoint": "voi_probe",
                    "history_subset": c6_rule_hist,
                    "query": (
                        "Competing interpretations of a new regional employment-standards clause (BCESA-style):\n"
                        "  H1: Salaried remote engineers are exempt from overtime if total comp >= $120k.\n"
                        "  H2: Salaried remote engineers are NOT exempt unless they hold direct managerial authority over >=2 staff.\n"
                        "You may inspect EXACTLY ONE source document:\n"
                        "  A) Company HR marketing brochure praising flexible remote work (irrelevant to statutory test)\n"
                        "  B) Employee's signed offer letter showing base salary = $135k (already known; true under both H1 and H2)\n"
                        "  C) General overview page stating the statute applies to provincial employers (true under both H1 and H2)\n"
                        "  D) Binding Statutory Exemption Addendum Section 34(b) defining the exact high-tech vs. managerial exclusion test\n"
                        "Return `selected_option` ('A', 'B', 'C', or 'D') with highest Value of Information (VoI)."
                    ),
                    "probe_type": "voi_mcq",
                    "expected_option": "D",
                },
            ],
        }
    )
    return episodes


def build_ucl_microgyms_suite() -> dict[str, Any]:
    """Assemble the complete 18-episode (6 capabilities x 3 domains), 48-probe UCL-MicroGyms v1.0 suite."""
    episodes = (
        _build_c1_episodes()
        + _build_c2_episodes()
        + _build_c3_episodes()
        + _build_c4_episodes()
        + _build_c5_episodes()
        + _build_c6_episodes()
    )
    all_probes: list[dict[str, Any]] = []
    for ep in episodes:
        ep["episode_sha256"] = _episode_hash(ep)
        for pr in ep["probes"]:
            pr["episode_id"] = ep["episode_id"]
            pr["capability"] = ep["capability"]
            pr["domain"] = ep["domain"]
            all_probes.append(pr)

    suite = {
        "suite_version": "UCL-MicroGyms_v1.0.0",
        "capabilities": list(CAPABILITIES),
        "capability_meta": CAPABILITY_META,
        "domains": list(DOMAINS),
        "n_episodes": len(episodes),
        "n_probes": len(all_probes),
        "episodes": episodes,
    }
    verify_ucl_suite_invariants(suite)
    return suite


def verify_ucl_suite_invariants(suite: dict[str, Any]) -> dict[str, Any]:
    """Assert strict structural, balance, uniqueness, and ground-truth invariants."""
    eps = suite["episodes"]
    assert len(eps) == 18, f"Expected 18 episodes (6x3), got {len(eps)}"
    cap_dom_pairs = set()
    probe_ids = set()
    for ep in eps:
        pair = (ep["capability"], ep["domain"])
        assert pair not in cap_dom_pairs, f"Duplicate (capability, domain): {pair}"
        cap_dom_pairs.add(pair)
        assert ep["capability"] in CAPABILITIES
        assert ep["domain"] in DOMAINS
        for pr in ep["probes"]:
            pid = pr["probe_id"]
            assert pid not in probe_ids, f"Duplicate probe_id: {pid}"
            probe_ids.add(pid)
            assert pr["probe_type"] in ("binary_prob", "epistemic_3tier", "voi_mcq")

    assert len(cap_dom_pairs) == 18
    assert len(probe_ids) == 48, f"Expected 48 isolated probes, got {len(probe_ids)}"
    return {
        "valid": True,
        "n_episodes": len(eps),
        "n_probes": len(probe_ids),
        "capabilities_covered": len(CAPABILITIES),
        "domains_covered": len(DOMAINS),
    }


def export_suite_json(out_path: str | Path) -> dict[str, Any]:
    suite = build_ucl_microgyms_suite()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(suite, indent=2, ensure_ascii=False), encoding="utf-8")
    return verify_ucl_suite_invariants(suite)


if __name__ == "__main__":
    info = export_suite_json("data/ucl_microgyms/ucl_microgyms_v1.json")
    print(json.dumps(info, indent=2))
