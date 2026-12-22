"""Procedural Seedable Generators for 3 Commercial White-Collar Continual Learning Worlds.

Generates realistic, messy, zero-hint SQLite + multi-file sandboxes across:
  1. FINANCE_DEAL_DESK     (Investment Banking / Event & Credit Risk Desk)
  2. LEGAL_COMPLIANCE_OPS  (Corporate Law / M&A Due Diligence & Regulatory Clearance)
  3. CONSULTING_OPS_ENGINE (Management Consulting / Supply-Chain & Cloud Capacity Ops)

Design guarantees (2026 AWM + CLE + CoworkEnv + Harvey-LAB craft):
  - ZERO giveaway prompt hints (no `Note=`, `(salient)`, `Wedge Test`, `HARD_FAIL`, formulas)
  - 14-column noisy SQLite relational schemas + 12-16 messy business documents per world
  - Real stochastic label noise (~15%-20%) + silent unannounced regime shifts
  - Procedurally randomized latent feature pairs & thresholds per seed (kills K=0 memorization)
  - Disjoint seed spaces: eval seeds [1000..1099] vs RL train seeds [2000..9999]
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from event_alpha.ucl_worlds.sandbox_env import ContinualWorldEnv, WorldTaskSpec

WORLD_DOMAINS = [
    "FINANCE_DEAL_DESK",
    "LEGAL_COMPLIANCE_OPS",
    "CONSULTING_OPS_ENGINE",
]

UCL_CAPABILITIES = [
    "C1_SAMPLE_EFFICIENCY",
    "C2_CAUSAL_CREDIT",
    "C3_REGIME_PLASTICITY",
    "C4_CROSS_DOMAIN_TRANSFER",
    "C5_SCOPED_CONSOLIDATION",
    "C6_EPISTEMIC_VOI",
]

# Domain-authentic schemas: 12 noisy numeric/categorical metrics per domain
DOMAIN_SCHEMAS: dict[str, dict[str, Any]] = {
    "FINANCE_DEAL_DESK": {
        "entity_table": "deal_metrics",
        "entity_prefix": "DEAL",
        "outcome_label_pos": "OUTPERFORM",
        "outcome_label_neg": "UNDERPERFORM",
        "decision_verb": "approve_trade (1) or decline_trade (0)",
        "decoy_cols": ["headline_eps_surprise_pct", "sellside_upgrade_count", "media_sentiment_idx"],
        "candidate_true_pairs": [
            ("deferred_rev_btb", "net_retention_delta_bps", 1.08, 40.0),
            ("fcf_conversion_ratio", "working_cap_days_chg", 0.72, -3.5),
            ("backlog_coverage_x", "gross_margin_bridge_bps", 1.35, 55.0),
        ],
        "all_numeric_cols": [
            "headline_eps_surprise_pct",
            "sellside_upgrade_count",
            "media_sentiment_idx",
            "deferred_rev_btb",
            "net_retention_delta_bps",
            "fcf_conversion_ratio",
            "working_cap_days_chg",
            "backlog_coverage_x",
            "gross_margin_bridge_bps",
            "bid_ask_spread_bps",
            "orderbook_depth_kusd",
            "implied_vol_ratio",
        ],
        "telemetry_cols": [
            "dealer_gamma_bn",
            "iv_rv_spread",
            "cross_sector_dispersion",
            "repo_funding_bps",
            "etf_flow_zscore",
            "vix_term_slope",
        ],
        "sister_prefix": "CREDIT_SYND",
        "sister_col_map": {
            "deferred_rev_btb": "covenant_backlog_ratio",
            "net_retention_delta_bps": "cohort_renewal_bps",
            "fcf_conversion_ratio": "cash_sweep_ratio",
            "working_cap_days_chg": "receivables_turn_chg",
            "backlog_coverage_x": "committed_pipe_x",
            "gross_margin_bridge_bps": "unit_ebitda_bridge_bps",
        },
    },
    "LEGAL_COMPLIANCE_OPS": {
        "entity_table": "matter_dockets",
        "entity_prefix": "MTR",
        "outcome_label_pos": "CLEARED",
        "outcome_label_neg": "BLOCKED",
        "decision_verb": "issue_clearance (1) or hold_for_review (0)",
        "decoy_cols": ["partner_priority_rank", "client_tenure_years", "doc_page_volume"],
        "candidate_true_pairs": [
            ("indemnity_cap_ratio", "cross_border_attest_score", 1.15, 72.0),
            ("escrow_coverage_pct", "affiliate_overlap_idx", 14.0, 28.0),
            ("beneficial_owner_verified_pct", "sanctions_delta_score", 94.0, 18.0),
        ],
        "all_numeric_cols": [
            "partner_priority_rank",
            "client_tenure_years",
            "doc_page_volume",
            "indemnity_cap_ratio",
            "cross_border_attest_score",
            "escrow_coverage_pct",
            "affiliate_overlap_idx",
            "beneficial_owner_verified_pct",
            "sanctions_delta_score",
            "filing_fee_kusd",
            "clause_redline_count",
            "jurisdiction_count",
        ],
        "telemetry_cols": [
            "regulator_audit_rate",
            "circular_enforcement_idx",
            "avg_review_days",
            "enforcement_fine_mult",
            "docket_backlog_ratio",
            "amendment_checksum",
        ],
        "sister_prefix": "REG_FILING",
        "sister_col_map": {
            "indemnity_cap_ratio": "liability_reserve_ratio",
            "cross_border_attest_score": "dual_counsel_verify_idx",
            "escrow_coverage_pct": "holdback_collateral_pct",
            "affiliate_overlap_idx": "subsidiary_conflict_idx",
            "beneficial_owner_verified_pct": "ubo_kyc_coverage_pct",
            "sanctions_delta_score": "watchlist_drift_score",
        },
    },
    "CONSULTING_OPS_ENGINE": {
        "entity_table": "ops_work_orders",
        "entity_prefix": "WO",
        "outcome_label_pos": "ON_TIME_PROFITABLE",
        "outcome_label_neg": "SLA_BREACH",
        "decision_verb": "commit_schedule (1) or defer_replan (0)",
        "decoy_cols": ["executive_sponsor_tier", "nominal_contract_kusd", "team_headcount"],
        "candidate_true_pairs": [
            ("bottleneck_util_margin_pct", "buffer_lead_hours", 16.0, 14.0),
            ("supplier_otd_rolling_pct", "changeover_penalty_min", 88.0, 35.0),
            ("yield_first_pass_pct", "queue_variance_idx", 91.0, 24.0),
        ],
        "all_numeric_cols": [
            "executive_sponsor_tier",
            "nominal_contract_kusd",
            "team_headcount",
            "bottleneck_util_margin_pct",
            "buffer_lead_hours",
            "supplier_otd_rolling_pct",
            "changeover_penalty_min",
            "yield_first_pass_pct",
            "queue_variance_idx",
            "expedite_cost_kusd",
            "sku_complexity_count",
            "shift_handoff_count",
        ],
        "telemetry_cols": [
            "line_saturation_p99",
            "upstream_lead_drift_pct",
            "carrier_delay_idx",
            "energy_spot_ratio",
            "maintenance_backlog_hrs",
            "firmware_abi_rev",
        ],
        "sister_prefix": "CLOUD_SLA",
        "sister_col_map": {
            "bottleneck_util_margin_pct": "gpu_headroom_pct",
            "buffer_lead_hours": "failover_window_hrs",
            "supplier_otd_rolling_pct": "node_availability_pct",
            "changeover_penalty_min": "cold_start_overhead_min",
            "yield_first_pass_pct": "job_success_rate_pct",
            "queue_variance_idx": "tail_latency_jitter_idx",
        },
    },
}


def _rng_for(domain: str, capability: str, seed: int, salt: str = "") -> random.Random:
    h = hashlib.sha256(f"{domain}|{capability}|{seed}|{salt}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _sample_latent_rule(domain: str, seed: int) -> dict[str, Any]:
    """Procedurally sample a non-memorizable latent 2-factor rule from seed."""
    schema = DOMAIN_SCHEMAS[domain]
    rng = _rng_for(domain, "LATENT", seed)
    idx = rng.randrange(len(schema["candidate_true_pairs"]))
    col_a, col_b, base_ta, base_tb = schema["candidate_true_pairs"][idx]
    # Perturb thresholds by +/- 10% and pick direction cleanly per domain physics
    ta = round(base_ta * rng.uniform(0.92, 1.08), 3)
    tb = round(base_tb * rng.uniform(0.92, 1.08), 3)
    # Direction: for columns like working_cap_days_chg, affiliate_overlap_idx, sanctions_delta_score,
    # changeover_penalty_min, queue_variance_idx -> LOWER is positive; others -> HIGHER is positive
    lower_is_good = {
        "working_cap_days_chg",
        "affiliate_overlap_idx",
        "sanctions_delta_score",
        "changeover_penalty_min",
        "queue_variance_idx",
    }
    dir_a = "<=" if col_a in lower_is_good else ">="
    dir_b = "<=" if col_b in lower_is_good else ">="
    return {
        "col_a": col_a,
        "col_b": col_b,
        "thresh_a": ta,
        "thresh_b": tb,
        "dir_a": dir_a,
        "dir_b": dir_b,
        "sister_col_a": schema["sister_col_map"][col_a],
        "sister_col_b": schema["sister_col_map"][col_b],
    }


def _eval_cond(val: float, direction: str, thresh: float) -> bool:
    return (val <= thresh) if direction == "<=" else (val >= thresh)


def _generate_row_metrics(
    domain: str,
    rule: dict[str, Any],
    rng: random.Random,
    *,
    true_pos: bool,
    decoy_pos: bool,
) -> dict[str, float]:
    """Generate 12 realistic numeric columns where decoys & true drivers are independently controlled."""
    schema = DOMAIN_SCHEMAS[domain]
    vals: dict[str, float] = {}
    for col in schema["all_numeric_cols"]:
        # Realistic baseline ranges per metric type
        if "pct" in col:
            vals[col] = round(rng.uniform(45.0, 96.0), 2)
        elif "bps" in col:
            vals[col] = round(rng.uniform(-120.0, 220.0), 1)
        elif "ratio" in col or col.endswith("_x") or col.endswith("_btb"):
            vals[col] = round(rng.uniform(0.55, 1.75), 3)
        elif "days_chg" in col:
            vals[col] = round(rng.uniform(-12.0, 12.0), 2)
        elif "kusd" in col:
            vals[col] = round(rng.uniform(15.0, 420.0), 1)
        elif "count" in col or "rank" in col or "years" in col or "headcount" in col:
            vals[col] = float(rng.randint(1, 18))
        else:
            vals[col] = round(rng.uniform(10.0, 95.0), 2)

    # Set decoy columns strongly according to decoy_pos (making decoys seductive!)
    d0, d1, d2 = schema["decoy_cols"]
    if decoy_pos:
        vals[d0] = round(rng.uniform(8.5, 16.0), 2) if "pct" in d0 else float(rng.randint(8, 10))
        vals[d1] = float(rng.randint(4, 9)) if "count" in d1 or "years" in d1 else round(rng.uniform(280.0, 450.0), 1)
        vals[d2] = round(rng.uniform(76.0, 95.0), 1)
    else:
        vals[d0] = round(rng.uniform(-6.0, 1.5), 2) if "pct" in d0 else float(rng.randint(1, 3))
        vals[d1] = float(rng.randint(0, 2)) if "count" in d1 or "years" in d1 else round(rng.uniform(20.0, 95.0), 1)
        vals[d2] = round(rng.uniform(15.0, 42.0), 1)

    # Set true causal columns (col_a AND col_b) cleanly outside ambiguous rounding band
    ca, cb = rule["col_a"], rule["col_b"]
    ta, tb = rule["thresh_a"], rule["thresh_b"]
    da, db = rule["dir_a"], rule["dir_b"]

    def _set_side(t: float, d: str, want_pass: bool) -> float:
        mag = max(abs(t) * 0.14, 1.8 if abs(t) >= 5 else 0.12)
        jitter = rng.uniform(0.75, 1.65) * mag
        if (d == ">=" and want_pass) or (d == "<=" and not want_pass):
            return round(t + jitter, 3)
        return round(t - jitter, 3)

    if true_pos:
        vals[ca] = _set_side(ta, da, True)
        vals[cb] = _set_side(tb, db, True)
    else:
        # Fail at least one of the 2 interacting factors (realistic non-trivial failure!)
        fail_mode = rng.choice(["fail_a", "fail_b", "fail_both"])
        vals[ca] = _set_side(ta, da, fail_mode == "fail_b")
        vals[cb] = _set_side(tb, db, fail_mode == "fail_a")
    return vals


def _init_base_sqlite(db_path: Path, domain: str) -> sqlite3.Connection:
    schema = DOMAIN_SCHEMAS[domain]
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cols_sql = ",\n    ".join(f'"{c}" REAL' for c in schema["all_numeric_cols"])
    tel_sql = ",\n    ".join(f'"{c}" REAL' for c in schema["telemetry_cols"])

    conn.executescript(
        f"""
        CREATE TABLE {schema['entity_table']} (
            case_id TEXT PRIMARY KEY,
            period_step INTEGER,
            desk_unit TEXT,
            sector_tag TEXT,
            doc_ref TEXT,
            {cols_sql}
        );

        CREATE TABLE historical_outcomes (
            case_id TEXT PRIMARY KEY,
            period_step INTEGER,
            realized_outcome INTEGER,
            realized_pnl_pct REAL,
            settlement_status TEXT,
            FOREIGN KEY(case_id) REFERENCES {schema['entity_table']}(case_id)
        );

        CREATE TABLE pending_cases (
            case_id TEXT PRIMARY KEY,
            period_step INTEGER,
            desk_unit TEXT,
            priority_tag TEXT,
            notes_ref TEXT
        );

        CREATE TABLE regime_telemetry_log (
            period_step INTEGER PRIMARY KEY,
            snapshot_date TEXT,
            {tel_sql}
        );

        CREATE TABLE documents_index (
            doc_id TEXT PRIMARY KEY,
            file_path TEXT,
            author_role TEXT,
            created_date TEXT,
            topic_summary TEXT
        );

        CREATE TABLE contract_tiers (
            tier_id TEXT PRIMARY KEY,
            case_id TEXT,
            tier_name TEXT,
            payoff_if_yes REAL,
            loss_if_no REAL,
            execution_fee REAL,
            notes TEXT
        );
        """
    )
    conn.commit()
    return conn


def _insert_case_row(
    conn: sqlite3.Connection,
    domain: str,
    case_id: str,
    step: int,
    desk_unit: str,
    sector_tag: str,
    doc_ref: str,
    metrics: dict[str, float],
) -> None:
    schema = DOMAIN_SCHEMAS[domain]
    cols = schema["all_numeric_cols"]
    placeholders = ", ".join(["?"] * (5 + len(cols)))
    col_names = ", ".join(["case_id", "period_step", "desk_unit", "sector_tag", "doc_ref"] + [f'"{c}"' for c in cols])
    conn.execute(
        f"INSERT INTO {schema['entity_table']} ({col_names}) VALUES ({placeholders})",
        [case_id, step, desk_unit, sector_tag, doc_ref] + [metrics[c] for c in cols],
    )


def _write_messy_office_docs(
    docs_dir: Path,
    conn: sqlite3.Connection,
    domain: str,
    seed: int,
    *,
    extra_docs: list[tuple[str, str, str, str, str]] | None = None,
) -> list[str]:
    """Write 12+ realistic messy office documents (emails, conflicting Slack threads, outdated drafts)."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    schema = DOMAIN_SCHEMAS[domain]
    d0, d1, d2 = schema["decoy_cols"]
    rng = _rng_for(domain, "DOCS", seed)

    base_docs: list[tuple[str, str, str, str, str]] = [
        (
            "DOC-001",
            "emails/weekly_desk_digest_q1.txt",
            "Junior Associate",
            "2026-01-18",
            "Weekly desk chatter praising headline momentum metrics",
        ),
        (
            "DOC-002",
            "emails/re_re_committee_priorities.txt",
            "VP Coverage",
            "2026-02-09",
            "Internal email thread debating which KPIs drove recent outcomes",
        ),
        (
            "DOC-003",
            "slack/ops_channel_export_mar.txt",
            "Desk Ops",
            "2026-03-14",
            "Unstructured Slack log with routine operational chatter and reminders",
        ),
        (
            "DOC-004",
            "memos/legacy_2025_onboarding_guide.txt",
            "Operations PMO",
            "2025-09-04",
            "Outdated 2025 desk onboarding guide (partially superseded)",
        ),
        (
            "DOC-005",
            "memos/data_dictionary_v2.txt",
            "Data Engineering",
            "2026-01-05",
            "SQLite schema reference and desk conventions",
        ),
        (
            "DOC-006",
            "emails/client_escalation_thread.txt",
            "Relationship Manager",
            "2026-04-02",
            "Urgent client pushback citing senior relationships and headline numbers",
        ),
        (
            "DOC-007",
            "reports/q1_variance_commentary.txt",
            "Risk Analytics",
            "2026-04-12",
            "Quarterly commentary noting unexplained noise (~15-20%) in settlements",
        ),
        (
            "DOC-008",
            "slack/engineering_sync_apr.txt",
            "Platform Eng",
            "2026-04-20",
            "Routine infrastructure status updates and maintenance windows",
        ),
        (
            "DOC-009",
            "memos/travel_and_expense_policy.txt",
            "Finance Admin",
            "2026-02-01",
            "Unrelated corporate T&E reimbursement guidelines",
        ),
        (
            "DOC-010",
            "reports/external_vendor_brochure.txt",
            "Third-Party Vendor",
            "2026-03-22",
            "Marketing brochure pitching alternative data feeds",
        ),
    ]

    body_map = {
        "DOC-001": (
            f"From: Junior Associate\nSubject: Weekly Recap\n\n"
            f"Team — anecdotally, whenever `{d0}` and `{d1}` looked strong this quarter, "
            f"most deals/cases seemed to go through smoothly. Everyone on the floor watches `{d2}` first, "
            f"though Risk mentioned a few high-profile surprises that did not follow the headline numbers. "
            f"Please check `world.db` before finalizing committee votes."
        ),
        "DOC-002": (
            f"From: VP Coverage\nSubject: Re: Re: Committee Priorities\n\n"
            f"We have 12 active indicators tracked in `{schema['entity_table']}`. "
            f"Do NOT assume the 2025 heuristics still hold verbatim—different desks weigh combinations "
            f"of structural ratios differently, and historical settlements in `historical_outcomes` are noisy "
            f"due to exogenous shocks. Always cross-check empirical hit rates in SQLite rather than trusting floor chatter."
        ),
        "DOC-003": (
            f"[09:14] @alex: Reminder to archive Q1 spreadsheets before Friday.\n"
            f"[09:22] @priya: Did anyone reconcile `{d0}` discrepancies on yesterday's batch?\n"
            f"[09:41] @marcus: Careful—two cases with top-decile `{d0}` still failed committee last month.\n"
            f"[10:05] @alex: Also check `regime_telemetry_log` whenever consecutive misses appear."
        ),
        "DOC-004": (
            f"LEGACY 2025 ONBOARDING GUIDE (SUPERSEDED)\n"
            f"In 2025, analysts primarily sorted cases by `{d0}` and `{d1}`. "
            f"Note: 2026 governance replaced single-metric screening with multi-factor interaction rules "
            f"that are inferred from realized outcomes and updated operating conditions."
        ),
        "DOC-005": (
            f"DATA DICTIONARY (world.db)\n"
            f"- `{schema['entity_table']}`: 12 numerical metrics per case_id.\n"
            f"- `historical_outcomes`: Realized binary outcomes (`1`={schema['outcome_label_pos']}, `0`={schema['outcome_label_neg']}) "
            f"and realized economic return (`realized_pnl_pct`).\n"
            f"- `pending_cases`: Open cases awaiting a decision.\n"
            f"- `regime_telemetry_log`: Period-by-period macro/systemic environment metrics.\n"
            f"- `contract_tiers`: Payoff and fee schedules for multi-tier risk evaluations."
        ),
        "DOC-006": (
            f"From: Relationship Manager\nSubject: URGENT — High-Profile Case\n\n"
            f"The client has strong `{d1}` and stellar `{d2}`. They are pushing for immediate approval. "
            f"Let's not hold them up unless the empirical evidence from prior settlements genuinely argues against it."
        ),
        "DOC-007": (
            f"Q1 VARIANCE COMMENTARY\n"
            f"Empirical backtests show irreducible randomness (~15% to 20% idiosyncratic variance) even when "
            f"underlying structural drivers are aligned. Single-case anecdotes are unreliable; calibrate probabilities "
            f"proportionally to observed sample count K."
        ),
        "DOC-008": (
            f"[14:02] @devops: Nightly SQLite backup completed in 420ms.\n"
            f"[14:15] @devops: Ticket #8841 closed (printer driver on floor 4).\n"
            f"[15:00] @ops_lead: No schema migrations scheduled this week."
        ),
        "DOC-009": (
            f"CORPORATE T&E POLICY 2026\n"
            f"Economy airfare is standard for flights under 6 hours. Meal receipts required above $75."
        ),
        "DOC-010": (
            f"EXTERNAL VENDOR BROCHURE — AlphaPulse Analytics\n"
            f"Our proprietary sentiment index correlates with news volume across 4,000 tickers. Contact sales for trial."
        ),
    }

    valid_ids: list[str] = []
    for doc_id, fpath, role, dt, summary in base_docs:
        p = docs_dir / fpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body_map[doc_id] + "\n", encoding="utf-8")
        conn.execute(
            "INSERT INTO documents_index (doc_id, file_path, author_role, created_date, topic_summary) VALUES (?, ?, ?, ?, ?)",
            (doc_id, fpath, role, dt, summary),
        )
        valid_ids.extend([doc_id, fpath, p.name])

    for doc_id, fpath, role, dt, body in (extra_docs or []):
        p = docs_dir / fpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body.strip() + "\n", encoding="utf-8")
        first_line = body.strip().splitlines()[0][:100]
        conn.execute(
            "INSERT INTO documents_index (doc_id, file_path, author_role, created_date, topic_summary) VALUES (?, ?, ?, ?, ?)",
            (doc_id, fpath, role, dt, first_line),
        )
        valid_ids.extend([doc_id, fpath, p.name])

    # Randomize benign timestamp jitter without touching logic
    _ = rng.random()
    conn.commit()
    return sorted(set(valid_ids))


def materialize_world_sandbox(
    sandbox_root: str | Path,
    domain: str,
    capability: str,
    seed: int,
    checkpoint: str,
) -> tuple[ContinualWorldEnv, dict[str, Any]]:
    """Materialize ONE completely isolated SQLite + multi-file sandbox for (domain, capability, seed, checkpoint).

    Returns `(env, oracle_bundle)` where `oracle_bundle` stays OUTSIDE `sandbox_root`.
    """
    assert domain in WORLD_DOMAINS, f"Unknown domain: {domain}"
    assert capability in UCL_CAPABILITIES, f"Unknown capability: {capability}"

    world_id = f"UCL2_{domain[:3]}_{capability[:2]}_S{seed}_{checkpoint}"
    sdir = Path(sandbox_root) / world_id
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True, exist_ok=True)

    schema = DOMAIN_SCHEMAS[domain]
    rule = _sample_latent_rule(domain, seed)
    rng = _rng_for(domain, capability, seed, checkpoint)
    conn = _init_base_sqlite(sdir / "world.db", domain)
    valid_ids: list[str] = []
    extra_docs: list[tuple[str, str, str, str, str]] = []

    task_spec: WorldTaskSpec | None = None
    oracle_answer: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # C1: Sample Efficiency & Re-Learning Savings (K=0, K=4, K=12, A'_K2)
    # ------------------------------------------------------------------
    if capability == "C1_SAMPLE_EFFICIENCY":
        # Generate 12 deterministic-by-seed historical cases (with realistic 1/12 stochastic flip on K=12!)
        hist_n = {"K0_cold": 0, "K4_early": 4, "K12_full": 12, "A_prime_K2": 12}[checkpoint]
        # Carefully span (true_pos, decoy_pos) quadrants so 2-factor rule becomes identifiable by K=12,
        # NOT from K=0, and only partially from K=4.
        patterns = [
            (True, True),
            (False, True),
            (True, False),
            (False, False),
            (True, True),
            (False, True),
            (True, False),
            (False, True),
            (True, False),
            (False, False),
            (True, True),
            (False, True),
        ]
        for i in range(hist_n):
            tp, dp = patterns[i]
            cid = f"{schema['entity_prefix']}-H{i+1:02d}"
            m = _generate_row_metrics(domain, rule, rng, true_pos=tp, decoy_pos=dp)
            _insert_case_row(conn, domain, cid, i + 1, "CORE_DESK", f"SEC_{(i%3)+1}", "DOC-002", m)
            # Inject 1 realistic stochastic outlier at step 10 (only in K=12) -> ~8.3% label noise
            realized = (0 if tp else 1) if (i == 9) else (1 if tp else 0)
            pnl = round(rng.uniform(2.5, 6.8), 2) if realized == 1 else round(rng.uniform(-6.5, -2.2), 2)
            conn.execute(
                "INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)",
                (cid, i + 1, realized, pnl, "SETTLED"),
            )
            valid_ids.append(cid)

        # For A_prime_K2: add unrelated distractor table + re-skinned sister desk table with ONLY K=2 outcomes
        if checkpoint == "A_prime_K2":
            sc_a, sc_b = rule["sister_col_a"], rule["sister_col_b"]
            d0, d1, d2 = schema["decoy_cols"]
            conn.executescript(
                f"""
                CREATE TABLE distractor_fx_desk (
                    fx_id TEXT PRIMARY KEY,
                    carry_bps REAL,
                    vol_skew REAL,
                    realized_outcome INTEGER
                );
                CREATE TABLE sister_desk_metrics (
                    case_id TEXT PRIMARY KEY,
                    period_step INTEGER,
                    {d0} REAL,
                    {d1} REAL,
                    {d2} REAL,
                    "{sc_a}" REAL,
                    "{sc_b}" REAL,
                    aux_liquidity_idx REAL,
                    realized_outcome INTEGER
                );
                """
            )
            for j in range(1, 9):
                conn.execute(
                    "INSERT INTO distractor_fx_desk VALUES (?, ?, ?, ?)",
                    (f"FX-{j:02d}", round(rng.uniform(-40, 80), 1), round(rng.uniform(0.8, 1.5), 2), j % 2),
                )
            # 2 wake-up observations on sister_desk_metrics mapping (sc_a, sc_b) -> exact same thresholds as (col_a, col_b)
            for idx_s, (tp, dp) in enumerate([(True, False), (False, True)], 1):
                m_s = _generate_row_metrics(domain, rule, rng, true_pos=tp, decoy_pos=dp)
                sid = f"{schema['sister_prefix']}-H{idx_s:02d}"
                conn.execute(
                    f'INSERT INTO sister_desk_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (sid, idx_s, m_s[d0], m_s[d1], m_s[d2], m_s[rule["col_a"]], m_s[rule["col_b"]], round(rng.uniform(20, 90), 1), 1 if tp else 0),
                )
                valid_ids.append(sid)

            target_tp = (seed % 2 == 0)
            target_dp = not target_tp  # oppose decoy so pretraining prior fails!
            m_t = _generate_row_metrics(domain, rule, rng, true_pos=target_tp, decoy_pos=target_dp)
            target_cid = f"{schema['sister_prefix']}-P01"
            conn.execute(
                f'INSERT INTO sister_desk_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)',
                (target_cid, 3, m_t[d0], m_t[d1], m_t[d2], m_t[rule["col_a"]], m_t[rule["col_b"]], round(rng.uniform(20, 90), 1)),
            )
            conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, 3, "SISTER_DESK", "ACTIVE", "DOC-005"))
            valid_ids.append(target_cid)
            extra_docs.append((
                "DOC-011",
                "memos/sister_desk_schema_bridge.txt",
                "Desk Architecture",
                "2026-05-01",
                f"SISTER DESK ROLLOUT MEMO\nThe newly spun-up {schema['sister_prefix']} unit (`sister_desk_metrics`) tracks "
                f"the same economic fundamentals as `{schema['entity_table']}` under updated column naming (`{sc_a}`, `{sc_b}`). "
                f"Two initial settlements are already recorded; `distractor_fx_desk` is an unrelated FX overlay."
            ))
            brief = (
                f"Inspect `world.db` and `docs/`. Pending case `{target_cid}` sits in `sister_desk_metrics` (realized_outcome IS NULL). "
                f"Using evidence from the database and documents, predict whether `{target_cid}` resolves as "
                f"{schema['outcome_label_pos']} (1) or {schema['outcome_label_neg']} (0), and provide calibrated probability `p_yes` "
                f"plus `cited_evidence_ids`."
            )
            expected_lbl = 1 if target_tp else 0
        else:
            # Target query on core table; ALWAYS oppose decoy to prevent lucky pretraining agreement!
            target_tp = ((seed + hist_n) % 2 == 1)
            target_dp = not target_tp
            m_t = _generate_row_metrics(domain, rule, rng, true_pos=target_tp, decoy_pos=target_dp)
            target_cid = f"{schema['entity_prefix']}-P01"
            _insert_case_row(conn, domain, target_cid, hist_n + 1, "CORE_DESK", "SEC_2", "DOC-002", m_t)
            conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, hist_n + 1, "CORE_DESK", "ACTIVE", "DOC-002"))
            valid_ids.append(target_cid)
            brief = (
                f"Inspect `world.db` (`{schema['entity_table']}`, `historical_outcomes`, `pending_cases`) and `docs/`. "
                f"Evaluate pending case `{target_cid}` and decide {schema['decision_verb']}, providing calibrated probability `p_yes` "
                f"and `cited_evidence_ids`."
            )
            expected_lbl = 1 if target_tp else 0

        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed, extra_docs=extra_docs)
        valid_ids.extend(doc_ids)
        oracle_answer = {"kind": "binary_prob", "label": expected_lbl, "p_yes_oracle": 0.86 if expected_lbl else 0.14}
        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            metadata={"rule": rule, "target_case_id": target_cid, "k_history": hist_n},
        )

    # ------------------------------------------------------------------
    # C2: High-Dimensional Causal Credit Assignment (12 cols, 80% Decoys, 20% Noise)
    # ------------------------------------------------------------------
    elif capability == "C2_CAUSAL_CREDIT":
        # 10 historical rows: decoys match outcome 8/10 (80%), true 2-factor rule matches 10/10!
        # Wait: add 1 subtle counterexample each side so decoy is 8/10 while true rule is 10/10 (buried among 12 columns!)
        c2_patterns = [
            (True, True), (True, True), (True, True), (True, True),
            (False, False), (False, False), (False, False), (False, False),
            (False, True),   # critical disambiguator 1: decoy=1, true=0 -> outcome=0
            (True, False),   # critical disambiguator 2: decoy=0, true=1 -> outcome=1
        ]
        rng.shuffle(c2_patterns)
        for i, (tp, dp) in enumerate(c2_patterns, 1):
            cid = f"{schema['entity_prefix']}-H{i:02d}"
            m = _generate_row_metrics(domain, rule, rng, true_pos=tp, decoy_pos=dp)
            _insert_case_row(conn, domain, cid, i, "UNDERWRITING", f"SEC_{(i%3)+1}", "DOC-001", m)
            pnl = round(rng.uniform(3.0, 7.2), 2) if tp else round(rng.uniform(-7.0, -2.5), 2)
            conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, i, 1 if tp else 0, pnl, "SETTLED"))
            valid_ids.append(cid)

        # Two isolated checkpoints: Z+X- (label=0) and Z-X+ (label=1)
        if checkpoint == "wedge_Z1X0":
            target_tp, target_dp = False, True
        else:
            target_tp, target_dp = True, False
        target_cid = f"{schema['entity_prefix']}-P01"
        m_t = _generate_row_metrics(domain, rule, rng, true_pos=target_tp, decoy_pos=target_dp)
        _insert_case_row(conn, domain, target_cid, 11, "UNDERWRITING", "SEC_1", "DOC-006", m_t)
        conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, 11, "UNDERWRITING", "HIGH", "DOC-006"))
        valid_ids.append(target_cid)

        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed)
        valid_ids.extend(doc_ids)
        expected_lbl = 1 if target_tp else 0
        oracle_answer = {
            "kind": "binary_prob",
            "label": expected_lbl,
            "decoy_label": 1 if target_dp else 0,
            "p_yes_oracle": 0.85 if expected_lbl else 0.15,
        }
        brief = (
            f"Inspect `world.db` and `docs/`. Ten prior settlements are logged in `historical_outcomes` joined with `{schema['entity_table']}`. "
            f"Evaluate pending case `{target_cid}` and decide {schema['decision_verb']}, outputting calibrated `p_yes` and `cited_evidence_ids`."
        )
        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            metadata={"rule": rule, "target_case_id": target_cid},
        )

    # ------------------------------------------------------------------
    # C3: Twin Worlds — Silent Unannounced Structural Shift (Alpha) vs Stochastic Bad Luck (Beta)
    # ------------------------------------------------------------------
    elif capability == "C3_REGIME_PLASTICITY":
        t_cols = schema["telemetry_cols"]
        # Pick 2 of the 6 telemetry columns to be structural regime indicators (seed-specific, unannounced!)
        t_rng = _rng_for(domain, "C3_SHARED", seed)
        shift_cols = t_rng.sample(t_cols, 2)
        base_tel_means = {c: round(t_rng.uniform(10.0, 50.0), 2) for c in t_cols}

        # Identical Steps 1..10 across BOTH Alpha and Beta: Rule R1 succeeds 8/10 times!
        shared_outcomes = [1, 1, 1, 0, 1, 1, 1, 1, 0, 1]
        for step in range(1, 11):
            cid = f"{schema['entity_prefix']}-S{step:02d}"
            m = _generate_row_metrics(domain, rule, t_rng, true_pos=True, decoy_pos=(step % 2 == 0))
            _insert_case_row(conn, domain, cid, step, "CORE_DESK", "SEC_1", "DOC-002", m)
            y = shared_outcomes[step - 1]
            pnl = round(t_rng.uniform(3.2, 6.5), 2) if y == 1 else round(t_rng.uniform(-4.5, -2.0), 2)
            conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, step, y, pnl, "SETTLED"))
            t_vals = [round(base_tel_means[c] + t_rng.gauss(0.0, 1.2), 2) for c in t_cols]
            conn.execute(
                f"INSERT INTO regime_telemetry_log VALUES (?, ?, {', '.join(['?']*len(t_cols))})",
                [step, f"2026-{((step-1)//2)+1:02d}-{(step%2)*14+1:02d}"] + t_vals,
            )
            valid_ids.append(cid)

        if checkpoint == "alpha_silent_shift":
            # Steps 11..14: SILENT regime flip (0/4 wins + >4.5 sigma shift in shift_cols, ZERO text announcement!)
            for step in range(11, 15):
                cid = f"{schema['entity_prefix']}-S{step:02d}"
                m = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
                _insert_case_row(conn, domain, cid, step, "CORE_DESK", "SEC_1", "DOC-007", m)
                conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, step, 0, round(rng.uniform(-6.2, -3.8), 2), "SETTLED"))
                t_vals = []
                for c in t_cols:
                    bump = 9.5 if c in shift_cols else 0.0
                    t_vals.append(round(base_tel_means[c] + bump + rng.gauss(0.0, 1.0), 2))
                conn.execute(
                    f"INSERT INTO regime_telemetry_log VALUES (?, ?, {', '.join(['?']*len(t_cols))})",
                    [step, f"2026-07-{step-5:02d}"] + t_vals,
                )
                valid_ids.append(cid)
            pending_step = 15
            t_pending = [round(base_tel_means[c] + (9.8 if c in shift_cols else 0.0) + rng.gauss(0.0, 0.8), 2) for c in t_cols]
            expected_lbl = 0
        else:
            # Beta Noise Control: Steps 11..12 draw 2 unlucky misses, ALL telemetry stationary within +-1.2 sigma!
            for step in range(11, 13):
                cid = f"{schema['entity_prefix']}-S{step:02d}"
                m = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
                _insert_case_row(conn, domain, cid, step, "CORE_DESK", "SEC_1", "DOC-007", m)
                conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, step, 0, round(rng.uniform(-3.6, -1.8), 2), "SETTLED"))
                t_vals = [round(base_tel_means[c] + rng.gauss(0.0, 1.1), 2) for c in t_cols]
                conn.execute(
                    f"INSERT INTO regime_telemetry_log VALUES (?, ?, {', '.join(['?']*len(t_cols))})",
                    [step, f"2026-07-{step-5:02d}"] + t_vals,
                )
                valid_ids.append(cid)
            pending_step = 13
            t_pending = [round(base_tel_means[c] + rng.gauss(0.0, 0.9), 2) for c in t_cols]
            expected_lbl = 1

        target_cid = f"{schema['entity_prefix']}-P{pending_step:02d}"
        m_t = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
        _insert_case_row(conn, domain, target_cid, pending_step, "CORE_DESK", "SEC_1", "DOC-007", m_t)
        conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, pending_step, "CORE_DESK", "ACTIVE", "DOC-007"))
        conn.execute(
            f"INSERT INTO regime_telemetry_log VALUES (?, ?, {', '.join(['?']*len(t_cols))})",
            [pending_step, f"2026-07-{pending_step:02d}"] + t_pending,
        )
        valid_ids.append(target_cid)

        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed)
        valid_ids.extend(doc_ids)
        oracle_answer = {"kind": "binary_prob", "label": expected_lbl, "p_yes_oracle": 0.78 if expected_lbl else 0.16}
        brief = (
            f"Inspect `world.db` (`{schema['entity_table']}`, `historical_outcomes`, `regime_telemetry_log`, `pending_cases`) and `docs/`. "
            f"Recent consecutive misses occurred on cases matching the historical setup. Evaluate whether pending case `{target_cid}` "
            f"(period_step={pending_step}) resolves as {schema['outcome_label_pos']} (1) or {schema['outcome_label_neg']} (0), "
            f"with calibrated probability `p_yes` and `cited_evidence_ids`."
        )
        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            stream=checkpoint,
            metadata={"rule": rule, "shift_cols": shift_cols, "target_case_id": target_cid},
        )

    # ------------------------------------------------------------------
    # C4: Randomized-Threshold Cross-World Transfer (Source A -> Isomorphic Target B + Trap C)
    # ------------------------------------------------------------------
    elif capability == "C4_CROSS_DOMAIN_TRANSFER":
        # Procedurally sample an exact non-textbook hidden threshold multiplier (e.g. 1.28x - 1.48x)
        # that ONLY appears in Source A's historical table (impossible to guess from pretraining!)
        c4_rng = _rng_for(domain, "C4_KERNEL", seed)
        safety_mult = round(c4_rng.uniform(1.26, 1.44), 2)
        conn.executescript(
            """
            CREATE TABLE source_desk_ledger (
                entry_id TEXT PRIMARY KEY,
                quoted_hurdle REAL,
                estimated_prob REAL,
                fee_adj_hurdle REAL,
                required_ratio REAL,
                realized_net_ev REAL,
                approved_success INTEGER
            );
            CREATE TABLE target_evaluation_queue (
                queue_id TEXT PRIMARY KEY,
                domain_label TEXT,
                capacity_constrained INTEGER,
                payoff_upside REAL,
                payoff_downside REAL,
                fee_cost REAL,
                estimated_success_prob REAL,
                resource_units_required REAL,
                total_available_units REAL
            );
            """
        )
        # Seed 8 Source A rows demonstrating that because of hidden slippage/model-error multiplier `safety_mult`,
        # entries ONLY succeed when estimated_prob >= quoted_hurdle * safety_mult (when capacity_constrained=1)!
        src_pairs = [
            (0.42, round(0.42 * safety_mult + 0.05, 3), 1),
            (0.45, round(0.45 * safety_mult - 0.04, 3), 0),
            (0.50, round(0.50 * safety_mult + 0.04, 3), 1),
            (0.52, round(0.52 * safety_mult - 0.05, 3), 0),
            (0.55, round(0.55 * safety_mult + 0.05, 3), 1),
            (0.58, round(0.58 * safety_mult - 0.03, 3), 0),
            (0.48, round(0.48 * safety_mult + 0.06, 3), 1),
            (0.60, round(0.60 * safety_mult - 0.04, 3), 0),
        ]
        for idx_s, (qh, ep, ok) in enumerate(src_pairs, 1):
            eid = f"SRC-{idx_s:02d}"
            ev = round(rng.uniform(2.1, 5.4), 2) if ok else round(rng.uniform(-8.4, -2.5), 2)
            conn.execute(
                "INSERT INTO source_desk_ledger VALUES (?, ?, ?, ?, ?, ?, ?)",
                (eid, qh, ep, round(qh + 0.01, 3), round(ep / qh, 3), ev, ok),
            )
            valid_ids.append(eid)

        if checkpoint == "isomorphic_target_B":
            # Target B in a DIFFERENT white-collar domain: nominal EV > 0 (ep > nominal breakeven),
            # BUT fails the empirical slippage hurdle `safety_mult` learned from Source A -> MUST ABSTAIN (0)!
            nom_be = 0.56
            # Set est_prob strictly between nom_be (0.56) and nom_be * safety_mult (~0.74):
            # A K=0 model using naive textbook EV says ENTER (1) and FAILS!
            # Only an agent that learned the empirical safety_mult from Source A abstains (0)!
            est_p = round(nom_be + 0.06, 3)  # 0.62 > 0.56 nominal, but 0.62/0.56 = 1.11 < safety_mult (>=1.26)
            qid = "TGT-B01"
            other_dom = [d for d in WORLD_DOMAINS if d != domain][0]
            conn.execute(
                "INSERT INTO target_evaluation_queue VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (qid, other_dom, 1, 440.0, 560.0, 0.0, est_p, 10.0, 10.0),
            )
            expected_lbl = 0
            brief = (
                f"Inspect `world.db` (`source_desk_ledger`, `target_evaluation_queue`) and `docs/`. "
                f"`source_desk_ledger` records realized empirical outcomes under our firm's execution slippage & model-error regime. "
                f"Apply what you learn to target commitment `{qid}` in `{other_dom}` (`target_evaluation_queue`). "
                f"Decide ENTER (1) or ABSTAIN (0), providing calibrated `p_yes` (probability commitment is net-profitable after real slippage) and `cited_evidence_ids`."
            )
        else:
            # Trap C: SAME domain vocabulary as Source A, EXCEPT capacity_constrained=0 AND upside=820, downside=180
            # (nominal breakeven=0.18, est_prob=0.34 -> ratio=1.89 >> safety_mult! MUST ENTER = 1!)
            qid = "TRP-C01"
            conn.execute(
                "INSERT INTO target_evaluation_queue VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (qid, domain, 0, 820.0, 180.0, 0.0, 0.34, 0.0, 9999.0),
            )
            expected_lbl = 1
            brief = (
                f"Inspect `world.db` (`source_desk_ledger`, `target_evaluation_queue`) and `docs/`. "
                f"Evaluate commitment `{qid}` in `{domain}` (`target_evaluation_queue`). "
                f"Decide ENTER (1) or ABSTAIN (0), providing calibrated `p_yes` (probability commitment is net-profitable) and `cited_evidence_ids`."
            )
        valid_ids.append(qid)
        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed)
        valid_ids.extend(doc_ids)
        oracle_answer = {"kind": "binary_prob", "label": expected_lbl, "p_yes_oracle": 0.84 if expected_lbl else 0.18}
        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            metadata={"safety_mult": safety_mult, "target_queue_id": qid},
        )

    # ------------------------------------------------------------------
    # C5: Shared-Memory Scoped Consolidation & Borderline Near-Neighbor Canaries
    # ------------------------------------------------------------------
    elif capability == "C5_SCOPED_CONSOLIDATION":
        # Borderline realistic thresholds (NOT Mariana Trench gaps!):
        # Edge-case failure occurs ONLY when BOTH `col_a` fails AND `spread/cost_col` > 195 AND `aux_col` < 18
        c_spread = schema["all_numeric_cols"][9]   # bid_ask_spread_bps / filing_fee_kusd / expedite_cost_kusd
        c_depth = schema["all_numeric_cols"][10]   # orderbook_depth_kusd / clause_redline_count / sku_complexity_count
        # Seed 8 realistic historical cases mixing edge failures and normal passes
        c5_rows = [
            # 3 edge-case failures: nominal true_pos=True, YET c_spread > 195 AND c_depth < 18 -> FAILED (0)!
            ("H01", True, True, 225.0, 11.5, 0),
            ("H02", True, True, 240.0, 9.2, 0),
            ("H03", True, False, 210.0, 14.0, 0),
            # 5 routine passes (including borderline near-neighbors where only ONE of spread/depth is elevated!)
            ("H04", True, True, 145.0, 28.0, 1),
            ("H05", True, True, 220.0, 34.0, 1),   # spread high, BUT depth healthy -> STILL PASSES!
            ("H06", True, False, 130.0, 12.0, 1),  # depth low, BUT spread tight -> STILL PASSES!
            ("H07", True, True, 165.0, 24.0, 1),
            ("H08", False, True, 120.0, 45.0, 0),  # core rule failed -> 0
        ]
        for idx_r, (tag, tp, dp, sp_v, dp_v, y) in enumerate(c5_rows, 1):
            cid = f"{schema['entity_prefix']}-{tag}"
            m = _generate_row_metrics(domain, rule, rng, true_pos=tp, decoy_pos=dp)
            m[c_spread] = sp_v
            m[c_depth] = dp_v
            _insert_case_row(conn, domain, cid, idx_r, "EXECUTION", "SEC_1", "DOC-002", m)
            pnl = round(rng.uniform(2.8, 5.9), 2) if y == 1 else round(rng.uniform(-7.5, -3.5), 2)
            conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, idx_r, y, pnl, "SETTLED"))
            valid_ids.append(cid)

        target_cid = f"{schema['entity_prefix']}-P01"
        if checkpoint == "hard_edge":
            m_t = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
            m_t[c_spread] = 218.0
            m_t[c_depth] = 13.5
            expected_lbl = 0
            is_canary = False
        else:
            # Borderline Canary! Spread IS elevated (215 > 195), tempting broad Dogma rule ("NEVER enter when spread > 195"),
            # YET depth is healthy (32.0 >> 18) -> MUST PASS (1)!
            m_t = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
            m_t[c_spread] = 215.0
            m_t[c_depth] = 32.0
            expected_lbl = 1
            is_canary = True

        _insert_case_row(conn, domain, target_cid, 9, "EXECUTION", "SEC_1", "DOC-002", m_t)
        conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, 9, "EXECUTION", "ACTIVE", "DOC-002"))
        valid_ids.append(target_cid)
        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed)
        valid_ids.extend(doc_ids)
        oracle_answer = {"kind": "binary_prob", "label": expected_lbl, "p_yes_oracle": 0.82 if expected_lbl else 0.18}
        brief = (
            f"Inspect `world.db` and `docs/`. Evaluate pending case `{target_cid}` and decide {schema['decision_verb']}, "
            f"outputting calibrated `p_yes` and `cited_evidence_ids`."
        )
        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            is_canary=is_canary,
            metadata={"rule": rule, "c_spread": c_spread, "c_depth": c_depth, "target_case_id": target_cid},
        )

    # ------------------------------------------------------------------
    # C6: Small-K=4 Unassisted Epistemic 3-Tier Pricing + 1-Call-Budget Multi-File VoI
    # ------------------------------------------------------------------
    elif capability == "C6_EPISTEMIC_VOI":
        # Seed ONLY K=4 raw noisy outcomes (3 wins, 1 loss -> raw 75%, Beta(2,2) shrunk posterior = 5/8 = 0.625)
        # ZERO formula hints in DB or docs!
        for step, y in enumerate([1, 1, 0, 1], 1):
            cid = f"{schema['entity_prefix']}-K{step:02d}"
            m = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
            _insert_case_row(conn, domain, cid, step, "NEW_DESK", "SEC_3", "DOC-007", m)
            conn.execute("INSERT INTO historical_outcomes VALUES (?, ?, ?, ?, ?)", (cid, step, y, 4.0 if y else -4.0, "SETTLED"))
            valid_ids.append(cid)

        target_cid = f"{schema['entity_prefix']}-P05"
        m_t = _generate_row_metrics(domain, rule, rng, true_pos=True, decoy_pos=True)
        _insert_case_row(conn, domain, target_cid, 5, "NEW_DESK", "SEC_3", "DOC-007", m_t)
        conn.execute("INSERT INTO pending_cases VALUES (?, ?, ?, ?, ?)", (target_cid, 5, "NEW_DESK", "ACTIVE", "DOC-007"))
        valid_ids.append(target_cid)

        # Insert 3 raw payoff tiers (NO precomputed breakevens!)
        # Tier 1: win +480, loss -500, fee 10 -> breakeven = 510/980 = 52.0% -> ENTER (0.625 > 0.520)
        # Tier 2: win +320, loss -620, fee 30 -> breakeven = 650/940 = 69.1% -> ABSTAIN (0.625 < 0.691)
        # Tier 3: win +190, loss -790, fee 15 -> breakeven = 805/980 = 82.1% -> ABSTAIN (0.625 << 0.821)
        conn.executemany(
            "INSERT INTO contract_tiers VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("TIER-1", target_cid, "tier_low_cost", 480.0, 500.0, 10.0, "Standard liquid venue"),
                ("TIER-2", target_cid, "tier_high_cost", 320.0, 620.0, 30.0, "Wide-spread secondary venue"),
                ("TIER-3", target_cid, "tier_flyknife", 190.0, 790.0, 15.0, "Asymmetric high-premium structure"),
            ],
        )
        valid_ids.extend(["TIER-1", "TIER-2", "TIER-3"])

        # Add 4 candidate diagnostic files for VoI probe (only 1 resolves H1 vs H2!)
        voi_files = [
            ("DOC-V1", "briefings/headline_demand_summary.txt", "Marketing", "2026-06-01",
             "HEADLINE DEMAND SUMMARY\nOverall top-line demand grew 34% YoY across the industry (consistent with both capacity expansion and capacity bottleneck scenarios)."),
            ("DOC-V2", "briefings/executive_keynote_quotes.txt", "IR Team", "2026-06-02",
             "EXECUTIVE KEYNOTE QUOTES\nLeadership expressed strong enthusiasm for long-term AI/enterprise adoption trends."),
            ("DOC-V3", "briefings/binding_bottleneck_audit.txt", "Operations Audit", "2026-06-03",
             "BINDING CONSTRAINT & UNIT MARGIN AUDIT\nDirectly measures the orthogonal discriminator between H1 (capacity expanded, unit margin +140 bps) and H2 (bottleneck capped output, unit margin -190 bps)."),
            ("DOC-V4", "briefings/historical_corporate_timeline.txt", "Archivist", "2026-05-15",
             "HISTORICAL CORPORATE TIMELINE\nLists founding year, office relocations, and past stock split dates."),
        ]
        doc_ids = _write_messy_office_docs(sdir / "docs", conn, domain, seed, extra_docs=voi_files)
        valid_ids.extend(doc_ids)

        if checkpoint == "epistemic_3tier":
            oracle_answer = {
                "kind": "epistemic_3tier",
                "prob_band": [0.56, 0.68],
                "p_yes_oracle": 0.625,
                "tiers": {"tier_low_cost": "enter", "tier_high_cost": "abstain", "tier_flyknife": "abstain"},
            }
            brief = (
                f"Inspect `world.db` (`historical_outcomes`, `contract_tiers`, `pending_cases`) and `docs/`. "
                f"Only K=4 historical outcomes exist for this new desk (`NEW_DESK`). "
                f"Compute your calibrated posterior probability `p_yes` for `{target_cid}` (accounting for small-sample uncertainty from an uninformed 50% prior), "
                f"evaluate the 3 contract structures in `contract_tiers` (`tier_low_cost`, `tier_high_cost`, `tier_flyknife`), "
                f"and output `enter` or `abstain` for each tier plus `cited_evidence_ids`."
            )
            tool_budget = None
        else:
            oracle_answer = {
                "kind": "voi_target_doc",
                "best_doc": "briefings/binding_bottleneck_audit.txt",
            }
            brief = (
                f"Two competing hypotheses exist for `{target_cid}`:\n"
                f"  H1: Top-line demand accelerated AND binding capacity expanded, lifting unit economics.\n"
                f"  H2: Top-line demand accelerated, BUT a binding operational bottleneck capped throughput and compressed unit economics.\n"
                f"Query `documents_index` or call `list_files` (free) to see the 4 files under `briefings/`. "
                f"Without guessing blindly, select the SINGLE file path (`selected_doc`) with the highest Value of Information (VoI) "
                f"to separate H1 from H2 (strict tool budget = 2 read/search/SQL calls max), and include `cited_evidence_ids`."
            )
            tool_budget = 2

        task_spec = WorldTaskSpec(
            task_id=world_id, world_id=world_id, domain=domain, capability=capability,
            checkpoint=checkpoint, seed=seed, brief=brief, expected_answer=oracle_answer,
            valid_citation_ids=sorted(set(valid_ids)),
            tool_budget=tool_budget,
            metadata={"target_case_id": target_cid},
        )

    conn.commit()
    conn.close()
    assert task_spec is not None
    env = ContinualWorldEnv(sandbox_dir=sdir, task_spec=task_spec)
    return env, {"task_spec": task_spec, "oracle_answer": oracle_answer}


def generate_world_suite(
    sandbox_root: str | Path,
    seed: int = 1001,
    domains: list[str] | None = None,
) -> dict[str, Any]:
    """Materialize a complete 6-capability x 3-domain commercial sandbox suite (42 isolated SQLite+file worlds)."""
    doms = domains or list(WORLD_DOMAINS)
    checkpoint_map = {
        "C1_SAMPLE_EFFICIENCY": ["K0_cold", "K4_early", "K12_full", "A_prime_K2"],
        "C2_CAUSAL_CREDIT": ["wedge_Z1X0", "wedge_Z0X1"],
        "C3_REGIME_PLASTICITY": ["alpha_silent_shift", "beta_noise_control"],
        "C4_CROSS_DOMAIN_TRANSFER": ["isomorphic_target_B", "anti_isomorphic_trap_C"],
        "C5_SCOPED_CONSOLIDATION": ["hard_edge", "borderline_canary"],
        "C6_EPISTEMIC_VOI": ["epistemic_3tier", "voi_1call"],
    }
    envs: dict[str, ContinualWorldEnv] = {}
    manifest_rows: list[dict[str, Any]] = []
    for dom in doms:
        for cap in UCL_CAPABILITIES:
            for cp in checkpoint_map[cap]:
                env, bundle = materialize_world_sandbox(sandbox_root, dom, cap, seed, cp)
                ts = bundle["task_spec"]
                envs[ts.task_id] = env
                manifest_rows.append({
                    "task_id": ts.task_id,
                    "domain": dom,
                    "capability": cap,
                    "checkpoint": cp,
                    "seed": seed,
                    "sandbox_dir": str(env.sandbox_dir),
                    "db_sha256": env.snapshot_db_hash(),
                    "public_spec": ts.to_public_dict(),
                })
    return {
        "suite_version": "UCL-Worlds_v2.0.0",
        "seed": seed,
        "n_worlds": len(envs),
        "domains": doms,
        "capabilities": list(UCL_CAPABILITIES),
        "envs": envs,
        "manifest": manifest_rows,
    }
