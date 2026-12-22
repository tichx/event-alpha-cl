"""EventAlpha Real-PIT-100 (V2) — 100% Genuine Point-in-Time Financial Benchmark Package."""

from event_alpha.real_pit.compiler import KALSHI_C2_SPECS, compile_real_pit_benchmark
from event_alpha.real_pit.data_harvester import (
    MAX_LIVE_EPOCHAL_CALLS,
    MarketPanelStore,
    cached_epochal_fetch,
    cached_epochal_search,
    epochal_cache_key,
    extract_pit_kalshi_release,
    extract_pit_sec_fundamentals,
)
from event_alpha.real_pit.pit_verifier import (
    RPIT_TASK_FAMILIES,
    aggregate_pit_trials,
    check_zero_secret_leakage,
    evaluate_pit_trial,
    generate_naive_always_long_response,
    generate_rational_pit_baseline_response,
    grade_pit_outcome,
    load_pit_tasks,
    parse_pit_submission,
    run_pit_algebraic_checks,
    verify_pit_cot,
)
from event_alpha.real_pit.prompt_builder import build_pit_prompt
from event_alpha.real_pit.universe import (
    EX_ANTE_SECTOR_PEERS,
    ISSUER_ALIASES,
    get_issuer_alias,
    get_issuer_descriptor,
    get_issuer_label,
    relative_day_label,
    scan_equity_prompt_leaks,
    scrub_pit_text,
)

__all__ = [
    "EX_ANTE_SECTOR_PEERS",
    "ISSUER_ALIASES",
    "KALSHI_C2_SPECS",
    "MAX_LIVE_EPOCHAL_CALLS",
    "MarketPanelStore",
    "RPIT_TASK_FAMILIES",
    "aggregate_pit_trials",
    "build_pit_prompt",
    "cached_epochal_fetch",
    "cached_epochal_search",
    "check_zero_secret_leakage",
    "compile_real_pit_benchmark",
    "epochal_cache_key",
    "evaluate_pit_trial",
    "extract_pit_kalshi_release",
    "extract_pit_sec_fundamentals",
    "generate_naive_always_long_response",
    "generate_rational_pit_baseline_response",
    "get_issuer_alias",
    "get_issuer_descriptor",
    "get_issuer_label",
    "grade_pit_outcome",
    "load_pit_tasks",
    "parse_pit_submission",
    "relative_day_label",
    "run_pit_algebraic_checks",
    "scan_equity_prompt_leaks",
    "scrub_pit_text",
    "verify_pit_cot",
]
