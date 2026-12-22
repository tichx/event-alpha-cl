"""Anti-Leakage, Scale-Randomization, Memory-Probe, PIT Universe Audit & Verified-300 Compiler."""
from __future__ import annotations

from typing import Any

from .deidentify import (
    CASE_INSENSITIVE_FORBIDDEN_ENTITIES,
    CASE_SENSITIVE_TICKERS,
    DEFAULT_SALT,
    ISSUER_PROFILES,
    LAMBDA_EPS_BOUNDS,
    LAMBDA_REV_BOUNDS,
    RENDERING_MODES,
    SECTOR_CODE_MAP,
    compute_scale_multipliers,
    extract_dollar_tokens,
    render_all_four_modes,
    render_task_in_mode,
    transform_financial_spec,
    verify_entity_and_date_blindness,
    verify_zero_numeric_fingerprint,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_V0_PANEL_PATH": ("universe_audit", "DEFAULT_V0_PANEL_PATH"),
    "PIT_UNIVERSE_SELECTION_PROTOCOL": ("universe_audit", "PIT_UNIVERSE_SELECTION_PROTOCOL"),
    "PITIssuerSnapshot": ("universe_audit", "PITIssuerSnapshot"),
    "audit_panel_universe": ("universe_audit", "audit_panel_universe"),
    "select_pit_universe": ("universe_audit", "select_pit_universe"),
    "DEFAULT_OUT_DIR": ("verified_compiler", "DEFAULT_OUT_DIR"),
    "FIREWALL_DATE": ("verified_compiler", "FIREWALL_DATE"),
    "compile_verified_dataset": ("verified_compiler", "compile_verified_dataset"),
    "load_panel_pools": ("verified_compiler", "load_panel_pools"),
    "run_12_axiom_gate": ("verified_compiler", "run_12_axiom_gate"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(f".{mod_name}", __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CASE_INSENSITIVE_FORBIDDEN_ENTITIES",
    "CASE_SENSITIVE_TICKERS",
    "DEFAULT_OUT_DIR",
    "DEFAULT_SALT",
    "DEFAULT_V0_PANEL_PATH",
    "FIREWALL_DATE",
    "ISSUER_PROFILES",
    "LAMBDA_EPS_BOUNDS",
    "LAMBDA_REV_BOUNDS",
    "PITIssuerSnapshot",
    "PIT_UNIVERSE_SELECTION_PROTOCOL",
    "RENDERING_MODES",
    "SECTOR_CODE_MAP",
    "audit_panel_universe",
    "compile_verified_dataset",
    "compute_scale_multipliers",
    "extract_dollar_tokens",
    "load_panel_pools",
    "render_all_four_modes",
    "render_task_in_mode",
    "run_12_axiom_gate",
    "select_pit_universe",
    "transform_financial_spec",
    "verify_entity_and_date_blindness",
    "verify_zero_numeric_fingerprint",
]
