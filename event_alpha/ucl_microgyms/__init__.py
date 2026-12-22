"""Universal Continual Learning Atomic Micro-Gyms (UCL-MicroGyms v1.0).

Measures 6 domain-general continual learning atomic capabilities (C1-C6) across
3 completely heterogeneous real-world domains:
  - FINANCE_EVENTS (grounded in EventAlpha real market/earnings data)
  - CODE_DIAGNOSTICS (grounded in SWE-bench_Lite real repository bug contracts)
  - PROCEDURAL_RULES (grounded in CL-bench real stateful rule/policy workflows)
"""

from event_alpha.ucl_microgyms.suite import (
    CAPABILITIES,
    DOMAINS,
    build_ucl_microgyms_suite,
    verify_ucl_suite_invariants,
)
from event_alpha.ucl_microgyms.scorer import (
    evaluate_arm_on_ucl_suite,
    grade_probe_response,
    parse_ucl_response,
)

__all__ = [
    "CAPABILITIES",
    "DOMAINS",
    "build_ucl_microgyms_suite",
    "verify_ucl_suite_invariants",
    "evaluate_arm_on_ucl_suite",
    "grade_probe_response",
    "parse_ucl_response",
]
