"""UCL-Worlds v2.0: Commercial-Grade Executable Continual Learning Environments.

Code-driven, SQLite-backed, multi-file stateful sandboxes implementing:
  - 3 procedural seedable white-collar worlds (Finance, Legal/Compliance, Consulting/Ops)
  - All 6 universal continual learning capabilities (C1-C6) with zero prompt crutches
  - CoworkEnv/Harvey-LAB 4-stage automated QA & hallucination gate
  - Standard JSON-RPC 2.0 MCP server + verl/Prime-Intellect RL training adapter
"""

from event_alpha.ucl_worlds.sandbox_env import (
    ContinualWorldEnv,
    SandboxSecurityError,
    ToolCallBudgetExceeded,
    WorldTaskSpec,
)
from event_alpha.ucl_worlds.world_generators import (
    WORLD_DOMAINS,
    generate_world_suite,
    materialize_world_sandbox,
)
from event_alpha.ucl_worlds.qa_gate import (
    lint_zero_hint_sandbox,
    run_commercial_qa_gate,
)
from event_alpha.ucl_worlds.rl_adapter import (
    compute_ucl_rl_reward,
    make_rl_environment,
    sample_disjoint_seed_splits,
)

__all__ = [
    "ContinualWorldEnv",
    "SandboxSecurityError",
    "ToolCallBudgetExceeded",
    "WorldTaskSpec",
    "WORLD_DOMAINS",
    "generate_world_suite",
    "materialize_world_sandbox",
    "lint_zero_hint_sandbox",
    "run_commercial_qa_gate",
    "compute_ucl_rl_reward",
    "make_rl_environment",
    "sample_disjoint_seed_splits",
]
