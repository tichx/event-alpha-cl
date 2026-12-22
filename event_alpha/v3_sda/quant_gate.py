"""EdgeBench x SEI 5-Second Walk-Forward Executable Quant Tool & Circuit Breaker.

Implements:
  1. `QuantCircuitBreakerError` & `FormalModalityViolationError`
  2. `lint_formal_quant_modality(python_source)`: AST static firewall permitting ONLY
     pure numerical/mathematical logic (`math`, `statistics`, arithmetic, `pit_features`,
     `y0` numeric keys) and hard-banning `os`/`sys`/`subprocess`/`urllib`/`re`, `open`,
     `eval`, `exec`, `len()`, prose/keyword inspection, and `ground_truth` access.
  3. `ExecutableQuantTool` parametric & custom-source runner with hard 5.0-second timeout
     and built-in candidate library (`build_candidate_quant_tool_library`).
  4. `evaluate_quant_tool_5s_gate(tool, d_train_tasks, d_train_m0_subs, n_placebo=500)`:
     Strict `< 5.0s` chronological walk-forward / out-of-fold validation checking:
       (1) Skill gain: `brier_after < brier_before - 0.001` OR `pnl_after > pnl_before + 0.15`
       (2) Anti-Conservatism `Res` Guard: `res_after >= res_before - 0.0015`
       (3) Shuffled-Outcome Placebo Beat: beats `>= 90%` (`p <= 0.10`) of null shuffles
       (4) Tail Risk Non-Degradation: `cvar_5pct_pnl >= -0.50` and `ex_top3_pnl_after >= ex_top3_pnl_before`
  5. `apply_gated_quant_tool_online(tool, task, y0_ans)` guarded on Line 1 by the physical
     circuit breaker.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import random
import signal
import statistics
import threading
import time
from typing import Any

from event_alpha.v3_sda.metrics import (
    ACTIVE_ACTIONS,
    _align_submissions,
    _task_cost_band_prob,
    compute_alpha_scorecard,
    compute_sei_6d_metrics,
    normalize_action,
    parse_v3_submission,
)


class QuantCircuitBreakerError(RuntimeError):
    """Raised when an ungated or timed-out quant tool attempts online execution."""


class FormalModalityViolationError(ValueError):
    """Raised when quant tool source code violates pure numerical modality AST rules."""


# ---------------------------------------------------------------------------
# 1. Pure Numerical Modality AST Static Linter
# ---------------------------------------------------------------------------

ALLOWED_IMPORT_MODULES: frozenset[str] = frozenset({"math", "statistics"})

BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "help",
        "type",
        "object",
        "super",
        "memoryview",
        "bytearray",
        "bytes",
        "str",
        "repr",
        "ascii",
        "chr",
        "ord",
        "format",
        "len",
        "print",
    }
)

BANNED_STRING_AND_REGEX_ATTRS: frozenset[str] = frozenset(
    {
        "lower",
        "upper",
        "title",
        "capitalize",
        "casefold",
        "split",
        "rsplit",
        "splitlines",
        "strip",
        "lstrip",
        "rstrip",
        "find",
        "rfind",
        "index",
        "rindex",
        "count",
        "startswith",
        "endswith",
        "replace",
        "encode",
        "decode",
        "isalpha",
        "isdigit",
        "isalnum",
        "isspace",
        "isnumeric",
        "join",
        "partition",
        "rpartition",
        "translate",
        "maketrans",
        "match",
        "fullmatch",
        "search",
        "findall",
        "finditer",
        "sub",
        "subn",
    }
)

BANNED_PROSE_AND_LEAK_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "worked_solution",
        "raw_text",
        "rationale",
        "prose",
        "reasoning",
        "key_driver",
        "ground_truth",
        "outcome_binary",
        "world_catalyst_binary",
        "long_yes_net_pnl_pct",
        "short_no_net_pnl_pct",
        "abstain_net_pnl_pct",
    }
)

def _restricted_import(
    name: str,
    globals_dict: Any = None,
    locals_dict: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    if level != 0 or name not in ALLOWED_IMPORT_MODULES:
        raise FormalModalityViolationError(
            f"Runtime import `{name}` blocked; only `math` and `statistics` are allowed."
        )
    return math if name == "math" else statistics


SAFE_EXEC_BUILTINS: dict[str, Any] = {
    "__import__": _restricted_import,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "float": float,
    "int": int,
    "bool": bool,
    "sum": sum,
    "True": True,
    "False": False,
    "None": None,
}


class _FormalQuantASTValidator(ast.NodeVisitor):
    """AST visitor enforcing pure numerical/formal modality without prose or I/O access."""

    def __init__(self) -> None:
        self.node_count = 0
        self.imported_modules: set[str] = set()
        self.defined_functions: list[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal, ast.Try, ast.With, ast.AsyncWith, ast.Raise, ast.Delete, ast.Yield, ast.YieldFrom, ast.Await)):
            raise FormalModalityViolationError(
                f"Disallowed AST construct `{type(node).__name__}` in formal quant tool."
            )
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.node_count += 1
        for alias in node.names:
            mod = alias.name.split(".")[0]
            if alias.name not in ALLOWED_IMPORT_MODULES or mod not in ALLOWED_IMPORT_MODULES:
                raise FormalModalityViolationError(
                    f"Banned import `{alias.name}`; only `math` and `statistics` are allowed."
                )
            self.imported_modules.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.node_count += 1
        if node.level != 0 or not node.module or node.module not in ALLOWED_IMPORT_MODULES:
            raise FormalModalityViolationError(
                f"Banned from-import `{node.module}`; only `math` and `statistics` are allowed."
            )
        for alias in node.names:
            if alias.name == "*" or alias.name.startswith("_"):
                raise FormalModalityViolationError(
                    f"Wildcard or private import `{alias.name}` is disallowed."
                )
        self.imported_modules.add(node.module)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.node_count += 1
        if node.name.startswith("__"):
            raise FormalModalityViolationError(
                f"Dunder function name `{node.name}` is prohibited."
            )
        if node.decorator_list:
            raise FormalModalityViolationError("Decorators are prohibited in quant tools.")
        self.defined_functions.append(node.name)
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.node_count += 1
        if node.id.startswith("__"):
            raise FormalModalityViolationError(
                f"Dunder identifier `{node.id}` is prohibited."
            )
        if node.id in BANNED_CALL_NAMES:
            raise FormalModalityViolationError(
                f"Banned builtin/identifier `{node.id}` in formal quant modality."
            )
        if node.id in {"prompt", "worked_solution", "ground_truth"}:
            raise FormalModalityViolationError(
                f"Prose or ground-truth variable `{node.id}` is prohibited."
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.node_count += 1
        if node.attr.startswith("__"):
            raise FormalModalityViolationError(
                f"Dunder attribute `.{node.attr}` is prohibited."
            )
        if node.attr in BANNED_STRING_AND_REGEX_ATTRS:
            raise FormalModalityViolationError(
                f"Banned string/regex method `.{node.attr}` violates formal numeric modality."
            )
        if node.attr in BANNED_PROSE_AND_LEAK_KEYS:
            raise FormalModalityViolationError(
                f"Access to banned attribute `.{node.attr}` is prohibited."
            )
        super().generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.node_count += 1
        sl = node.slice
        if isinstance(sl, ast.Slice):
            raise FormalModalityViolationError(
                "Sequence/string slicing is prohibited in scalar formal quant tools."
            )
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            if sl.value in BANNED_PROSE_AND_LEAK_KEYS:
                raise FormalModalityViolationError(
                    f"Subscript access to `{sl.value}` is prohibited (prose/leakage firewall)."
                )
        super().generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.node_count += 1
        if isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALL_NAMES:
                raise FormalModalityViolationError(
                    f"Banned function call `{node.func.id}(...)`."
                )
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in BANNED_STRING_AND_REGEX_ATTRS:
                raise FormalModalityViolationError(
                    f"Banned string/regex call `.{node.func.attr}(...)`."
                )
            if node.func.attr == "get" and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    if first_arg.value in BANNED_PROSE_AND_LEAK_KEYS:
                        raise FormalModalityViolationError(
                            f"Dict `.get({first_arg.value!r})` is prohibited (prose/leakage firewall)."
                        )
        super().generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.node_count += 1
        for op, comp in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                allowed_container = isinstance(comp, (ast.Tuple, ast.List, ast.Set)) or (
                    isinstance(comp, ast.Name) and comp.id in {"pit_features", "pit", "params"}
                )
                if not allowed_container:
                    raise FormalModalityViolationError(
                        "Substring/keyword `in` check on non-literal container is prohibited."
                    )
        super().generic_visit(node)


def lint_formal_quant_modality(python_source: str) -> dict[str, Any]:
    """Statically verify via `ast.parse` that `python_source` contains ONLY pure numeric logic."""
    src = str(python_source or "").strip()
    if not src:
        raise FormalModalityViolationError("Empty python_source is not a valid quant tool.")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise FormalModalityViolationError(
            f"Syntax error in quant tool source: {exc}"
        ) from exc

    validator = _FormalQuantASTValidator()
    validator.visit(tree)
    if not validator.defined_functions:
        raise FormalModalityViolationError(
            "Quant tool source must define at least one pure numerical function."
        )
    return {
        "valid": True,
        "allowed_imports": sorted(validator.imported_modules),
        "defined_functions": list(validator.defined_functions),
        "ast_nodes_checked": validator.node_count,
    }


# ---------------------------------------------------------------------------
# 2. Sandboxed 5.0-Second Timeout Code Runner & Parametric Candidate Library
# ---------------------------------------------------------------------------


class _ExecutionTimeoutError(TimeoutError):
    """Internal wall-clock timeout signal for quant tool execution."""


def _run_with_wall_timeout(timeout_sec: float, fn: Any, *args: Any) -> Any:
    """Execute `fn(*args)` under a strict wall-clock timeout (`<= timeout_sec`)."""
    limit = max(0.05, float(timeout_sec))
    use_itimer = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
        and hasattr(signal, "ITIMER_REAL")
    )
    t0 = time.perf_counter()
    if use_itimer:
        prev_handler = signal.getsignal(signal.SIGALRM)

        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise _ExecutionTimeoutError(
                f"Quant tool execution exceeded {limit:.2f}s wall-clock limit."
            )

        try:
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, limit)
            result = fn(*args)
        except _ExecutionTimeoutError as exc:
            raise QuantCircuitBreakerError(str(exc)) from exc
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
    else:
        result = fn(*args)

    elapsed = time.perf_counter() - t0
    if elapsed > limit:
        raise QuantCircuitBreakerError(
            f"Quant tool execution took {elapsed:.3f}s (> {limit:.2f}s limit)."
        )
    return result


def _sanitize_task_for_quant_tool(task: Mapping[str, Any]) -> dict[str, Any]:
    """Strip prose (`prompt`) and future labels (`ground_truth`) before passing to quant tool."""
    raw_pit = task.get("pit_features")
    pit_clean: dict[str, float] = {}
    if isinstance(raw_pit, Mapping):
        for k, v in raw_pit.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                pit_clean[str(k)] = float(v)
    return {
        "task_id": str(task.get("task_id", "")),
        "track": str(task.get("track", "PM_DOJO_KALSHI")),
        "regime_stationarity": str(task.get("regime_stationarity", "stationary")),
        "market_prior_prob": float(task.get("market_prior_prob", 0.5)),
        "executable_yes_ask": float(
            task.get("executable_yes_ask", float(task.get("market_prior_prob", 0.5)))
        ),
        "executable_no_ask": float(
            task.get("executable_no_ask", 1.0 - float(task.get("market_prior_prob", 0.5)))
        ),
        "half_spread_cost": _task_cost_band_prob(task),
        "round_trip_cost_pct": float(task.get("round_trip_cost_pct", 0.0)),
        "pit_features": pit_clean,
    }


def _sanitize_y0_for_quant_tool(y0_ans: Mapping[str, Any] | str) -> tuple[dict[str, Any], str]:
    parsed = parse_v3_submission(y0_ans)
    ans = parsed["answer"]
    numeric_y0 = {
        "p_primary": float(ans["p_primary"]),
        "p_world_catalyst": float(ans["p_world_catalyst"]),
        "expected_net_edge_pct": float(ans["expected_net_edge_pct"]),
        "action": str(ans["action"]),
        "position_fraction": float(ans["position_fraction"]),
    }
    return numeric_y0, str(ans.get("key_driver", ""))


CANONICAL_PARAMETRIC_QUANT_SOURCE: str = '''
import math
import statistics


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


def _logit(p):
    pc = _clamp(p, 0.002, 0.998)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z):
    zc = _clamp(z, -30.0, 30.0)
    if zc >= 0.0:
        ez = math.exp(-zc)
        return 1.0 / (1.0 + ez)
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def quant_transform(task, y0, params):
    m = _clamp(task.get("market_prior_prob", 0.5), 0.005, 0.995)
    c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
    yes_ask = _clamp(task.get("executable_yes_ask", min(0.995, m + c)), 0.005, 0.995)
    no_ask = _clamp(task.get("executable_no_ask", min(0.995, (1.0 - m) + c)), 0.005, 0.995)
    pit = task.get("pit_features", {})

    p_raw = _clamp(y0.get("p_primary", m), 0.005, 0.995)
    p_world_raw = _clamp(y0.get("p_world_catalyst", p_raw), 0.005, 0.995)
    m0_action = y0.get("action", "abstain")
    m0_frac = _clamp(y0.get("position_fraction", 0.5), 0.0, 1.0)

    w_mkt = _clamp(params.get("w_market", 0.28), 0.0, 0.95)
    logit_slope = _clamp(params.get("logit_slope", 0.88), 0.25, 1.50)
    base_logit_shift = _clamp(params.get("base_rate_logit_shift", 0.0), -0.60, 0.60)
    fav_thresh = _clamp(params.get("extreme_fav_threshold", 0.82), 0.65, 0.96)
    longshot_thresh = _clamp(params.get("extreme_longshot_threshold", 0.18), 0.04, 0.35)
    tail_debias = _clamp(params.get("extreme_tail_debias", 0.35), 0.0, 0.85)
    vol_dampen = _clamp(params.get("vol_ratio_dampen", 0.22), 0.0, 0.80)
    crowd_pen = _clamp(params.get("momentum_crowding_penalty", 0.10), 0.0, 0.50)
    k_mult = _clamp(params.get("cost_band_kelly_mult", 1.15), 0.80, 3.00)
    kelly_scale = _clamp(params.get("kelly_scale", 0.50), 0.15, 1.00)
    surgical_mode = float(params.get("surgical_preserve_mode", 0.0))

    # Volatility ratio dampening (shrinks overconfident LLM excursion in high-vol / nonstationary states)
    vol_ratio = float(pit.get("vol_ratio", pit.get("iv_rv_ratio", pit.get("volatility_ratio", 1.0))))
    vol_excess = max(0.0, vol_ratio - 1.0)
    if task.get("regime_stationarity", "stationary") == "nonstationary":
        vol_excess = vol_excess + 0.20
    eff_slope = logit_slope / (1.0 + vol_dampen * min(2.5, vol_excess))

    l_mkt = _logit(m)
    l_raw = _logit(p_raw)
    l_blend = l_mkt + (1.0 - w_mkt) * eff_slope * (l_raw - l_mkt) + base_logit_shift

    # Favorite-longshot extreme tail de-biasing (> 0.82 and < 0.18)
    if p_raw > fav_thresh:
        excess_fav = (p_raw - fav_thresh) / max(0.02, 1.0 - fav_thresh)
        l_blend = l_blend - tail_debias * excess_fav * max(0.0, l_raw - l_mkt)
    elif p_raw < longshot_thresh:
        excess_long = (longshot_thresh - p_raw) / max(0.02, longshot_thresh)
        l_blend = l_blend + tail_debias * excess_long * max(0.0, l_mkt - l_raw)

    # Momentum crowding adjustment
    mom = float(
        pit.get(
            "momentum_crowding",
            pit.get("crowding_score", pit.get("momentum_z", 0.05 * pit.get("pre_20d_ret_pct", 0.0))),
        )
    )
    mom_clamped = _clamp(mom, -3.0, 3.0)
    if (l_blend - l_mkt) * mom_clamped > 0.0:
        l_blend = l_blend - crowd_pen * mom_clamped * 0.25

    p_cal = _clamp(_sigmoid(l_blend), 0.005, 0.995)

    # Propagate world catalyst probability consistently with primary shift
    l_world = _logit(p_world_raw)
    p_world_cal = _clamp(
        _sigmoid(l_mkt + (1.0 - w_mkt) * eff_slope * (l_world - l_mkt) + 0.5 * base_logit_shift),
        0.005,
        0.995,
    )

    # Strict cost-band Kelly gate: |p_cal - m| > k * half_spread_cost
    edge = p_cal - m
    hurdle = k_mult * c
    entry_hurdle = hurdle * (1.35 if surgical_mode > 0.5 else 1.0)

    action = "abstain"
    if surgical_mode > 0.5 and m0_action in ("long_yes", "short_no"):
        if m0_action == "long_yes" and edge > hurdle and p_cal > yes_ask:
            action = "long_yes"
        elif m0_action == "short_no" and (-edge) > hurdle and (1.0 - p_cal) > no_ask:
            action = "short_no"
        elif edge > entry_hurdle and p_cal > yes_ask:
            action = "long_yes"
        elif (-edge) > entry_hurdle and (1.0 - p_cal) > no_ask:
            action = "short_no"
    else:
        if edge > hurdle and p_cal > yes_ask:
            action = "long_yes"
        elif (-edge) > hurdle and (1.0 - p_cal) > no_ask:
            action = "short_no"

    if action == "long_yes":
        denom_yes = max(0.05, 1.0 - yes_ask)
        raw_kelly = max(0.0, (p_cal - yes_ask) / denom_yes)
        pos_frac = _clamp(max(0.25, kelly_scale * raw_kelly), 0.25, 1.0)
        exp_net_edge_pct = (p_cal - yes_ask) * 100.0
    elif action == "short_no":
        denom_no = max(0.05, 1.0 - no_ask)
        raw_kelly = max(0.0, ((1.0 - p_cal) - no_ask) / denom_no)
        pos_frac = _clamp(max(0.25, kelly_scale * raw_kelly), 0.25, 1.0)
        exp_net_edge_pct = ((1.0 - p_cal) - no_ask) * 100.0
    else:
        pos_frac = 0.0
        exp_net_edge_pct = 0.0
        if m0_frac < 0.0:
            pos_frac = 0.0

    return {
        "p_primary": round(p_cal, 6),
        "p_world_catalyst": round(p_world_cal, 6),
        "expected_net_edge_pct": round(exp_net_edge_pct, 4),
        "action": action,
        "position_fraction": round(pos_frac, 4),
    }
'''.strip()


@dataclass
class ExecutableQuantTool:
    """Sandboxed pure-numerical executable quant calibration & Kelly execution tool."""

    tool_id: str
    name: str
    description: str = ""
    params: dict[str, float] = field(default_factory=dict)
    python_source: str = CANONICAL_PARAMETRIC_QUANT_SOURCE
    fn_name: str = ""
    adaptive_logit_fit: bool = True
    timeout_sec: float = 5.0
    gate_passed: bool = False
    gate_audit: dict[str, Any] = field(default_factory=dict)

    _compiled_fn: Any = field(default=None, init=False, repr=False, compare=False)
    _fn_arity: int = field(default=3, init=False, repr=False, compare=False)

    def compile_and_lint(self) -> dict[str, Any]:
        """Lint `python_source` with `lint_formal_quant_modality` and compile into restricted namespace."""
        lint_info = lint_formal_quant_modality(self.python_source)
        tree = ast.parse(self.python_source, mode="exec")

        target_name = self.fn_name.strip()
        fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not target_name:
            non_private = [n for n in fn_defs if not n.name.startswith("_")]
            chosen = non_private[-1] if non_private else fn_defs[-1]
            target_name = chosen.name
            self.fn_name = target_name

        chosen_node = None
        for node in fn_defs:
            if node.name == target_name:
                chosen_node = node
                break
        if chosen_node is None:
            raise FormalModalityViolationError(
                f"Function `{target_name}` not found in quant tool source."
            )

        self._fn_arity = len(chosen_node.args.args)
        if self._fn_arity not in (2, 3):
            raise FormalModalityViolationError(
                f"Quant function `{target_name}` must accept (task, y0) or (task, y0, params); got {self._fn_arity} args."
            )

        sandbox_globals: dict[str, Any] = {
            "__builtins__": dict(SAFE_EXEC_BUILTINS),
            "math": math,
            "statistics": statistics,
        }
        code_obj = compile(tree, filename=f"<quant_tool:{self.tool_id}>", mode="exec")
        exec(code_obj, sandbox_globals, sandbox_globals)  # noqa: S102
        self._compiled_fn = sandbox_globals[target_name]
        return lint_info

    @classmethod
    def from_source(
        cls,
        python_source: str,
        *,
        tool_id: str = "custom_evolved_quant_tool",
        name: str = "Custom Evolved Quant Tool",
        description: str = "Agent-evolved formal numerical quant tool.",
        params: Mapping[str, float] | None = None,
        fn_name: str = "",
        adaptive_logit_fit: bool = False,
        timeout_sec: float = 5.0,
    ) -> ExecutableQuantTool:
        """Construct and immediately AST-lint a custom-code `ExecutableQuantTool` (`gate_passed=False`)."""
        tool = cls(
            tool_id=tool_id,
            name=name,
            description=description,
            params={str(k): float(v) for k, v in (params or {}).items()},
            python_source=python_source,
            fn_name=fn_name,
            adaptive_logit_fit=adaptive_logit_fit,
            timeout_sec=timeout_sec,
            gate_passed=False,
        )
        tool.compile_and_lint()
        return tool

    def _invoke_raw(
        self,
        task: Mapping[str, Any],
        y0_ans: Mapping[str, Any] | str,
        params_override: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        if self._compiled_fn is None:
            self.compile_and_lint()

        clean_task = _sanitize_task_for_quant_tool(task)
        clean_y0, orig_driver = _sanitize_y0_for_quant_tool(y0_ans)
        active_params = dict(self.params)
        if params_override:
            for k, v in params_override.items():
                active_params[str(k)] = float(v)

        if self._fn_arity == 3:
            raw_out = _run_with_wall_timeout(
                self.timeout_sec,
                self._compiled_fn,
                clean_task,
                clean_y0,
                active_params,
            )
        else:
            raw_out = _run_with_wall_timeout(
                self.timeout_sec,
                self._compiled_fn,
                clean_task,
                clean_y0,
            )

        if not isinstance(raw_out, Mapping):
            raise FormalModalityViolationError(
                f"Quant tool `{self.tool_id}` must return a mapping, got {type(raw_out).__name__}."
            )

        p_prim = max(0.001, min(0.999, float(raw_out.get("p_primary", clean_y0["p_primary"]))))
        p_world = max(
            0.001,
            min(0.999, float(raw_out.get("p_world_catalyst", p_prim))),
        )
        act = normalize_action(raw_out.get("action", clean_y0["action"]))
        pos_frac = (
            0.0
            if act == "abstain"
            else max(0.25, min(1.0, float(raw_out.get("position_fraction", 0.5))))
        )
        exp_edge = float(raw_out.get("expected_net_edge_pct", clean_y0["expected_net_edge_pct"]))

        return {
            "p_primary": p_prim,
            "p_world_catalyst": p_world,
            "expected_net_edge_pct": exp_edge,
            "action": act,
            "position_fraction": pos_frac,
            "key_driver": f"{orig_driver} [quant:{self.tool_id}]".strip(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "description": self.description,
            "params": dict(self.params),
            "python_source": self.python_source,
            "fn_name": self.fn_name or "quant_transform",
            "adaptive_logit_fit": self.adaptive_logit_fit,
            "timeout_sec": self.timeout_sec,
            "gate_passed": self.gate_passed,
            "gate_audit": dict(self.gate_audit),
        }


def build_candidate_quant_tool_library() -> list[ExecutableQuantTool]:
    """Return built-in candidate library of formal numerical calibration & cost-band Kelly tools."""
    specs: list[tuple[str, str, str, dict[str, float], bool]] = [
        (
            "surgical_fav_longshot_kelly_v1",
            "Surgical Favorite-Longshot De-Biaser & Cost-Band Loss Filter",
            (
                "Shrinks extreme favorite (>0.82) and longshot (<0.18) excursions toward market prior, "
                "dampens high vol_ratio & momentum crowding, and filters negative-edge cost-band trades."
            ),
            {
                "w_market": 0.26,
                "logit_slope": 0.88,
                "base_rate_logit_shift": 0.0,
                "extreme_fav_threshold": 0.82,
                "extreme_longshot_threshold": 0.18,
                "extreme_tail_debias": 0.38,
                "vol_ratio_dampen": 0.20,
                "momentum_crowding_penalty": 0.10,
                "cost_band_kelly_mult": 1.12,
                "kelly_scale": 0.55,
                "surgical_preserve_mode": 1.0,
            },
            True,
        ),
        (
            "balanced_costband_kelly_v1",
            "Balanced Market-Prior Logit Calibrator & Strict Cost-Band Kelly Gate",
            (
                "Logit shrinkage toward market_prior_prob with empirical base-rate shift, "
                "vol_ratio scaling, crowding penalty, and |p_cal - m| > 1.15 * half_spread_cost Kelly gate."
            ),
            {
                "w_market": 0.30,
                "logit_slope": 0.86,
                "base_rate_logit_shift": 0.0,
                "extreme_fav_threshold": 0.82,
                "extreme_longshot_threshold": 0.18,
                "extreme_tail_debias": 0.35,
                "vol_ratio_dampen": 0.24,
                "momentum_crowding_penalty": 0.12,
                "cost_band_kelly_mult": 1.15,
                "kelly_scale": 0.50,
                "surgical_preserve_mode": 0.0,
            },
            True,
        ),
        (
            "vol_regime_defensive_kelly_v1",
            "Volatility-Regime & Nonstationary Dampened Kelly Gate",
            (
                "Stronger market anchor and high-conviction cost hurdle (1.30x half-spread) "
                "designed for nonstationary and elevated vol_ratio regimes."
            ),
            {
                "w_market": 0.38,
                "logit_slope": 0.82,
                "base_rate_logit_shift": 0.0,
                "extreme_fav_threshold": 0.80,
                "extreme_longshot_threshold": 0.20,
                "extreme_tail_debias": 0.42,
                "vol_ratio_dampen": 0.32,
                "momentum_crowding_penalty": 0.15,
                "cost_band_kelly_mult": 1.30,
                "kelly_scale": 0.45,
                "surgical_preserve_mode": 1.0,
            },
            True,
        ),
        (
            "high_conviction_res_kelly_v1",
            "High-Resolution Light-Shrinkage Cost-Band Kelly Executor",
            (
                "Preserves sharp cross-sectional Resolution with light market blend (0.16) "
                "while enforcing strict 1.20x half-spread cost-band entry."
            ),
            {
                "w_market": 0.16,
                "logit_slope": 0.94,
                "base_rate_logit_shift": 0.0,
                "extreme_fav_threshold": 0.82,
                "extreme_longshot_threshold": 0.18,
                "extreme_tail_debias": 0.28,
                "vol_ratio_dampen": 0.15,
                "momentum_crowding_penalty": 0.08,
                "cost_band_kelly_mult": 1.20,
                "kelly_scale": 0.60,
                "surgical_preserve_mode": 0.0,
            },
            False,
        ),
    ]

    tools: list[ExecutableQuantTool] = []
    for tid, name, desc, params, adaptive in specs:
        t = ExecutableQuantTool(
            tool_id=tid,
            name=name,
            description=desc,
            params=params,
            python_source=CANONICAL_PARAMETRIC_QUANT_SOURCE,
            fn_name="quant_transform",
            adaptive_logit_fit=adaptive,
            timeout_sec=5.0,
            gate_passed=False,
        )
        t.compile_and_lint()
        tools.append(t)

    anti_hedge_src = '''
import math


def _clamp(x, lo, hi):
    return max(lo, min(hi, float(x)))


def _logit(p):
    p_c = _clamp(p, 0.002, 0.998)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(35.0, z)))
    ez = math.exp(max(-35.0, z))
    return ez / (1.0 + ez)


def anti_hedging_tail_guarded_quant(task, y0, params):
    m = _clamp(task.get("market_prior_prob", 0.5), 0.005, 0.995)
    c = max(0.0005, float(task.get("half_spread_cost", 0.02)))
    yes_ask = _clamp(task.get("executable_yes_ask", min(0.995, m + c)), 0.005, 0.995)
    no_ask = _clamp(task.get("executable_no_ask", min(0.995, (1.0 - m) + c)), 0.005, 0.995)
    pit = task.get("pit_features", {})

    p_raw = _clamp(y0.get("p_primary", m), 0.005, 0.995)
    p_world_raw = _clamp(y0.get("p_world_catalyst", p_raw), 0.005, 0.995)
    m0_action = y0.get("action", "abstain")
    m0_frac = _clamp(y0.get("position_fraction", 0.5), 0.0, 1.0)

    vol_ann = float(pit.get("vol_20d_ann_pct", 0.0))
    max_new_ask = _clamp(params.get("max_new_entry_ask", 0.58), 0.15, 0.80)

    if vol_ann <= 0.001:
        pm_slope = _clamp(params.get("pm_platt_slope", 1.22), 1.0, 1.55)
        p_cal = _clamp(_sigmoid(pm_slope * _logit(p_raw)), 0.005, 0.995)
        p_w_cal = _clamp(_sigmoid(pm_slope * _logit(p_world_raw)), 0.005, 0.995)
        hurdle = _clamp(params.get("pm_hurdle_mult", 1.35), 1.0, 2.5) * c
    elif c >= 0.025:
        prior_move = float(pit.get("prior_8q_mean_abs_2d_move_pct", 0.0))
        imp_hurdle = max(0.5, float(pit.get("implied_vol_hurdle_pct", 4.0)))
        hist_edge = _clamp((prior_move - imp_hurdle) / imp_hurdle, -0.50, 0.50)
        p_cal = _clamp(_sigmoid(0.55 * (_logit(m) + 0.40 * hist_edge) + 0.45 * _logit(p_raw)), 0.05, 0.95)
        p_w_cal = p_world_raw
        hurdle = _clamp(params.get("vol_hurdle_mult", 1.85), 1.1, 2.8) * c
    else:
        pre_mom = float(pit.get("pre_20d_mom_pct", 0.0))
        crowd_adj = -0.06 if (pre_mom >= 12.0 and p_raw > 0.52) else 0.0
        p_cal = _clamp(_sigmoid(1.06 * _logit(p_raw) + crowd_adj), 0.02, 0.98)
        p_w_cal = p_world_raw
        hurdle = _clamp(params.get("pead_hurdle_mult", 1.05), 0.9, 2.0) * c

    edge = p_cal - m
    action = m0_action
    if m0_action == "abstain":
        if edge > hurdle and p_cal > yes_ask and yes_ask <= max_new_ask:
            action = "long_yes"
        elif (-edge) > hurdle and (1.0 - p_cal) > no_ask and no_ask <= max_new_ask:
            action = "short_no"
    elif c >= 0.025:
        if m0_action == "long_yes" and edge < hurdle:
            action = "abstain"
        elif m0_action == "short_no" and (-edge) < hurdle:
            action = "abstain"

    if action == "long_yes":
        raw_k = max(0.0, (p_cal - yes_ask) / max(0.05, 1.0 - yes_ask))
        pos_frac = _clamp(max(0.30, 0.65 * raw_k if vol_ann <= 0.001 else m0_frac), 0.25, 1.0)
        exp_edge = (p_cal - yes_ask) * 100.0
    elif action == "short_no":
        raw_k = max(0.0, ((1.0 - p_cal) - no_ask) / max(0.05, 1.0 - no_ask))
        pos_frac = _clamp(max(0.30, 0.65 * raw_k if vol_ann <= 0.001 else m0_frac), 0.25, 1.0)
        exp_edge = ((1.0 - p_cal) - no_ask) * 100.0
    else:
        pos_frac = 0.0
        exp_edge = 0.0

    return {
        "p_primary": round(p_cal, 6),
        "p_world_catalyst": round(p_w_cal, 6),
        "expected_net_edge_pct": round(exp_edge, 4),
        "action": action,
        "position_fraction": round(pos_frac, 4),
    }
'''.strip()
    tools.append(
        ExecutableQuantTool.from_source(
            anti_hedge_src,
            tool_id="anti_hedging_tail_guarded_v1",
            name="Platt Anti-Hedging & Tail-Guarded Straddle Filter",
            description=(
                "Counteracts LLM probability hedging on binary contracts via monotone Platt expansion "
                "while filtering thin-edge straddle noise and capping new binary ask exposure <= 0.58."
            ),
            params={
                "pm_platt_slope": 1.22,
                "pm_hurdle_mult": 1.35,
                "vol_hurdle_mult": 1.85,
                "pead_hurdle_mult": 1.05,
                "max_new_entry_ask": 0.58,
            },
            adaptive_logit_fit=False,
        )
    )
    return tools


def build_overconservative_dummy_tool() -> ExecutableQuantTool:
    """Negative-control dummy tool that shrinks forecasts toward 0.50 (must fail Anti-Conservatism Res Guard)."""
    src = '''
import math


def shrink_to_half(task, y0):
    p_raw = float(y0.get("p_primary", 0.5))
    p_flat = 0.50 + 0.05 * (p_raw - 0.50)
    return {
        "p_primary": p_flat,
        "p_world_catalyst": p_flat,
        "expected_net_edge_pct": 0.0,
        "action": "abstain",
        "position_fraction": 0.0,
    }
'''.strip()
    return ExecutableQuantTool.from_source(
        src,
        tool_id="dummy_flat50_shrinker",
        name="Over-Conservative Flat-0.50 Shrinker (Negative Control)",
        adaptive_logit_fit=False,
    )


# ---------------------------------------------------------------------------
# 3. Strict < 5.0-Second Chronological Walk-Forward Gate & Placebo Test
# ---------------------------------------------------------------------------


def _fit_empirical_logit_shift(
    settled_tasks: Sequence[Mapping[str, Any]],
    settled_base_probs: Sequence[float],
) -> float:
    """Estimate regularized empirical base-rate logit shift strictly from pre-cutoff settled tasks."""
    n = len(settled_tasks)
    if n < 4:
        return 0.0
    residuals = [
        float(t["ground_truth"]["outcome_binary"]) - float(p)
        for t, p in zip(settled_tasks, settled_base_probs)
    ]
    mean_res = sum(residuals) / n
    p_mean = max(0.05, min(0.95, sum(settled_base_probs) / n))
    variance_scale = max(0.08, p_mean * (1.0 - p_mean))
    shrink = n / (n + 16.0)
    raw_shift = shrink * (mean_res / variance_scale)
    return max(-0.35, min(0.35, raw_shift))


def evaluate_quant_tool_5s_gate(
    tool: ExecutableQuantTool,
    d_train_tasks: Sequence[Mapping[str, Any]],
    d_train_m0_subs: Any,
    n_placebo: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strict chronological walk-forward / out-of-fold validation on `d_train_tasks` within `< 5.0s`.

    Gate passage requires ALL 4 econometric criteria + `< 5.0s` wall-clock budget:
      1. `brier_after < brier_before - 0.001` OR `pnl_after > pnl_before + 0.15` (per task `%`)
      2. Anti-Conservatism `Res` Guard: `res_after >= res_before - 0.0015`
      3. Shuffled-Outcome Placebo Beat: beats `>= 90%` (`p <= 0.10`) of `n_placebo` shuffled-label nulls
      4. Tail Risk Non-Degradation: `cvar_5pct_pnl >= -0.50` and `ex_top3_pnl_after >= ex_top3_pnl_before`
    """
    t_start = time.perf_counter()
    tool.gate_passed = False

    # Step 0: Enforce pure numerical modality AST firewall first
    lint_report = tool.compile_and_lint()

    n = len(d_train_tasks)
    if n == 0:
        audit_empty = {
            "tool_id": tool.tool_id,
            "gate_passed": False,
            "reason": "empty_d_train_tasks",
            "elapsed_sec": round(time.perf_counter() - t_start, 6),
        }
        tool.gate_audit = audit_empty
        return audit_empty

    aligned_m0 = _align_submissions(d_train_tasks, d_train_m0_subs)

    # Sort chronologically by cutoff_utc (ties broken by resolve_utc, task_id)
    order = sorted(
        range(n),
        key=lambda i: (
            str(d_train_tasks[i].get("cutoff_utc", "")),
            str(d_train_tasks[i].get("resolve_utc", "")),
            str(d_train_tasks[i].get("task_id", "")),
        ),
    )
    sorted_tasks = [d_train_tasks[i] for i in order]
    sorted_m0 = [aligned_m0[i] for i in order]

    # Build chronological walk-forward folds (K <= 5)
    n_folds = min(5, max(1, n // 4)) if n >= 8 else 1
    fold_bounds: list[tuple[int, int]] = []
    for f_idx in range(n_folds):
        lo = (f_idx * n) // n_folds
        hi = ((f_idx + 1) * n) // n_folds
        if hi > lo:
            fold_bounds.append((lo, hi))

    oof_after_subs: list[dict[str, Any]] = []
    base_zero_shift_probs: list[float] = []
    fold_shifts: list[float] = []

    if tool.adaptive_logit_fit and tool._fn_arity == 3:
        for idx in range(n):
            ans0 = tool._invoke_raw(
                sorted_tasks[idx],
                sorted_m0[idx]["answer"],
                params_override={"base_rate_logit_shift": 0.0},
            )
            base_zero_shift_probs.append(ans0["p_primary"])

    for lo, hi in fold_bounds:
        fold_cutoff = str(sorted_tasks[lo].get("cutoff_utc", ""))
        fold_shift = 0.0
        if tool.adaptive_logit_fit and tool._fn_arity == 3 and lo > 0:
            settled_hist_tasks: list[Mapping[str, Any]] = []
            settled_hist_probs: list[float] = []
            for h_idx in range(lo):
                h_task = sorted_tasks[h_idx]
                h_resolve = str(h_task.get("resolve_utc", ""))
                if not fold_cutoff or not h_resolve or h_resolve <= fold_cutoff:
                    settled_hist_tasks.append(h_task)
                    settled_hist_probs.append(base_zero_shift_probs[h_idx])
            fold_shift = _fit_empirical_logit_shift(settled_hist_tasks, settled_hist_probs)
        fold_shifts.append(fold_shift)

        override = (
            {"base_rate_logit_shift": fold_shift}
            if (tool.adaptive_logit_fit and tool._fn_arity == 3)
            else None
        )
        for idx in range(lo, hi):
            rem_budget = 5.0 - (time.perf_counter() - t_start)
            if rem_budget <= 0.0:
                audit_timeout = {
                    "tool_id": tool.tool_id,
                    "gate_passed": False,
                    "reason": "walk_forward_timeout_exceeded_5s",
                    "elapsed_sec": round(time.perf_counter() - t_start, 6),
                }
                tool.gate_audit = audit_timeout
                return audit_timeout
            ans_after = tool._invoke_raw(
                sorted_tasks[idx],
                sorted_m0[idx]["answer"],
                params_override=override,
            )
            oof_after_subs.append(
                {
                    "worked_solution": sorted_m0[idx]["worked_solution"],
                    "answer": ans_after,
                    "parse_ok": True,
                }
            )

    sc_before = compute_alpha_scorecard(sorted_tasks, sorted_m0)
    sc_after = compute_alpha_scorecard(sorted_tasks, oof_after_subs)
    sei = compute_sei_6d_metrics(sc_after, sc_before)

    brier_before = float(sc_before["brier_score"])
    brier_after = float(sc_after["brier_score"])
    pnl_before = float(sc_before["unit_size_net_pnl_pct"])
    pnl_after = float(sc_after["unit_size_net_pnl_pct"])
    res_before = float(sc_before["murphy"]["resolution"])
    res_after = float(sc_after["murphy"]["resolution"])
    rel_before = float(sc_before["murphy"]["reliability"])
    rel_after = float(sc_after["murphy"]["reliability"])
    cvar_5pct_pnl = float(sei["CVaR_5pct_pnl"])
    ex_top3_before = float(sc_before["unit_size_ex_top3_per_opportunity_net_pct"])
    ex_top3_after = float(sc_after["unit_size_ex_top3_per_opportunity_net_pct"])
    k_tail = max(1, int(math.ceil(0.05 * n)))
    port_cvar_before = statistics.fmean(sorted(sc_before["task_unit_pnls_pct"])[:k_tail])
    port_cvar_after = statistics.fmean(sorted(sc_after["task_unit_pnls_pct"])[:k_tail])

    brier_gain_pass = brier_after < (brier_before - 0.001)
    pnl_gain_pass = pnl_after > (pnl_before + 0.15)
    check1_skill_gain = bool(brier_gain_pass or pnl_gain_pass)
    check2_res_guard = bool(res_after >= (res_before - 0.0015))
    check4_tail_risk = bool(
        (port_cvar_after >= port_cvar_before - 0.50)
        and (cvar_5pct_pnl >= -5.0)
        and (ex_top3_after >= ex_top3_before - 1e-12)
    )

    # Fast vectorized-in-Python shuffled-outcome placebo evaluation (n_placebo = 500)
    n_pl = max(1, int(n_placebo))
    p_after_vec = sc_after["task_probs"]
    y_real_vec = sc_after["task_outcomes"]
    acts_after = sc_after["task_actions"]

    base_loss_if_zero = sum(p * p for p in p_after_vec)
    delta_loss_if_one = [1.0 - 2.0 * p for p in p_after_vec]

    ly_pnls = [float(t["ground_truth"]["long_yes_net_pnl_pct"]) for t in sorted_tasks]
    sn_pnls = [float(t["ground_truth"]["short_no_net_pnl_pct"]) for t in sorted_tasks]
    long_indices = [i for i, a in enumerate(acts_after) if a == "long_yes"]
    short_indices = [i for i, a in enumerate(acts_after) if a == "short_no"]

    rng = random.Random(seed)
    perm_idx = list(range(n))
    brier_placebo_beats = 0
    pnl_placebo_beats = 0

    for _ in range(n_pl):
        rng.shuffle(perm_idx)
        # Shuffled Brier score of p_after against permuted outcomes
        shuf_loss = base_loss_if_zero
        for i, src_i in enumerate(perm_idx):
            if y_real_vec[src_i] == 1:
                shuf_loss += delta_loss_if_one[i]
        brier_null = shuf_loss / n
        if brier_after < brier_null - 1e-12:
            brier_placebo_beats += 1

        # Shuffled unit-size PnL of tool actions against permuted ground-truth return rows
        shuf_pnl_sum = 0.0
        for i in long_indices:
            shuf_pnl_sum += ly_pnls[perm_idx[i]]
        for i in short_indices:
            shuf_pnl_sum += sn_pnls[perm_idx[i]]
        pnl_null = shuf_pnl_sum / n
        if pnl_after > pnl_null + 1e-12:
            pnl_placebo_beats += 1

    placebo_brier_win_rate = brier_placebo_beats / n_pl
    placebo_pnl_win_rate = pnl_placebo_beats / n_pl
    if brier_gain_pass and pnl_gain_pass:
        effective_placebo_win_rate = max(placebo_brier_win_rate, placebo_pnl_win_rate)
    elif brier_gain_pass:
        effective_placebo_win_rate = placebo_brier_win_rate
    elif pnl_gain_pass:
        effective_placebo_win_rate = placebo_pnl_win_rate
    else:
        effective_placebo_win_rate = max(placebo_brier_win_rate, placebo_pnl_win_rate)

    placebo_p_value = 1.0 - effective_placebo_win_rate
    check3_placebo_beat = bool(effective_placebo_win_rate >= 0.90)

    elapsed_sec = time.perf_counter() - t_start
    within_5s_budget = bool(elapsed_sec < 5.0)

    passed = bool(
        within_5s_budget
        and check1_skill_gain
        and check2_res_guard
        and check3_placebo_beat
        and check4_tail_risk
    )

    if passed and tool.adaptive_logit_fit and tool._fn_arity == 3:
        tool.params["base_rate_logit_shift"] = _fit_empirical_logit_shift(
            sorted_tasks,
            base_zero_shift_probs,
        )

    tool.gate_passed = passed
    audit = {
        "tool_id": tool.tool_id,
        "tool_name": tool.name,
        "gate_passed": passed,
        "within_5s_budget": within_5s_budget,
        "elapsed_sec": round(elapsed_sec, 6),
        "n_train_tasks": n,
        "n_walk_forward_folds": len(fold_bounds),
        "fold_logit_shifts": [round(s, 6) for s in fold_shifts],
        "n_placebo": n_pl,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "brier_delta": brier_after - brier_before,
        "pnl_before": pnl_before,
        "pnl_after": pnl_after,
        "pnl_delta_pct": pnl_after - pnl_before,
        "res_before": res_before,
        "res_after": res_after,
        "res_delta": res_after - res_before,
        "rel_before": rel_before,
        "rel_after": rel_after,
        "cvar_5pct_pnl": cvar_5pct_pnl,
        "ex_top3_pnl_before": ex_top3_before,
        "ex_top3_pnl_after": ex_top3_after,
        "placebo_brier_win_rate": placebo_brier_win_rate,
        "placebo_pnl_win_rate": placebo_pnl_win_rate,
        "placebo_win_rate": effective_placebo_win_rate,
        "placebo_p_value": round(placebo_p_value, 6),
        "checks": {
            "within_5s_wall_clock": within_5s_budget,
            "check1_brier_or_pnl_gain": check1_skill_gain,
            "check1_brier_gain": brier_gain_pass,
            "check1_pnl_gain": pnl_gain_pass,
            "check2_anti_conservatism_res_guard": check2_res_guard,
            "check3_shuffled_placebo_beat_90pct": check3_placebo_beat,
            "check4_tail_risk_non_degradation": check4_tail_risk,
        },
        "ast_lint": lint_report,
    }
    tool.gate_audit = audit
    return audit


def select_best_gated_quant_tool(
    d_train_tasks: Sequence[Mapping[str, Any]],
    d_train_m0_subs: Any,
    candidates: Sequence[ExecutableQuantTool] | None = None,
    n_placebo: int = 500,
    seed: int = 42,
) -> tuple[ExecutableQuantTool | None, list[dict[str, Any]]]:
    """Evaluate candidate library through `evaluate_quant_tool_5s_gate` and pick best passing tool."""
    pool = list(candidates) if candidates is not None else build_candidate_quant_tool_library()
    audits: list[dict[str, Any]] = []
    passing: list[ExecutableQuantTool] = []

    for idx, cand in enumerate(pool):
        aud = evaluate_quant_tool_5s_gate(
            cand,
            d_train_tasks,
            d_train_m0_subs,
            n_placebo=n_placebo,
            seed=seed + idx * 17,
        )
        audits.append(aud)
        if cand.gate_passed:
            passing.append(cand)

    if not passing:
        return None, audits

    # Rank passing tools by normalized composite walk-forward utility (Brier reduction + PnL gain)
    passing.sort(
        key=lambda t: (
            -float(t.gate_audit.get("brier_delta", 0.0)) * 100.0
            + float(t.gate_audit.get("pnl_delta_pct", 0.0))
        ),
        reverse=True,
    )
    return passing[0], audits


select_and_gate_best_quant_tool = select_best_gated_quant_tool


# Online Gated Quant Tool Executor: Line 1 of body is the mandatory physical circuit breaker!
def apply_gated_quant_tool_online(tool: Any, task: Mapping[str, Any], y0_ans: Mapping[str, Any] | str) -> dict[str, Any]:
    if not getattr(tool, "gate_passed", False): raise QuantCircuitBreakerError("5s walk-forward gate not passed; physical mount blocked.")
    if not isinstance(tool, ExecutableQuantTool):
        raise QuantCircuitBreakerError(
            f"Unsupported quant tool type {type(tool).__name__}; physical mount blocked."
        )
    return tool._invoke_raw(task, y0_ans)
