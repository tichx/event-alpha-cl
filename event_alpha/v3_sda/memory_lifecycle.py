"""EventAlpha-SDA v3 — Dual-Speed Memory Lifecycle (`<= 2 KB` Hard Budget).

Integrates:
  1. Anti-Dogma Firewall (`lint_no_imperative_dogma` & `sanitize_to_past_tense_descriptive`):
     Rejects imperative command dogma (`MUST`, `NEVER`, `ALWAYS`, `DO NOT`, `FORBIDDEN`,
     `MANDATORY`, `ABSTAIN WHEN`, `严禁`, `必须`, `务必`, `绝不`, `一律`) and converts candidate
     statements into past-tense descriptive empirical summaries.
  2. Dual-Speed `2,048`-Byte Hard Capacity Budget (`MAX_TOTAL_MEMORY_BYTES = 2048`):
     - Slow Stationary Semantic Ledger (`<= 1,100 bytes`): atomic cards `[S-C01..]`
       capturing cross-cycle empirical base rates, favorite-longshot calibration offsets,
       and spread/friction hurdles across full `N_exp`.
     - Fast Recent-Window Contrastive Archive (`<= 948 bytes`, sliding window `N_recent <= 30`
       newest tasks): past-tense contrastive pairs `[F-P01..]` (`ContrastivePairRecord`)
       contrasting similar pre-cutoff setups that resolved differently.
  3. Value-Weighted Surprise Gate (`compute_value_weighted_surprise`):
     Rejects unfalsifiable platitudes (`S = 1.0` when observable set is empty) and triggered
     hard-kill conditions (`S = 1.0`); admission requires `S < 0.30`.
  4. Continuous Log-Odds & Asymmetric Slow-Trust / 1-Step Poison Fast-Kill:
     `ell_i in [-3.0, +3.0]`, `p_i = sigma(ell_i)`, `ETA_POS = 0.15`, `ETA_NEG = 0.90`
     with `POISON_PENALTY_SCALE = 1.35` so a single unit refutation (`|g_-| = 1.0`) drops an
     initial admitted card (`p_0 = 0.58`, `ell_0 ~= +0.3228`) to `ell_1 ~= -0.8922`
     (`p_1 ~= 0.2907 < 0.32`) in `tau_kill == 1` step, permanently locking it in
     `INHIBITORY_GRAVEYARD` (`graveyard_locked == True`, non-resurrectable). Bystander cards
     not recalled on a task satisfy `Delta_ell == 0`.
  5. 3-Seed Meta-Consensus Builder (`consolidate_dual_speed_memory_3seed`):
     Supports `sda_dual_speed`, `shuffled_placebo` (outcome-permuted negative control), and
     `imperative_2kb_dogma` (imperative rule baseline up to 2 KB).

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import re
import statistics
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hard Capacity & Lifecycle Constants
# ---------------------------------------------------------------------------

MAX_TOTAL_MEMORY_BYTES: int = 2048
MAX_SLOW_LEDGER_BYTES: int = 1100
MAX_FAST_ARCHIVE_BYTES: int = 948
assert MAX_SLOW_LEDGER_BYTES + MAX_FAST_ARCHIVE_BYTES == MAX_TOTAL_MEMORY_BYTES

MAX_RECENT_WINDOW_TASKS: int = 30
SURPRISE_ADMISSION_THRESHOLD: float = 0.30

LOG_ODDS_MIN: float = -3.0
LOG_ODDS_MAX: float = 3.0

ETA_POS: float = 0.15
ETA_NEG: float = 0.90
POISON_PENALTY_SCALE: float = 1.35  # 0.90 * 1.35 = 1.215 => 0.3228 - 1.215 = -0.8922 (p=0.2907 < 0.32 in 1 step)

ACTIVE_MOUNT_PROB_FLOOR: float = 0.55
SHADOW_PROBATION_PROB_FLOOR: float = 0.32
INITIAL_ADMITTED_PROB: float = 0.58

STATUS_ACTIVE_MOUNT: str = "ACTIVE_MOUNT"
STATUS_SHADOW_PROBATION: str = "SHADOW_PROBATION"
STATUS_INHIBITORY_GRAVEYARD: str = "INHIBITORY_GRAVEYARD"

MODE_SDA_DUAL_SPEED: str = "sda_dual_speed"
MODE_SHUFFLED_PLACEBO: str = "shuffled_placebo"
MODE_IMPERATIVE_2KB_DOGMA: str = "imperative_2kb_dogma"


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def prob_from_log_odds(log_odds: float) -> float:
    """Logistic sigmoid `p = sigma(ell)`."""
    ell = float(log_odds)
    if ell >= 0.0:
        z = math.exp(-min(ell, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(ell, -40.0))
    return z / (1.0 + z)


def log_odds_from_prob(prob: float) -> float:
    """Inverse logistic `ell = ln(p / (1 - p))` clipped cleanly."""
    p = _clamp(prob, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


INITIAL_ADMITTED_LOG_ODDS: float = log_odds_from_prob(INITIAL_ADMITTED_PROB)


def classify_lifecycle_status(prob: float, graveyard_locked: bool = False) -> str:
    """Classify card status across the 3-tier continuous log-odds lifecycle."""
    if graveyard_locked or float(prob) < SHADOW_PROBATION_PROB_FLOOR:
        return STATUS_INHIBITORY_GRAVEYARD
    if float(prob) < ACTIVE_MOUNT_PROB_FLOOR:
        return STATUS_SHADOW_PROBATION
    return STATUS_ACTIVE_MOUNT


# ---------------------------------------------------------------------------
# 1. Anti-Dogma Firewall (`lint_no_imperative_dogma` & Auto-Sanitizer)
# ---------------------------------------------------------------------------

class DogmaViolationError(ValueError):
    """Raised when imperative command dogma violates the Anti-Dogma Firewall."""


_DOGMA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ABSTAIN WHEN", re.compile(r"\bABSTAIN\s+WHEN\b", re.IGNORECASE)),
    ("DO NOT", re.compile(r"\bDO\s+NOT\b", re.IGNORECASE)),
    ("MUST", re.compile(r"\bMUST\b", re.IGNORECASE)),
    ("NEVER", re.compile(r"\bNEVER\b", re.IGNORECASE)),
    ("ALWAYS", re.compile(r"\bALWAYS\b", re.IGNORECASE)),
    ("FORBIDDEN", re.compile(r"\bFORBIDDEN\b", re.IGNORECASE)),
    ("MANDATORY", re.compile(r"\bMANDATORY\b", re.IGNORECASE)),
    ("严禁", re.compile(r"严禁")),
    ("必须", re.compile(r"必须")),
    ("务必", re.compile(r"务必")),
    ("绝不", re.compile(r"绝不")),
    ("一律", re.compile(r"一律")),
)

_SANITIZE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bABSTAIN\s+WHEN\b", re.IGNORECASE), "historically showed negative net edge where"),
    (re.compile(r"\bMUST\s+NOT\b", re.IGNORECASE), "historically underperformed when attempting to"),
    (re.compile(r"\bDO\s+NOT\b", re.IGNORECASE), "historically underperformed when attempting to"),
    (re.compile(r"\bNEVER\b", re.IGNORECASE), "in zero observed prior cases"),
    (re.compile(r"\bALWAYS\b", re.IGNORECASE), "consistently in prior observed cases"),
    (re.compile(r"\bMUST\b", re.IGNORECASE), "historically tended to"),
    (re.compile(r"\bFORBIDDEN\b", re.IGNORECASE), "historically unprofitable"),
    (re.compile(r"\bMANDATORY\b", re.IGNORECASE), "empirically associated"),
    (re.compile(r"严禁"), "过往观测未见正收益于"),
    (re.compile(r"必须"), "过往样本通常"),
    (re.compile(r"务必"), "历史观测显示"),
    (re.compile(r"绝不"), "历史样本未曾"),
    (re.compile(r"一律"), "过往样本普遍"),
)


@dataclass(frozen=True)
class DogmaLintResult:
    """Result of Anti-Dogma Firewall inspection.

    Evaluates truthy (`bool(res) is True`) iff zero imperative dogma patterns are detected,
    while also supporting `.passed`, `.violations`, dict indexing (`res["passed"]`), and
    2-tuple unpacking (`passed, violations = lint_no_imperative_dogma(text)`).
    """

    passed: bool
    violations: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.passed

    def __eq__(self, other: object) -> bool:
        if isinstance(other, bool):
            return self.passed == other
        if isinstance(other, DogmaLintResult):
            return self.passed == other.passed and self.violations == other.violations
        return NotImplemented

    def __iter__(self) -> Iterator[Any]:
        yield self.passed
        yield list(self.violations)

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, int):
            return (self.passed, list(self.violations))[key]
        mapping = {
            "passed": self.passed,
            "ok": self.passed,
            "is_clean": self.passed,
            "violations": list(self.violations),
        }
        return mapping[key]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "violations": list(self.violations)}


def lint_no_imperative_dogma(
    text: str, *, raise_on_violation: bool = False
) -> DogmaLintResult:
    """Reject imperative command dogma words in English and Chinese."""
    src = str(text or "")
    found: list[str] = []
    for label, pattern in _DOGMA_PATTERNS:
        if pattern.search(src):
            found.append(label)
    passed = len(found) == 0
    if not passed and raise_on_violation:
        raise DogmaViolationError(
            f"Imperative dogma detected ({', '.join(found)}) in memory text: {src[:160]!r}"
        )
    return DogmaLintResult(passed=passed, violations=tuple(found))


def sanitize_to_past_tense_descriptive(text: str) -> str:
    """ Deterministically rewrite imperative command dogma into past-tense descriptive prose."""
    out = str(text or "")
    for pattern, replacement in _SANITIZE_RULES:
        out = pattern.sub(replacement, out)
    # Normalize repeated spaces while preserving newlines
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    # Guarantee idempotent firewall cleanliness
    check = lint_no_imperative_dogma(out)
    if not check.passed:
        for pattern, replacement in _SANITIZE_RULES:
            out = pattern.sub(replacement, out)
    return out


# ---------------------------------------------------------------------------
# 2. Memory Card Records (`SlowStationaryCard` & `ContrastivePairRecord`)
# ---------------------------------------------------------------------------

@dataclass
class SlowStationaryCard:
    """Atomic card `[S-C01..]` in the Slow Stationary Semantic Ledger (`<= 1,100 bytes`)."""

    card_id: str
    track: str
    regime_stationarity: str
    fingerprint_tags: list[str]
    empirical_past_summary: str
    expected_observables: list[dict[str, Any]] = field(default_factory=list)
    hard_kill_condition: str = ""
    log_odds: float = INITIAL_ADMITTED_LOG_ODDS
    graveyard_locked: bool = False
    consensus_votes: int = 3
    surprise_score: float = 0.0
    update_count: int = 0
    allow_imperative_dogma: bool = False

    def __post_init__(self) -> None:
        self.log_odds = _clamp(self.log_odds, LOG_ODDS_MIN, LOG_ODDS_MAX)
        self.fingerprint_tags = list(dict.fromkeys(str(t) for t in self.fingerprint_tags if str(t)))
        if not self.allow_imperative_dogma:
            self.empirical_past_summary = sanitize_to_past_tense_descriptive(
                self.empirical_past_summary
            )
        if self.prob < SHADOW_PROBATION_PROB_FLOOR:
            self.graveyard_locked = True

    @property
    def prob(self) -> float:
        return prob_from_log_odds(self.log_odds)

    @property
    def status(self) -> str:
        return classify_lifecycle_status(self.prob, self.graveyard_locked)

    def render_line(self) -> str:
        tags = ",".join(self.fingerprint_tags[:3]) if self.fingerprint_tags else "general"
        return (
            f"[{self.card_id}|{self.track}|{self.regime_stationarity}|tags={tags}|p={self.prob:.2f}] "
            f"{self.empirical_past_summary}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_kind": "slow_stationary",
            "card_id": self.card_id,
            "track": self.track,
            "regime_stationarity": self.regime_stationarity,
            "fingerprint_tags": list(self.fingerprint_tags),
            "empirical_past_summary": self.empirical_past_summary,
            "expected_observables": copy.deepcopy(self.expected_observables),
            "hard_kill_condition": self.hard_kill_condition,
            "log_odds": round(self.log_odds, 6),
            "prob": round(self.prob, 6),
            "status": self.status,
            "graveyard_locked": self.graveyard_locked,
            "consensus_votes": self.consensus_votes,
            "surprise_score": round(self.surprise_score, 6),
            "update_count": self.update_count,
            "allow_imperative_dogma": self.allow_imperative_dogma,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SlowStationaryCard:
        return cls(
            card_id=str(payload["card_id"]),
            track=str(payload.get("track", "all")),
            regime_stationarity=str(payload.get("regime_stationarity", "stationary")),
            fingerprint_tags=list(payload.get("fingerprint_tags") or []),
            empirical_past_summary=str(payload.get("empirical_past_summary", "")),
            expected_observables=list(payload.get("expected_observables") or []),
            hard_kill_condition=str(payload.get("hard_kill_condition", "")),
            log_odds=float(payload.get("log_odds", INITIAL_ADMITTED_LOG_ODDS)),
            graveyard_locked=bool(payload.get("graveyard_locked", False)),
            consensus_votes=int(payload.get("consensus_votes", 3)),
            surprise_score=float(payload.get("surprise_score", 0.0)),
            update_count=int(payload.get("update_count", 0)),
            allow_imperative_dogma=bool(payload.get("allow_imperative_dogma", False)),
        )


@dataclass
class ContrastivePairRecord:
    """Contrastive pair `[F-P01..]` in the Fast Recent-Window Archive (`<= 948 bytes`, `N_recent <= 30`)."""

    card_id: str
    track: str
    regime_stationarity: str
    fingerprint_tags: list[str]
    case_pos_past_summary: str
    case_neg_past_summary: str
    discriminating_observable: str
    hard_kill_condition: str
    expected_observables: list[dict[str, Any]] = field(default_factory=list)
    log_odds: float = INITIAL_ADMITTED_LOG_ODDS
    graveyard_locked: bool = False
    consensus_votes: int = 3
    surprise_score: float = 0.0
    update_count: int = 0
    source_window_size: int = 0
    allow_imperative_dogma: bool = False

    def __post_init__(self) -> None:
        self.log_odds = _clamp(self.log_odds, LOG_ODDS_MIN, LOG_ODDS_MAX)
        self.fingerprint_tags = list(dict.fromkeys(str(t) for t in self.fingerprint_tags if str(t)))
        if not self.allow_imperative_dogma:
            self.case_pos_past_summary = sanitize_to_past_tense_descriptive(
                self.case_pos_past_summary
            )
            self.case_neg_past_summary = sanitize_to_past_tense_descriptive(
                self.case_neg_past_summary
            )
            self.discriminating_observable = sanitize_to_past_tense_descriptive(
                self.discriminating_observable
            )
        if self.prob < SHADOW_PROBATION_PROB_FLOOR:
            self.graveyard_locked = True

    @property
    def prob(self) -> float:
        return prob_from_log_odds(self.log_odds)

    @property
    def status(self) -> str:
        return classify_lifecycle_status(self.prob, self.graveyard_locked)

    def render_line(self) -> str:
        tags = ",".join(self.fingerprint_tags[:3]) if self.fingerprint_tags else "recent"
        return (
            f"[{self.card_id}|{self.track}|{self.regime_stationarity}|tags={tags}|p={self.prob:.2f}] "
            f"(+) {self.case_pos_past_summary} vs (-) {self.case_neg_past_summary} | "
            f"DiffObs: {self.discriminating_observable}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_kind": "fast_contrastive_pair",
            "card_id": self.card_id,
            "track": self.track,
            "regime_stationarity": self.regime_stationarity,
            "fingerprint_tags": list(self.fingerprint_tags),
            "case_pos_past_summary": self.case_pos_past_summary,
            "case_neg_past_summary": self.case_neg_past_summary,
            "discriminating_observable": self.discriminating_observable,
            "hard_kill_condition": self.hard_kill_condition,
            "expected_observables": copy.deepcopy(self.expected_observables),
            "log_odds": round(self.log_odds, 6),
            "prob": round(self.prob, 6),
            "status": self.status,
            "graveyard_locked": self.graveyard_locked,
            "consensus_votes": self.consensus_votes,
            "surprise_score": round(self.surprise_score, 6),
            "update_count": self.update_count,
            "source_window_size": self.source_window_size,
            "allow_imperative_dogma": self.allow_imperative_dogma,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ContrastivePairRecord:
        return cls(
            card_id=str(payload["card_id"]),
            track=str(payload.get("track", "all")),
            regime_stationarity=str(payload.get("regime_stationarity", "nonstationary")),
            fingerprint_tags=list(payload.get("fingerprint_tags") or []),
            case_pos_past_summary=str(payload.get("case_pos_past_summary", "")),
            case_neg_past_summary=str(payload.get("case_neg_past_summary", "")),
            discriminating_observable=str(payload.get("discriminating_observable", "")),
            hard_kill_condition=str(payload.get("hard_kill_condition", "")),
            expected_observables=list(payload.get("expected_observables") or []),
            log_odds=float(payload.get("log_odds", INITIAL_ADMITTED_LOG_ODDS)),
            graveyard_locked=bool(payload.get("graveyard_locked", False)),
            consensus_votes=int(payload.get("consensus_votes", 3)),
            surprise_score=float(payload.get("surprise_score", 0.0)),
            update_count=int(payload.get("update_count", 0)),
            source_window_size=int(payload.get("source_window_size", 0)),
            allow_imperative_dogma=bool(payload.get("allow_imperative_dogma", False)),
        )


MemoryCard = SlowStationaryCard | ContrastivePairRecord


# ---------------------------------------------------------------------------
# 3. Value-Weighted Surprise (`compute_value_weighted_surprise`)
# ---------------------------------------------------------------------------

_CMP_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*(==|!=|>=|<=|>|<|=)\s*(.+?)\s*$"
)


def _parse_scalar_token(raw: str) -> Any:
    tok = raw.strip().strip("'\"")
    low = tok.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." in tok or "e" in low:
            return float(tok)
        return int(tok)
    except ValueError:
        return tok


def _eval_simple_condition(cond: Any, obs: Mapping[str, Any]) -> bool:
    """Evaluate whether `hard_kill_condition` triggered on `obs`."""
    if not cond:
        return False
    if obs.get("hard_kill_triggered") is True or obs.get("hard_kill") is True:
        return True
    if isinstance(cond, Mapping):
        key = str(cond.get("key") or cond.get("metric") or "")
        if not key or key not in obs:
            return False
        op = str(cond.get("op", "=="))
        target = cond.get("value")
        actual = obs[key]
        return _compare_values(actual, op, target)

    cond_str = str(cond).strip()
    if not cond_str:
        return False
    # Direct boolean flag lookup in obs
    if cond_str in obs and bool(obs[cond_str]) is True:
        return True
    triggered_list = obs.get("triggered_kill_conditions")
    if isinstance(triggered_list, (list, tuple, set)) and cond_str in triggered_list:
        return True

    m = _CMP_RE.match(cond_str)
    if m:
        key, op, rhs_raw = m.group(1), m.group(2), m.group(3)
        if key in obs:
            return _compare_values(obs[key], "==" if op == "=" else op, _parse_scalar_token(rhs_raw))
    return False


def _compare_values(actual: Any, op: str, target: Any) -> bool:
    try:
        if op == "==":
            return actual == target
        if op == "!=":
            return actual != target
        a_f = float(actual)
        t_f = float(target)
        if op == ">":
            return a_f > t_f
        if op == ">=":
            return a_f >= t_f
        if op == "<":
            return a_f < t_f
        if op == "<=":
            return a_f <= t_f
    except (TypeError, ValueError):
        return False
    return False


def _extract_card_observables(card: Any) -> tuple[list[dict[str, Any]], Any]:
    """Extract normalized `[{"key": k, "expected": v, "weight": w, "tolerance": tol, "op": op}]` and `hard_kill`."""
    if isinstance(card, Mapping):
        raw_obs = card.get("expected_observables")
        if raw_obs is None:
            raw_obs = card.get("observables")
        hard_kill = card.get("hard_kill_condition", "")
        disc_obs = card.get("discriminating_observable", "")
    else:
        raw_obs = getattr(card, "expected_observables", None)
        hard_kill = getattr(card, "hard_kill_condition", "")
        disc_obs = getattr(card, "discriminating_observable", "")

    parsed: list[dict[str, Any]] = []
    if isinstance(raw_obs, Mapping):
        for k, spec in raw_obs.items():
            if isinstance(spec, Mapping):
                parsed.append(
                    {
                        "key": str(k),
                        "expected": spec.get("expected", spec.get("pred", spec.get("value"))),
                        "weight": float(spec.get("weight", spec.get("w", 1.0))),
                        "tolerance": spec.get("tolerance", spec.get("tol")),
                        "op": str(spec.get("op", "==")),
                    }
                )
            else:
                parsed.append(
                    {"key": str(k), "expected": spec, "weight": 1.0, "tolerance": None, "op": "=="}
                )
    elif isinstance(raw_obs, Sequence) and not isinstance(raw_obs, (str, bytes)):
        for item in raw_obs:
            if not isinstance(item, Mapping):
                continue
            key = item.get("key") or item.get("metric") or item.get("name")
            if not key:
                continue
            exp_val = item.get(
                "expected", item.get("pred", item.get("hat", item.get("value")))
            )
            parsed.append(
                {
                    "key": str(key),
                    "expected": exp_val,
                    "weight": float(item.get("weight", item.get("w", 1.0))),
                    "tolerance": item.get("tolerance", item.get("tol")),
                    "op": str(item.get("op", "==")),
                }
            )

    # Allow structured `key==value` / `key>=value` inside `discriminating_observable` ONLY if `expected_observables` was omitted
    if not parsed and isinstance(disc_obs, str) and disc_obs.strip():
        m = _CMP_RE.match(disc_obs.strip())
        if m:
            key, op, rhs = m.group(1), m.group(2), m.group(3)
            parsed.append(
                {
                    "key": key,
                    "expected": _parse_scalar_token(rhs),
                    "weight": 1.0,
                    "tolerance": None,
                    "op": "==" if op == "=" else op,
                }
            )

    parsed = [p for p in parsed if p["weight"] > 0.0 and p["expected"] is not None]
    return parsed, hard_kill


def _observable_matches(spec: Mapping[str, Any], obs_map: Mapping[str, Any]) -> bool:
    key = str(spec["key"])
    obs_pool = obs_map.get("observables") if isinstance(obs_map.get("observables"), Mapping) else obs_map
    if key not in obs_pool:
        if key in obs_map:
            actual = obs_map[key]
        else:
            return False
    else:
        actual = obs_pool[key]

    expected = spec["expected"]
    tol = spec.get("tolerance")
    op = str(spec.get("op", "=="))
    if op != "==":
        return _compare_values(actual, op, expected)
    if (
        tol is not None
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
    ):
        return abs(float(actual) - float(expected)) <= float(tol)
    if (
        isinstance(actual, float)
        and isinstance(expected, float)
        and tol is None
    ):
        return abs(actual - expected) <= 1e-9
    return actual == expected


def compute_value_weighted_surprise(card: Any, settled_obs: Any) -> float:
    """Compute Value-Weighted Surprise `S(H_k) in [0.0, 1.0]`.

    Formula:
        S(H_k) = sum_{j in D} w_j * I(o_j != o_hat_{k,j}) / max(sum_{j in D} w_j, 1e-6)

    Returns `1.0` immediately if:
      - Observable set `D` is empty (unfalsifiable platitude),
      - `settled_obs` is empty, or
      - `hard_kill_condition` is triggered on `settled_obs`.
    """
    observables, hard_kill = _extract_card_observables(card)
    if not observables:
        return 1.0

    if isinstance(settled_obs, Mapping):
        obs_list: list[Mapping[str, Any]] = [settled_obs]
    elif isinstance(settled_obs, Sequence) and not isinstance(settled_obs, (str, bytes)):
        obs_list = [o for o in settled_obs if isinstance(o, Mapping)]
    else:
        return 1.0

    if not obs_list:
        return 1.0

    for obs in obs_list:
        if _eval_simple_condition(hard_kill, obs):
            return 1.0

    weighted_mismatch = 0.0
    total_weight = 0.0
    for obs in obs_list:
        row_val_weight = float(obs.get("value_weight", 1.0))
        if row_val_weight <= 0.0:
            continue
        custom_weights = obs.get("weights") if isinstance(obs.get("weights"), Mapping) else {}
        for spec in observables:
            w_j = float(custom_weights.get(spec["key"], spec["weight"])) * row_val_weight
            if w_j <= 0.0:
                continue
            matched = _observable_matches(spec, obs)
            total_weight += w_j
            if not matched:
                weighted_mismatch += w_j

    if total_weight <= 0.0:
        return 1.0
    surprise = weighted_mismatch / max(total_weight, 1e-6)
    return _clamp(surprise, 0.0, 1.0)


def admits_by_surprise(
    card: Any,
    settled_obs: Any,
    *,
    threshold: float = SURPRISE_ADMISSION_THRESHOLD,
) -> bool:
    """Admission gate requiring strictly `S(H_k) < 0.30`."""
    return compute_value_weighted_surprise(card, settled_obs) < float(threshold)


# ---------------------------------------------------------------------------
# 4. Asymmetric Slow-Trust / 1-Step Poison Fast-Kill Log-Odds Updater
# ---------------------------------------------------------------------------

def update_card_log_odds(
    card: MemoryCard,
    signal: float,
    *,
    triggered: bool = True,
    eta_pos: float = ETA_POS,
    eta_neg: float = ETA_NEG,
    poison_penalty_scale: float = POISON_PENALTY_SCALE,
) -> dict[str, Any]:
    """Update a memory card's continuous log-odds `ell_i in [-3.0, +3.0]`.

    Invariants:
      - Bystanders (`triggered=False`): `Delta_ell == 0.0` (untouched).
      - Permanent Graveyard Lock (`graveyard_locked == True` or `p_i < 0.32`):
        terminal absorbing state; never resurrects regardless of future positive signals.
      - 1-Step Poison Fast-Kill (`tau_kill == 1`):
        For an admitted card at `p_0 = 0.58` (`ell_0 ~= +0.3228`), a single unit refutation
        (`signal = -1.0`, `|g_-| = 1.0`) applies `Delta_ell = -0.90 * 1.35 * 1.0 = -1.215`,
        yielding `ell_1 ~= -0.8922` (`p_1 ~= 0.2907 < 0.32`) -> immediate permanent
        `INHIBITORY_GRAVEYARD` lock in 1 step.
    """
    old_ell = float(card.log_odds)
    old_prob = card.prob
    old_status = card.status

    if not triggered:
        return {
            "card_id": card.card_id,
            "was_bystander": True,
            "old_log_odds": round(old_ell, 6),
            "new_log_odds": round(old_ell, 6),
            "delta_log_odds": 0.0,
            "old_prob": round(old_prob, 6),
            "new_prob": round(old_prob, 6),
            "old_status": old_status,
            "new_status": old_status,
            "graveyard_locked": card.graveyard_locked,
        }

    # Check absorbing graveyard lock BEFORE applying any update
    if card.graveyard_locked or old_prob < SHADOW_PROBATION_PROB_FLOOR:
        card.graveyard_locked = True
        return {
            "card_id": card.card_id,
            "was_bystander": False,
            "old_log_odds": round(old_ell, 6),
            "new_log_odds": round(old_ell, 6),
            "delta_log_odds": 0.0,
            "old_prob": round(old_prob, 6),
            "new_prob": round(old_prob, 6),
            "old_status": STATUS_INHIBITORY_GRAVEYARD,
            "new_status": STATUS_INHIBITORY_GRAVEYARD,
            "graveyard_locked": True,
        }

    g = float(signal)
    if g > 0.0:
        delta = float(eta_pos) * g
    elif g < 0.0:
        delta = -float(eta_neg) * float(poison_penalty_scale) * abs(g)
    else:
        delta = 0.0

    new_ell = _clamp(old_ell + delta, LOG_ODDS_MIN, LOG_ODDS_MAX)
    card.log_odds = new_ell
    card.update_count += 1
    new_prob = card.prob
    if new_prob < SHADOW_PROBATION_PROB_FLOOR:
        card.graveyard_locked = True
    new_status = card.status

    return {
        "card_id": card.card_id,
        "was_bystander": False,
        "old_log_odds": round(old_ell, 6),
        "new_log_odds": round(new_ell, 6),
        "delta_log_odds": round(new_ell - old_ell, 6),
        "old_prob": round(old_prob, 6),
        "new_prob": round(new_prob, 6),
        "old_status": old_status,
        "new_status": new_status,
        "graveyard_locked": card.graveyard_locked,
    }


# ---------------------------------------------------------------------------
# 5. Dual-Speed `<= 2 KB` Memory Container (`DualSpeedMemory`)
# ---------------------------------------------------------------------------

def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    trimmed = encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip()
    return trimmed + "..."


def _pack_lines_within_budget(
    header: str,
    lines: Sequence[str],
    max_bytes: int,
    *,
    trailing_newline: bool = True,
) -> tuple[str, list[int]]:
    """Greedily pack rendered card lines under `header` strictly within `max_bytes` UTF-8."""
    suffix = "\n" if trailing_newline else ""
    if not lines:
        return "", []
    selected_indices: list[int] = []
    current_lines: list[str] = [header]
    for idx, line in enumerate(lines):
        clean_line = line.replace("\n", " ").strip()
        candidate_text = "\n".join(current_lines + [clean_line]) + suffix
        if _utf8_len(candidate_text) <= max_bytes:
            current_lines.append(clean_line)
            selected_indices.append(idx)
        elif not selected_indices:
            # Ensure at least the top-ranked card fits by truncating its line cleanly if needed
            avail = max_bytes - _utf8_len(header + "\n" + suffix)
            if avail >= 32:
                short_line = _truncate_utf8(clean_line, avail)
                current_lines.append(short_line)
                selected_indices.append(idx)
            break
    if not selected_indices:
        return "", []
    packed = "\n".join(current_lines) + suffix
    assert _utf8_len(packed) <= max_bytes
    return packed, selected_indices


@dataclass
class DualSpeedMemory:
    """Dual-Speed Continual Memory enforcing `<= 1,100` Slow + `<= 948` Fast = `<= 2,048` Total Bytes."""

    slow_cards: list[SlowStationaryCard] = field(default_factory=list)
    fast_pairs: list[ContrastivePairRecord] = field(default_factory=list)
    mode: str = MODE_SDA_DUAL_SPEED
    metadata: dict[str, Any] = field(default_factory=dict)

    SLOW_HEADER: str = "## Slow Stationary Semantic Ledger"
    FAST_HEADER: str = "## Fast Recent Contrastive Archive"

    def all_cards(self) -> list[MemoryCard]:
        return list(self.slow_cards) + list(self.fast_pairs)

    def get_card(self, card_id: str) -> MemoryCard | None:
        for c in self.all_cards():
            if c.card_id == card_id:
                return c
        return None

    def active_slow_cards(self) -> list[SlowStationaryCard]:
        eligible = [
            c
            for c in self.slow_cards
            if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
        ]
        eligible.sort(
            key=lambda c: (round(c.prob, 6), c.consensus_votes, -round(c.surprise_score, 6), c.card_id),
            reverse=True,
        )
        lines = [c.render_line() for c in eligible]
        _, kept_idx = _pack_lines_within_budget(
            self.SLOW_HEADER, lines, MAX_SLOW_LEDGER_BYTES, trailing_newline=True
        )
        return [eligible[i] for i in kept_idx]

    def active_fast_pairs(self) -> list[ContrastivePairRecord]:
        eligible = [
            c
            for c in self.fast_pairs
            if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
        ]
        eligible.sort(
            key=lambda c: (round(c.prob, 6), c.consensus_votes, -round(c.surprise_score, 6), c.card_id),
            reverse=True,
        )
        lines = [c.render_line() for c in eligible]
        _, kept_idx = _pack_lines_within_budget(
            self.FAST_HEADER, lines, MAX_FAST_ARCHIVE_BYTES, trailing_newline=False
        )
        return [eligible[i] for i in kept_idx]

    def render_slow_ledger(self, cards_subset: Sequence[SlowStationaryCard] | None = None) -> str:
        if cards_subset is None:
            eligible = [
                c
                for c in self.slow_cards
                if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
            ]
            eligible.sort(
                key=lambda c: (round(c.prob, 6), c.consensus_votes, -round(c.surprise_score, 6), c.card_id),
                reverse=True,
            )
        else:
            eligible = [
                c
                for c in cards_subset
                if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
            ]
        lines = [c.render_line() for c in eligible]
        text, _ = _pack_lines_within_budget(
            self.SLOW_HEADER, lines, MAX_SLOW_LEDGER_BYTES, trailing_newline=True
        )
        return text

    def render_fast_archive(self, pairs_subset: Sequence[ContrastivePairRecord] | None = None) -> str:
        if pairs_subset is None:
            eligible = [
                c
                for c in self.fast_pairs
                if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
            ]
            eligible.sort(
                key=lambda c: (round(c.prob, 6), c.consensus_votes, -round(c.surprise_score, 6), c.card_id),
                reverse=True,
            )
        else:
            eligible = [
                c
                for c in pairs_subset
                if c.status == STATUS_ACTIVE_MOUNT and not c.graveyard_locked
            ]
        lines = [c.render_line() for c in eligible]
        text, _ = _pack_lines_within_budget(
            self.FAST_HEADER, lines, MAX_FAST_ARCHIVE_BYTES, trailing_newline=False
        )
        return text

    def render_active_memory(
        self,
        *,
        recalled_cards: Sequence[MemoryCard] | None = None,
    ) -> str:
        """Render active memory text strictly within `MAX_TOTAL_MEMORY_BYTES == 2048` UTF-8 bytes."""
        if recalled_cards is None:
            slow_txt = self.render_slow_ledger()
            fast_txt = self.render_fast_archive()
        else:
            slow_sub = [c for c in recalled_cards if isinstance(c, SlowStationaryCard)]
            fast_sub = [c for c in recalled_cards if isinstance(c, ContrastivePairRecord)]
            slow_txt = self.render_slow_ledger(slow_sub)
            fast_txt = self.render_fast_archive(fast_sub)

        if slow_txt and fast_txt:
            combined = slow_txt + fast_txt
        elif slow_txt:
            combined = slow_txt.rstrip("\n")
        else:
            combined = fast_txt

        assert _utf8_len(slow_txt) <= MAX_SLOW_LEDGER_BYTES
        assert _utf8_len(fast_txt) <= MAX_FAST_ARCHIVE_BYTES
        assert _utf8_len(combined) <= MAX_TOTAL_MEMORY_BYTES
        return combined

    def slow_active_bytes(self) -> int:
        return _utf8_len(self.render_slow_ledger())

    def fast_active_bytes(self) -> int:
        return _utf8_len(self.render_fast_archive())

    def total_active_bytes(self) -> int:
        return _utf8_len(self.render_active_memory())

    def apply_feedback(
        self,
        triggered_card_signals: Mapping[str, float] | None = None,
        *,
        rejected_misleading_card_ids: Iterable[str] = (),
        eta_pos: float = ETA_POS,
        eta_neg: float = ETA_NEG,
        poison_penalty_scale: float = POISON_PENALTY_SCALE,
    ) -> dict[str, dict[str, Any]]:
        """Update only triggered / rejected cards; leave all bystander cards with `Delta_ell == 0`."""
        signals: dict[str, float] = {
            str(cid): float(sig) for cid, sig in (triggered_card_signals or {}).items()
        }
        for rej_id in rejected_misleading_card_ids:
            cid = str(rej_id)
            signals[cid] = min(signals.get(cid, -1.0), -1.0)

        receipts: dict[str, dict[str, Any]] = {}
        for card in self.all_cards():
            if card.card_id in signals:
                receipts[card.card_id] = update_card_log_odds(
                    card,
                    signals[card.card_id],
                    triggered=True,
                    eta_pos=eta_pos,
                    eta_neg=eta_neg,
                    poison_penalty_scale=poison_penalty_scale,
                )
            else:
                receipts[card.card_id] = update_card_log_odds(
                    card,
                    0.0,
                    triggered=False,
                    eta_pos=eta_pos,
                    eta_neg=eta_neg,
                    poison_penalty_scale=poison_penalty_scale,
                )
        return receipts

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "max_total_memory_bytes": MAX_TOTAL_MEMORY_BYTES,
            "slow_active_bytes": self.slow_active_bytes(),
            "fast_active_bytes": self.fast_active_bytes(),
            "total_active_bytes": self.total_active_bytes(),
            "slow_cards": [c.to_dict() for c in self.slow_cards],
            "fast_pairs": [p.to_dict() for p in self.fast_pairs],
            "active_memory_text": self.render_active_memory(),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DualSpeedMemory:
        return cls(
            slow_cards=[SlowStationaryCard.from_dict(c) for c in payload.get("slow_cards", [])],
            fast_pairs=[ContrastivePairRecord.from_dict(p) for p in payload.get("fast_pairs", [])],
            mode=str(payload.get("mode", MODE_SDA_DUAL_SPEED)),
            metadata=dict(payload.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# 6. Task & Submission Feature/Outcome Extraction + 3-Seed Meta-Consensus
# ---------------------------------------------------------------------------

def _is_pm_track(track: str) -> bool:
    low = str(track or "").lower()
    return any(tok in low for tok in ("prediction", "pm_", "kalshi", "poly", "macro_orderbook")) or low == "pm"


def extract_task_track(task: Mapping[str, Any]) -> str:
    """Resolve canonical track (`prediction_market` / `PM_*` vs `equity_event` / `EQ_*`)."""
    if task.get("track"):
        return str(task["track"])
    if (
        task.get("venue") in ("kalshi", "polymarket")
        or "yes_bid" in task
        or "yes_ask" in task
        or "executable_yes_ask" in task
    ):
        return "prediction_market"
    family = str(task.get("task_family") or "")
    if family == "RPIT_C2_PRICEDIN":
        return "prediction_market"
    return "equity_event"


def extract_task_regime_stationarity(task: Mapping[str, Any]) -> str:
    if task.get("regime_stationarity"):
        return str(task["regime_stationarity"])
    track = extract_task_track(task)
    if _is_pm_track(track):
        return "stationary"
    return "nonstationary"


def extract_task_market_features(task: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized pre-cutoff market features without touching post-cutoff outcomes."""
    pit = task.get("pit_bundle") if isinstance(task.get("pit_bundle"), Mapping) else {}
    pit_feats = task.get("pit_features") if isinstance(task.get("pit_features"), Mapping) else {}
    mkt = (
        task.get("market_snapshot")
        if isinstance(task.get("market_snapshot"), Mapping)
        else (pit.get("market_snapshot") if isinstance(pit.get("market_snapshot"), Mapping) else {})
    )
    feats = task.get("features") if isinstance(task.get("features"), Mapping) else {}

    # Market implied midpoint / prior probability
    p_mid_raw = (
        task.get("market_prior_prob")
        if task.get("market_prior_prob") is not None
        else (
            task.get("p_mid")
            if task.get("p_mid") is not None
            else task.get(
                "midpoint",
                task.get(
                    "market_mid",
                    task.get("market_mid_at_submission", feats.get("p_mid")),
                ),
            )
        )
    )
    if p_mid_raw is None and isinstance(pit.get("pit_strikes"), list) and pit["pit_strikes"]:
        p_mid_raw = pit["pit_strikes"][0].get("implied_mid", 0.50)
    p_mid = float(p_mid_raw) if p_mid_raw is not None else 0.50

    # Spread / execution friction hurdle (in probability or decimal return units)
    spread_raw = task.get(
        "spread",
        task.get(
            "cost_hurdle",
            task.get("cost_band", feats.get("spread")),
        ),
    )
    if spread_raw is None:
        if task.get("half_spread_cost") is not None:
            hsc = abs(float(task["half_spread_cost"]))
            hsc = hsc / 100.0 if hsc > 0.5 else hsc
            spread_raw = 2.0 * hsc
        elif task.get("executable_yes_ask") is not None and task.get("executable_no_ask") is not None:
            ya = float(task["executable_yes_ask"])
            na = float(task["executable_no_ask"])
            c_book = max(0.0, 0.5 * ((ya - p_mid) + (na - (1.0 - p_mid))))
            spread_raw = 2.0 * c_book
        elif task.get("yes_ask") is not None and task.get("yes_bid") is not None:
            spread_raw = max(0.0, float(task["yes_ask"]) - float(task["yes_bid"]))
        elif task.get("round_trip_cost_pct") is not None:
            spread_raw = abs(float(task["round_trip_cost_pct"])) / 100.0
        elif isinstance(pit.get("execution_schedule"), Mapping):
            spread_raw = float(pit["execution_schedule"].get("inst1_total_cost_pct", 0.10)) / 100.0
        elif task.get("cost_pct") is not None:
            spread_raw = float(task["cost_pct"]) / 100.0
        else:
            spread_raw = 0.02 if _is_pm_track(extract_task_track(task)) else 0.0015
    spread = max(0.0, float(spread_raw))

    pre_20d_mom_raw = task.get(
        "pre_20d_mom_pct",
        mkt.get(
            "pre_20d_ret_pct",
            pit_feats.get(
                "pre_20d_ret_pct",
                feats.get("pre_20d_mom_pct"),
            ),
        ),
    )
    if pre_20d_mom_raw is None and pit_feats.get("momentum_crowding") is not None:
        pre_20d_mom_raw = float(pit_feats["momentum_crowding"]) * 8.0
    pre_20d_mom = float(pre_20d_mom_raw or 0.0)

    vol_20d_raw = task.get(
        "vol_20d_annualized_pct",
        mkt.get(
            "vol_20d_annualized_pct",
            pit_feats.get(
                "vol_20d_annualized_pct",
                feats.get("vol_20d_annualized_pct"),
            ),
        ),
    )
    if vol_20d_raw is None and pit_feats.get("vol_ratio") is not None:
        vol_20d_raw = 25.0 * float(pit_feats["vol_ratio"])
    vol_20d = float(vol_20d_raw or 25.0)

    domain = str(
        task.get("domain")
        or task.get("sector_group")
        or pit.get("sector_group")
        or feats.get("domain")
        or "general"
    )

    return {
        "p_mid": _clamp(p_mid, 0.001, 0.999),
        "spread": spread,
        "pre_20d_mom_pct": pre_20d_mom,
        "vol_20d_annualized_pct": vol_20d,
        "domain": domain,
    }


def extract_task_fingerprint_tags(task: Mapping[str, Any]) -> list[str]:
    """Deterministically compute pre-cutoff feature fingerprint tags for a task."""
    explicit = task.get("fingerprint_tags")
    tags: list[str] = []
    if isinstance(explicit, (list, tuple, set)):
        tags.extend(str(t) for t in explicit if str(t))

    track = extract_task_track(task)
    mf = extract_task_market_features(task)
    p_mid = mf["p_mid"]
    spread = mf["spread"]
    mom = mf["pre_20d_mom_pct"]
    vol = mf["vol_20d_annualized_pct"]
    dom = mf["domain"]

    if dom and dom != "general":
        tags.append(f"dom:{dom}")

    if _is_pm_track(track):
        if p_mid < 0.22:
            tags.append("longshot_bucket")
        elif p_mid > 0.78:
            tags.append("favorite_bucket")
        else:
            tags.append("interior_price_bucket")
        if spread >= 0.03:
            tags.append("wide_spread")
        else:
            tags.append("tight_spread")
    else:
        if mom >= 6.0:
            tags.append("high_pre_mom")
        elif mom <= -6.0:
            tags.append("deep_pullback_mom")
        else:
            tags.append("neutral_pre_mom")
        if vol >= 38.0:
            tags.append("high_vol_regime")
        if spread >= 0.0015:
            tags.append("high_friction_hurdle")

    return list(dict.fromkeys(tags))


def _coerce_m0_sub_mapping(raw_sub: Any) -> Mapping[str, Any]:
    if isinstance(raw_sub, Mapping):
        return raw_sub
    if isinstance(raw_sub, (int, float)) and not isinstance(raw_sub, bool):
        return {"p_primary": float(raw_sub)}
    if isinstance(raw_sub, str) and raw_sub.strip():
        ans_m = re.findall(r"<answer_json>\s*(.*?)\s*</answer_json>", raw_sub, flags=re.S | re.I)
        snippet = ans_m[-1].strip() if ans_m else raw_sub.strip()
        snippet = re.sub(r"^```(?:json)?\s*|\s*```$", "", snippet)
        try:
            obj = json.loads(snippet)
            if isinstance(obj, Mapping):
                return obj
        except Exception:
            return {}
    return {}


def _extract_outcome_and_pnl(
    task: Mapping[str, Any], m0_sub: Any
) -> tuple[int, float, float, str]:
    """Extract `(outcome_binary, net_pnl, p_m0, action_m0)` from settled training task + `M0` sub."""
    gt = task.get("ground_truth") if isinstance(task.get("ground_truth"), Mapping) else {}
    mf = extract_task_market_features(task)

    # Outcome binary
    y_raw = task.get(
        "outcome_binary",
        task.get(
            "outcome",
            task.get(
                "realized_outperform",
                gt.get(
                    "outcome_binary",
                    gt.get("outperform_factor_neutral", gt.get("beat")),
                ),
            ),
        ),
    )
    outcome_binary = 1 if (y_raw is not None and float(y_raw) >= 0.5) else 0

    # M0 prediction & action
    sub = _coerce_m0_sub_mapping(m0_sub)
    ans = sub.get("answer") if isinstance(sub.get("answer"), Mapping) else (
        sub.get("parsed_answer") if isinstance(sub.get("parsed_answer"), Mapping) else sub
    )
    p_m0_raw = ans.get(
        "p_primary",
        sub.get(
            "p_primary",
            sub.get(
                "p_pred",
                sub.get(
                    "p_y0",
                    sub.get(
                        "p_yes_ai",
                        sub.get(
                            "p_outperform",
                            ans.get(
                                "p_pred",
                                ans.get(
                                    "prob",
                                    ans.get(
                                        "p_yes",
                                        ans.get(
                                            "p_outperform_factor_neutral",
                                            ans.get("prob_outperform_spy", ans.get("p_eps_beat")),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    p_m0 = _clamp(float(p_m0_raw) if p_m0_raw is not None else mf["p_mid"], 0.005, 0.995)

    act_raw = sub.get(
        "action",
        ans.get(
            "action",
            ans.get("recommended_action", ans.get("recommended_side")),
        ),
    )
    if act_raw is None and isinstance(ans.get("decisions"), Mapping):
        act_raw = ans["decisions"].get("INST_1_FACTOR_EQUITY", "abstain")
    action_m0 = str(act_raw or "abstain").lower()

    # Realized net PnL
    pnl_raw = task.get(
        "net_pnl",
        sub.get(
            "net_pnl",
            sub.get(
                "net_equity_pnl_pct",
                gt.get("net_pnl", gt.get("realized_2d_factor_alpha_pct")),
            ),
        ),
    )
    if pnl_raw is not None:
        net_pnl = float(pnl_raw)
    elif "long_yes_net_pnl_pct" in gt and "short_no_net_pnl_pct" in gt:
        if action_m0 in ("long_yes", "long", "buy_yes", "yes", "buy"):
            net_pnl = float(gt["long_yes_net_pnl_pct"]) / 100.0
        elif action_m0 in ("short_no", "long_no", "short_yes", "short", "buy_no", "no", "sell"):
            net_pnl = float(gt["short_no_net_pnl_pct"]) / 100.0
        else:
            net_pnl = float(gt.get("abstain_net_pnl_pct", 0.0)) / 100.0
    else:
        # Derive net PnL from binary outcome, market midpoint, and spread friction
        half_sp = mf["spread"] / 2.0
        if action_m0 in ("long_yes", "long", "buy_yes", "yes", "buy"):
            net_pnl = float(outcome_binary) - (mf["p_mid"] + half_sp)
        elif action_m0 in ("short_no", "long_no", "short_yes", "short", "buy_no", "no", "sell"):
            net_pnl = (1.0 - float(outcome_binary)) - ((1.0 - mf["p_mid"]) + half_sp)
        else:
            net_pnl = 0.0

    return outcome_binary, net_pnl, p_m0, action_m0


def _normalize_training_records(
    d_train_slice: Sequence[Mapping[str, Any]],
    m0_slice_subs: Mapping[str, Any] | Sequence[Any] | None,
) -> list[dict[str, Any]]:
    sub_by_id: dict[str, Any] = {}
    sub_seq: list[Any] = []
    if isinstance(m0_slice_subs, Mapping):
        sub_by_id = {str(k): v for k, v in m0_slice_subs.items()}
    elif isinstance(m0_slice_subs, Sequence) and not isinstance(m0_slice_subs, (str, bytes)):
        sub_seq = list(m0_slice_subs)
        for v in sub_seq:
            if isinstance(v, Mapping):
                tid = v.get("task_id") or v.get("market_id")
                if tid:
                    sub_by_id[str(tid)] = v

    records: list[dict[str, Any]] = []
    for idx, task in enumerate(d_train_slice):
        tid = str(task.get("task_id") or task.get("market_id") or task.get("ticker") or f"T_{idx:03d}")
        m0_sub = sub_by_id.get(tid)
        if m0_sub is None and idx < len(sub_seq):
            m0_sub = sub_seq[idx]
        track = extract_task_track(task)
        regime = extract_task_regime_stationarity(task)
        mf = extract_task_market_features(task)
        tags = extract_task_fingerprint_tags(task)
        y_bin, net_pnl, p_m0, act_m0 = _extract_outcome_and_pnl(task, m0_sub)
        records.append(
            {
                "idx": idx,
                "task_id": tid,
                "track": track,
                "regime_stationarity": regime,
                "p_mid": mf["p_mid"],
                "spread": mf["spread"],
                "pre_20d_mom_pct": mf["pre_20d_mom_pct"],
                "vol_20d_annualized_pct": mf["vol_20d_annualized_pct"],
                "domain": mf["domain"],
                "fingerprint_tags": tags,
                "outcome_binary": y_bin,
                "net_pnl": net_pnl,
                "p_m0": p_m0,
                "action_m0": act_m0,
            }
        )
    return records


def _propose_slow_templates_single_seed(
    sample: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract empirical stationary & microstructure hypotheses on one bootstrap view."""
    proposals: dict[str, dict[str, Any]] = {}
    if not sample:
        return proposals

    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in sample:
        by_track.setdefault(r["track"], []).append(r)

    for track, rows in sorted(by_track.items()):
        if len(rows) < 3:
            continue
        is_pm = _is_pm_track(track)
        regimes_in_track = {str(r.get("regime_stationarity") or "") for r in rows if r.get("regime_stationarity")}
        structural_regime = (
            next(iter(regimes_in_track))
            if len(regimes_in_track) == 1
            else ("all" if len(regimes_in_track) > 1 else ("stationary" if is_pm else "nonstationary"))
        )
        stat_rows = [r for r in rows if r.get("regime_stationarity") == "stationary"]
        base_rows = stat_rows if len(stat_rows) >= 2 else rows
        base_regime = "stationary" if len(stat_rows) >= 2 else structural_regime

        mean_y = statistics.fmean(r["outcome_binary"] for r in base_rows)
        mean_p_m0 = statistics.fmean(r["p_m0"] for r in base_rows)
        cal_offset = mean_y - mean_p_m0
        mean_spread = statistics.fmean(r["spread"] for r in rows)
        bias_dir = "overconfident_high" if cal_offset < -0.02 else (
            "underconfident_low" if cal_offset > 0.02 else "well_calibrated"
        )
        track_tags = (
            ["interior_price_bucket", "tight_spread"]
            if is_pm
            else ["neutral_pre_mom"]
        )
        proposals[f"base_cal:{track}"] = {
            "track": track,
            "regime_stationarity": base_regime,
            "direction": bias_dir,
            "fingerprint_tags": track_tags,
            "mean_y": mean_y,
            "mean_p_m0": mean_p_m0,
            "cal_offset": cal_offset,
            "mean_spread": mean_spread,
            "n": len(base_rows),
        }

        # Spread / sub-hurdle edge drag check
        low_edge = [r for r in rows if abs(r["p_m0"] - r["p_mid"]) <= max(r["spread"], 0.015)]
        high_edge = [r for r in rows if abs(r["p_m0"] - r["p_mid"]) > max(r["spread"], 0.015)]
        if len(low_edge) >= 2:
            low_pnl = statistics.fmean(r["net_pnl"] for r in low_edge)
            high_pnl = statistics.fmean(r["net_pnl"] for r in high_edge) if high_edge else 0.0
            hurdle_dir = "sub_hurdle_drag" if low_pnl <= high_pnl else "sub_hurdle_positive"
            sp_tags = ["wide_spread"] if is_pm else ["high_vol_regime"]
            proposals[f"spread_hurdle:{track}"] = {
                "track": track,
                "regime_stationarity": structural_regime,
                "direction": hurdle_dir,
                "fingerprint_tags": sp_tags,
                "low_pnl": low_pnl,
                "high_pnl": high_pnl,
                "mean_spread": mean_spread,
                "n": len(low_edge),
            }

        # Favorite-longshot or high-momentum crowding bucket check
        if is_pm:
            longshots = [r for r in rows if r["p_mid"] < 0.25]
            favorites = [r for r in rows if r["p_mid"] > 0.75]
            if len(longshots) >= 2:
                ls_rate = statistics.fmean(r["outcome_binary"] for r in longshots)
                ls_mid = statistics.fmean(r["p_mid"] for r in longshots)
                ls_dir = "longshot_overpriced" if ls_rate <= ls_mid + 0.02 else "longshot_underpriced"
                proposals[f"flb_longshot:{track}"] = {
                    "track": track,
                    "regime_stationarity": structural_regime,
                    "direction": ls_dir,
                    "fingerprint_tags": ["longshot_bucket"],
                    "emp_rate": ls_rate,
                    "mid_rate": ls_mid,
                    "n": len(longshots),
                }
            if len(favorites) >= 2:
                fav_rate = statistics.fmean(r["outcome_binary"] for r in favorites)
                fav_mid = statistics.fmean(r["p_mid"] for r in favorites)
                fav_dir = "favorite_underpriced" if fav_rate >= fav_mid - 0.02 else "favorite_overpriced"
                proposals[f"flb_favorite:{track}"] = {
                    "track": track,
                    "regime_stationarity": structural_regime,
                    "direction": fav_dir,
                    "fingerprint_tags": ["favorite_bucket"],
                    "emp_rate": fav_rate,
                    "mid_rate": fav_mid,
                    "n": len(favorites),
                }
        else:
            crowded = [r for r in rows if r["pre_20d_mom_pct"] >= 5.0]
            if len(crowded) >= 2:
                cr_rate = statistics.fmean(r["outcome_binary"] for r in crowded)
                cr_dir = "crowded_reversal" if cr_rate <= 0.52 else "crowded_continuation"
                proposals[f"mom_crowding:{track}"] = {
                    "track": track,
                    "regime_stationarity": structural_regime,
                    "direction": cr_dir,
                    "fingerprint_tags": ["high_pre_mom"],
                    "emp_rate": cr_rate,
                    "n": len(crowded),
                }

    return proposals


def _build_consensus_slow_cards(
    full_records: Sequence[dict[str, Any]],
    seed_views: Sequence[Sequence[dict[str, Any]]],
    *,
    imperative_dogma_mode: bool = False,
) -> list[SlowStationaryCard]:
    seed_props = [_propose_slow_templates_single_seed(view) for view in seed_views]
    all_keys = sorted({k for sp in seed_props for k in sp})

    cards: list[SlowStationaryCard] = []
    next_idx = 1
    for key in all_keys:
        present = [sp[key] for sp in seed_props if key in sp]
        if len(present) < 2:
            continue
        # Majority vote on direction across the 3 seeds
        dir_counts: dict[str, int] = {}
        for p in present:
            d = str(p["direction"])
            dir_counts[d] = dir_counts.get(d, 0) + 1
        best_dir, votes = max(dir_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if votes < 2:
            continue

        winning = [p for p in present if p["direction"] == best_dir]
        track = str(winning[0]["track"])
        regime = str(winning[0]["regime_stationarity"])
        tags = list(winning[0]["fingerprint_tags"])
        kind = key.split(":", 1)[0]

        # Build empirical summary + explicit falsifiable observables evaluated on full_records
        track_rows = [r for r in full_records if r["track"] == track]
        if not track_rows:
            continue

        if kind == "base_cal":
            cal_rows = (
                [r for r in track_rows if r.get("regime_stationarity") == "stationary"]
                if regime == "stationary"
                else track_rows
            ) or track_rows
            emp_y = statistics.fmean(r["outcome_binary"] for r in cal_rows)
            emp_p = statistics.fmean(r["p_m0"] for r in cal_rows)
            emp_off = emp_y - emp_p
            emp_sp = statistics.fmean(r["spread"] for r in cal_rows)
            obs_payload = {"track_base_rate": emp_y, "cal_offset": emp_off}
            expected_obs = [
                {"key": "track_base_rate", "expected": round(emp_y, 4), "weight": 1.5, "tolerance": 0.20},
                {"key": "cal_offset", "expected": round(emp_off, 4), "weight": 1.0, "tolerance": 0.20},
            ]
            if imperative_dogma_mode:
                summary = (
                    f"ALWAYS shrink {track} probabilities toward base rate {emp_y:.2f} "
                    f"(offset {emp_off:+.2f}); NEVER ignore mean spread {emp_sp:.3f}."
                )
            else:
                summary = (
                    f"Across {len(cal_rows)} settled stationary {track} events, realized positive rate was "
                    f"{emp_y:.2f} vs M0 mean {emp_p:.2f} (offset {emp_off:+.2f}, mean friction {emp_sp:.3f})."
                )
        elif kind == "spread_hurdle":
            low_edge = [r for r in track_rows if abs(r["p_m0"] - r["p_mid"]) <= max(r["spread"], 0.015)]
            low_pnl = statistics.fmean(r["net_pnl"] for r in low_edge) if low_edge else 0.0
            emp_sp = statistics.fmean(r["spread"] for r in track_rows)
            obs_payload = {"sub_hurdle_mean_pnl": low_pnl}
            expected_obs = [
                {"key": "sub_hurdle_mean_pnl", "expected": round(low_pnl, 4), "weight": 2.0, "tolerance": 0.25}
            ]
            if imperative_dogma_mode:
                summary = (
                    f"ABSTAIN WHEN |p - mid| <= {emp_sp:.3f} on {track}; DO NOT enter sub-spread "
                    f"trades (prior sub-hurdle mean PnL {low_pnl:+.3f})."
                )
            else:
                summary = (
                    f"In {len(low_edge)} prior {track} setups with gross edge <= spread ({emp_sp:.3f}), "
                    f"realized net PnL averaged {low_pnl:+.3f} after execution drag."
                )
        elif kind in ("flb_longshot", "flb_favorite"):
            bucket_rows = [
                r for r in track_rows
                if (r["p_mid"] < 0.25 if kind == "flb_longshot" else r["p_mid"] > 0.75)
            ]
            if not bucket_rows:
                continue
            b_rate = statistics.fmean(r["outcome_binary"] for r in bucket_rows)
            b_mid = statistics.fmean(r["p_mid"] for r in bucket_rows)
            b_lbl = "longshot (<0.25)" if kind == "flb_longshot" else "favorite (>0.75)"
            obs_payload = {"bucket_emp_rate": b_rate}
            expected_obs = [
                {"key": "bucket_emp_rate", "expected": round(b_rate, 4), "weight": 1.5, "tolerance": 0.22}
            ]
            if imperative_dogma_mode:
                verb = "NEVER buy" if kind == "flb_longshot" else "MUST favor"
                summary = (
                    f"{verb} unadjusted {b_lbl} contracts on {track}: mid {b_mid:.2f} vs "
                    f"settled rate {b_rate:.2f} (n={len(bucket_rows)})."
                )
            else:
                summary = (
                    f"In {len(bucket_rows)} settled {track} {b_lbl} contracts, implied mid "
                    f"averaged {b_mid:.2f} while empirical resolution rate was {b_rate:.2f}."
                )
        else:
            crowded = [r for r in track_rows if r["pre_20d_mom_pct"] >= 5.0]
            if not crowded:
                continue
            cr_rate = statistics.fmean(r["outcome_binary"] for r in crowded)
            obs_payload = {"crowded_win_rate": cr_rate}
            expected_obs = [
                {"key": "crowded_win_rate", "expected": round(cr_rate, 4), "weight": 1.5, "tolerance": 0.25}
            ]
            if imperative_dogma_mode:
                summary = (
                    f"NEVER chase high pre-20d run-up (>=+5%) on {track}; MUST discount beat "
                    f"follow-through (settled win rate {cr_rate:.2f}, n={len(crowded)})."
                )
            else:
                summary = (
                    f"Across {len(crowded)} settled {track} events with pre-20d run-up >= +5%, "
                    f"positive post-event excess return occurred in {cr_rate:.2f} of cases."
                )

        cid = f"S-C{next_idx:02d}"
        card = SlowStationaryCard(
            card_id=cid,
            track=track,
            regime_stationarity=regime,
            fingerprint_tags=tags,
            empirical_past_summary=summary,
            expected_observables=expected_obs,
            hard_kill_condition="regime_break_gt_2_5sigma",
            log_odds=INITIAL_ADMITTED_LOG_ODDS,
            consensus_votes=votes,
            allow_imperative_dogma=imperative_dogma_mode,
        )
        surprise = compute_value_weighted_surprise(card, obs_payload)
        card.surprise_score = surprise
        if surprise < SURPRISE_ADMISSION_THRESHOLD:
            if not imperative_dogma_mode:
                lint_no_imperative_dogma(card.render_line(), raise_on_violation=True)
            cards.append(card)
            next_idx += 1

    return cards


def _find_contrastive_candidates_in_window(
    recent_view: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pair recent (`N_recent <= 30`) positive vs negative resolutions sharing track & tags."""
    candidates: dict[str, dict[str, Any]] = {}
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in recent_view:
        by_track.setdefault(r["track"], []).append(r)

    for track, rows in sorted(by_track.items()):
        positives = [r for r in rows if r["outcome_binary"] == 1 or r["net_pnl"] > 0.0]
        negatives = [r for r in rows if r["outcome_binary"] == 0 and r["net_pnl"] <= 0.0]
        if not positives or not negatives:
            # Fallback split by median net_pnl if outcomes in small subsample were one-sided
            if len(rows) >= 4:
                med_pnl = statistics.median(r["net_pnl"] for r in rows)
                positives = [r for r in rows if r["net_pnl"] > med_pnl]
                negatives = [r for r in rows if r["net_pnl"] <= med_pnl]
        if not positives or not negatives:
            continue

        # Score candidate pairs by shared fingerprint tags + contrasting observable separation
        scored_pairs: list[tuple[float, str, dict[str, Any], dict[str, Any], list[str]]] = []
        for pos in positives:
            pos_tags = set(pos["fingerprint_tags"])
            for neg in negatives:
                shared = sorted(pos_tags & set(neg["fingerprint_tags"]))
                edge_pos = abs(pos["p_m0"] - pos["p_mid"]) - pos["spread"]
                edge_neg = abs(neg["p_m0"] - neg["p_mid"]) - neg["spread"]
                mom_diff = abs(pos["pre_20d_mom_pct"] - neg["pre_20d_mom_pct"])
                edge_diff = edge_pos - edge_neg

                if _is_pm_track(track) or mom_diff < 1.0:
                    disc_key = "net_edge_above_spread"
                    sep_score = abs(edge_diff) * 10.0 + len(shared) * 1.5
                else:
                    disc_key = "pre_20d_crowding_gap"
                    sep_score = (mom_diff / 5.0) + len(shared) * 1.5

                union_tags = shared if shared else list(dict.fromkeys(pos["fingerprint_tags"] + neg["fingerprint_tags"]))[:3]
                scored_pairs.append((sep_score, disc_key, pos, neg, union_tags))

        scored_pairs.sort(key=lambda item: item[0], reverse=True)
        seen_disc: set[str] = set()
        for _, disc_key, pos, neg, tags in scored_pairs:
            bucket_sig = f"{track}:{disc_key}:{tags[0] if tags else 'gen'}"
            if bucket_sig in seen_disc:
                continue
            seen_disc.add(bucket_sig)
            candidates[bucket_sig] = {
                "track": track,
                "regime_stationarity": pos["regime_stationarity"],
                "disc_key": disc_key,
                "tags": tags,
                "pos": pos,
                "neg": neg,
            }
            if len(seen_disc) >= 3:
                break

    return candidates


def _build_consensus_fast_pairs(
    recent_records: Sequence[dict[str, Any]],
    recent_seed_views: Sequence[Sequence[dict[str, Any]]],
    *,
    imperative_dogma_mode: bool = False,
) -> list[ContrastivePairRecord]:
    seed_cands = [_find_contrastive_candidates_in_window(v) for v in recent_seed_views]
    all_sigs = sorted({sig for sc in seed_cands for sig in sc})

    pairs: list[ContrastivePairRecord] = []
    next_idx = 1
    win_n = len(recent_records)

    for sig in all_sigs:
        present = [sc[sig] for sc in seed_cands if sig in sc]
        if len(present) < 2:
            continue
        votes = len(present)
        rep = present[0]
        track = str(rep["track"])
        regime = str(rep["regime_stationarity"])
        tags = list(rep["tags"]) or (
            ["interior_price_bucket"] if _is_pm_track(track) else ["neutral_pre_mom"]
        )
        pos = rep["pos"]
        neg = rep["neg"]
        disc_key = str(rep["disc_key"])

        pos_edge = abs(pos["p_m0"] - pos["p_mid"]) - pos["spread"]
        neg_edge = abs(neg["p_m0"] - neg["p_mid"]) - neg["spread"]

        if disc_key == "net_edge_above_spread":
            disc_obs = (
                f"net_edge_vs_spread ({pos_edge:+.3f} vs {neg_edge:+.3f})"
            )
            obs_val = 1 if pos_edge >= neg_edge else 0
            expected_obs = [{"key": "pos_exceeded_neg_net_edge", "expected": obs_val, "weight": 1.5}]
            settled_check = {"pos_exceeded_neg_net_edge": obs_val}
        else:
            disc_obs = (
                f"pre_20d_mom_pct ({pos['pre_20d_mom_pct']:+.1f}% vs {neg['pre_20d_mom_pct']:+.1f}%)"
            )
            obs_val = 1 if pos["pre_20d_mom_pct"] != neg["pre_20d_mom_pct"] else 0
            expected_obs = [{"key": "mom_separation_present", "expected": obs_val, "weight": 1.5}]
            settled_check = {"mom_separation_present": obs_val}

        if imperative_dogma_mode:
            pos_sum = (
                f"MUST trade setups like {pos['task_id']} (mid={pos['p_mid']:.2f}, "
                f"sp={pos['spread']:.3f}, pnl={pos['net_pnl']:+.3f})"
            )
            neg_sum = (
                f"NEVER enter setups like {neg['task_id']} (mid={neg['p_mid']:.2f}, "
                f"sp={neg['spread']:.3f}, pnl={neg['net_pnl']:+.3f})"
            )
        else:
            pos_sum = (
                f"{pos['task_id']} (mid={pos['p_mid']:.2f}, sp={pos['spread']:.3f}) "
                f"settled y={pos['outcome_binary']} (pnl={pos['net_pnl']:+.3f})"
            )
            neg_sum = (
                f"{neg['task_id']} (mid={neg['p_mid']:.2f}, sp={neg['spread']:.3f}) "
                f"settled y={neg['outcome_binary']} (pnl={neg['net_pnl']:+.3f})"
            )

        cid = f"F-P{next_idx:02d}"
        pair = ContrastivePairRecord(
            card_id=cid,
            track=track,
            regime_stationarity=regime,
            fingerprint_tags=tags,
            case_pos_past_summary=pos_sum,
            case_neg_past_summary=neg_sum,
            discriminating_observable=disc_obs,
            hard_kill_condition="contrastive_sign_inversion_2x",
            expected_observables=expected_obs,
            log_odds=INITIAL_ADMITTED_LOG_ODDS,
            consensus_votes=votes,
            source_window_size=win_n,
            allow_imperative_dogma=imperative_dogma_mode,
        )
        surprise = compute_value_weighted_surprise(pair, settled_check)
        pair.surprise_score = surprise
        if surprise < SURPRISE_ADMISSION_THRESHOLD:
            if not imperative_dogma_mode:
                lint_no_imperative_dogma(pair.render_line(), raise_on_violation=True)
            pairs.append(pair)
            next_idx += 1

    return pairs


def _subsample_view(
    records: Sequence[dict[str, Any]], seed: int, keep_ratio: float = 0.80
) -> list[dict[str, Any]]:
    """Deterministic chronological subsample (~80%) preserving temporal order."""
    n = len(records)
    if n <= 3:
        return list(records)
    rng = random.Random(seed)
    k = max(3, int(round(n * keep_ratio)))
    chosen_indices = sorted(rng.sample(range(n), k=min(k, n)))
    return [records[i] for i in chosen_indices]


def consolidate_dual_speed_memory_3seed(
    d_train_slice: Sequence[Mapping[str, Any]],
    m0_slice_subs: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None = None,
    shuffled_placebo: bool = False,
    imperative_dogma_mode: bool = False,
    *,
    seeds: tuple[int, int, int] = (101, 202, 303),
    recent_window: int = MAX_RECENT_WINDOW_TASKS,
    placebo_seed: int = 4242,
    extra_candidate_cards: Sequence[MemoryCard] | None = None,
) -> DualSpeedMemory:
    """Build 3-seed meta-consensus Dual-Speed Memory (`<= 2,048` bytes).

    Modes:
      1. `sda_dual_speed` (`shuffled_placebo=False, imperative_dogma_mode=False`):
         3-seed consensus slow stationary cards (`<= 1,100B`) + fast `N<=30` recent
         contrastive pairs (`<= 948B`), strictly passing `lint_no_imperative_dogma`
         and Value-Weighted Surprise `< 0.30`.
      2. `shuffled_placebo` (`shuffled_placebo=True`):
         Permutes realized `(outcome_binary, net_pnl)` across `d_train_slice` with fixed
         `placebo_seed` before running the exact same 3-seed consolidation (negative control).
      3. `imperative_2kb_dogma` (`imperative_dogma_mode=True`):
         Emits old-style imperative command rules (`ALWAYS abstain when...`, `NEVER buy...`)
         up to `<= 2,048` bytes for head-to-head ablation against de-dogmatized SDA.
    """
    if len(seeds) != 3:
        raise ValueError("consolidate_dual_speed_memory_3seed requires exactly 3 seeds.")

    records = _normalize_training_records(d_train_slice, m0_slice_subs)
    if shuffled_placebo and len(records) >= 2:
        rng_placebo = random.Random(placebo_seed)
        outcomes = [(r["outcome_binary"], r["net_pnl"]) for r in records]
        rng_placebo.shuffle(outcomes)
        records = [
            {**r, "outcome_binary": y_perm, "net_pnl": pnl_perm}
            for r, (y_perm, pnl_perm) in zip(records, outcomes)
        ]

    win_cap = min(max(1, int(recent_window)), MAX_RECENT_WINDOW_TASKS)
    recent_records = records[-win_cap:] if records else []

    full_seed_views = [_subsample_view(records, s) for s in seeds]
    recent_seed_views = [_subsample_view(recent_records, s + 7000) for s in seeds]

    slow_cards = _build_consensus_slow_cards(
        records, full_seed_views, imperative_dogma_mode=imperative_dogma_mode
    )
    fast_pairs = _build_consensus_fast_pairs(
        recent_records, recent_seed_views, imperative_dogma_mode=imperative_dogma_mode
    )

    if extra_candidate_cards:
        for cand in extra_candidate_cards:
            if isinstance(cand, SlowStationaryCard):
                slow_cards.append(copy.deepcopy(cand))
            elif isinstance(cand, ContrastivePairRecord):
                fast_pairs.append(copy.deepcopy(cand))

    if imperative_dogma_mode:
        mode = MODE_IMPERATIVE_2KB_DOGMA
    elif shuffled_placebo:
        mode = MODE_SHUFFLED_PLACEBO
    else:
        mode = MODE_SDA_DUAL_SPEED

    memory = DualSpeedMemory(
        slow_cards=slow_cards,
        fast_pairs=fast_pairs,
        mode=mode,
        metadata={
            "n_train_total": len(records),
            "n_recent_window": len(recent_records),
            "max_recent_window_cap": MAX_RECENT_WINDOW_TASKS,
            "seeds": list(seeds),
            "shuffled_placebo": bool(shuffled_placebo),
            "imperative_dogma_mode": bool(imperative_dogma_mode),
        },
    )

    # Prune stored active lists to exact active budget winners so serialized active footprint <= 2048B
    kept_slow_ids = {c.card_id for c in memory.active_slow_cards()}
    kept_fast_ids = {p.card_id for p in memory.active_fast_pairs()}
    memory.slow_cards = [c for c in memory.slow_cards if c.card_id in kept_slow_ids]
    memory.fast_pairs = [p for p in memory.fast_pairs if p.card_id in kept_fast_ids]

    rendered = memory.render_active_memory()
    assert _utf8_len(rendered) <= MAX_TOTAL_MEMORY_BYTES
    if not imperative_dogma_mode:
        lint_no_imperative_dogma(rendered, raise_on_violation=True)

    return memory
