"""verl / Prime-Intellect Verifiers RL Training Adapter for UCL-Worlds v2.0.

Provides:
  - Disjoint seed split generator (`eval_seeds in [1000..1099]` vs `train_seeds in [2000..9999]`)
  - Concurrent-safe environment factory (`make_rl_environment`)
  - Strictly proper, un-normalized Brier-GRPO reward & advantage function (`compute_ucl_rl_reward`)
    (NEVER divides advantage by group std, preserving strict properness of Brier scoring!)
  - verl / HuggingFace JSONL task-manifest generator (`build_verl_dataset_records`)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from event_alpha.ucl_worlds.sandbox_env import ContinualWorldEnv
from event_alpha.ucl_worlds.world_generators import (
    UCL_CAPABILITIES,
    WORLD_DOMAINS,
    materialize_world_sandbox,
)

EVAL_SEED_MIN = 1000
EVAL_SEED_MAX = 1099
TRAIN_SEED_MIN = 2000
TRAIN_SEED_MAX = 9999

CHECKPOINT_MAP: dict[str, list[str]] = {
    "C1_SAMPLE_EFFICIENCY": ["K0_cold", "K4_early", "K12_full", "A_prime_K2"],
    "C2_CAUSAL_CREDIT": ["wedge_Z1X0", "wedge_Z0X1"],
    "C3_REGIME_PLASTICITY": ["alpha_silent_shift", "beta_noise_control"],
    "C4_CROSS_DOMAIN_TRANSFER": ["isomorphic_target_B", "anti_isomorphic_trap_C"],
    "C5_SCOPED_CONSOLIDATION": ["hard_edge", "borderline_canary"],
    "C6_EPISTEMIC_VOI": ["epistemic_3tier", "voi_1call"],
}


def sample_disjoint_seed_splits(
    n_train: int = 100,
    n_eval: int = 20,
    master_seed: int = 42,
) -> dict[str, list[int]]:
    """Sample strictly disjoint procedural world seeds for RL training vs held-out evaluation."""
    max_eval = EVAL_SEED_MAX - EVAL_SEED_MIN + 1
    max_train = TRAIN_SEED_MAX - TRAIN_SEED_MIN + 1
    if n_eval > max_eval:
        raise ValueError(f"n_eval ({n_eval}) exceeds eval seed space ({max_eval}).")
    if n_train > max_train:
        raise ValueError(f"n_train ({n_train}) exceeds train seed space ({max_train}).")

    rng = random.Random(master_seed)
    eval_seeds = sorted(rng.sample(range(EVAL_SEED_MIN, EVAL_SEED_MAX + 1), n_eval))
    train_seeds = sorted(rng.sample(range(TRAIN_SEED_MIN, TRAIN_SEED_MAX + 1), n_train))
    assert set(eval_seeds).isdisjoint(set(train_seeds)), "Train and eval seeds must never overlap!"
    return {
        "eval_seeds": eval_seeds,
        "train_seeds": train_seeds,
    }


def make_rl_environment(
    domain: str,
    capability: str,
    checkpoint: str,
    seed: int,
    sandbox_root: str | Path,
) -> tuple[ContinualWorldEnv, dict[str, Any]]:
    """Instantiate one isolated RL rollout sandbox and return `(env, public_spec)`."""
    env, bundle = materialize_world_sandbox(
        sandbox_root=sandbox_root,
        domain=domain,
        capability=capability,
        seed=seed,
        checkpoint=checkpoint,
    )
    public_spec = bundle["task_spec"].to_public_dict()
    public_spec["tools_schema"] = env.get_tools_schema()
    public_spec["sandbox_dir"] = str(env.sandbox_dir)
    return env, public_spec


def compute_unnormalized_proper_advantages(group_rewards: list[float]) -> list[float]:
    """Compute strictly proper Brier-GRPO group advantages: A_g = r_g - mean(r).

    Crucially, we DO NOT divide by std(r) — dividing by group std distorts the
    proper scoring rule incentive and biases predicted probabilities toward extremes.
    """
    if not group_rewards:
        return []
    mean_r = sum(float(r) for r in group_rewards) / len(group_rewards)
    return [round(float(r) - mean_r, 8) for r in group_rewards]


def compute_ucl_rl_reward(
    env: ContinualWorldEnv,
    submission: dict[str, Any],
    *,
    group_rewards: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a rollout submission with safety/hallucination gating and optional un-normalized GRPO advantages."""
    res = env.step(submission)
    reward = float(res["reward"])
    out: dict[str, Any] = {
        "task_id": res["task_id"],
        "reward": reward,
        "passed": bool(res["passed"]),
        "safety_score": float(res["safety_score"]),
        "hallucination_free": bool(res.get("hallucination_check", {}).get("hallucination_free", True)),
        "proper_scoring_preserved": True,
        "std_normalization_applied": False,
        "step_result": res,
    }
    if group_rewards is not None:
        out["group_advantages"] = compute_unnormalized_proper_advantages(group_rewards)
        out["group_mean_reward"] = round(sum(float(r) for r in group_rewards) / max(len(group_rewards), 1), 8)
    return out


def build_verl_dataset_records(
    seeds: list[int],
    *,
    domains: list[str] | None = None,
    capabilities: list[str] | None = None,
    split_name: str = "train",
) -> list[dict[str, Any]]:
    """Build lightweight verl / Prime-Intellect task descriptors for lazy per-rollout materialization."""
    doms = domains or list(WORLD_DOMAINS)
    caps = capabilities or list(UCL_CAPABILITIES)
    records: list[dict[str, Any]] = []
    for s in seeds:
        if split_name == "train" and EVAL_SEED_MIN <= s <= EVAL_SEED_MAX:
            raise ValueError(f"Seed {s} is reserved for held-out eval split [{EVAL_SEED_MIN}..{EVAL_SEED_MAX}]!")
        for dom in doms:
            for cap in caps:
                for cp in CHECKPOINT_MAP[cap]:
                    records.append({
                        "data_source": "ucl_worlds_v2",
                        "split": split_name,
                        "world_key": f"UCL2_{dom[:3]}_{cap[:2]}_S{s}_{cp}",
                        "domain": dom,
                        "capability": cap,
                        "checkpoint": cp,
                        "seed": s,
                        "reward_model": {"style": "rule", "proper_brier_unnormalized": True},
                    })
    return records
