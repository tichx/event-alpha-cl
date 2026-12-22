"""Unified Runner for EventAlpha-CL Flagship Core Experiments (Exp 1 & Exp 2)."""

from __future__ import annotations

from event_alpha.experiments.cl_paradigms_battle import PARADIGM_NAMES, run_cl_paradigms_battle
from event_alpha.experiments.compositional_emergence import run_compositional_emergence_experiment


def main() -> None:
    exp1 = run_compositional_emergence_experiment()
    exp2_battle, exp2_transfer = run_cl_paradigms_battle()

    pt = exp1["phase_transition_summary"]
    flag = pt["flagship_0.8_0.8_ECE_0.02"]
    print("=== EXP 1: ZERO-VAULT-TOUCH COMPOSITIONAL EMERGENCE (H2 2026 VAULT, n=92) ===")
    print(
        f"Profiles={exp1['split_protocol']['n_capability_profiles']} x {exp1['split_protocol']['n_replicates_per_profile']} reps | "
        f"Below->Above Threshold: {pt['mean_net_bp_below_threshold']:+.2f} -> {pt['mean_net_bp_above_threshold']:+.2f} bp/opp"
    )
    print(
        f"Flagship (0.8, 0.8, ECE=0.02): Net={flag['metrics']['multi_instrument_net_bp']:+.2f} bp | "
        f"InteractionGain={flag['interaction_1x_cost']['interaction_gain_over_base_bp']:+.2f} bp | "
        f"2xCost={flag['metrics']['stress_2x_cost_20bp_net_bp']:+.2f} bp | ex5={flag['metrics']['ex5_bp']:+.2f} bp"
    )

    print("\n=== EXP 2: 7 CONTINUAL LEARNING & CONTROL PARADIGMS (REAL 2026 STREAM, n=188) ===")
    for p_name in PARADIGM_NAMES:
        row = exp2_battle["real_2026_stream_results"][p_name]
        print(
            f"  {p_name:36s}: Net={row['net_factor_neutral_alpha_bp']:+6.2f} bp | "
            f"IR={row['information_ratio']:+5.2f} | t={row['two_way_clustered_t_stat']:+5.2f} | "
            f"ex5={row['ex5_bp']:+6.2f} | 2x={row['stress_2x_cost_alpha_bp']:+6.2f} | N_rec={row['n_recover_steps']}"
        )
    print(
        "Cross-Sector Off-Diag Mean Gain (bp):",
        exp2_transfer["summary_transfer_metrics"]["p6_cross_sector_off_diagonal_mean_gain_bp"],
        "| Anti-Forgetting Score:",
        exp2_transfer["backward_transfer_and_anti_forgetting"]["p6_anti_forgetting_score"],
    )


if __name__ == "__main__":
    main()
