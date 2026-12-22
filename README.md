# EventAlpha-SDA v4.0 (`event-alpha-cl`)

**Scaling Continual Probability Resolution, Regime-Aware Non-Parametric Arbitration, and Strictly Proper Brier-GRPO Across a 336-Task Zero-Leakage Real-World Benchmark**

- **Paper Manuscript**: [`docs/EventAlpha_CL_Paper.md`](docs/EventAlpha_CL_Paper.md)
- **Verified Empirical Artifacts**: [`data/v4_sda/experiment_results/v4_master_scorecard.json`](data/v4_sda/experiment_results/v4_master_scorecard.json) · [`v4_scaling_curve.json`](data/v4_sda/experiment_results/v4_scaling_curve.json) · [`v4_changed_actions_ledger.jsonl`](data/v4_sda/experiment_results/v4_changed_actions_ledger.jsonl) · [`v4_tiktoken_receipt_ledger.json`](data/v4_sda/experiment_results/v4_tiktoken_receipt_ledger.json)
- **Contact**: Tiancheng Xu (`nx@berkeley.edu`, UC Berkeley)

---

## Overview

`EventAlpha-SDA v4.0` is an open-source, zero-hindsight continual-learning (CL) benchmark and architecture grounded in real-world probabilistic forecasting and event-driven market settlements. Rather than relying on static corpora or synthetic rules, it evaluates autonomous agents across **336 completely disjoint real-world events** (`D_train_240` historical experience pool $\to$ locked future blind exam `D_eval_fixed_96`) with:

- **100% Strict Per-Track Temporal Firewalls** ($\max T_{\text{resolve}}(\text{train}) < \min T_{\text{cutoff}}(\text{eval})$) and **0 `event_cluster_id` overlap** across all 336 events (`120+48` `PM_DOJO_KALSHI`, `60+24` `EQ_VOL_STRADDLE`, `60+24` `EQ_PEAD_SUPPLY`; 50% stationary / 50% non-stationary).
- **100% Pre-Cutoff Full-Text Evidence Coverage** (`96/96` locked evaluation tasks include verbatim pre-cutoff `/fetch` excerpts) to eliminate thin-snippet asymmetry against contemporaneous market prices.
- **Clean-Room Isolation (`1 Task = 1 Isolated Call`)**: All 18 experimental arms were executed across **`1,643` unique physical isolated LLM calls** (`11,286,942` `tiktoken:o200k_base` tokens) with zero multi-task prompt batching.
- **Alpha-First & Murphy-Frontier Evaluation**: Eliminates misleading rubric "pass rates" in favor of Brier Score, Murphy `Reliability / Resolution` decomposition, net-of-cost Unit & Sized PnL, `Ex-Top-3` outlier-stripped return, SEI 6-D risk metrics (`CVaR_5%`, `NTR`, `NTS`, `ECM`), `2×2` Möbius cross-swaps, and 5,000-draw event-cluster bootstrap $p$-values.

---

## Core Architectural Innovations & Verified Findings (`D_eval_fixed_96`, `N = 96`)

| Experimental Arm | Brier ↓ | Murphy `Rel` ↓ | Murphy `Res` ↑ | Unit Net PnL/Opp | Sized Net PnL/Opp | `Ex-Top-3` Unit | SEI `CVaR_5%` | Online Cost (`ECM`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Market_Prior` | `0.2169` | `0.0124` | `0.0368` | `+0.00%` | `+0.00%` | `+0.00%` | — | `$0.00` |
| `Pro_M0_Stateless` ($N=0$) | `0.2278` | `0.0160` | `0.0323` | `+0.17%` | `-0.02%` | `-1.81%` | `0.00%` | `$3.89` (`1.00×`) |
| `Pro_Imperative_2KB_Dogma_N240` | `0.2277` | `0.0260` | `0.0456` | `-0.33%` | `-0.02%` | `-1.93%` | **`-86.77%`** | `$2.04` (`1.91×`) |
| `Pro_EventAlpha_SDA_V4_N60` *(Regime-Decayed Peak)* | `0.2270` | `0.0167` | `0.0354` | **`+0.91%`** | **`+0.20%`** | **`-1.08%`** | `-9.03%` | `$8.30` (`0.47×`) |
| `Pro_EventAlpha_SDA_V4_N240` *(+5s Quant Gate)* | **`0.2268`** | `0.0160` | **`0.0371`** | `+0.37%` | `+0.13%` | `-1.62%` | **`-3.23%`** | `$7.57` (`0.51×`) |
| `Pro_EventAlpha_SDA_V4_Stateful_N240` *(Online Graveyard)* | `0.2270` | **`0.0152`** | `0.0346` | `+0.37%` | `+0.13%` | `-1.62%` | **`-3.23%`** | `$7.57` (`13` blocks) |
| `StrongToWeak_FlashExec_SDA_V4_N30` *(Pro $\to$ Flash)* | `0.2344` | `0.0298` | `0.0375` | **`+0.90%`** | **`+0.43%` (#1)** | `-1.09%` | `-14.81%` | **`$0.96` (`4.06×`)** |
| `StrongToWeak_FlashExec_SDA_V4_N240` *(Pro $\to$ Flash)* | `0.2320` | `0.0230` | `0.0343` | `+0.51%` | `+0.13%` | `-1.47%` | **`-3.66%`** | **`$0.99` (`3.93×`)** |
| `Parametric_StdNorm_GRPO_Control_N240` *(Std-Divided)* | **`0.3515`**\* | **`0.1241`** | `0.0184` | **`-1.93%`** | **`-0.99%`** | `-3.35%` | `-104.61%` | `$3.89` (`1.00×`) |
| `Parametric_Proper_Brier_NoStd_N15` *(Recent Un-Norm)* | **`0.2227`** | `0.0182` | **`0.0464`** | **`+2.80%`** | — | **`+0.36%`** | — | `$3.89` (`1.00×`) |

- **1. Anti-Dogma Dual-Speed Memory & Regime Quarantine (`event_alpha/v4_sda/upgrades_v4.py`)**: Exponential recency decay ($\tau_{\text{nonstat}}=45\text{d}, \tau_{\text{stat}}=240\text{d}$) + Rolling Two-Window Z-Quarantine eliminates mid-scale regime dilution (`N=60` peak `+0.91%/opp`) and cuts tail risk `26.8×` vs. imperative playbooks (`CVaR_5% = -3.23%` vs. `-86.77%`).
- **2. `< 5.0s` Pure-AST Walk-Forward Quant Gate (`event_alpha/v3_sda/quant_gate.py`)**: Vetoes over-conservative shrinkers and `100%` of shuffled-outcome placebo tools (`500/500` shuffles), lifting overall `Pro` Resolution above `Market_Prior` (`0.0371–0.0383` vs. `0.0368`).
- **3. Evidence-Anchored SHA-256 Blinded Stage R2b & 1-Step Poison Graveyard**: Rejects `74.5%` of shuffled-placebo drafts under complete origin blinding; chronological `tau_kill=1` graveyard persistence locks 3 refuted cards and prevents `13` subsequent poison recalls (`0.0` bystander drift).
- **4. Strictly Proper Un-Normalized `Brier-GRPO` vs. `Std-Normalized GRPO`**: Proves algebraically and empirically that dividing group-rollout advantage $A_g = r_g - \bar{r}$ by $\text{std}_g(r)$ destroys quadratic calibration (`Brier = 0.3515`, `p = 0.0004`), whereas un-normalized `Proper Brier-GRPO` pierces the Murphy Resolution Wall (`Res = 0.046–0.052`, achieving positive outlier-stripped `Ex-Top-3 = +0.36%/opp`).
- **5. Strong-to-Weak Compute Arbitrage**: Mounting `Pro`'s offline archive onto `Flash` online SDA achieves the `#1` Sized Net PnL (`+0.43%/opp`, `+41.3%` cum) at `4.06×` lower online cost than stateless `Pro`.

---

## Quickstart & Verification (`91/91` Automated Tests)

```bash
pip install --no-build-isolation -e .

# Run full 91-test verification suite (V1 + V2 Real-PIT + Live Arena + V3 + V4 EventAlpha-SDA)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Verify 336-task V4 Dual-Pool Corpus firewalls & zero-leakage invariants
python3 -m event_alpha.v4_sda.corpus_builder_v4

# Inspect V4 18-arm Master Scorecard & Scaling Curve
python3 -c 'import json; d=json.load(open("data/v4_sda/experiment_results/v4_master_scorecard.json")); print(list(d["scorecards"].keys()))'
```

## License

MIT License.
