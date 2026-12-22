# Public Pre-Event Expert Judgments Mapped to Human-Core-24

> **Honesty & Methodological Caveat:** This file documents **real, dated, pre-event public analyst/PM statements** retrieved from open web sources and post-hoc mapped onto [human_expert_exam_packet.json](file:///home/antigravity/event_alpha_bench/data/meta_eval/human_expert_exam_packet.json). It is **not** a substitute for recruiting human experts to sit the anonymized 24-question exam:
> - **Coverage is 1/24 (`HC_VAULT_01`, NVDA Q3 FY27 earnings, Nov 2026).** Sixteen of the 24 exam items are synthetic/counterfactual scenarios that can never have public pre-event analyst coverage; six other real-event items had no freely accessible, mappable named pre-event call.
> - Experts addressed at most 3 of the 9 sub-fields of `HC_VAULT_01` (EPS beat, Q4 guidance, own-stock direction); unaddressed sub-fields (peer rotation, 3-day straddle, liquidity trap) were filled with Market-Consensus defaults, so the official composite score (`0.40–0.60`) mostly reflects those defaults.
> - Verbal-to-probability mapping is subjective (see `mapping_rules` in [public_expert_judgments.json](file:///home/antigravity/event_alpha_bench/data/meta_eval/public_expert_judgments.json)); `n = 5` on a single event provides **no statistical power**.
> - Buy/undervalued sell-side ratings reflect multi-quarter valuation theses rather than explicit 1-day post-earnings calls.

## Named Pre-Event Experts (`HC_VAULT_01` — NVDA Q3 FY27, Pre-Release Nov 12–17, 2026)

| Expert | Firm & Role | Pre-Event Date | Coverage | Primary Calls Correct | Expressed-Prob Brier ↓ | Mapped 1D Own-Stock Call (Realized: `-2.585%`) | Official Scorer Outcome Score | Portfolio Net % (w/ defaults) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Timothy Arcuri** | UBS (sell-side semis analyst) | 2026-11-16 | 1/24 | 2/3 (66.7%) | 0.0082 | `long` (wrong) | 0.40 | +3.064% |
| **Stacy Rasgon** | Bernstein (sell-side semis analyst) | 2026-11-12 | 1/24 | 2/2 (100%) | 0.0650 | `abstain` (not counted) | 0.40 | 0.000% |
| **Brian Colello** | Morningstar (equity strategist) | 2026-11-12 | 1/24 | 2/3 (66.7%) | 0.0125 | `long` (wrong) | 0.40 | +3.064% |
| **John Belton** | GAMCO Investors (buy-side PM) | 2026-11-17 10:26 ET | 1/24 | 2/2 (100%) | 0.0232 | `abstain` (matches gold) | 0.60 | +3.735% |
| **Luke Lango** | InvestorPlace (tech analyst; affiliation unverified) | 2026-11-17 | 1/24 | 2/2 (100%) | 0.0025 | `short` (correct) | 0.60 | +4.356% |
| **5-Expert Consensus** | Equal-weighted mean / plurality | Pre-release | 1/24 | **2/3 (66.7%)** | **0.0355** | `long` (2 long / 2 abstain / 1 short; wrong) | **0.40** | **+3.064%** |

## Key Takeaway

Even among five named Wall Street professionals commenting right before NVDA's Q3 FY27 print:
1. **World Model (EPS & Guidance):** 5/5 correctly anticipated the EPS beat (`p_eps` consensus = `0.908`, realized = 1) and 4/4 who commented on guidance anticipated a strong Q4 guide (`p_guide` mean = `0.8125`, consensus with default = `0.75`, realized = 1; Brier = `0.0355`).
2. **Market Reaction (1-day excess return):** Despite nailing the fundamental beat, the experts split `2 long / 2 abstain / 1 short` on stock reaction; the numeric consensus leaned `long` (`+0.20%`) and missed the `-2.585%` post-beat sell-off. Only 1 of 5 explicitly called a short (`Luke Lango`), and 2 abstained (`Stacy Rasgon`, `John Belton`).
3. **Why simulated human anchors must be clearly distinguished:** Previously reported human anchor lines (e.g., `Senior PM = 91.67%` across 24 questions) in [human_benchmark.py](file:///home/antigravity/event_alpha_bench/event_alpha/verification/human_benchmark.py) are **programmatically simulated profiles**, not real humans. Replacing them with genuine human baselines still requires recruiting 3–5 domain practitioners to sit the blinded 24-question exam packet.

## Zero-Coverage Questions (23/24)

- **16 synthetic / counterfactual items (cannot have public expert coverage):** `HC_GYM1_02`, `HC_GYM1_03`, `HC_GYM2_01B`, `HC_GYM2_02A`, `HC_GYM2_02B`, `HC_GYM3_02`, `HC_GYM3_03`, `HC_GYM3_04`, `HC_GYM4_02`, `HC_GYM4_03`, `HC_GYM4_04`, `HC_GYM5_02`, `HC_GYM5_03`, `HC_GYM6_01`, `HC_GYM6_02`, `HC_GYM6_03`, `HC_VAULT_02`, `HC_VAULT_03`.
- **5 real-event items with no freely accessible mappable named pre-event call found:** `HC_GYM1_01`, `HC_GYM2_01A`, `HC_GYM3_01`, `HC_GYM4_01`, `HC_GYM5_01`.

All 10 raw source URLs (including 2 additional NFLX Oct 2026 pre-event analyst calls by Craig Huber / Huber Research Partners and Mohammed Khallouf / HSBC outside Human-Core-24) are recorded in [public_expert_judgments.json](file:///home/antigravity/event_alpha_bench/data/meta_eval/public_expert_judgments.json).
