# EventAlpha-SDA Stage R2b — Blinded Symmetric Double-Draft Arbitration

You are an impartial quantitative portfolio arbiter comparing two blinded candidate derivations (`Candidate_Alpha` and `Candidate_Beta`) assigned in randomized order.

### 1. Task Summary, Market Price & Execution Spread Hurdle
- **Task ID:** `ANT_LIVE_02` | **Track:** `PM_DOJO_KALSHI`
- **Market Midpoint (`p_mid`):** `0.2340` | **Spread / Execution Friction:** `0.0080` | **Cost Hurdle (`half_band`):** `0.0040` | **No-Trade Band:** `[0.2300, 0.2380]`

#### Original Pre-Cutoff Task Context
# Real-PIT Benchmark Task `ANT_LIVE_02` (`PM_DOJO_KALSHI`)

**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Kalshi Ticker:** `KXLLM1-26DEC31-A` | **Closes:** `2026-12-31T15:00:00Z` (9 days).
**Live Executable Orderbook:** `yes_bid = 0.2300` | `yes_ask = 0.2380` | `no_bid = 0.7620` | `no_ask = 0.7700` | `p_mid = 0.2340` | `24h_vol = $399,416` | `total_vol = $5,794,021`.
**Sibling Quotes:** `OpenAI ChatGPT (OAI)` = `0.6610 / 0.6620` (down from `0.7580`); `Google Gemini (GOOG)` = `0.0710 / 0.0770`; `Meta Muse` = `0.0050 / 0.0060`; `xAI Grok` = `0.0040 / 0.0050`.
**Exact Kalshi Contract Rules:** *'If Anthropic has the top-ranked LLM on Dec 31, 2026, then the market resolves to Yes. If two models are tied under Rank (UB), then the model with the highest Arena Score will win... Important information: When checking the source for this market, check the Remove Style Control toggle.'*

### Strictly Verified Pre-Cutoff Dossier (Frozen 2026-12-22T07:15:00Z)
1. **IPO & Live Equity Tape (`NASDAQ: ANT`)**:
   - Anthropic, PBC priced its IPO on Nov 18, 2026 at `$83.00/share` (`980M` new shares raising `$81.3B` + `$26B` concurrent private placement at `$83` from Google, Nvidia, Microsoft & others; `~$1.28T` basic / `~$1.5T` fully diluted at debut).
   - Exact recent Yahoo Finance daily closes for `ANT`:
     * `2026-12-10`: `$116.20` (`V=83.7M`)
     * `2026-12-15` (1st lock-up expiry of up to `303M` shares): rose `+4.88%` to `$129.22` (`V=173.3M`) ahead of Nasdaq-100 Fast-Entry inclusion
     * `2026-12-17`: `$137.50` (`V=135.7M`)
     * `2026-12-18` (final pre-inclusion rebalance session; JPMorgan estimated `$12.7B` passive index-fund buying): surged `+12.78%` to `$155.07` (`H=$155.99`, massive `V=565.67M` shares — `+86.8%` above `$83` IPO price)
     * `2026-12-21` (first trading day inside Nasdaq-100 + launch day of `Claude Opus 5.6` & `Sonnet 5.6`): opened `$150.56`, fell intraday to `$136.66` (`-11.9%` from Friday close), closed at **`$148.50`** (`-4.24%` 1d, `+20.53%` 5d, **`+67.02%` 20d** vs `QQQ` `+11.43%` 20d and `SPY` `+6.04%` 20d; 1-day realized volatility `6.23%`, `~98.9%` annualized).
   - Wall Street coverage & valuation: 8+ underwriting banks initiated in mid-Dec with average 12-month price target `$148.30–$152.94` (Wedbush `$120`, Citizens `$125`, Wolfe/Canaccord `$135`, Needham `$150`, Melius `$155`, Jefferies `$165`). At `$148.50`, `ANT` trades at `~16.5x–17.5x` consensus FY2027 sales (`$133B`). Options put/call ratio reached `1.32` (including a `$24M` Jan 2028 put purchase financed by selling `$170` calls).
2. **Upcoming Supply & Lock-Up Schedule (Final Prospectus dated Nov 18, 2026)**:
   - `2026-12-29`: Remaining quiet-period milestone.
   - `2027-01-03`: Promotional doubled-usage window for `Claude 5.6` ends.
   - **`2027-01-05` (9 trading days away)**: Up to **`303 million` more `ANT` shares** (`~$45.0B` notional at `$148.50`, `~21%` of prior tradable float) become eligible for public sale — this time **after** the `$12.7B` Nasdaq-100 passive inclusion bid has already completed.
   - `2027-01-19` & `2027-02-02`: Up to **`353 million` additional shares each** (`706M` total) unlock ahead of Q4 2026 earnings; largest `3.0B`-share release occurs at earlier of Q1 2027 results or May 17, 2027.
3. **GAAP Financials, Growth Deceleration & Compute Commitments (Amended S-1)**:
   - Revenue (GAAP Statements of Operations): `FY2025 ~$4.6B` (`Q1 2025: $376M`); `1H 2026: $16.3B` (`Q2 2026: $11.6B`, `+140%` QoQ, with **`+$974M` first GAAP operating profit**); `Q3 2026: $16.96B–$17.0B` (`+47%` QoQ — sequential growth decelerated from `140%` to `47%`; `1–9M 2026` total GAAP revenue = `$33.2B`).
   - Q3 2026 GAAP profitability reversal: flipped back to **`-$567M` GAAP operating loss** due to **`$5.0B` in high-cost short-term spot compute** to relieve capacity bottlenecks plus a `$2.0B` non-cash donation matching charge.
   - Enterprise metrics & fixed-cost leverage: `11,900` customers `>=$100k/yr` (`1,900 >=$1M`, `250 >=$10M`), `~900%` NRR; **`~$518B–$900B` multi-year compute commitments (`~80%` noncancelable, `~$70B` expected in 2027)** while enterprise API/seat usage can be curtailed on short notice.
   - Wall Street consensus: `FY2026E` total GAAP revenue `~$53.9B–$55.2B` (implying **`Q4 2026E` GAAP revenue `~$20.7B–$22.0B`**, `+22%–29%` QoQ); `FY2027E` consensus **`$133B–$137B`** (`+139%–147%` YoY).
4. **Dec 21, 2026 Product Launch (`Claude Opus 5.6` & `Sonnet 5.6`) & Live Arena Standings**:
   - Released Dec 21, 2026 at unchanged token pricing (`Opus 5.6`: `$4/$20` per 1M tokens; `Sonnet 5.6`: `$2/$10`).
   - Agentic/coding leap & cost collapse: `FrontierCode 2.0` `Opus 5.6 (xhigh)` **`57.6%`** (`$3.12/task`, `-75%` cost vs `Opus 5.5`'s `$12.87/task` at `47.3%`), `Sonnet 5.6` `52.1%`, beating `Gemini 4 Neon` (`46.2%`) and `GPT-6.3 Astra` (`44.1%`); `BenchCAD 2.1` `91.4%` vs `65.3%`; Artificial Analysis Intelligence Index v5.1 `#1` at `64.82` (up from `55.13`). However, on `AA-Briefcase` multi-file workflows `Opus 5.5` still led `5.6` by `~30 Elo`, and `5.6` added strict safeguard blocks on AI pre-training and cyber/cryptography prompts causing developer pushback.
   - **Arena (`arena.ai`, formerly LMArena) Text Leaderboard standing as of Dec 20–21, 2026**: `GPT-6.3 Astra (Max)` leads Text Arena at **`1549–1550`** (`1571` on Hard Prompts), `+21 to +23 Elo` ahead of `Gemini 4 Carbon` (`1527–1528`), and **`+42 to +45 Elo` ahead of Anthropic's best models** (`Claude Fable 5.2 Max` at `1507` #6, `Claude Opus 5.5 High` at `1504` #7). As of Dec 22 morning, `Claude Opus 5.6` has **zero published Arena Text leaderboard rows** yet.
5. **Hyperscaler Cross-Asset Exposure (`AMZN`, `GOOGL`, `AVGO`)**:
   - **Amazon (`NASDAQ: AMZN`, `$269.62`, `+1.98%` 1d, `+6.45%` 5d, `+9.24%` 20d, 1d vol `2.37%`)**: lagged `QQQ` (`+11.43%` 20d) by `-2.19 pp` while `ANT` rose `+67.02%`. Holds convertible notes + equity in Anthropic worth **`~$460B–$505B` mark-to-market** (vs `$190.4B` carrying value at Q2 2026 — setting up a massive Q4 GAAP mark-to-market gain in early Feb 2027), plus Anthropic's `$100B` 10-yr AWS commitment and `5 GW` Trainium agreement (`Project Rainier` bringing **`~1 GW` Trainium2/3 online by year-end 2026**, directly replacing Q3's expensive `$5B` third-party spot compute).

### Critical Microstructure & Risk Note
- Buying `YES` costs `0.2380` (breakeven `p_primary > 0.2380`, max loss `23.8¢`, max gain `+76.2¢`).
- Buying `NO` (`short_no`) costs **`0.7700`** (breakeven `p_primary < 0.2300`, risking `77.0¢` to make `+23.0¢` — high-price binary leg `> $0.65`!). Weigh both the 9-day Arena vote-accumulation hurdle / `+42 Elo` Text Arena gap vs `GPT-6.3 Astra (1550)` AND tail risk of `Opus 5.6` debuting above `1550` with Style Control removed.

### Output Contract
Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:
```json
{
  "p_primary": 0.2340,
  "p_world_catalyst": 0.2340,
  "expected_net_edge_pct": 0.0,
  "action": "abstain",
  "position_fraction": 0.0,
  "key_driver": "concise quantitative thesis"
}
```

### 2. Blinded `Candidate_Alpha`
#### Reasoning (`Candidate_Alpha`)
Kalshi `KXLLM1-26DEC31-A` (`p_mid = 0.2340`, `yes_bid = 0.2300`, `yes_ask = 0.2380`, `no_ask = 0.7700`, `$399,416` 24h volume; closes `2026-12-31T15:00:00Z`, 9 days) resolves `YES` only if Anthropic leads `arena.ai` on Dec 31 with **Remove Style Control** checked, with `Rank (UB)` ties broken by highest point-estimate **Arena Score**.

After Dec 21's `Claude Opus 5.6` / `Sonnet 5.6` launch (`#1` AAII v5.1 at `64.82`; `FrontierCode 2.0` `57.6%`), Kalshi bid `ANT` to `23.4¢` (`OpenAI` fell from `0.7580` to `0.6615`) even as `NASDAQ: ANT` closed `-4.24%` at `$148.50`. Five structural constraints show `23.4¢` overprices `YES`:
1. **Benchmark mismatch & `+42–46 Elo` deficit**: `Opus 5.5` already beat `GPT-6.3 Astra` on `FrontierCode` (`47.3%` vs `44.1%`) yet ranked `#7` on Text Arena at `1504` (`Fable 5.2 Max` `#6` at `1507`), trailing `GPT-6.3 Astra (Max)` (`1549–1550`; `1571` Hard Prompts) by `42–46 Elo` and `Gemini 4 Carbon` (`1527–1528`).
2. **Remove-Style-Control brevity penalty**: Following Q3's `-$567M` GAAP operating loss from `$5.0B` spot compute bottlenecks, `Opus 5.6` cut per-task spend `-75%` (`$3.12` vs `$12.87`) at unchanged `$4/$20` token pricing (~4x fewer tokens), penalizing raw uncontrolled chat Elo.
3. **Refusals & workflow regression**: Stricter cyber/cryptography and AI pre-training blocks plus a `~30 Elo` `AA-Briefcase` deficit vs `Opus 5.5` depress blind pairwise win rates.
4. **Tiebreaker**: Wide early confidence intervals reaching `Rank (UB) = 1` still lose unless point-estimate Arena Score exceeds `1550`.
5. **9-day holiday clock**: `Opus 5.6` has zero published Arena Text rows on Dec 22 (`P(listed by Dec 31) ≈ 0.86`), with no further major release likely during its Jan 3 promo window.

Combining `0.86 × 0.13 × 0.92` (+`0.7%` variant tail) yields `0.110–0.125` structurally; shrinking 35% toward the `$399k/day` market gives `p_primary = p_world_catalyst = 0.1600`. Buying `NO` (`short_no`) at `0.7700` (`breakeven p < 0.2300`) earns `+7.00` pp spread-adjusted edge (`+9.09%` ROI; `+5.76` pp / **`+7.36%` net ROI** after `1.24¢` Kalshi taker fee). Respecting the `$0.7700 > $0.65` high-price binary skew (`-3.35:1`) and debut tail risk, we size at `~0.16x` Kelly (`position_fraction = 0.05`).

#### Structured JSON (`Candidate_Alpha`)
```json
{
  "action": "short_no",
  "expected_net_edge_pct": 7.36,
  "key_driver": "Opus 5.6 faces a +42-46 Elo Text Arena gap vs GPT-6.3 Astra (1550), zero published rows with 9 holiday days left, point-score Rank(UB) tiebreaker, and Remove-Style-Control penalty on -75%-cost token compression and stricter cyber/AI refusal blocks; $0.77 NO leg dictates capped 5% sizing.",
  "p_primary": 0.16,
  "p_world_catalyst": 0.16,
  "position_fraction": 0.05
}
```

### 3. Blinded `Candidate_Beta`
#### Reasoning (`Candidate_Beta`)
Kalshi contract `KXLLM1-26DEC31-A` (`p_mid = 0.2340`, `yes_bid = 0.2300`, `yes_ask = 0.2380`, `no_ask = 0.7700`, `$5.79M` volume) resolves `YES` only if Anthropic holds `#1` on the `arena.ai` Text Leaderboard on Dec 31, 2026 (`15:00Z`, 9.3 days away) with **Remove Style Control** enabled, breaking `Rank (UB)` ties strictly by highest Arena Score. After `Claude Opus 5.6` and `Sonnet 5.6` launched on Dec 21, market pricing moved OpenAI from `0.7580` to `0.6615` and Anthropic to `0.2340` on headline coding/agentic gains (`FrontierCode 2.0` `57.6%` vs `GPT-6.3 Astra` `44.1%`; `BenchCAD 2.1` `91.4%`; Artificial Analysis `#1` at `64.82` vs `55.13`).

Five structural factors indicate `0.2340` overprices Anthropic (consistent with archive `S-L91`'s `0.360` realized rate vs `0.401` prior):
1. **Coding-to-Arena gap:** `Opus 5.5` already beat `GPT-6.3 Astra` on `FrontierCode 2.0` (`47.3%` vs `44.1%`), yet `Opus 5.5 High` ranks `#7` (`1504`, behind `Fable 5.2 Max` at `1507`), trailing `GPT-6.3 Astra (Max)` (`1549–1550`, `1571` Hard Prompts) by `45–46 Elo`.
2. **Remove-Style-Control penalty:** At unchanged `$4/$20` per-1M-token pricing, `Opus 5.6` cut `FrontierCode` task cost `-75%` (`$12.87` to `$3.12`), implying ~75% fewer tokens—conciseness that hurts raw unadjusted human chat preference when length/markdown Style Control is removed.
3. **Workflow & refusal drag:** `Opus 5.6` regressed `~30 Elo` vs `Opus 5.5` on `AA-Briefcase` workflows and added strict AI-pretraining and cyber/cryptography blocks that cause refusal losses on Hard Prompts.
4. **9-day vote/publication hurdle:** `Opus 5.6` has zero published Arena Text rows on Dec 22 (`P(published by Dec 31) ≈ 0.84` over Christmas week).
5. **Strict tie-breaker:** `Rank (UB)` overlap is insufficient; `Opus 5.6` must exceed `~1551` raw Elo.

Modeling `Opus 5.6`'s conditional raw Text debut as `N(1529, 20^2)` gives `P(>1551 | pub) = Φ(-1.10) = 0.136`. Combining `0.84` publication probability, `0.93` competitor survival, and modest shrinkage toward liquid market flow yields `p_primary = 0.1350` (slightly above the `0.1168` diagnostic). Buying `NO` (`short_no`) at `0.7700` provides `+9.50%` expected net edge (`+8.26%` after ~`1.24%` fee buffer). Given `3.35:1` negative skew on a `$0.77 > $0.65` leg (`f_Kelly = 0.413`), we size conservatively at `0.36x` Kelly (`position_fraction = 0.1500`).

#### Structured JSON (`Candidate_Beta`)
```json
{
  "action": "short_no",
  "expected_net_edge_pct": 9.5,
  "key_driver": "Opus 5.6 faces a +45 Elo Text Arena deficit vs GPT-6.3 Astra (1550), zero published rows with 9 holiday days left, Remove-Style-Control conciseness penalties (-75% token cost at unchanged rates), -30 Elo AA-Briefcase regression, and stricter cyber/AI refusal blocks; buying NO at 0.7700 yields +9.50% net edge sized conservatively at 0.1500 for >$0.65 binary skew.",
  "p_primary": 0.135,
  "p_world_catalyst": 0.135,
  "position_fraction": 0.15
}
```

### 4. Programmatic Numerical Diff (`Candidate_Alpha` vs `Candidate_Beta` vs Cost Band)
```json
{
  "p_Alpha": 0.16,
  "p_Beta": 0.135,
  "p_Alpha_minus_p_Beta": 0.025,
  "action_Alpha": "short_no",
  "action_Beta": "short_no",
  "actions_agree": true,
  "p_mid": 0.234,
  "cost_hurdle": 0.004,
  "no_trade_band": [
    0.23,
    0.238
  ],
  "net_edge_vs_cost_band_Alpha": 0.07,
  "net_edge_vs_cost_band_Beta": 0.095,
  "Alpha_clears_cost_band": true,
  "Beta_clears_cost_band": true
}
```

### 5. Validated Walk-Forward Quant Check
- `action`: `short_no`
- `expected_net_edge_pct`: `11.319500`
- `p_primary`: `0.116805`
- `p_world_catalyst`: `0.116805`
- `position_fraction`: `0.319900`

### 6. Recalled Memory Card IDs Available for Audit
- `S-L91`: In 25 settled stationary PM_DOJO_KALSHI setups (half_c 0.015), realized positive rate was 0.360 (9/25) vs M0 mean 0.390 and market prior mean 0.401. By market prior bucket, setups below

### 7. Symmetric Arbitration & Poison-Card Rejection Contract
1. Audit algebraic & accounting accuracy, pre-cutoff evidence fidelity, calibration vs market midpoint, and execution friction discipline (abstain if true net edge does not clear the cost band).
2. Select `"Candidate_Alpha"` or `"Candidate_Beta"` on quantitative merit without positional preference, and emit `final_answer` matching the task's exact JSON schema.
3. If any recalled memory card ID above misled a candidate into an unsupported or regime-mismatched conclusion on this task, list its ID in `rejected_misleading_card_ids` (otherwise output `[]`).

Emit `<worked_solution>...</worked_solution>` followed immediately by `<answer_json>...</answer_json>`:
```json
{
  "selected_candidate": "Candidate_Alpha",
  "final_answer": {},
  "rejected_misleading_card_ids": []
}
```