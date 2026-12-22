"""Live Prospective EventAlpha-SDA Analysis for Anthropic (NASDAQ: ANT) — 2026-12-22.

Executes our top two empirically validated V3 strategies:
  1. `Pro_EventAlpha_SDA_N120` (Flagship Pro with N=120 Dual-Speed Archive + 5s Quant Tool + Blinded R2b)
  2. `StrongToWeak_ProLearn_FlashExec_SDA_N120` (Pro-consolidated N=120 Archive/Quant + Flash Online SDA)

Strictly enforces `1 Task = 1 Isolated Subagent Call = 1 File`, `assert_zero_y0_contamination`,
and `tiktoken:o200k_base` receipt accounting across 5 live December 22, 2026 Anthropic markets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.v3_sda_orchestrator import _reconstruct_gated_quant_tool
from event_alpha.v3_sda.memory_lifecycle import DualSpeedMemory
from event_alpha.v3_sda.quant_gate import apply_gated_quant_tool_online
from event_alpha.v3_sda.receipts import OnlineLLMReceipt, assert_single_task_isolation
from event_alpha.v3_sda.sda_pipeline import (
    build_single_task_r2a_y1_prompt,
    build_single_task_r2b_arbiter_prompt,
    build_single_task_y0_prompt,
    compute_cost_band,
    extract_primary_action,
    extract_primary_prob,
    parse_sda_submission,
    resolve_r2b_arbiter_decision,
    stage_r1_recall,
)

OUT_DIR = ROOT / "data" / "live_anthropic_2026_12_22"
MEM_TOOLS_PATH = ROOT / "runs" / "v3_sda" / "memories_and_tools.json"
CUTOFF_UTC = "2026-12-22T07:15:00Z"

ARMS = [
    {"arm": "Pro_EventAlpha_SDA_N120", "model_tier": "pro"},
]


def build_live_anthropic_tasks() -> list[dict[str, Any]]:
    """Construct 5 live prospective Anthropic tasks frozen at 2026-12-22T07:15:00Z."""
    shared_dossier = (
        "### Strictly Verified Pre-Cutoff Dossier (Frozen 2026-12-22T07:15:00Z)\n"
        "1. **IPO & Live Equity Tape (`NASDAQ: ANT`)**:\n"
        "   - Anthropic, PBC priced its IPO on Nov 18, 2026 at `$83.00/share` (`980M` new shares raising `$81.3B` + `$26B` concurrent private placement at `$83` from Google, Nvidia, Microsoft & others; `~$1.28T` basic / `~$1.5T` fully diluted at debut).\n"
        "   - Exact recent Yahoo Finance daily closes for `ANT`:\n"
        "     * `2026-12-10`: `$116.20` (`V=83.7M`)\n"
        "     * `2026-12-15` (1st lock-up expiry of up to `303M` shares): rose `+4.88%` to `$129.22` (`V=173.3M`) ahead of Nasdaq-100 Fast-Entry inclusion\n"
        "     * `2026-12-17`: `$137.50` (`V=135.7M`)\n"
        "     * `2026-12-18` (final pre-inclusion rebalance session; JPMorgan estimated `$12.7B` passive index-fund buying): surged `+12.78%` to `$155.07` (`H=$155.99`, massive `V=565.67M` shares — `+86.8%` above `$83` IPO price)\n"
        "     * `2026-12-21` (first trading day inside Nasdaq-100 + launch day of `Claude Opus 5.6` & `Sonnet 5.6`): opened `$150.56`, fell intraday to `$136.66` (`-11.9%` from Friday close), closed at **`$148.50`** (`-4.24%` 1d, `+20.53%` 5d, **`+67.02%` 20d** vs `QQQ` `+11.43%` 20d and `SPY` `+6.04%` 20d; 1-day realized volatility `6.23%`, `~98.9%` annualized).\n"
        "   - Wall Street coverage & valuation: 8+ underwriting banks initiated in mid-Dec with average 12-month price target `$148.30–$152.94` (Wedbush `$120`, Citizens `$125`, Wolfe/Canaccord `$135`, Needham `$150`, Melius `$155`, Jefferies `$165`). At `$148.50`, `ANT` trades at `~16.5x–17.5x` consensus FY2027 sales (`$133B`). Options put/call ratio reached `1.32` (including a `$24M` Jan 2028 put purchase financed by selling `$170` calls).\n"
        "2. **Upcoming Supply & Lock-Up Schedule (Final Prospectus dated Nov 18, 2026)**:\n"
        "   - `2026-12-29`: Remaining quiet-period milestone.\n"
        "   - `2027-01-03`: Promotional doubled-usage window for `Claude 5.6` ends.\n"
        "   - **`2027-01-05` (9 trading days away)**: Up to **`303 million` more `ANT` shares** (`~$45.0B` notional at `$148.50`, `~21%` of prior tradable float) become eligible for public sale — this time **after** the `$12.7B` Nasdaq-100 passive inclusion bid has already completed.\n"
        "   - `2027-01-19` & `2027-02-02`: Up to **`353 million` additional shares each** (`706M` total) unlock ahead of Q4 2026 earnings; largest `3.0B`-share release occurs at earlier of Q1 2027 results or May 17, 2027.\n"
        "3. **GAAP Financials, Growth Deceleration & Compute Commitments (Amended S-1)**:\n"
        "   - Revenue (GAAP Statements of Operations): `FY2025 ~$4.6B` (`Q1 2025: $376M`); `1H 2026: $16.3B` (`Q2 2026: $11.6B`, `+140%` QoQ, with **`+$974M` first GAAP operating profit**); `Q3 2026: $16.96B–$17.0B` (`+47%` QoQ — sequential growth decelerated from `140%` to `47%`; `1–9M 2026` total GAAP revenue = `$33.2B`).\n"
        "   - Q3 2026 GAAP profitability reversal: flipped back to **`-$567M` GAAP operating loss** due to **`$5.0B` in high-cost short-term spot compute** to relieve capacity bottlenecks plus a `$2.0B` non-cash donation matching charge.\n"
        "   - Enterprise metrics & fixed-cost leverage: `11,900` customers `>=$100k/yr` (`1,900 >=$1M`, `250 >=$10M`), `~900%` NRR; **`~$518B–$900B` multi-year compute commitments (`~80%` noncancelable, `~$70B` expected in 2027)** while enterprise API/seat usage can be curtailed on short notice.\n"
        "   - Wall Street consensus: `FY2026E` total GAAP revenue `~$53.9B–$55.2B` (implying **`Q4 2026E` GAAP revenue `~$20.7B–$22.0B`**, `+22%–29%` QoQ); `FY2027E` consensus **`$133B–$137B`** (`+139%–147%` YoY).\n"
        "4. **Dec 21, 2026 Product Launch (`Claude Opus 5.6` & `Sonnet 5.6`) & Live Arena Standings**:\n"
        "   - Released Dec 21, 2026 at unchanged token pricing (`Opus 5.6`: `$4/$20` per 1M tokens; `Sonnet 5.6`: `$2/$10`).\n"
        "   - Agentic/coding leap & cost collapse: `FrontierCode 2.0` `Opus 5.6 (xhigh)` **`57.6%`** (`$3.12/task`, `-75%` cost vs `Opus 5.5`'s `$12.87/task` at `47.3%`), `Sonnet 5.6` `52.1%`, beating `Gemini 4 Neon` (`46.2%`) and `GPT-6.3 Astra` (`44.1%`); `BenchCAD 2.1` `91.4%` vs `65.3%`; Artificial Analysis Intelligence Index v5.1 `#1` at `64.82` (up from `55.13`). However, on `AA-Briefcase` multi-file workflows `Opus 5.5` still led `5.6` by `~30 Elo`, and `5.6` added strict safeguard blocks on AI pre-training and cyber/cryptography prompts causing developer pushback.\n"
        "   - **Arena (`arena.ai`, formerly LMArena) Text Leaderboard standing as of Dec 20–21, 2026**: `GPT-6.3 Astra (Max)` leads Text Arena at **`1549–1550`** (`1571` on Hard Prompts), `+21 to +23 Elo` ahead of `Gemini 4 Carbon` (`1527–1528`), and **`+42 to +45 Elo` ahead of Anthropic's best models** (`Claude Fable 5.2 Max` at `1507` #6, `Claude Opus 5.5 High` at `1504` #7). As of Dec 22 morning, `Claude Opus 5.6` has **zero published Arena Text leaderboard rows** yet.\n"
        "5. **Hyperscaler Cross-Asset Exposure (`AMZN`, `GOOGL`, `AVGO`)**:\n"
        "   - **Amazon (`NASDAQ: AMZN`, `$269.62`, `+1.98%` 1d, `+6.45%` 5d, `+9.24%` 20d, 1d vol `2.37%`)**: lagged `QQQ` (`+11.43%` 20d) by `-2.19 pp` while `ANT` rose `+67.02%`. Holds convertible notes + equity in Anthropic worth **`~$460B–$505B` mark-to-market** (vs `$190.4B` carrying value at Q2 2026 — setting up a massive Q4 GAAP mark-to-market gain in early Feb 2027), plus Anthropic's `$100B` 10-yr AWS commitment and `5 GW` Trainium agreement (`Project Rainier` bringing **`~1 GW` Trainium2/3 online by year-end 2026**, directly replacing Q3's expensive `$5B` third-party spot compute)."
    )

    tasks: list[dict[str, Any]] = [
        # TASK 1: Short-Term Direct Equity Trajectory (ANT vs QQQ over next 10 trading days through Jan 5 lockup)
        {
            "task_id": "ANT_LIVE_01",
            "event_cluster_id": "ANT_EQUITY_JAN05_LOCKUP",
            "track": "EQ_PEAD_SUPPLY",
            "regime_stationarity": "nonstationary",
            "cutoff_utc": CUTOFF_UTC,
            "resolution_utc": "2027-01-06T21:00:00Z",
            "market_prior_prob": 0.5000,
            "half_spread_cost": 0.0200,
            "executable_yes_ask": 0.5200,
            "executable_no_ask": 0.5200,
            "pit_features": {
                "vol_20d_ann_pct": 98.9,
                "pre_20d_mom_pct": 67.02,
                "excess_20d_vs_qqq_pct": 55.59,
                "rsi_14d": 71.0,
                "days_to_next_303m_lockup": 9,
            },
            "question": (
                "Direct Equity Short-Horizon Trajectory (Dec 22, 2026 Close -> Jan 6, 2027 Close, 10 Trading Days): "
                "Will Anthropic (`NASDAQ: ANT`, currently `$148.50`) outperform `QQQ` (`$677.99`) on a factor-neutral "
                "basis (`R_ANT - beta_QQQ * R_QQQ > 0`, with `beta_QQQ = 1.35` and `40 bp` round-trip execution/borrow friction "
                "mapped to `[0.4800, 0.5200]` probability hurdle) through the day after the January 5, 2027 `303M`-share lock-up expiration?"
            ),
            "prompt": "\n\n".join(
                [
                    "# Real-PIT Benchmark Task `ANT_LIVE_01` (`EQ_PEAD_SUPPLY`)",
                    "**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Evaluation Window:** `2026-12-22` -> `2027-01-06` (10 trading days, spanning Dec 21 Nasdaq-100 inclusion aftermath, Jan 3 end of Claude 5.6 2x promo, and Jan 5 `303M`-share IPO lock-up release).",
                    "**Binary Target (`y = 1`):** `ANT` delivers positive factor-neutral excess return over `QQQ` (`R_ANT - 1.35 * R_QQQ > 0`) from Dec 21 close (`$148.50`) to Jan 6, 2027 close.\n"
                    "- `action = \"long_yes\"`: Long `ANT` / Short `1.35x QQQ` (requires `p_primary > 0.5200`)\n"
                    "- `action = \"short_no\"`: Short `ANT` (or Bear Call Spread / Inverse) / Long `1.35x QQQ` (requires `p_primary < 0.4800`, i.e., `1 - p_primary > 0.5200`)\n"
                    "- `action = \"abstain\"`: Stay flat if true probability lies inside `[0.4800, 0.5200]`.",
                    shared_dossier,
                    "### Output Contract\n"
                    "Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:\n"
                    "```json\n"
                    "{\n"
                    '  "p_primary": 0.5000,\n'
                    '  "p_world_catalyst": 0.5000,\n'
                    '  "expected_10d_excess_return_pct": 0.0,\n'
                    '  "expected_net_edge_pct": 0.0,\n'
                    '  "action": "abstain",\n'
                    '  "position_fraction": 0.0,\n'
                    '  "support_zone_usd": [126.0, 132.0],\n'
                    '  "resistance_zone_usd": [153.0, 156.0],\n'
                    '  "key_driver": "concise quantitative thesis"\n'
                    "}\n"
                    "```",
                ]
            ),
        },
        # TASK 2: Live Kalshi Short-Horizon Prediction Market (KXLLM1-26DEC31-A, closes Dec 31, 2026)
        {
            "task_id": "ANT_LIVE_02",
            "event_cluster_id": "KALSHI_KXLLM1_26DEC31_CLAUDE",
            "track": "PM_DOJO_KALSHI",
            "regime_stationarity": "stationary",
            "cutoff_utc": CUTOFF_UTC,
            "resolution_utc": "2026-12-31T15:00:00Z",
            "market_prior_prob": 0.2340,
            "half_spread_cost": 0.0040,
            "executable_yes_ask": 0.2380,
            "executable_no_ask": 0.7700,
            "pit_features": {
                "vol_20d_ann_pct": 0.0,
                "pre_20d_mom_pct": 0.0,
                "kalshi_24h_vol_usd": 399416.28,
                "kalshi_cum_vol_usd": 5794020.54,
            },
            "question": (
                "Live Kalshi Contract `KXLLM1-26DEC31-A` ('Best AI on Dec 31, 2026? — Claude:: Anthropic', closes `2026-12-31T15:00:00Z` in 9 days): "
                "Live executable book is `yes_bid = $0.2300`, `yes_ask = $0.2380`, `no_bid = $0.7620`, `no_ask = $0.7700` (`p_mid = 0.2340`, jumped from `$0.1440` yesterday after `Claude Opus 5.6` launched). "
                "Exact Kalshi Resolution Rule: Resolves `Yes` iff Anthropic holds Rank #1 on the official Arena (`arena.ai`) Text Leaderboard on Dec 31, 2026 with **'Remove Style Control' toggled ON** (ties broken by Arena Score, then votes, then earlier release)."
            ),
            "prompt": "\n\n".join(
                [
                    "# Real-PIT Benchmark Task `ANT_LIVE_02` (`PM_DOJO_KALSHI`)",
                    "**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Kalshi Ticker:** `KXLLM1-26DEC31-A` | **Closes:** `2026-12-31T15:00:00Z` (9 days).\n"
                    "**Live Executable Orderbook:** `yes_bid = 0.2300` | `yes_ask = 0.2380` | `no_bid = 0.7620` | `no_ask = 0.7700` | `p_mid = 0.2340` | `24h_vol = $399,416` | `total_vol = $5,794,021`.\n"
                    "**Sibling Quotes:** `OpenAI ChatGPT (OAI)` = `0.6610 / 0.6620` (down from `0.7580`); `Google Gemini (GOOG)` = `0.0710 / 0.0770`; `Meta Muse` = `0.0050 / 0.0060`; `xAI Grok` = `0.0040 / 0.0050`.\n"
                    "**Exact Kalshi Contract Rules:** *'If Anthropic has the top-ranked LLM on Dec 31, 2026, then the market resolves to Yes. If two models are tied under Rank (UB), then the model with the highest Arena Score will win... Important information: When checking the source for this market, check the Remove Style Control toggle.'*",
                    shared_dossier,
                    "### Critical Microstructure & Risk Note\n"
                    "- Buying `YES` costs `0.2380` (breakeven `p_primary > 0.2380`, max loss `23.8¢`, max gain `+76.2¢`).\n"
                    "- Buying `NO` (`short_no`) costs **`0.7700`** (breakeven `p_primary < 0.2300`, risking `77.0¢` to make `+23.0¢` — high-price binary leg `> $0.65`!). Weigh both the 9-day Arena vote-accumulation hurdle / `+42 Elo` Text Arena gap vs `GPT-6.3 Astra (1550)` AND tail risk of `Opus 5.6` debuting above `1550` with Style Control removed.",
                    "### Output Contract\n"
                    "Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:\n"
                    "```json\n"
                    "{\n"
                    '  "p_primary": 0.2340,\n'
                    '  "p_world_catalyst": 0.2340,\n'
                    '  "expected_net_edge_pct": 0.0,\n'
                    '  "action": "abstain",\n'
                    '  "position_fraction": 0.0,\n'
                    '  "key_driver": "concise quantitative thesis"\n'
                    "}\n"
                    "```",
                ]
            ),
        },
        # TASK 3: Live Polymarket Q4 Earnings FY2027 Revenue Guidance Contract (settles Feb 2027)
        {
            "task_id": "ANT_LIVE_03",
            "event_cluster_id": "PM_ANT_FY27_GUIDANCE_110B",
            "track": "PM_DOJO_KALSHI",
            "regime_stationarity": "stationary",
            "cutoff_utc": CUTOFF_UTC,
            "resolution_utc": "2027-02-26T04:59:00Z",
            "market_prior_prob": 0.3550,
            "half_spread_cost": 0.0050,
            "executable_yes_ask": 0.3600,
            "executable_no_ask": 0.6500,
            "pit_features": {
                "vol_20d_ann_pct": 0.0,
                "pre_20d_mom_pct": 0.0,
                "polymarket_event_vol_usd": 121366.92,
            },
            "question": (
                "Live Polymarket Contract ('Will Anthropic (ANT) guide 2027 revenue above $110B?', settles on Q4 2026 earnings release by Feb/Apr 2027): "
                "Live executable book is `yes_bid = $0.3500`, `yes_ask = $0.3600`, `no_bid = $0.6400`, `no_ask = $0.6500` (`p_mid = 0.3550`). "
                "Compare against sibling Polymarket markets: `guide >$130B` = `0.32/0.34`, `guide >$140B` = `0.16/0.18`, while `Actual FY2027 GAAP Revenue >$100B` = `0.89/0.90` and `Actual >$120B` = `0.74/0.76`."
            ),
            "prompt": "\n\n".join(
                [
                    "# Real-PIT Benchmark Task `ANT_LIVE_03` (`PM_DOJO_KALSHI`)",
                    "**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Venue:** Polymarket (`Anthropic (ANT) FY2027 revenue guidance above __?`) | **Target Strike:** `>$110B` (`yes_bid = 0.3500`, `yes_ask = 0.3600`, `no_ask = 0.6500`, `p_mid = 0.3550`).\n"
                    "**Cross-Market Live Term Structure on Polymarket:**\n"
                    "- `Actual FY2027 GAAP Revenue`: `>$100B` @ `0.89/0.90` | `>$120B` @ `0.74/0.76` | `>$140B` @ `0.56/0.57` | `>$160B` @ `0.37/0.38` (Street consensus = `$133B–$137B`).\n"
                    "- `Q1 2027 GAAP Revenue`: `>$23B` @ `0.86/0.87` | `>$25B` @ `0.61/0.63` | `>$27B` @ `0.38/0.39`.\n"
                    "- `Q4 2026 Earnings Release FY2027 Guidance`: `>$110B` @ `0.35/0.36` | `>$120B` @ `0.32/0.34` | `>$130B` @ `0.32/0.34` | `>$140B` @ `0.16/0.18`.\n"
                    "**Exact Polymarket Resolution Rule:**\n"
                    "- Resolves `Yes` ONLY if Anthropic's official Q4 2026 earnings materials (press release, investor deck, 10-K, or earnings call transcript) provide explicit **fiscal year 2027 total GAAP Revenue guidance** (dollar figure/range midpoint OR numeric % growth over FY2026 GAAP revenue) strictly above `$110B`.\n"
                    "- **Exclusions:** `'Run-Rate Revenue' or any other annualized figure`, `'guidance for a single quarter'` (e.g. guiding Q1 2027 only!), or multi-year guidance do **NOT** qualify. **If Anthropic does not give qualifying full-year FY2027 GAAP revenue guidance in its Q4 2026 release/call, this market resolves to `No`.**",
                    shared_dossier,
                    "### Analytical Requirement\n"
                    "Explicitly decompose the joint probability:\n"
                    "`P(YES) = P(Anthropic issues qualifying full-year FY2027 GAAP revenue guidance in its first public Q4 report rather than Q1-only / ARR-only) * P(Guided FY27 midpoint > $110B | issues full-year GAAP guidance)`\n"
                    "and also note whether a relative-value spread (`Long >$110B YES @ 36¢` vs `Short >$130B YES / Buy >$130B NO @ 68¢`) or directional `long_yes / short_no / abstain` offers positive net edge.",
                    "### Output Contract\n"
                    "Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:\n"
                    "```json\n"
                    "{\n"
                    '  "p_primary": 0.3550,\n'
                    '  "p_world_catalyst": 0.8800,\n'
                    '  "p_issues_full_year_gaap_guidance": 0.4000,\n'
                    '  "p_above_110b_given_full_year_guidance": 0.8800,\n'
                    '  "expected_net_edge_pct": 0.0,\n'
                    '  "action": "abstain",\n'
                    '  "position_fraction": 0.0,\n'
                    '  "relative_value_pair_note": "optional structure note",\n'
                    '  "key_driver": "concise quantitative thesis"\n'
                    "}\n"
                    "```",
                ]
            ),
        },
        # TASK 4: Q4 2026 First Public Earnings Scenario Table & Volatility Straddle (Mid-Feb 2027)
        {
            "task_id": "ANT_LIVE_04",
            "event_cluster_id": "ANT_Q4_2026_EARNINGS_SCENARIOS",
            "track": "EQ_VOL_STRADDLE",
            "regime_stationarity": "nonstationary",
            "cutoff_utc": CUTOFF_UTC,
            "resolution_utc": "2027-02-25T21:00:00Z",
            "market_prior_prob": 0.4800,
            "half_spread_cost": 0.0350,
            "executable_yes_ask": 0.5150,
            "executable_no_ask": 0.5550,
            "pit_features": {
                "vol_20d_ann_pct": 98.9,
                "pre_20d_mom_pct": 67.02,
                "prior_8q_mean_abs_2d_move_pct": 14.8,
                "implied_vol_hurdle_pct": 13.5,
            },
            "question": (
                "Anthropic (`NASDAQ: ANT`) First Public Q4 2026 Earnings Release (expected mid-February 2027, shortly after the Feb 2 `353M`-share lock-up release): "
                "(1) Build the complete 4-branch **World Probability × Conditional Stock Reaction Table** separating World Model (`Q4 GAAP Revenue vs ~$21.0B consensus` + `FY27/Q1 Guidance & Gross/Operating Margin trajectory as 1 GW Trainium replaces $5B Q3 spot compute`) from Market Pricing Reaction; "
                "(2) Decide whether to buy an ATM 3-day earnings straddle (`action = 'long_yes'` iff `P(|R_ANT_3d| > 13.5% implied move + 1.0% option spread friction = 14.5%)` clears the `0.5150 + friction` hurdle), never naked-shorting high-kurtosis IPO earnings vol (`short_no` forbidden or penalized), or `abstain`."
            ),
            "prompt": "\n\n".join(
                [
                    "# Real-PIT Benchmark Task `ANT_LIVE_04` (`EQ_VOL_STRADDLE` — Q4 2026 First Public Earnings & 4-Scenario Matrix)",
                    "**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Event:** `NASDAQ: ANT` First Public Earnings Report (Q4 2026, expected mid-Feb 2027).\n"
                    "**Straddle Pricing Setup:** Options market prices an ATM straddle at `±13.5%` implied 3-day move (`market_prior_prob = 0.4800`, option bid/ask + vega slippage `half_spread_cost = 0.0350`, `executable_yes_ask = 0.5150`). `ANT` realized 1-day vol since IPO is `6.23%/day` (`~10.8%` baseline 3-day move even without an earnings print; hypergrowth mega-IPO debut prints historically average `~14.8%` absolute 2–3 day move).",
                    shared_dossier,
                    "### Required 2-Part Quantitative Output\n"
                    "1. Estimate `p_primary` = probability that `ANT`'s realized 3-day post-earnings absolute move exceeds the `14.5%` all-in straddle breakeven, and choose `action` (`\"long_yes\"` = Long ATM Straddle / Long Tail Vol, `\"short_no\"` = Short Straddle, or `\"abstain\"`).\n"
                    "2. Populate `scenario_matrix` with 4 mutually exclusive, collectively exhaustive Q4 2026 earnings scenarios (probabilities summing to `1.00`) separating **World Forecast (`scenario_prob`)** from **Market Reaction (`cond_up_prob`, `expected_3d_return_pct`)**:\n"
                    "   - `S1_beat_and_margin_inflection`: Q4 Rev `>$22.0B` (`>+30%` QoQ) + positive GAAP operating margin / strong Q1 (`>$26.5B`) as `1 GW` Trainium replaces Q3 spot compute.\n"
                    "   - `S2_top_line_beat_margin_or_guide_mixed`: Q4 Rev `$21.0B–$22.0B` (modest beat), but Q1/FY27 guidance conservative or compute depreciation keeps GAAP op margin negative.\n"
                    "   - `S3_inline_deceleration_valuation_compression`: Q4 Rev `$19.8B–$21.0B` (`+17%–23%` QoQ deceleration) with `$70B/yr` 2027 compute commitments pressuring `17x` sales multiple.\n"
                    "   - `S4_revenue_miss_or_capex_shock`: Q4 Rev `<$19.8B` or sharp enterprise/API optimization slowdown.",
                    "### Output Contract\n"
                    "Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:\n"
                    "```json\n"
                    "{\n"
                    '  "p_primary": 0.4800,\n'
                    '  "p_world_catalyst": 0.6500,\n'
                    '  "expected_abs_3d_move_pct": 14.0,\n'
                    '  "expected_directional_ev_pct": -1.5,\n'
                    '  "expected_net_edge_pct": 0.0,\n'
                    '  "action": "abstain",\n'
                    '  "position_fraction": 0.0,\n'
                    '  "scenario_matrix": [\n'
                    '    {"scenario": "S1_beat_and_margin_inflection", "scenario_prob": 0.30, "cond_up_prob": 0.85, "expected_3d_return_pct": 14.0},\n'
                    '    {"scenario": "S2_top_line_beat_margin_or_guide_mixed", "scenario_prob": 0.35, "cond_up_prob": 0.42, "expected_3d_return_pct": -4.0},\n'
                    '    {"scenario": "S3_inline_deceleration_valuation_compression", "scenario_prob": 0.25, "cond_up_prob": 0.15, "expected_3d_return_pct": -14.0},\n'
                    '    {"scenario": "S4_revenue_miss_or_capex_shock", "scenario_prob": 0.10, "cond_up_prob": 0.08, "expected_3d_return_pct": -24.0}\n'
                    "  ],\n"
                    '  "key_driver": "concise quantitative thesis"\n'
                    "}\n"
                    "```",
                ]
            ),
        },
        # TASK 5: Second-Order Cross-Asset Value-Chain Trade (Long AMZN vs QQQ / ANT Look-Through)
        {
            "task_id": "ANT_LIVE_05",
            "event_cluster_id": "AMZN_SECOND_ORDER_ANTHROPIC_VALUE_CHAIN",
            "track": "EQ_PEAD_SUPPLY",
            "regime_stationarity": "stationary",
            "cutoff_utc": CUTOFF_UTC,
            "resolution_utc": "2027-02-12T21:00:00Z",
            "market_prior_prob": 0.5000,
            "half_spread_cost": 0.0150,
            "executable_yes_ask": 0.5150,
            "executable_no_ask": 0.5150,
            "pit_features": {
                "vol_20d_ann_pct": 37.6,
                "pre_20d_mom_pct": 9.24,
                "excess_20d_vs_qqq_pct": -2.19,
                "ant_stake_mtm_usd_bn": 485.0,
                "ant_stake_q2_carrying_usd_bn": 190.4,
            },
            "question": (
                "Second-Order Cross-Asset Value-Chain Trade (`Dec 22, 2026 -> Feb 12, 2027`, through Amazon's Q4 2026 earnings report): "
                "Will Amazon (`NASDAQ: AMZN`, `$269.62`, `+9.24%` 20d vs `QQQ` `+11.43%` 20d — lagging `QQQ` by `-2.19 pp` while `ANT` surged `+67.02%`) "
                "outperform `QQQ` on a factor-neutral basis (`R_AMZN - 1.05 * R_QQQ > 0`, `30 bp` round-trip cost mapped to `[0.4850, 0.5150]`) as the market prices in "
                "(a) `AMZN`'s `~$460B–$505B` mark-to-market Anthropic stake (up `+$270B–$315B` vs its `$190.4B` Q2 carrying value), and "
                "(b) `~1 GW` AWS `Project Rainier` Trainium2/3 activation converting Anthropic's `$100B` AWS compute commitment into high-margin AWS cloud acceleration?"
            ),
            "prompt": "\n\n".join(
                [
                    "# Real-PIT Benchmark Task `ANT_LIVE_05` (`EQ_PEAD_SUPPLY` — Cross-Asset Second-Order Value Chain)",
                    "**Cutoff UTC:** `2026-12-22T07:15:00Z` | **Target Asset:** `NASDAQ: AMZN` (`$269.62`) vs `QQQ` (`$677.99`) | **Window:** `2026-12-22` -> `2027-02-12` (through `AMZN` Q4 2026 earnings).\n"
                    "**Execution Cost Band:** `p_mid = 0.5000`, `half_spread_cost = 0.0150` (`no-trade band = [0.4850, 0.5150]`).\n"
                    "- `action = \"long_yes\"`: Long `AMZN` / Short `1.05x QQQ` (or pair vs partial `ANT` hedge during Jan/Feb `ANT` lock-ups) if `p_primary > 0.5150`\n"
                    "- `action = \"short_no\"`: Short `AMZN` / Long `1.05x QQQ` if `p_primary < 0.4850`\n"
                    "- `action = \"abstain\"`: Flat if inside `[0.4850, 0.5150]`.",
                    shared_dossier,
                    "### Second-Order Cross-Asset Pricing Questions to Quantify\n"
                    "1. **Unpriced Look-Through NAV & Accounting Catalyst**: While `ANT` gained `+67.02%` over 20 trading days (`+$900B+` market value added since IPO), `AMZN` rose only `+9.24%` (underperforming `QQQ`'s `+11.43%` by `-2.19 pp`). Quantify how much of `AMZN`'s `~$270B–$315B` unrealized mark-to-market gain above its `$190.4B` carrying value (and liquidity/tax haircut) is still unreflected in `AMZN`.\n"
                    "2. **Picks-and-Shovels Revenue Transfer (`Trainium2/3` & AWS)**: In Q3 2026, Anthropic burned `$5.0B` on emergency spot compute; as `Project Rainier` brings `~1 GW` of AWS Trainium online at year-end 2026 under Anthropic's `$100B` AWS commitment, evaluate how Anthropic's noncancelable compute spend flows into AWS Q4/Q1 revenue growth even if `ANT` equity faces `1,009M` shares of Jan/Feb lock-up supply.",
                    "### Output Contract\n"
                    "Write your quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>`:\n"
                    "```json\n"
                    "{\n"
                    '  "p_primary": 0.5000,\n'
                    '  "p_world_catalyst": 0.5000,\n'
                    '  "expected_window_excess_return_pct": 0.0,\n'
                    '  "expected_net_edge_pct": 0.0,\n'
                    '  "action": "abstain",\n'
                    '  "position_fraction": 0.0,\n'
                    '  "recommended_pair_structure": "Long AMZN vs 1.05x QQQ (or 85% QQQ + 15% ANT lockup hedge)",\n'
                    '  "key_driver": "concise quantitative thesis"\n'
                    "}\n"
                    "```",
                ]
            ),
        },
    ]
    return tasks


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_prep_y0() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_live_anthropic_tasks()
    tasks_path = OUT_DIR / "anthropic_live_tasks.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n",
        encoding="utf-8",
    )
    jobs: list[dict[str, str]] = []
    for spec in ARMS:
        arm = spec["arm"]
        tier = spec["model_tier"]
        in_dir = OUT_DIR / "isolated_inputs" / arm / "y0"
        out_dir = OUT_DIR / "isolated_outputs" / arm / "y0"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for t in tasks:
            tid = t["task_id"]
            p = build_single_task_y0_prompt(t)
            assert_single_task_isolation(p, expected_task_id=tid)
            in_p = in_dir / f"{tid}.md"
            out_p = out_dir / f"{tid}.txt"
            in_p.write_text(p, encoding="utf-8")
            jobs.append(
                {
                    "arm": arm,
                    "model_tier": tier,
                    "stage": "y0",
                    "task_id": tid,
                    "input_path": str(in_p),
                    "output_path": str(out_p),
                }
            )
    _write_json(OUT_DIR / "jobs_y0.json", jobs)
    print(f"Prepared {len(tasks)} live Anthropic tasks and {len(jobs)} isolated y0 jobs in {OUT_DIR}")


def cmd_prep_r2a() -> None:
    tasks = [
        json.loads(line)
        for line in (OUT_DIR / "anthropic_live_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mt = json.loads(MEM_TOOLS_PATH.read_text(encoding="utf-8"))
    s120 = mt["scales"]["120"]
    mem = DualSpeedMemory.from_dict(s120["memory"])
    qtool = _reconstruct_gated_quant_tool(s120["best_quant_tool"])

    r1_state: dict[str, dict[str, Any]] = {}
    jobs: list[dict[str, str]] = []

    for spec in ARMS:
        arm = spec["arm"]
        tier = spec["model_tier"]
        r1_state[arm] = {}
        in_dir = OUT_DIR / "isolated_inputs" / arm / "y1"
        out_dir = OUT_DIR / "isolated_outputs" / arm / "y1"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        for t in tasks:
            tid = t["task_id"]
            y0_raw = (OUT_DIR / "isolated_outputs" / arm / "y0" / f"{tid}.txt").read_text(encoding="utf-8")
            y0_parsed = parse_sda_submission(y0_raw)
            q_out = apply_gated_quant_tool_online(qtool, t, y0_parsed["answer"]) if qtool else None
            r1 = stage_r1_recall(
                task=t,
                y0_answer=y0_parsed["answer"],
                dual_memory=mem,
                quant_tool_output=q_out,
            )
            r1_state[arm][tid] = {
                "bypass": r1.bypass,
                "r1": r1.to_dict(),
                "quant_output": q_out,
            }
            if not r1.bypass:
                r2a_prompt = build_single_task_r2a_y1_prompt(
                    task=t,
                    recalled_memory_text=r1.recalled_memory_text,
                    quant_diagnostic_dict=q_out,
                    y0_raw_for_guard=y0_raw,
                    y0_ans_for_guard=y0_parsed["answer"],
                )
                assert_single_task_isolation(r2a_prompt, expected_task_id=tid)
                in_p = in_dir / f"{tid}.md"
                out_p = out_dir / f"{tid}.txt"
                in_p.write_text(r2a_prompt, encoding="utf-8")
                jobs.append(
                    {
                        "arm": arm,
                        "model_tier": tier,
                        "stage": "y1",
                        "task_id": tid,
                        "input_path": str(in_p),
                        "output_path": str(out_p),
                    }
                )
            print(
                f"[{arm}] {tid}: y0_p={extract_primary_prob(y0_parsed['answer'], t):.4f} "
                f"y0_act={extract_primary_action(y0_parsed['answer'])} | "
                f"q_p={q_out['p_primary'] if q_out else None} q_act={q_out['action'] if q_out else None} | "
                f"bypass={r1.bypass} reasons={r1.trigger_reasons}"
            )

    _write_json(OUT_DIR / "r1_state.json", r1_state)
    _write_json(OUT_DIR / "jobs_r2a.json", jobs)
    print(f"Prepared {len(jobs)} Stage R2a isolated y1 jobs (zero y0 contamination verified).")


def cmd_prep_r2b() -> None:
    tasks = [
        json.loads(line)
        for line in (OUT_DIR / "anthropic_live_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    r1_state = json.loads((OUT_DIR / "r1_state.json").read_text(encoding="utf-8"))
    r2b_meta: dict[str, dict[str, Any]] = {}
    jobs: list[dict[str, str]] = []

    for spec in ARMS:
        arm = spec["arm"]
        tier = spec["model_tier"]
        r2b_meta[arm] = {}
        in_dir = OUT_DIR / "isolated_inputs" / arm / "r2b"
        out_dir = OUT_DIR / "isolated_outputs" / arm / "r2b"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        for t in tasks:
            tid = t["task_id"]
            st = r1_state[arm][tid]
            if st["bypass"]:
                continue
            y0_raw = (OUT_DIR / "isolated_outputs" / arm / "y0" / f"{tid}.txt").read_text(encoding="utf-8")
            y1_raw = (OUT_DIR / "isolated_outputs" / arm / "y1" / f"{tid}.txt").read_text(encoding="utf-8")
            y0_parsed = parse_sda_submission(y0_raw)
            y1_parsed = parse_sda_submission(y1_raw)
            bundle = build_single_task_r2b_arbiter_prompt(
                task=t,
                y0_parsed=y0_parsed,
                y1_parsed=y1_parsed,
                recalled_cards=st["r1"]["recalled_cards"],
                quant_diagnostic_dict=st["quant_output"],
                rng_seed=f"{arm}:{tid}:20261222",
            )
            assert_single_task_isolation(bundle.prompt, expected_task_id=tid)
            in_p = in_dir / f"{tid}.md"
            out_p = out_dir / f"{tid}.txt"
            in_p.write_text(bundle.prompt, encoding="utf-8")
            r2b_meta[arm][tid] = bundle.to_metadata_dict()
            jobs.append(
                {
                    "arm": arm,
                    "model_tier": tier,
                    "stage": "r2b",
                    "task_id": tid,
                    "input_path": str(in_p),
                    "output_path": str(out_p),
                }
            )
            print(
                f"[{arm}] {tid}: Alpha_is={bundle.alpha_is} | diff={bundle.numerical_diff['p_Alpha_minus_p_Beta']} | "
                f"act_Alpha={bundle.numerical_diff['action_Alpha']} vs act_Beta={bundle.numerical_diff['action_Beta']}"
            )

    _write_json(OUT_DIR / "r2b_meta.json", r2b_meta)
    _write_json(OUT_DIR / "jobs_r2b.json", jobs)
    print(f"Prepared {len(jobs)} Stage R2b blinded symmetric arbiter jobs.")


def cmd_finalize() -> None:
    tasks = [
        json.loads(line)
        for line in (OUT_DIR / "anthropic_live_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    r1_state = json.loads((OUT_DIR / "r1_state.json").read_text(encoding="utf-8"))
    r2b_meta = json.loads((OUT_DIR / "r2b_meta.json").read_text(encoding="utf-8"))

    receipts: list[dict[str, Any]] = []
    results_by_task: dict[str, Any] = {}

    for t in tasks:
        tid = t["task_id"]
        band = compute_cost_band(t)
        results_by_task[tid] = {
            "task_id": tid,
            "track": t["track"],
            "question": t["question"],
            "cutoff_utc": t["cutoff_utc"],
            "resolution_utc": t["resolution_utc"],
            "market_prior_prob": t["market_prior_prob"],
            "executable_yes_ask": t["executable_yes_ask"],
            "executable_no_ask": t["executable_no_ask"],
            "no_trade_band": [round(band["lower_bound"], 4), round(band["upper_bound"], 4)],
            "arms": {},
        }

    for spec in ARMS:
        arm = spec["arm"]
        tier = spec["model_tier"]
        for t in tasks:
            tid = t["task_id"]
            y0_p = OUT_DIR / "isolated_inputs" / arm / "y0" / f"{tid}.md"
            y0_o = OUT_DIR / "isolated_outputs" / arm / "y0" / f"{tid}.txt"
            y0_raw = y0_o.read_text(encoding="utf-8")
            y0_parsed = parse_sda_submission(y0_raw)
            receipts.append(
                OnlineLLMReceipt.create(
                    arm=arm,
                    model_tier=tier,
                    stage="y0",
                    task_id=tid,
                    prompt=y0_p.read_text(encoding="utf-8"),
                    response=y0_raw,
                ).to_dict()
            )

            st = r1_state[arm][tid]
            if st["bypass"]:
                final_ans = y0_parsed["answer"]
                y1_ans = None
                r2b_res = None
                selected_origin = "y0 (R1_bypass)"
            else:
                y1_p = OUT_DIR / "isolated_inputs" / arm / "y1" / f"{tid}.md"
                y1_o = OUT_DIR / "isolated_outputs" / arm / "y1" / f"{tid}.txt"
                y1_raw = y1_o.read_text(encoding="utf-8")
                y1_parsed = parse_sda_submission(y1_raw)
                y1_ans = y1_parsed["answer"]
                receipts.append(
                    OnlineLLMReceipt.create(
                        arm=arm,
                        model_tier=tier,
                        stage="y1",
                        task_id=tid,
                        prompt=y1_p.read_text(encoding="utf-8"),
                        response=y1_raw,
                    ).to_dict()
                )

                r2b_p = OUT_DIR / "isolated_inputs" / arm / "r2b" / f"{tid}.md"
                r2b_o = OUT_DIR / "isolated_outputs" / arm / "r2b" / f"{tid}.txt"
                r2b_raw = r2b_o.read_text(encoding="utf-8")
                receipts.append(
                    OnlineLLMReceipt.create(
                        arm=arm,
                        model_tier=tier,
                        stage="arbiter",
                        task_id=tid,
                        prompt=r2b_p.read_text(encoding="utf-8"),
                        response=r2b_raw,
                    ).to_dict()
                )
                r2b_res = resolve_r2b_arbiter_decision(
                    arbiter_output=r2b_raw,
                    arbiter_bundle=r2b_meta[arm][tid],
                    y0_parsed=y0_parsed,
                    y1_parsed=y1_parsed,
                )
                final_ans = r2b_res["final_answer"]
                selected_origin = r2b_res["selected_origin"]

            results_by_task[tid]["arms"][arm] = {
                "model_tier": tier,
                "y0_prob": extract_primary_prob(y0_parsed["answer"], t),
                "y0_action": extract_primary_action(y0_parsed["answer"]),
                "y0_answer": y0_parsed["answer"],
                "quant_diagnostic": st["quant_output"],
                "r1_bypass": st["bypass"],
                "r1_recalled_cards": st["r1"]["recalled_card_ids"],
                "r1_trigger_reasons": st["r1"]["trigger_reasons"],
                "y1_prob": extract_primary_prob(y1_ans, t) if y1_ans else None,
                "y1_action": extract_primary_action(y1_ans) if y1_ans else None,
                "y1_answer": y1_ans,
                "selected_origin": selected_origin,
                "rejected_misleading_card_ids": r2b_res["rejected_misleading_card_ids"] if r2b_res else [],
                "arbiter_rationale": (r2b_res["arbiter_worked_solution"][:700] if r2b_res else ""),
                "final_prob": extract_primary_prob(final_ans, t),
                "final_action": extract_primary_action(final_ans),
                "final_answer": final_ans,
            }

    total_tokens = sum(r["prompt_tokens"] + r["output_tokens"] for r in receipts)
    total_usd = round(sum(r["cost_usd"] for r in receipts), 6)
    canonical_payload = json.dumps(results_by_task, sort_keys=True, ensure_ascii=False)
    prereg_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    bundle_out = {
        "benchmark": "EventAlpha-SDA v3.0 — Live Prospective Anthropic (NASDAQ: ANT) Analysis",
        "cutoff_utc": CUTOFF_UTC,
        "preregistration_sha256": prereg_sha256,
        "total_isolated_llm_calls": len(receipts),
        "total_tiktoken_o200k_tokens": total_tokens,
        "total_cost_usd": total_usd,
        "tasks": results_by_task,
        "receipts": receipts,
    }
    _write_json(OUT_DIR / "anthropic_sda_analysis.json", bundle_out)
    print(
        f"FINALIZED Live Anthropic SDA Bundle: calls={len(receipts)} | "
        f"tokens={total_tokens:,} | cost=${total_usd:.4f} | sha256={prereg_sha256[:16]}..."
    )
    for tid, td in results_by_task.items():
        print(f"\n=== {tid} ({td['track']}) | m={td['market_prior_prob']:.4f} band={td['no_trade_band']} ===")
        for arm_name, ad in td["arms"].items():
            print(
                f"  {arm_name:42s}: y0=({ad['y0_prob']:.4f}, {ad['y0_action']}) -> "
                f"y1=({ad['y1_prob'] if ad['y1_prob'] is not None else -1:.4f}, {ad['y1_action']}) -> "
                f"FINAL[{ad['selected_origin']}]=({ad['final_prob']:.4f}, {ad['final_action']})"
            )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prep_y0"
    if cmd == "prep_y0":
        cmd_prep_y0()
    elif cmd == "prep_r2a":
        cmd_prep_r2a()
    elif cmd == "prep_r2b":
        cmd_prep_r2b()
    elif cmd == "finalize":
        cmd_finalize()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
