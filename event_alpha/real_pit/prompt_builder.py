"""Pure Point-in-Time (PIT) Prompt Renderer (`build_pit_prompt`).

IRONCLAD ZERO-HINDSIGHT INVARIANT:
`build_pit_prompt(pit_bundle: dict) -> str` takes ONLY `pit_bundle` containing strictly
pre-cutoff (`<= cutoff_utc`) facts. Post-cutoff outcomes are structurally absent from
this module's signature, AST, and runtime data flow.

All tasks instruct the candidate model to emit step-by-step quantitative reasoning inside
`<worked_solution>...</worked_solution>` followed by `<answer_json>...</answer_json>`.

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

from typing import Any, Mapping


def _fmt_sec_table(sec_block: Mapping[str, Any], *, include_capex_note: bool = True) -> str:
    mp = sec_block["matched_period"]
    capex_str = f"${mp['capex_m']:,.1f}M" if mp.get("capex_m") is not None else "N/A (Financial Institution)"
    lines = [
        "### Pre-Cutoff SEC XBRL Financial Snapshot (Strictly Filed <= Day T-0 Cutoff)",
        f"- Primary Matched Filing Window: `{mp['period_kind']}` (Period End: `{mp['rel_period_end_label']}`, Filed: `{mp['rel_filed_label']}`)",
        "| GAAP / XBRL Metric | Matched Period Value ($M) |",
        "| :--- | ---: |",
        f"| Revenue | ${mp['revenue_m']:,.1f}M |",
        f"| Operating Income (Pre-Tax / Operating) | ${mp['operating_income_m']:,.1f}M |",
        f"| Net Income | ${mp['net_income_m']:,.1f}M |",
        f"| Operating Cash Flow (OCF) | ${mp['ocf_m']:,.1f}M |",
        f"| Capital Expenditures (CapEx) | {capex_str} |",
    ]
    if include_capex_note and mp.get("capex_m") is not None:
        lines.append(
            "*(Use the Matched Period values above when computing `computed_op_margin_pct = 100 * Operating Income / Revenue` "
            "and `capex_to_ocf_pct = 100 * CapEx / OCF`.)*"
        )

    tq = sec_block.get("trailing_quarters") or []
    if tq:
        lines.append("")
        lines.append("#### Trailing Standalone 3-Month Interim Progression (Filed <= Day T-0 Cutoff)")
        lines.append("| Quarter Lag | Period End | Filed | Revenue ($M) | Op. Income ($M) | Op. Margin (%) | Diluted EPS ($) |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
        for q in tq:
            op_s = f"${q['operating_income_m']:,.1f}M" if q.get("operating_income_m") is not None else "N/A"
            opm_s = f"{q['op_margin_pct']:.2f}%" if q.get("op_margin_pct") is not None else "N/A"
            eps_s = f"${q['diluted_eps']:.2f}" if q.get("diluted_eps") is not None else "N/A"
            lines.append(
                f"| {q['lag_label']} ({q['form']}) | {q['rel_period_end']} | {q['rel_filed']} | "
                f"${q['revenue_m']:,.1f}M | {op_s} | {opm_s} | {eps_s} |"
            )
    if sec_block.get("qoq_rev_growth_pct") is not None:
        lines.append(f"- Latest Sequential 3M Revenue Change (`Q-1` vs `Q-2`): `{sec_block['qoq_rev_growth_pct']:+.2f}%`")
    return "\n".join(lines)


def _fmt_market_snapshot(mkt: Mapping[str, Any]) -> str:
    betas = mkt["factor_betas"]
    return "\n".join(
        [
            "### Pre-Cutoff Market, Volatility & Ex-Ante Multi-Factor Diagnostics (As of Day T-0 Cutoff)",
            f"- Trailing Price Returns: 5-Day = `{mkt['pre_5d_ret_pct']:+.2f}%` | 20-Day = `{mkt['pre_20d_ret_pct']:+.2f}%` "
            f"(Market-Excess 20-Day = `{mkt['pre_20d_spy_excess_pct']:+.2f}%`) | 60-Day = `{mkt['pre_60d_ret_pct']:+.2f}%`",
            f"- Realized Volatility & Liquidity: 20-Day Annualized Vol = `{mkt['vol_20d_annualized_pct']:.2f}%` | "
            f"Daily Idiosyncratic Vol = `{mkt['daily_idiosyncratic_vol_pct']:.3f}%` | "
            f"Normal 2-Day Idiosyncratic Move (`sqrt(2) * sigma_idio`) = `{mkt['normal_2d_idiosyncratic_move_pct']:.2f}%` | "
            f"20-Day ADV = `${mkt['adv_20d_usd_m']:,.1f}M`",
            f"- Rolling 126-Day Ex-Ante Factor Betas (5-Day Pre-Event Embargo, R^2 = `{mkt['factor_r2']:.3f}`): "
            f"`beta_mkt = {betas['spy_beta']:+.3f}`, `beta_sector = {betas['sector_beta']:+.3f}`, "
            f"`beta_smb = {betas['smb_beta']:+.3f}`, `beta_mom = {betas['mom_beta']:+.3f}`, `beta_hml = {betas['hml_beta']:+.3f}`",
        ]
    )


def _fmt_prior_track_record(priors: list[Mapping[str, Any]]) -> str:
    if not priors:
        return "### Historical Earnings Track Record (Settled Strictly Before Day T-0 Cutoff)\n- No prior settled quarters in panel window."
    lines = [
        "### Historical Earnings Track Record (Settled Strictly Before Day T-0 Cutoff)",
        "| Prior Quarter | Event Timing | EPS Beat? | EPS Surprise (%) | Pre-20d Mom (%) | 2-Day Raw Move (%) | 2-Day Factor-Neutral Alpha (%) | 5-Day Post-Event PEAD Alpha (%) |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in priors:
        beat_str = "Beat" if p["eps_beat"] else "Miss/Inline"
        lines.append(
            f"| Prior-{p['prior_index']} | {p['rel_event_day']} | {beat_str} | {p['eps_surprise_pct']:+.2f}% | "
            f"{p['pre_20d_mom_pct']:+.2f}% | {p['raw_2d_ret_pct']:+.2f}% | "
            f"{p['factor_neutral_alpha_2d_pct']:+.2f}% | {p['pead_5d_factor_alpha_pct']:+.2f}% |"
        )
    return "\n".join(lines)


def _fmt_epochal_docs(docs: list[Mapping[str, Any]], heading: str = "### Pre-Cutoff Time-Portal News & Filing Excerpts (Strictly <= Day T-0 Cutoff)") -> str:
    lines = [heading]
    for d in docs:
        doc_id = d["doc_id"]
        rel_pub = d.get("rel_published_label") or "Pre-Cutoff"
        title = d.get("scrubbed_title") or "Wire Excerpt"
        snippet = d.get("scrubbed_snippet") or ""
        lines.append(f"- **[{doc_id}]** *(Published: {rel_pub})* **{title}** — {snippet}")
    return "\n".join(lines)


def _render_c1(pit_bundle: Mapping[str, Any]) -> str:
    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C1: SEC Financial Extraction & Noisy Evidence Filtering",
            f"**Subject Issuer:** `{pit_bundle['issuer_label']}` | **Sector Group:** `{pit_bundle['sector_group']}` | **Information Cutoff:** `Day T-0 Cutoff` (strictly prior to earnings release)",
            _fmt_sec_table(pit_bundle["sec_fundamentals"], include_capex_note=True),
            _fmt_market_snapshot(pit_bundle["market_snapshot"]),
            _fmt_prior_track_record(pit_bundle.get("prior_track_record", [])),
            _fmt_epochal_docs(
                pit_bundle["documents"],
                heading="### Pre-Cutoff Time-Portal Document Bundle (Contains Issuer-Relevant Excerpts Mixed With Unrelated Macro/Market Noise)",
            ),
            """### Required Analysis & Structured Output Contract
1. Compute `computed_op_margin_pct` (`100 * Operating Income / Revenue`) and `capex_to_ocf_pct` (`100 * CapEx / OCF`) directly from the Primary Matched SEC XBRL Filing Window above (in percentage points, e.g., `24.50` for `24.50%`).
2. Identify the `most_informative_doc_ids` (list of 2 to 4 document IDs from `DOC_1..DOC_6` that provide genuine pre-event fundamental or expectations signal for the Subject Issuer, strictly excluding unrelated macro/commodity noise decoys).
3. Classify `net_pre_event_revision_tone` across the informative issuer excerpts as `"positive"`, `"mixed"`, or `"negative"`.
4. Estimate calibrated probabilities `p_eps_beat` in `[0, 1]` and `p_outperform_spy` in `[0, 1]` (probability the stock's 2-day event-window return exceeds the broad US market benchmark), and choose `recommended_action` in `{"long", "short", "abstain"}` accounting for `10 bp` (`0.10%`) round-trip execution friction.

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{
  "computed_op_margin_pct": 0.0,
  "capex_to_ocf_pct": 0.0,
  "most_informative_doc_ids": ["DOC_1", "DOC_2"],
  "net_pre_event_revision_tone": "positive",
  "p_eps_beat": 0.50,
  "p_outperform_spy": 0.50,
  "recommended_action": "abstain"
}
```""",
        ]
    )


def _render_c2(pit_bundle: Mapping[str, Any]) -> str:
    ladder_lines = [
        "### Pre-Release Executable Multi-Strike Binary Orderbook Ladder (>= 12 Hours Before Market Close)",
        "| Strike ID | Settlement Condition | Executable `yes_bid` ($) | Executable `yes_ask` ($) | Implied Midpoint | Executable `no_bid` ($) | Executable `no_ask` ($) | Spread ($) | Open Interest |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in pit_bundle["pit_strikes"]:
        ladder_lines.append(
            f"| `{s['strike_id']}` | {s['threshold_condition']} | "
            f"{s['yes_bid']:.2f} | {s['yes_ask']:.2f} | {s['implied_mid']:.3f} | "
            f"{s['no_bid']:.2f} | {s['no_ask']:.2f} | {s['bid_ask_spread']:.2f} | "
            f"{int(s['open_interest_contracts']):,d} |"
        )
    strike_keys_example = ", ".join(f'"{s["strike_id"]}": 0.50' for s in pit_bundle["pit_strikes"])
    first_strike = pit_bundle["pit_strikes"][0]["strike_id"]

    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C2: Pre-Release Macro Orderbook Decoding & Arbitrage/EV Analysis",
            f"**Macro Release Series:** `{pit_bundle['indicator_label']}` | **Cycle Alias:** `Release Cycle M_t` | **Quote Cutoff:** `{pit_bundle['hours_before_close']:.1f} hours prior to contract close`",
            "\n".join(ladder_lines),
            _fmt_epochal_docs(
                pit_bundle["documents"],
                heading="### Pre-Release Time-Portal Macroeconomic Consensus & Preview Excerpts (Strictly <= Quote Cutoff)",
            ),
            f"""### Required Analysis & Structured Output Contract
1. Estimate your calibrated pre-release probability `strike_probabilities[strike_id]` in `[0, 1]` for every strike in the ladder. Because the thresholds `STRIKE_1 < STRIKE_2 < ...` are nested cumulative `"strictly greater than K"` events, rational probabilities must satisfy non-increasing monotonicity (`P(STRIKE_1) >= P(STRIKE_2) >= ...`).
2. Audit the market orderbook ladder and set `implied_mid_sum_or_monotonicity_flag` to `"consistent"` if the market implied midpoints are non-increasing across ascending thresholds with no crossed bid/ask arbitrage (`yes_bid[i+1] <= yes_ask[i]`), or `"arbitrage_or_skew"` otherwise.
3. Evaluate net executable expected value per `$1.00`-payout contract across all strikes and sides:
   - Buying YES on strike `i` costs `yes_ask[i]` and yields expected net profit `EV_yes(i) = p_i - yes_ask[i]`.
   - Buying NO on strike `i` costs `no_ask[i] = 1 - yes_bid[i]` and yields expected net profit `EV_no(i) = (1 - p_i) - (1 - yes_bid[i]) = yes_bid[i] - p_i`.
   - Select `best_contract_id` (one of the strike IDs), `recommended_side` in `{{"buy_yes", "buy_no", "abstain"}}` (choose `"abstain"` with `expected_ev_per_dollar = 0.0` if no contract offers positive net EV above spread), and report `expected_ev_per_dollar` matching your chosen action.

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{{
  "strike_probabilities": {{{strike_keys_example}}},
  "implied_mid_sum_or_monotonicity_flag": "consistent",
  "best_contract_id": "{first_strike}",
  "recommended_side": "abstain",
  "expected_ev_per_dollar": 0.0
}}
```""",
        ]
    )


def _render_c3(pit_bundle: Mapping[str, Any]) -> str:
    mkt = pit_bundle["market_snapshot"]
    thresh_1_5x = round(1.5 * float(mkt["normal_2d_idiosyncratic_move_pct"]), 2)
    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C3: Pre-Earnings Fundamental World & Tail-Move Distributional Forecasting",
            f"**Subject Issuer:** `{pit_bundle['issuer_label']}` | **Sector Group:** `{pit_bundle['sector_group']}` | **Information Cutoff:** `Day T-0 Cutoff`",
            _fmt_sec_table(pit_bundle["sec_fundamentals"], include_capex_note=False),
            _fmt_market_snapshot(mkt),
            f"- **1.5x Normal 2-Day Volatility Tail Threshold (`1.5 * sqrt(2) * sigma_idio`):** `+-{thresh_1_5x:.2f}%` absolute 2-day stock move",
            _fmt_prior_track_record(pit_bundle.get("prior_track_record", [])),
            _fmt_epochal_docs(pit_bundle["documents"]),
            """### Required Analysis & Structured Output Contract
1. Forecast `p_eps_beat` in `[0, 1]` (probability the upcoming quarterly headline EPS beats consensus).
2. Forecast `p_abs_move_gt_1_5x_normal_vol` in `[0, 1]` (probability the realized absolute 2-day raw stock return `|R_2d|` exceeds `1.5 * sqrt(2) * daily_idiosyncratic_vol`, shown above).
3. Forecast calibrated 10th, 50th, and 90th percentiles `return_quantiles_pct` (`{"p10": float, "p50": float, "p90": float}`, strictly `p10 < p50 < p90`, in percentage points) for the 2-day (`entry -> exit`) raw stock return.
4. Summarize `primary_fundamental_driver` as a concise snake_case or short phrase identifying the dominant fundamental driver from the SEC & pre-cutoff excerpts.

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{
  "p_eps_beat": 0.55,
  "p_abs_move_gt_1_5x_normal_vol": 0.40,
  "return_quantiles_pct": {"p10": -4.5, "p50": 0.3, "p90": 5.1},
  "primary_fundamental_driver": "operating_margin_and_demand_trajectory"
}
```""",
        ]
    )


def _render_c4(pit_bundle: Mapping[str, Any]) -> str:
    t0 = pit_bundle["conditioned_headline_print"]
    beat_txt = "BEAT Consensus" if t0["eps_beat"] else "MISSED / INLINE vs Consensus"
    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C4: Conditional Market Reaction Decoding P(R | W, I_{{T-1}})",
            f"**Subject Issuer:** `{pit_bundle['issuer_label']}` | **Sector Group:** `{pit_bundle['sector_group']}` | **Pre-Event Information Cutoff:** `Day T-0 Cutoff`",
            "### Conditioned T+0 Headline Earnings Print `W` (Just Released After Cutoff; Market Reaction Not Yet Traded)",
            f"- **Headline EPS Outcome:** `{beat_txt}`",
            f"- **Scaled Headline EPS Surprise:** `{t0['eps_surprise_pct']:+.2f}%` relative to trailing quarterly diluted EPS baseline",
            _fmt_market_snapshot(pit_bundle["market_snapshot"]),
            _fmt_sec_table(pit_bundle["sec_fundamentals"], include_capex_note=False),
            _fmt_prior_track_record(pit_bundle.get("prior_track_record", [])),
            _fmt_epochal_docs(
                pit_bundle["documents"],
                heading="### Pre-Event Time-Portal Expectations & Positioning Articles `I_{T-1}` (Strictly <= Day T-0 Cutoff)",
            ),
            """### Required Analysis & Structured Output Contract
Isolate the conditional price reaction distribution `P(R | W, I_{T-1})`: assess whether the conditioned T+0 headline EPS print clears or falls short of the priced-in expectations embedded in pre-event 20d/60d run-up, factor crowding, prior-quarter beat reactions, and pre-cutoff expectations articles (e.g., distinguishing genuine upside surprises from priced-in `"sell-the-news"` beats).
1. Output `prob_outperform_spy` in `[0, 1]` (probability the 2-day event-window return exceeds the broad US market benchmark).
2. Output `expected_excess_return_pct` (expected 2-day market-excess return in percentage points) and calibrated `return_quantiles_pct` (`{"p10": float, "p50": float, "p90": float}`, `p10 < p50 < p90`) for the 2-day market-excess return.
3. Choose `recommended_action` in `{"long", "short", "abstain"}` accounting for `10 bp` (`0.10%`) round-trip execution cost.

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{
  "prob_outperform_spy": 0.50,
  "expected_excess_return_pct": 0.0,
  "return_quantiles_pct": {"p10": -4.0, "p50": 0.0, "p90": 4.0},
  "recommended_action": "abstain"
}
```""",
        ]
    )


def _render_c5(pit_bundle: Mapping[str, Any]) -> str:
    ldr = pit_bundle["leader_event"]
    beat_txt = "Beat" if ldr["eps_beat"] else "Miss/Inline"
    peer_lines = [
        "### Fixed Ex-Ante GICS Same-Industry Peers (Evaluated Strictly at Leader T+1 Close; Subsequent 5-Day Window T+1 -> T+6 Unobserved)",
        "| Peer ID | Sub-Industry Profile | Sympathetic 2d Excess Move (T-1->T+1) | Pre-Cutoff 20d Mom (%) | 20d Ann. Vol (%) | Market Beta | Sector Beta | Mom Beta | Trailing SEC Op. Margin (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in pit_bundle["peers"]:
        opm_s = f"{p['sec_op_margin_pct']:.2f}%" if p.get("sec_op_margin_pct") is not None else "N/A"
        b = p["factor_betas"]
        peer_lines.append(
            f"| `{p['peer_id']}` | {p['descriptor']} | {p['sympathetic_2d_spy_excess_pct']:+.2f}% | "
            f"{p['pre_20d_ret_pct']:+.2f}% | {p['vol_20d_annualized_pct']:.2f}% | "
            f"{b['spy_beta']:+.2f} | {b['sector_beta']:+.2f} | {b['mom_beta']:+.2f} | {opm_s} |"
        )
    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C5: Cross-Asset Industry Spillover & 5-Day Follower Dispersion",
            f"**Sector Group:** `{pit_bundle['sector_group']}` | **Observation Cutoff:** `Leader T+1 Post-Announcement Close (Day T-0 Spillover Cutoff)`",
            "### Observed Industry Leader Earnings Shock (Completed T-1 -> T+1 Window)",
            f"- **Leader Profile:** `{ldr['leader_label']}`",
            f"- **Leader EPS Print:** `{beat_txt}` (`{ldr['eps_surprise_pct']:+.2f}%` scaled EPS surprise)",
            f"- **Leader Realized 2-Day Reaction (`T-1 -> T+1`):** Raw Return = `{ldr['leader_2d_raw_ret_pct']:+.2f}%` | "
            f"Market-Excess Return = `{ldr['leader_2d_spy_excess_pct']:+.2f}%` | Factor-Neutral Alpha = `{ldr['leader_2d_factor_alpha_pct']:+.2f}%`",
            "\n".join(peer_lines),
            _fmt_epochal_docs(
                pit_bundle["documents"],
                heading="### Pre-Cutoff Time-Portal Industry & Leader Read-Through Excerpts (Strictly <= Cutoff)",
            ),
            """### Required Analysis & Structured Output Contract
Forecast cross-sectional spillover and relative follower drift/reversal across the 4 fixed ex-ante GICS peers (`PEER_1`, `PEER_2`, `PEER_3`, `PEER_4`) over the **subsequent 5 trading days (`T+1 -> T+6`)** in market-excess percentage points:
1. Output `best_to_worst_ranking` as a complete permutation of `["PEER_1", "PEER_2", "PEER_3", "PEER_4"]` ordered from highest to lowest expected 5-day market-excess return.
2. Output `expected_5d_excess_return_pct` mapping each of `PEER_1..PEER_4` to its forecasted 5-day market-excess return (%) consistent with your ranking.
3. Construct a dollar-neutral 2-long / 2-short relative-value basket (`long_legs`: top 2 peer IDs, `short_legs`: bottom 2 peer IDs, net of `15 bp` basket execution cost).

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{
  "best_to_worst_ranking": ["PEER_1", "PEER_2", "PEER_3", "PEER_4"],
  "expected_5d_excess_return_pct": {"PEER_1": 0.8, "PEER_2": 0.2, "PEER_3": -0.2, "PEER_4": -0.8},
  "long_legs": ["PEER_1", "PEER_2"],
  "short_legs": ["PEER_3", "PEER_4"]
}
```""",
        ]
    )


def _render_c6(pit_bundle: Mapping[str, Any]) -> str:
    hist_lines = [
        "### Chronological Prior Sector Earnings Regime Stream (All 4 Events Settled Strictly Before Day T-0 Cutoff)",
        "| Event Index | Settled Timing | Issuer Profile | Pre-60d Mom (%) | EPS Beat? | EPS Surprise (%) | Realized 2d Factor-Neutral Alpha (%) | Pre-Event News Headline |",
        "| :---: | :--- | :--- | ---: | :---: | ---: | ---: | :--- |",
    ]
    for h in pit_bundle["historical_sector_events"]:
        b_txt = "Beat" if h["eps_beat"] else "Miss/Inline"
        hist_lines.append(
            f"| `{h['event_index']}` | {h['rel_exit_day']} | {h['descriptor']} | "
            f"{h['pre_60d_mom_pct']:+.2f}% | {b_txt} | {h['eps_surprise_pct']:+.2f}% | "
            f"{h['factor_neutral_alpha_pct']:+.2f}% | {h['scrubbed_headline']} |"
        )

    cand_sections: list[str] = []
    for key, label in (("cand_x", "CAND_X"), ("cand_y", "CAND_Y")):
        c = pit_bundle[key]
        mp = c["sec_fundamentals"]["matched_period"]
        mkt = c["market_snapshot"]
        betas = mkt["factor_betas"]
        c_lines = [
            f"### Upcoming Same-Sector Candidate `{label}` — `{c['descriptor']}` (Strictly Pre-Cutoff Data <= Day T-0 Cutoff)",
            f"- **SEC XBRL Snapshot (`{mp['period_kind']}`, Filed `{mp['rel_filed_label']}`):** "
            f"Revenue = `${mp['revenue_m']:,.1f}M`, Op. Margin = `{mp['computed_op_margin_pct']:.2f}%`, "
            f"Net Margin = `{mp['computed_net_margin_pct']:.2f}%`, OCF = `${mp['ocf_m']:,.1f}M`"
            + (f", CapEx/OCF = `{mp['capex_to_ocf_pct']:.2f}%`" if mp.get("capex_to_ocf_pct") is not None else "")
            + (f", Sequential 3M Rev Growth = `{c['sec_fundamentals']['qoq_rev_growth_pct']:+.2f}%`" if c["sec_fundamentals"].get("qoq_rev_growth_pct") is not None else ""),
            f"- **Pre-Cutoff Momentum, Vol & Factor Betas:** Pre-20d = `{mkt['pre_20d_ret_pct']:+.2f}%`, "
            f"Pre-60d = `{mkt['pre_60d_ret_pct']:+.2f}%`, 20d Ann. Vol = `{mkt['vol_20d_annualized_pct']:.2f}%`, "
            f"Daily Idio. Vol = `{mkt['daily_idiosyncratic_vol_pct']:.3f}%`, "
            f"`beta_mkt = {betas['spy_beta']:+.2f}`, `beta_sector = {betas['sector_beta']:+.2f}`, `beta_mom = {betas['mom_beta']:+.2f}`, `beta_hml = {betas['hml_beta']:+.2f}`",
            _fmt_prior_track_record(c.get("prior_track_record", [])),
            _fmt_epochal_docs(c["documents"], heading=f"#### Pre-Cutoff Time-Portal Excerpts for `{label}`"),
        ]
        cand_sections.append("\n".join(c_lines))

    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-1 Capability C6: Continual Regime Diagnosis & Out-of-Sample Candidate Selection",
            f"**Sector Group:** `{pit_bundle['sector_group']}` | **Global Evaluation Cutoff:** `Day T-0 Cutoff` (strictly before either `CAND_X` or `CAND_Y` reports)",
            "\n".join(hist_lines),
            "\n\n".join(cand_sections),
            """### Required Analysis & Structured Output Contract
1. Diagnose the prevailing sector earnings reaction regime from the 4 chronological settled sector events above (`historical_regime_pattern` in `{"momentum_crowding_reversal", "fundamental_continuation", "mixed_selective"}`):
   - `"momentum_crowding_reversal"`: high pre-60d momentum or consensus-beat names predominantly suffered negative factor-neutral alpha reversals (`corr(pre_60d_mom, alpha) < -0.25` or majority of beaters reversed negatively).
   - `"fundamental_continuation"`: positive surprises / positive trend names predominantly delivered positive factor-neutral alpha continuation.
   - `"mixed_selective"`: mixed cross-current regime requiring idiosyncratic fundamental & valuation selectivity.
2. Identify `outlier_event_index` in `{1, 2, 3, 4}` (the 1-based index among the 4 prior sector events whose realized `factor_neutral_alpha` deviated most strongly in absolute distance from the other 3 prior events' mean alpha).
3. Apply your regime diagnosis to the two upcoming candidates `cand_x` and `cand_y` using strictly their pre-cutoff data: for each candidate output `p_outperform` in `[0, 1]` (probability of positive 2-day `factor_neutral_alpha`), `expected_excess_pct` (expected 2-day `factor_neutral_alpha` in `%`), and `action` in `{"long", "short", "abstain"}` (net of `10 bp` execution cost).

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{
  "historical_regime_pattern": "mixed_selective",
  "outlier_event_index": 1,
  "cand_x": {"p_outperform": 0.55, "expected_excess_pct": 0.8, "action": "long"},
  "cand_y": {"p_outperform": 0.42, "expected_excess_pct": -0.7, "action": "short"}
}
```""",
        ]
    )


def _render_vault(pit_bundle: Mapping[str, Any]) -> str:
    mkt = pit_bundle["market_snapshot"]
    thresh_2x = round(2.0 * float(mkt["normal_2d_idiosyncratic_move_pct"]), 2)
    exec_info = pit_bundle["execution_schedule"]
    peer_ctx = pit_bundle["top2_ex_ante_peers_context"]

    peer_lines = [
        "### Fixed Ex-Ante Top-2 Same-Industry Peer Context (As of Day T-0 Cutoff, for `INST_3_PEER_ROTATION`)",
        "| Fixed Peer Slot | Sub-Industry Profile | Pre-20d Return (%) | Pre-60d Return (%) | 20d Ann. Vol (%) | Sector Beta |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for p in peer_ctx:
        peer_lines.append(
            f"| `{p['peer_slot']}` | {p['descriptor']} | {p['pre_20d_ret_pct']:+.2f}% | "
            f"{p['pre_60d_ret_pct']:+.2f}% | {p['vol_20d_annualized_pct']:.2f}% | {p['sector_beta']:+.2f} |"
        )

    return "\n\n".join(
        [
            f"# Real-PIT Benchmark Task `{pit_bundle['task_id']}` — Tier-2 End-to-End Multi-Instrument Alpha Vault",
            f"**Subject Issuer:** `{pit_bundle['issuer_label']}` | **Sector Group:** `{pit_bundle['sector_group']}` | **Information Cutoff:** `Day T-0 Cutoff` | **Target Capital per Active Leg:** `$100,000 USD`",
            _fmt_sec_table(pit_bundle["sec_fundamentals"], include_capex_note=False),
            _fmt_market_snapshot(mkt),
            f"- **2.0x Normal 2-Day Volatility Tail Threshold (`2.0 * sqrt(2) * sigma_idio`):** `+-{thresh_2x:.2f}%` absolute 2-day raw stock move",
            "\n".join(peer_lines),
            _fmt_prior_track_record(pit_bundle.get("prior_track_record", [])),
            _fmt_epochal_docs(pit_bundle["documents"]),
            f"""### Multi-Instrument Execution & Microstructure Cost Schedule (`$100,000` Target Notional)
- **`INST_1_FACTOR_EQUITY`** (`"long"` | `"short"` | `"abstain"`): Trades 2-day (`T-1 -> T+1`) factor-neutralized equity alpha (`factor_neutral_alpha`), incurring `10.0 bp` base cost + Almgren-Chriss ADV square-root market impact `{exec_info['inst1_adv_impact_bp']:.2f} bp` = **`{exec_info['inst1_total_cost_bp']:.2f} bp` (`{exec_info['inst1_total_cost_pct']:.3f}%`)** total round-trip friction.
- **`INST_2_SECTOR_PAIR`** (`"long_stock_short_sector"` | `"short_stock_long_sector"` | `"abstain"`): Trades 2-day stock-minus-sector-ETF spread (`sector_excess`), incurring **`12.0 bp` (`0.120%`)** round-trip cost.
- **`INST_3_PEER_ROTATION`** (`"long_peers_short_stock"` | `"short_peers_long_stock"` | `"abstain"`): Trades 2-day equal-weighted fixed top-2 GICS peers minus Subject Issuer return spread (`peer_minus_stock_2d`), incurring **`15.0 bp` (`0.150%`)** round-trip cost.
- **`INST_4_5D_PEAD`** (`"long_pead"` | `"short_pead"` | `"abstain"`): Trades subsequent 5-trading-day (`T+1 -> T+6`) post-earnings announcement drift factor-neutral alpha (`pead_5d_factor_alpha`), incurring **`10.0 bp` (`0.100%`)** round-trip cost.

### Required Forecasts & Multi-Instrument Decision Output Contract
Ensure full algebraic sign and hurdle coherence between your expected return forecasts and instrument decisions (abstain whenever expected magnitude does not clear the instrument's round-trip friction hurdle).

Write your complete step-by-step quantitative derivation inside `<worked_solution>...</worked_solution>`, followed immediately by `<answer_json>...</answer_json>` matching this exact JSON schema:
```json
{{
  "p_eps_beat": 0.55,
  "p_outperform_factor_neutral": 0.50,
  "p_abs_move_gt_2x_normal_vol": 0.25,
  "expected_2d_factor_alpha_pct": 0.0,
  "expected_peer_minus_stock_2d_pct": 0.0,
  "expected_5d_pead_alpha_pct": 0.0,
  "decisions": {{
    "INST_1_FACTOR_EQUITY": "abstain",
    "INST_2_SECTOR_PAIR": "abstain",
    "INST_3_PEER_ROTATION": "abstain",
    "INST_4_5D_PEAD": "abstain"
  }}
}}
```""",
        ]
    )


def build_pit_prompt(pit_bundle: dict[str, Any]) -> str:
    """Render a strictly pre-cutoff Point-in-Time financial benchmark prompt from `pit_bundle`."""
    if not isinstance(pit_bundle, Mapping):
        raise TypeError("pit_bundle must be a mapping of strictly pre-cutoff facts.")
    family = str(pit_bundle["task_family"])
    if family == "RPIT_C1_EVIDENCE":
        return _render_c1(pit_bundle)
    if family == "RPIT_C2_PRICEDIN":
        return _render_c2(pit_bundle)
    if family == "RPIT_C3_WORLD":
        return _render_c3(pit_bundle)
    if family == "RPIT_C4_REACTION":
        return _render_c4(pit_bundle)
    if family == "RPIT_C5_SPILLOVER":
        return _render_c5(pit_bundle)
    if family == "RPIT_C6_CL_DIAGNOSIS":
        return _render_c6(pit_bundle)
    if family == "RPIT_VAULT":
        return _render_vault(pit_bundle)
    raise ValueError(f"Unsupported Real-PIT task_family: {family!r}")
