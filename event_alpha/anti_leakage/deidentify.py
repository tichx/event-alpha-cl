"""Anti-Leakage, Entity De-Identification, Scale-Randomization & Memory-Probe Engine.

Solves the Implicit Numeric Fingerprinting critique (e.g., an LLM recognizing
"$109.1B Q3 revenue" and "$2.47 consensus EPS" as NVIDIA Nov 2026 even when the
ticker is replaced by an alias) via four deterministic prompt rendering modes:

  1. `named`:
     Original ticker, company name, real calendar dates, actual spot price, and
     raw dollar numbers.
  2. `entity_blind`:
     Sector-coded alias (e.g., `SEMI-Firm-04`), relative day clock (`Day T-0`),
     and spot price rebased to `100.00`, while keeping raw fundamental dollar scale.
  3. `scale_randomized_blind` (Gold Anti-Fingerprint Standard):
     Full entity/date blinding + rebased spot `100.00` + deterministic SHA256-seeded
     scale multiplier `lambda_rev in [0.37, 2.73]` applied to all extensive dollar
     aggregates (`Revenue`, `CapEx`, `FCF`, `Segment Dollars`, `Market Cap`,
     `OpEx savings`, `Orderbook Depth`, `Trade Capital`) and independent per-share
     multiplier `lambda_eps in [0.43, 2.41]` applied consistently to all per-share
     dollar figures (`Consensus EPS`, `Realized EPS`, `Contract EPS strike`,
     `EPS surprise`, `Guidance EPS`), with implicit share-count closure
     `lambda_shares = lambda_rev / lambda_eps` so 100% of dimensionless percentages,
     margins, growth rates, valuation multiples, probabilities, and stock returns
     remain strictly invariant.
  4. `memory_probe`:
     Zero-evidence bare probe in named mode exposing ONLY `(ticker, company_name,
     calendar_date, consensus_eps)` and asking for EPS beat & 1-day excess return
     direction without any pre-cutoff news or context (quantifying parametric
     memorization edge per arXiv:2611.22177).

Zero external dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any

RENDERING_MODES: tuple[str, ...] = (
    "named",
    "entity_blind",
    "scale_randomized_blind",
    "memory_probe",
)

LAMBDA_REV_BOUNDS: tuple[float, float] = (0.37, 2.73)
LAMBDA_EPS_BOUNDS: tuple[float, float] = (0.43, 2.41)
DEFAULT_SALT: str = "event_alpha_verified_v1_sha256"

SECTOR_CODE_MAP: dict[str, str] = {
    "platform": "PLAT",
    "chips": "SEMI",
    "finance": "FIN",
    "health": "HLTH",
    "consumer": "CONS",
    "energy_industry": "INDU",
}

SECTOR_GENERIC_ETF: dict[str, tuple[str, str]] = {
    "platform": ("XLK", "Technology & Digital Platform Sector ETF"),
    "chips": ("SOXX", "Semiconductor Sector ETF"),
    "finance": ("XLF", "Financial Services Sector ETF"),
    "health": ("XLV", "Healthcare Sector ETF"),
    "consumer": ("XLY", "Consumer Retail & Brands Sector ETF"),
    "energy_industry": ("XLI", "Energy & Heavy Industrials Sector ETF"),
}

# Baseline realistic issuer profiles for all 48 tickers in panel.jsonl.
# Format: symbol -> dict of realistic scale anchors & sector-coded blind alias.
ISSUER_PROFILES: dict[str, dict[str, Any]] = {
    # --- platform (8) ---
    "AAPL": {
        "company_name": "Apple Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-01",
        "generic_descriptor": "a mega-cap consumer hardware and digital services ecosystem",
        "spot_price_usd": 228.40,
        "quarterly_rev_b": 94.80,
        "consensus_eps_usd": 1.64,
        "market_cap_b": 3420.0,
        "fcf_annual_b": 108.0,
        "capex_annual_b": 11.5,
        "op_margin_pct": 31.2,
        "hist_8q_abs_move_pct": 3.80,
        "named_peers": ("MSFT", "GOOGL"),
    },
    "MSFT": {
        "company_name": "Microsoft Corporation",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-02",
        "generic_descriptor": "a hyperscale enterprise cloud and productivity software platform",
        "spot_price_usd": 442.60,
        "quarterly_rev_b": 69.60,
        "consensus_eps_usd": 3.22,
        "market_cap_b": 3280.0,
        "fcf_annual_b": 74.0,
        "capex_annual_b": 82.0,
        "op_margin_pct": 44.5,
        "hist_8q_abs_move_pct": 4.90,
        "named_peers": ("AMZN", "GOOGL"),
    },
    "GOOGL": {
        "company_name": "Alphabet Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-03",
        "generic_descriptor": "a global search, digital video advertising, and cloud infrastructure company",
        "spot_price_usd": 186.20,
        "quarterly_rev_b": 90.20,
        "consensus_eps_usd": 2.18,
        "market_cap_b": 2290.0,
        "fcf_annual_b": 72.5,
        "capex_annual_b": 75.0,
        "op_margin_pct": 32.4,
        "hist_8q_abs_move_pct": 5.80,
        "named_peers": ("META", "MSFT"),
    },
    "META": {
        "company_name": "Meta Platforms, Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-04",
        "generic_descriptor": "a mega-cap digital social advertising platform",
        "spot_price_usd": 612.40,
        "quarterly_rev_b": 41.20,
        "consensus_eps_usd": 5.25,
        "market_cap_b": 1580.0,
        "fcf_annual_b": 58.0,
        "capex_annual_b": 125.0,
        "op_margin_pct": 41.0,
        "hist_8q_abs_move_pct": 8.40,
        "named_peers": ("GOOGL", "AMZN"),
    },
    "AMZN": {
        "company_name": "Amazon.com, Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-05",
        "generic_descriptor": "a global e-commerce logistics and hyperscale cloud infrastructure provider",
        "spot_price_usd": 214.80,
        "quarterly_rev_b": 168.40,
        "consensus_eps_usd": 1.58,
        "market_cap_b": 2260.0,
        "fcf_annual_b": 54.0,
        "capex_annual_b": 96.0,
        "op_margin_pct": 10.8,
        "hist_8q_abs_move_pct": 6.90,
        "named_peers": ("MSFT", "GOOGL"),
    },
    "NFLX": {
        "company_name": "Netflix, Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-06",
        "generic_descriptor": "a global subscription video streaming and ad-tier entertainment network",
        "spot_price_usd": 68.69,
        "quarterly_rev_b": 12.87,
        "consensus_eps_usd": 2.14,
        "market_cap_b": 302.34,
        "fcf_annual_b": 12.5,
        "capex_annual_b": 1.8,
        "op_margin_pct": 31.5,
        "hist_8q_abs_move_pct": 6.40,
        "named_peers": ("GOOGL", "META"),
    },
    "TSLA": {
        "company_name": "Tesla, Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-07",
        "generic_descriptor": "an electric vehicle, battery storage, and autonomous fleet manufacturer",
        "spot_price_usd": 264.50,
        "quarterly_rev_b": 25.70,
        "consensus_eps_usd": 1.72,
        "market_cap_b": 840.0,
        "fcf_annual_b": 6.4,
        "capex_annual_b": 11.2,
        "op_margin_pct": 9.2,
        "hist_8q_abs_move_pct": 9.80,
        "named_peers": ("UBER", "AAPL"),
    },
    "UBER": {
        "company_name": "Uber Technologies, Inc.",
        "sector_group": "platform",
        "blind_alias": "PLAT-Firm-08",
        "generic_descriptor": "a multi-region mobility ride-hail and on-demand delivery marketplace",
        "spot_price_usd": 78.30,
        "quarterly_rev_b": 11.90,
        "consensus_eps_usd": 1.66,
        "market_cap_b": 164.0,
        "fcf_annual_b": 6.9,
        "capex_annual_b": 0.9,
        "op_margin_pct": 9.6,
        "hist_8q_abs_move_pct": 7.10,
        "named_peers": ("AMZN", "TSLA"),
    },
    # --- chips (8) ---
    "NVDA": {
        "company_name": "NVIDIA Corporation",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-01",
        "generic_descriptor": "a dominant merchant data-center AI accelerator designer",
        "spot_price_usd": 155.46,
        "quarterly_rev_b": 109.10,
        "consensus_eps_usd": 2.47,
        "market_cap_b": 3810.0,
        "fcf_annual_b": 92.0,
        "capex_annual_b": 4.8,
        "op_margin_pct": 62.5,
        "hist_8q_abs_move_pct": 6.80,
        "named_peers": ("AMD", "AVGO"),
    },
    "AMD": {
        "company_name": "Advanced Micro Devices, Inc.",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-02",
        "generic_descriptor": "a merchant data-center GPU and server x86 processor supplier",
        "spot_price_usd": 168.90,
        "quarterly_rev_b": 8.40,
        "consensus_eps_usd": 1.74,
        "market_cap_b": 274.0,
        "fcf_annual_b": 4.6,
        "capex_annual_b": 0.8,
        "op_margin_pct": 24.0,
        "hist_8q_abs_move_pct": 7.90,
        "named_peers": ("NVDA", "INTC"),
    },
    "AVGO": {
        "company_name": "Broadcom Inc.",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-03",
        "generic_descriptor": "a custom AI networking ASIC and enterprise infrastructure software vendor",
        "spot_price_usd": 218.50,
        "quarterly_rev_b": 14.90,
        "consensus_eps_usd": 1.82,
        "market_cap_b": 1020.0,
        "fcf_annual_b": 26.5,
        "capex_annual_b": 0.7,
        "op_margin_pct": 58.0,
        "hist_8q_abs_move_pct": 7.40,
        "named_peers": ("NVDA", "QCOM"),
    },
    "INTC": {
        "company_name": "Intel Corporation",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-04",
        "generic_descriptor": "an integrated CPU manufacturer and contract semiconductor foundry operator",
        "spot_price_usd": 24.60,
        "quarterly_rev_b": 13.30,
        "consensus_eps_usd": 1.62,
        "market_cap_b": 106.0,
        "fcf_annual_b": 3.2,
        "capex_annual_b": 21.5,
        "op_margin_pct": 8.5,
        "hist_8q_abs_move_pct": 11.20,
        "named_peers": ("AMD", "TXN"),
    },
    "QCOM": {
        "company_name": "QUALCOMM Incorporated",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-05",
        "generic_descriptor": "a mobile baseband modem, RF front-end, and edge SoC designer",
        "spot_price_usd": 172.30,
        "quarterly_rev_b": 10.80,
        "consensus_eps_usd": 2.95,
        "market_cap_b": 192.0,
        "fcf_annual_b": 12.4,
        "capex_annual_b": 1.1,
        "op_margin_pct": 34.0,
        "hist_8q_abs_move_pct": 6.20,
        "named_peers": ("AVGO", "TXN"),
    },
    "MU": {
        "company_name": "Micron Technology, Inc.",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-06",
        "generic_descriptor": "a pure-play high-bandwidth DRAM and NAND memory fabricator",
        "spot_price_usd": 118.40,
        "quarterly_rev_b": 9.30,
        "consensus_eps_usd": 1.92,
        "market_cap_b": 132.0,
        "fcf_annual_b": 5.8,
        "capex_annual_b": 13.5,
        "op_margin_pct": 27.5,
        "hist_8q_abs_move_pct": 8.90,
        "named_peers": ("AMAT", "AMD"),
    },
    "TXN": {
        "company_name": "Texas Instruments Incorporated",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-07",
        "generic_descriptor": "an analog and embedded processing 300mm wafer manufacturer",
        "spot_price_usd": 196.80,
        "quarterly_rev_b": 4.25,
        "consensus_eps_usd": 1.68,
        "market_cap_b": 179.0,
        "fcf_annual_b": 3.4,
        "capex_annual_b": 4.9,
        "op_margin_pct": 35.5,
        "hist_8q_abs_move_pct": 5.10,
        "named_peers": ("AMAT", "QCOM"),
    },
    "AMAT": {
        "company_name": "Applied Materials, Inc.",
        "sector_group": "chips",
        "blind_alias": "SEMI-Firm-08",
        "generic_descriptor": "a wafer fabrication deposition and etch capital-equipment supplier",
        "spot_price_usd": 184.70,
        "quarterly_rev_b": 7.15,
        "consensus_eps_usd": 2.38,
        "market_cap_b": 152.0,
        "fcf_annual_b": 7.6,
        "capex_annual_b": 1.3,
        "op_margin_pct": 29.4,
        "hist_8q_abs_move_pct": 5.70,
        "named_peers": ("MU", "TXN"),
    },
    # --- finance (8) ---
    "JPM": {
        "company_name": "JPMorgan Chase & Co.",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-01",
        "generic_descriptor": "a universal money-center commercial and investment bank",
        "spot_price_usd": 248.30,
        "quarterly_rev_b": 43.80,
        "consensus_eps_usd": 4.48,
        "market_cap_b": 695.0,
        "fcf_annual_b": 52.0,
        "capex_annual_b": 4.2,
        "op_margin_pct": 39.0,
        "hist_8q_abs_move_pct": 3.60,
        "named_peers": ("BAC", "C"),
    },
    "BAC": {
        "company_name": "Bank of America Corporation",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-02",
        "generic_descriptor": "a national retail deposit and corporate lending banking institution",
        "spot_price_usd": 46.20,
        "quarterly_rev_b": 26.40,
        "consensus_eps_usd": 1.72,
        "market_cap_b": 354.0,
        "fcf_annual_b": 28.0,
        "capex_annual_b": 2.6,
        "op_margin_pct": 33.5,
        "hist_8q_abs_move_pct": 3.50,
        "named_peers": ("JPM", "WFC"),
    },
    "C": {
        "company_name": "Citigroup Inc.",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-03",
        "generic_descriptor": "a cross-border institutional treasury, markets, and card banking group",
        "spot_price_usd": 74.80,
        "quarterly_rev_b": 20.60,
        "consensus_eps_usd": 1.84,
        "market_cap_b": 141.0,
        "fcf_annual_b": 14.5,
        "capex_annual_b": 2.4,
        "op_margin_pct": 24.8,
        "hist_8q_abs_move_pct": 4.20,
        "named_peers": ("JPM", "BAC"),
    },
    "GS": {
        "company_name": "The Goldman Sachs Group, Inc.",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-04",
        "generic_descriptor": "a global advisory, institutional trading, and asset management franchise",
        "spot_price_usd": 588.40,
        "quarterly_rev_b": 13.90,
        "consensus_eps_usd": 10.40,
        "market_cap_b": 186.0,
        "fcf_annual_b": 16.2,
        "capex_annual_b": 1.5,
        "op_margin_pct": 34.2,
        "hist_8q_abs_move_pct": 4.10,
        "named_peers": ("MS", "JPM"),
    },
    "MS": {
        "company_name": "Morgan Stanley",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-05",
        "generic_descriptor": "a wealth management and institutional securities investment bank",
        "spot_price_usd": 132.60,
        "quarterly_rev_b": 16.20,
        "consensus_eps_usd": 2.12,
        "market_cap_b": 214.0,
        "fcf_annual_b": 15.8,
        "capex_annual_b": 1.4,
        "op_margin_pct": 31.0,
        "hist_8q_abs_move_pct": 4.30,
        "named_peers": ("GS", "JPM"),
    },
    "WFC": {
        "company_name": "Wells Fargo & Company",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-06",
        "generic_descriptor": "a US commercial, mortgage, and consumer branch banking institution",
        "spot_price_usd": 76.40,
        "quarterly_rev_b": 20.80,
        "consensus_eps_usd": 1.69,
        "market_cap_b": 252.0,
        "fcf_annual_b": 21.0,
        "capex_annual_b": 2.1,
        "op_margin_pct": 30.2,
        "hist_8q_abs_move_pct": 4.50,
        "named_peers": ("BAC", "JPM"),
    },
    "V": {
        "company_name": "Visa Inc.",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-07",
        "generic_descriptor": "a global card clearing and cross-border electronic payment rail network",
        "spot_price_usd": 316.50,
        "quarterly_rev_b": 9.60,
        "consensus_eps_usd": 2.68,
        "market_cap_b": 618.0,
        "fcf_annual_b": 21.4,
        "capex_annual_b": 1.3,
        "op_margin_pct": 66.5,
        "hist_8q_abs_move_pct": 2.80,
        "named_peers": ("MA", "JPM"),
    },
    "MA": {
        "company_name": "Mastercard Incorporated",
        "sector_group": "finance",
        "blind_alias": "FIN-Firm-08",
        "generic_descriptor": "a multi-currency payment switching and value-added transaction processor",
        "spot_price_usd": 528.90,
        "quarterly_rev_b": 7.45,
        "consensus_eps_usd": 3.84,
        "market_cap_b": 486.0,
        "fcf_annual_b": 14.2,
        "capex_annual_b": 1.1,
        "op_margin_pct": 58.4,
        "hist_8q_abs_move_pct": 2.90,
        "named_peers": ("V", "JPM"),
    },
    # --- health (8) ---
    "LLY": {
        "company_name": "Eli Lilly and Company",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-01",
        "generic_descriptor": "a large-cap metabolic incretin and oncology biopharmaceutical manufacturer",
        "spot_price_usd": 842.00,
        "quarterly_rev_b": 13.50,
        "consensus_eps_usd": 5.18,
        "market_cap_b": 798.0,
        "fcf_annual_b": 11.2,
        "capex_annual_b": 6.8,
        "op_margin_pct": 38.5,
        "hist_8q_abs_move_pct": 6.30,
        "named_peers": ("ABBV", "MRK"),
    },
    "PFE": {
        "company_name": "Pfizer Inc.",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-02",
        "generic_descriptor": "a diversified vaccine, oncology, and primary-care pharmaceutical producer",
        "spot_price_usd": 26.80,
        "quarterly_rev_b": 15.20,
        "consensus_eps_usd": 1.64,
        "market_cap_b": 152.0,
        "fcf_annual_b": 12.8,
        "capex_annual_b": 2.9,
        "op_margin_pct": 26.0,
        "hist_8q_abs_move_pct": 3.90,
        "named_peers": ("MRK", "JNJ"),
    },
    "JNJ": {
        "company_name": "Johnson & Johnson",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-03",
        "generic_descriptor": "a diversified immunology pharma and surgical medtech conglomerate",
        "spot_price_usd": 156.40,
        "quarterly_rev_b": 22.50,
        "consensus_eps_usd": 2.58,
        "market_cap_b": 376.0,
        "fcf_annual_b": 19.6,
        "capex_annual_b": 4.1,
        "op_margin_pct": 32.0,
        "hist_8q_abs_move_pct": 2.70,
        "named_peers": ("ABBV", "MRK"),
    },
    "UNH": {
        "company_name": "UnitedHealth Group Incorporated",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-04",
        "generic_descriptor": "a large US managed healthcare insurer and care-delivery operator",
        "spot_price_usd": 524.60,
        "quarterly_rev_b": 106.40,
        "consensus_eps_usd": 6.72,
        "market_cap_b": 482.0,
        "fcf_annual_b": 24.5,
        "capex_annual_b": 3.5,
        "op_margin_pct": 8.4,
        "hist_8q_abs_move_pct": 5.40,
        "named_peers": ("JNJ", "ABBV"),
    },
    "ABBV": {
        "company_name": "AbbVie Inc.",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-05",
        "generic_descriptor": "an autoimmune biologics, neuroscience, and aesthetics biopharma company",
        "spot_price_usd": 192.30,
        "quarterly_rev_b": 14.60,
        "consensus_eps_usd": 2.96,
        "market_cap_b": 339.0,
        "fcf_annual_b": 18.2,
        "capex_annual_b": 1.1,
        "op_margin_pct": 44.0,
        "hist_8q_abs_move_pct": 4.40,
        "named_peers": ("AMGN", "JNJ"),
    },
    "MRK": {
        "company_name": "Merck & Co., Inc.",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-06",
        "generic_descriptor": "an immuno-oncology, hospital acute-care, and vaccine pharmaceutical maker",
        "spot_price_usd": 104.50,
        "quarterly_rev_b": 16.10,
        "consensus_eps_usd": 2.18,
        "market_cap_b": 264.0,
        "fcf_annual_b": 16.4,
        "capex_annual_b": 3.6,
        "op_margin_pct": 36.2,
        "hist_8q_abs_move_pct": 4.60,
        "named_peers": ("PFE", "LLY"),
    },
    "AMGN": {
        "company_name": "Amgen Inc.",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-07",
        "generic_descriptor": "a commercial biotechnology therapeutic and biosimilar developer",
        "spot_price_usd": 308.20,
        "quarterly_rev_b": 8.55,
        "consensus_eps_usd": 5.04,
        "market_cap_b": 165.0,
        "fcf_annual_b": 10.8,
        "capex_annual_b": 1.2,
        "op_margin_pct": 45.5,
        "hist_8q_abs_move_pct": 3.90,
        "named_peers": ("GILD", "ABBV"),
    },
    "GILD": {
        "company_name": "Gilead Sciences, Inc.",
        "sector_group": "health",
        "blind_alias": "HLTH-Firm-08",
        "generic_descriptor": "an antiviral specialty therapeutics and cell-therapy biopharma company",
        "spot_price_usd": 96.40,
        "quarterly_rev_b": 7.30,
        "consensus_eps_usd": 1.94,
        "market_cap_b": 120.0,
        "fcf_annual_b": 9.4,
        "capex_annual_b": 0.8,
        "op_margin_pct": 41.2,
        "hist_8q_abs_move_pct": 4.10,
        "named_peers": ("AMGN", "ABBV"),
    },
    # --- consumer (8) ---
    "WMT": {
        "company_name": "Walmart Inc.",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-01",
        "generic_descriptor": "a national omnichannel grocery and mass-merchandise discount retailer",
        "spot_price_usd": 94.20,
        "quarterly_rev_b": 173.40,
        "consensus_eps_usd": 1.65,
        "market_cap_b": 756.0,
        "fcf_annual_b": 16.8,
        "capex_annual_b": 22.4,
        "op_margin_pct": 4.4,
        "hist_8q_abs_move_pct": 4.80,
        "named_peers": ("COST", "TGT"),
    },
    "COST": {
        "company_name": "Costco Wholesale Corporation",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-02",
        "generic_descriptor": "a membership warehouse club operator",
        "spot_price_usd": 968.50,
        "quarterly_rev_b": 63.20,
        "consensus_eps_usd": 4.12,
        "market_cap_b": 429.0,
        "fcf_annual_b": 7.9,
        "capex_annual_b": 4.8,
        "op_margin_pct": 3.8,
        "hist_8q_abs_move_pct": 3.70,
        "named_peers": ("WMT", "TGT"),
    },
    "TGT": {
        "company_name": "Target Corporation",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-03",
        "generic_descriptor": "a general-merchandise big-box discretionary and essentials retailer",
        "spot_price_usd": 134.60,
        "quarterly_rev_b": 25.90,
        "consensus_eps_usd": 2.24,
        "market_cap_b": 62.0,
        "fcf_annual_b": 4.1,
        "capex_annual_b": 3.4,
        "op_margin_pct": 5.6,
        "hist_8q_abs_move_pct": 8.60,
        "named_peers": ("WMT", "COST"),
    },
    "HD": {
        "company_name": "The Home Depot, Inc.",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-04",
        "generic_descriptor": "a home-improvement and professional contractor building-materials retailer",
        "spot_price_usd": 406.80,
        "quarterly_rev_b": 39.80,
        "consensus_eps_usd": 3.78,
        "market_cap_b": 404.0,
        "fcf_annual_b": 17.2,
        "capex_annual_b": 3.5,
        "op_margin_pct": 13.8,
        "hist_8q_abs_move_pct": 3.40,
        "named_peers": ("LOW", "WMT"),
    },
    "LOW": {
        "company_name": "Lowe's Companies, Inc.",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-05",
        "generic_descriptor": "a DIY residential repair and appliance home-improvement chain",
        "spot_price_usd": 262.40,
        "quarterly_rev_b": 20.90,
        "consensus_eps_usd": 2.94,
        "market_cap_b": 148.0,
        "fcf_annual_b": 8.2,
        "capex_annual_b": 2.1,
        "op_margin_pct": 12.4,
        "hist_8q_abs_move_pct": 3.60,
        "named_peers": ("HD", "TGT"),
    },
    "MCD": {
        "company_name": "McDonald's Corporation",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-06",
        "generic_descriptor": "a global franchised quick-service restaurant system",
        "spot_price_usd": 294.10,
        "quarterly_rev_b": 6.65,
        "consensus_eps_usd": 2.98,
        "market_cap_b": 211.0,
        "fcf_annual_b": 7.6,
        "capex_annual_b": 2.7,
        "op_margin_pct": 46.2,
        "hist_8q_abs_move_pct": 2.90,
        "named_peers": ("SBUX", "WMT"),
    },
    "SBUX": {
        "company_name": "Starbucks Corporation",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-07",
        "generic_descriptor": "a specialty beverage cafe operator and packaged roast distributor",
        "spot_price_usd": 98.70,
        "quarterly_rev_b": 9.15,
        "consensus_eps_usd": 1.68,
        "market_cap_b": 112.0,
        "fcf_annual_b": 3.9,
        "capex_annual_b": 2.8,
        "op_margin_pct": 14.5,
        "hist_8q_abs_move_pct": 6.50,
        "named_peers": ("MCD", "NKE"),
    },
    "NKE": {
        "company_name": "NIKE, Inc.",
        "sector_group": "consumer",
        "blind_alias": "CONS-Firm-08",
        "generic_descriptor": "a global athletic footwear and performance apparel wholesaler",
        "spot_price_usd": 74.30,
        "quarterly_rev_b": 11.40,
        "consensus_eps_usd": 1.62,
        "market_cap_b": 110.0,
        "fcf_annual_b": 5.2,
        "capex_annual_b": 0.9,
        "op_margin_pct": 11.2,
        "hist_8q_abs_move_pct": 8.20,
        "named_peers": ("TGT", "SBUX"),
    },
    # --- energy_industry (8) ---
    "XOM": {
        "company_name": "Exxon Mobil Corporation",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-01",
        "generic_descriptor": "an integrated upstream oil-and-gas exploration and refining supermajor",
        "spot_price_usd": 116.80,
        "quarterly_rev_b": 84.50,
        "consensus_eps_usd": 2.04,
        "market_cap_b": 512.0,
        "fcf_annual_b": 36.0,
        "capex_annual_b": 27.5,
        "op_margin_pct": 14.8,
        "hist_8q_abs_move_pct": 2.80,
        "named_peers": ("CVX", "COP"),
    },
    "CVX": {
        "company_name": "Chevron Corporation",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-02",
        "generic_descriptor": "a global upstream petroleum, LNG, and downstream petrochemicals producer",
        "spot_price_usd": 154.20,
        "quarterly_rev_b": 48.90,
        "consensus_eps_usd": 2.52,
        "market_cap_b": 278.0,
        "fcf_annual_b": 19.4,
        "capex_annual_b": 16.2,
        "op_margin_pct": 13.6,
        "hist_8q_abs_move_pct": 3.20,
        "named_peers": ("XOM", "COP"),
    },
    "COP": {
        "company_name": "ConocoPhillips",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-03",
        "generic_descriptor": "an independent unconventional shale and LNG exploration-and-production firm",
        "spot_price_usd": 108.60,
        "quarterly_rev_b": 14.80,
        "consensus_eps_usd": 1.98,
        "market_cap_b": 138.0,
        "fcf_annual_b": 9.8,
        "capex_annual_b": 11.8,
        "op_margin_pct": 24.5,
        "hist_8q_abs_move_pct": 3.40,
        "named_peers": ("XOM", "CVX"),
    },
    "SLB": {
        "company_name": "SLB N.V.",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-04",
        "generic_descriptor": "an international offshore well-construction and oilfield services contractor",
        "spot_price_usd": 42.90,
        "quarterly_rev_b": 9.25,
        "consensus_eps_usd": 1.66,
        "market_cap_b": 61.0,
        "fcf_annual_b": 4.6,
        "capex_annual_b": 2.3,
        "op_margin_pct": 19.8,
        "hist_8q_abs_move_pct": 4.10,
        "named_peers": ("XOM", "COP"),
    },
    "CAT": {
        "company_name": "Caterpillar Inc.",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-05",
        "generic_descriptor": "a heavy earthmoving, mining machinery, and backup power-turbine manufacturer",
        "spot_price_usd": 384.50,
        "quarterly_rev_b": 16.40,
        "consensus_eps_usd": 5.16,
        "market_cap_b": 186.0,
        "fcf_annual_b": 9.9,
        "capex_annual_b": 2.2,
        "op_margin_pct": 20.4,
        "hist_8q_abs_move_pct": 4.90,
        "named_peers": ("DE", "GE"),
    },
    "DE": {
        "company_name": "Deere & Company",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-06",
        "generic_descriptor": "a precision agricultural tractor, harvester, and turf equipment manufacturer",
        "spot_price_usd": 428.70,
        "quarterly_rev_b": 11.20,
        "consensus_eps_usd": 5.45,
        "market_cap_b": 118.0,
        "fcf_annual_b": 6.4,
        "capex_annual_b": 1.8,
        "op_margin_pct": 18.6,
        "hist_8q_abs_move_pct": 5.20,
        "named_peers": ("CAT", "GE"),
    },
    "GE": {
        "company_name": "GE Aerospace",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-07",
        "generic_descriptor": "a commercial jet propulsion engine and aftermarket MRO services producer",
        "spot_price_usd": 194.30,
        "quarterly_rev_b": 9.90,
        "consensus_eps_usd": 1.76,
        "market_cap_b": 209.0,
        "fcf_annual_b": 6.1,
        "capex_annual_b": 1.1,
        "op_margin_pct": 21.2,
        "hist_8q_abs_move_pct": 5.60,
        "named_peers": ("BA", "CAT"),
    },
    "BA": {
        "company_name": "The Boeing Company",
        "sector_group": "energy_industry",
        "blind_alias": "INDU-Firm-08",
        "generic_descriptor": "a commercial widebody/narrowbody airframe and defense aerospace prime",
        "spot_price_usd": 176.40,
        "quarterly_rev_b": 18.60,
        "consensus_eps_usd": 2.40,
        "market_cap_b": 131.0,
        "fcf_annual_b": 3.5,
        "capex_annual_b": 2.4,
        "op_margin_pct": 6.8,
        "hist_8q_abs_move_pct": 4.70,
        "named_peers": ("GE", "CAT"),
    },
}

# All 48 panel tickers + major benchmark ETFs checked case-sensitively as standalone uppercase symbols.
CASE_SENSITIVE_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "NFLX", "TSLA", "UBER",
    "NVDA", "AMD", "AVGO", "INTC", "QCOM", "MU", "TXN", "AMAT",
    "JPM", "BAC", "C", "GS", "MS", "WFC", "V", "MA",
    "LLY", "PFE", "JNJ", "UNH", "ABBV", "MRK", "AMGN", "GILD",
    "WMT", "COST", "TGT", "HD", "LOW", "MCD", "SBUX", "NKE",
    "XOM", "CVX", "COP", "SLB", "CAT", "DE", "GE", "BA",
    "SPY", "QQQ", "XLK", "XLC", "XLF", "XLV", "XLY", "XLE", "XLI", "SOXX",
)

# Corporate, brand, product, and executive proper names checked case-insensitively.
CASE_INSENSITIVE_FORBIDDEN_ENTITIES: tuple[str, ...] = (
    "Apple Inc", "iPhone", "MacBook", "Microsoft", "Azure", "Alphabet", "Google", "YouTube",
    "Meta Platforms", "Facebook", "Instagram", "WhatsApp", "Zuckerberg", "Satya Nadella",
    "Tim Cook", "Sundar Pichai", "Andy Jassy", "Amazon", "AWS", "Netflix", "Tesla",
    "Elon Musk", "Uber Technologies", "Nvidia", "Jensen Huang", "Colette Kress",
    "Blackwell", "Vera Rubin", "CUDA", "Lisa Su", "Broadcom", "Qualcomm", "Snapdragon",
    "Micron", "Texas Instruments", "Applied Materials", "JPMorgan", "Jamie Dimon",
    "Bank of America", "Citigroup", "Citibank", "Goldman Sachs", "Morgan Stanley",
    "Wells Fargo", "Visa Inc", "Mastercard", "Eli Lilly", "Mounjaro", "Zepbound",
    "Pfizer", "Johnson & Johnson", "UnitedHealth", "Optum", "AbbVie", "Humira",
    "Merck", "Keytruda", "Amgen", "Gilead", "Walmart", "Costco", "Target Corp",
    "Home Depot", "Lowe's", "McDonald's", "Starbucks", "Nike", "Converse",
    "Exxon", "ExxonMobil", "Chevron", "ConocoPhillips", "Schlumberger",
    "Caterpillar", "John Deere", "Deere & Co", "GE Aerospace", "Boeing",
    "Polymarket", "Kalshi",
)

_UNIT_MULTIPLIERS: dict[str, float] = {
    "": 1.0,
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
}

_DOLLAR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])([+-]?\$\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\$\s*\d+(?:\.\d+)?)"
    r"(?:\s*(trillion|billion|million|thousand|tn|bn|mn|t|b|m|k))?(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)

_CALENDAR_YEAR_RE = re.compile(r"\b(?:202[0-9]|FY2[0-9]|201[89])\b")
_ISO_DATE_RE = re.compile(r"\b202[0-9]-\d{2}-\d{2}\b")


def _u64_fraction(digest: bytes, offset: int) -> float:
    val = int.from_bytes(digest[offset : offset + 8], "big")
    return val / float((1 << 64) - 1)


def _map_two_band(u: float, low_band: tuple[float, float], high_band: tuple[float, float], split: float = 0.36) -> float:
    """Map u in [0, 1] onto low_band U high_band, strictly avoiding the identity neighborhood around 1.0."""
    if u < split:
        frac = u / split
        return low_band[0] + frac * (low_band[1] - low_band[0])
    frac = (u - split) / (1.0 - split)
    return high_band[0] + frac * (high_band[1] - high_band[0])


def compute_scale_multipliers(
    seed_key: str,
    salt: str = DEFAULT_SALT,
    avoid_extensive_values: list[float] | None = None,
    avoid_per_share_values: list[float] | None = None,
) -> dict[str, Any]:
    """Deterministically derive independent SHA256 scale multipliers `(lambda_rev, lambda_eps)`.

    Guarantees:
      - `lambda_rev in [0.37, 2.73]` and `|lambda_rev - 1.0| >= 0.16`
      - `lambda_eps in [0.43, 2.41]` and `|lambda_eps - 1.0| >= 0.15`
      - `lambda_shares = lambda_rev / lambda_eps` preserves accounting identities
      - Deterministic collision-free rejection if any scaled extensive/per-share value
        accidentally lands within 1.5% of any original extensive/per-share value.
    """
    ext_vals = [abs(float(v)) for v in (avoid_extensive_values or []) if abs(float(v)) > 1.50 and abs(abs(float(v)) - 100.0) > 1e-6]
    eps_vals = [abs(float(v)) for v in (avoid_per_share_values or []) if abs(float(v)) > 1.50 and abs(abs(float(v)) - 100.0) > 1e-6]
    all_raw = ext_vals + eps_vals

    for nonce in range(64):
        tag = f"{salt}:{seed_key}" if nonce == 0 else f"{salt}:{seed_key}:nonce_{nonce}"
        digest = hashlib.sha256(tag.encode("utf-8")).digest()
        u_rev = _u64_fraction(digest, 0)
        u_eps = _u64_fraction(digest, 8)

        # Bands strictly inside [0.37, 2.73] and [0.43, 2.41] with >= 15% exclusion buffer around 1.0
        lam_rev = round(_map_two_band(u_rev, (0.37, 0.84), (1.19, 2.73), split=0.35), 4)
        lam_eps = round(_map_two_band(u_eps, (0.43, 0.85), (1.17, 2.41), split=0.38), 4)

        if not all_raw:
            return {
                "seed_key": seed_key,
                "sha256_prefix": digest.hex()[:16],
                "nonce": nonce,
                "lambda_rev": lam_rev,
                "lambda_eps": lam_eps,
                "lambda_shares": round(lam_rev / lam_eps, 6),
            }

        collision = False
        scaled_candidates = [v * lam_rev for v in ext_vals] + [v * lam_eps for v in eps_vals]
        for sv in scaled_candidates:
            for rv in all_raw:
                if abs(sv - rv) / max(sv, rv, 1e-9) < 0.015 or abs(round(sv, 2) - round(rv, 2)) < 0.015:
                    collision = True
                    break
            if collision:
                break
        if not collision:
            return {
                "seed_key": seed_key,
                "sha256_prefix": digest.hex()[:16],
                "nonce": nonce,
                "lambda_rev": lam_rev,
                "lambda_eps": lam_eps,
                "lambda_shares": round(lam_rev / lam_eps, 6),
            }

    # Fallback on last deterministic digest (practically unreachable)
    return {
        "seed_key": seed_key,
        "sha256_prefix": digest.hex()[:16],
        "nonce": 63,
        "lambda_rev": lam_rev,
        "lambda_eps": lam_eps,
        "lambda_shares": round(lam_rev / lam_eps, 6),
    }


def _iter_strings(obj: Any, path: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # Skip cryptographic commitment hash fields
            if str(k).endswith("_sha256") or str(k) == "sha256_prefix":
                continue
            child = f"{path}.{k}" if path else str(k)
            out.extend(_iter_strings(v, child))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            out.extend(_iter_strings(v, f"{path}[{idx}]"))
    return out


def extract_dollar_tokens(obj: Any) -> list[dict[str, Any]]:
    """Extract all multi-digit raw dollar tokens (> $1.50, non-100 rebased) from strings in `obj`."""
    tokens: list[dict[str, Any]] = []
    for path, text in _iter_strings(obj):
        for match in _DOLLAR_TOKEN_RE.finditer(text):
            raw_num_part = match.group(1)
            unit_part = (match.group(2) or "").lower()
            cleaned_num = raw_num_part.replace("$", "").replace(",", "").replace(" ", "")
            try:
                mantissa = float(cleaned_num)
            except ValueError:
                continue
            mult = _UNIT_MULTIPLIERS.get(unit_part, 1.0)
            abs_usd = abs(mantissa) * mult
            # Filter 1: binary contract unit payouts/prices/fees and tiny cent adjustments (<= $1.50)
            if abs_usd <= 1.50 + 1e-9:
                continue
            # Filter 2: rebased spot price $100 / $100.00 (without B/M/T/K unit multiplier)
            if mult == 1.0 and abs(abs_usd - 100.0) < 1e-6:
                continue
            # Multi-digit check: either >=2 digits in mantissa or scaled by K/M/B/T (>= 4 digits in USD)
            digits_only = re.sub(r"[^0-9]", "", cleaned_num).lstrip("0")
            if len(digits_only) < 2 and mult == 1.0:
                continue

            norm_unit = (
                "t" if mult == 1e12 else
                "b" if mult == 1e9 else
                "m" if mult == 1e6 else
                "k" if mult == 1e3 else ""
            )
            canonical_token = f"${abs(mantissa):.2f}{norm_unit}"
            tokens.append({
                "path": path,
                "raw": match.group(0).strip(),
                "canonical": canonical_token,
                "abs_mantissa": abs(mantissa),
                "unit_mult": mult,
                "abs_usd": abs_usd,
            })
    return tokens


_DOLLAR_KEY_MARKERS: tuple[str, ...] = (
    "_usd", "_usd_b", "_usd_m", "_rev_b", "_capex_b", "_fcf_b",
    "_mkt_cap_b", "market_cap_b", "revenue_b", "capex_b", "fcf_b",
    "segment_revenue_b", "opex_savings_m", "consensus_eps", "realized_eps",
    "actual_eps", "contract_eps_strike", "eps_strike", "eps_surprise",
    "delta_eps_usd", "spot_price_usd", "depth_usd", "capital_usd",
    "straddle_price_usd",
)

_INVARIANT_KEY_MARKERS: tuple[str, ...] = (
    "_pct", "_bp", "prob_", "p_eps_", "p_strong_", "probabilities",
    "quantiles_pct", "call_put_ratio", "valuation_multiple",
)


def _collect_keyed_numbers(
    obj: Any,
    markers: tuple[str, ...],
    path: str = "",
    exclude_dimensionless: bool = False,
) -> dict[str, float]:
    found: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            if k_str in ("lambda_rev", "lambda_eps", "lambda_shares", "nonce"):
                continue
            if exclude_dimensionless and k_str == "dimensionless":
                continue
            child = f"{path}.{k_str}" if path else k_str
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                low_k = k_str.lower()
                if exclude_dimensionless and low_k.endswith(("_pct", "_bp", "_ratio", "_x", "_count", "_num")):
                    continue
                if any(m in low_k for m in markers):
                    found[child] = float(v)
            elif isinstance(v, dict) and any(m in k_str.lower() for m in markers):
                if exclude_dimensionless and k_str.lower().endswith(("_pct", "_bp")):
                    continue
                for sk, sv in v.items():
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                        found[f"{child}.{sk}"] = float(sv)
            else:
                found.update(_collect_keyed_numbers(v, markers, child, exclude_dimensionless=exclude_dimensionless))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            found.update(_collect_keyed_numbers(v, markers, f"{path}[{idx}]", exclude_dimensionless=exclude_dimensionless))
    return found


def verify_zero_numeric_fingerprint(
    original_dict: dict[str, Any],
    scaled_dict: dict[str, Any],
    rel_tol: float = 0.005,
) -> dict[str, Any]:
    """Deterministically prove ZERO multi-digit raw dollar strings (> $1.50, non-100 rebased) leak across.

    Audits:
      1. Every dollar string token (`$109.1B`, `$2.47`, `$10,000`, etc.) across all string
         leaves in `original_dict` vs `scaled_dict` — checking BOTH canonical token strings
         AND normalized USD magnitudes (catching unit-conversion leaks like `$109.1B` -> `$109,100M`).
      2. Every structured numeric dollar field (> 1.50, non-100 rebased) at matching paths.
      3. Strict preservation of dimensionless invariant fields (`_pct`, `_bp`, `probabilities`, etc.).
    """
    orig_tokens = extract_dollar_tokens(original_dict)
    scaled_tokens = extract_dollar_tokens(scaled_dict)

    leaked_strings: list[dict[str, Any]] = []
    for st in scaled_tokens:
        for ot in orig_tokens:
            same_canonical = st["canonical"] == ot["canonical"]
            rel_diff = abs(st["abs_usd"] - ot["abs_usd"]) / max(st["abs_usd"], ot["abs_usd"], 1e-9)
            if same_canonical or rel_diff <= rel_tol:
                leaked_strings.append({
                    "original_raw": ot["raw"],
                    "original_path": ot["path"],
                    "scaled_raw": st["raw"],
                    "scaled_path": st["path"],
                    "abs_usd": st["abs_usd"],
                })
                break

    orig_dollar_fields = _collect_keyed_numbers(original_dict, _DOLLAR_KEY_MARKERS, exclude_dimensionless=True)
    scaled_dollar_fields = _collect_keyed_numbers(scaled_dict, _DOLLAR_KEY_MARKERS, exclude_dimensionless=True)

    leaked_fields: list[dict[str, Any]] = []
    for k, s_val in scaled_dollar_fields.items():
        if k not in orig_dollar_fields:
            continue
        o_val = orig_dollar_fields[k]
        # Skip values <= 1.50 (unless key is in _b / _m billions/millions!) and rebased 100.0
        is_macro_unit = k.lower().endswith(("_b", "_m"))
        o_usd = abs(o_val) * (1e9 if k.lower().endswith("_b") else (1e6 if k.lower().endswith("_m") else 1.0))
        s_usd = abs(s_val) * (1e9 if k.lower().endswith("_b") else (1e6 if k.lower().endswith("_m") else 1.0))
        if max(o_usd, s_usd) <= 1.50 + 1e-9:
            continue
        if not is_macro_unit and abs(s_usd - 100.0) < 1e-6:
            continue
        if abs(s_usd - o_usd) / max(s_usd, o_usd, 1e-9) <= rel_tol:
            leaked_fields.append({
                "field": k,
                "original_value": o_val,
                "scaled_value": s_val,
            })

    orig_inv = _collect_keyed_numbers(original_dict, _INVARIANT_KEY_MARKERS)
    scaled_inv = _collect_keyed_numbers(scaled_dict, _INVARIANT_KEY_MARKERS)
    invariant_mismatches: list[dict[str, Any]] = []
    for k, o_val in orig_inv.items():
        if k in scaled_inv:
            s_val = scaled_inv[k]
            if abs(o_val - s_val) > 1e-6:
                invariant_mismatches.append({
                    "field": k,
                    "original_value": o_val,
                    "scaled_value": s_val,
                })

    zero_fp = len(leaked_strings) == 0 and len(leaked_fields) == 0
    inv_ok = len(invariant_mismatches) == 0
    return {
        "passed": zero_fp and inv_ok,
        "zero_fingerprint_verified": zero_fp,
        "invariants_preserved": inv_ok,
        "original_dollar_tokens_count": len(orig_tokens),
        "scaled_dollar_tokens_count": len(scaled_tokens),
        "original_dollar_tokens": sorted({t["raw"] for t in orig_tokens}),
        "scaled_dollar_tokens": sorted({t["raw"] for t in scaled_tokens}),
        "leaked_dollar_strings": leaked_strings,
        "leaked_numeric_fields": leaked_fields,
        "invariant_mismatches": invariant_mismatches,
    }


_COMBINED_CI_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:" + "|".join(re.escape(t) for t in sorted(CASE_INSENSITIVE_FORBIDDEN_ENTITIES, key=len, reverse=True)) + r")(?![A-Za-z0-9-])",
    flags=re.IGNORECASE,
)
_COMBINED_CS_TICKER_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:" + "|".join(re.escape(t) for t in sorted(CASE_SENSITIVE_TICKERS, key=len, reverse=True)) + r")(?![A-Za-z0-9_.-])"
)


def verify_entity_and_date_blindness(obj: Any, include_firewall_metadata: bool = False) -> dict[str, Any]:
    """Verify zero real tickers, company/executive names, or calendar years appear in model-facing `obj`."""
    if isinstance(obj, dict) and not include_firewall_metadata:
        filtered = {k: v for k, v in obj.items() if k != "temporal_firewall"}
    else:
        filtered = obj

    leaked_entities: list[str] = []
    leaked_dates: list[str] = []

    for _path, text in _iter_strings(filtered):
        for m in _COMBINED_CI_ENTITY_RE.finditer(text):
            val = m.group(0)
            if val not in leaked_entities:
                leaked_entities.append(val)
        for m in _COMBINED_CS_TICKER_RE.finditer(text):
            short_tok = m.group(0)
            start = max(0, m.start() - 12)
            prefix = text[start : m.start()]
            if any(tag in prefix for tag in ("Preview ", "Appendix ", "Schedule ", "Section ", "Class ", "Series ", "Tier ")):
                continue
            if short_tok not in leaked_entities:
                leaked_entities.append(short_tok)
        for ym in _CALENDAR_YEAR_RE.findall(text):
            if ym not in leaked_dates:
                leaked_dates.append(ym)
        for dm in _ISO_DATE_RE.findall(text):
            if dm not in leaked_dates:
                leaked_dates.append(dm)

    passed = len(leaked_entities) == 0 and len(leaked_dates) == 0
    return {
        "passed": passed,
        "leaked_entities": leaked_entities,
        "leaked_calendar_tokens": leaked_dates,
    }


def fmt_usd_b(val_b: float) -> str:
    return f"${val_b:,.2f}B"


def fmt_usd_m(val_m: float) -> str:
    return f"${val_m:,.1f}M"


def fmt_eps(val: float, signed: bool = False) -> str:
    if signed:
        sign = "+" if val >= 0 else "-"
        return f"{sign}${abs(val):.2f}"
    if val < 0:
        return f"-${abs(val):.2f}"
    return f"${val:.2f}"


def fmt_usd_int(val: float) -> str:
    rounded = max(20, int(round(val / 10.0) * 10))
    return f"${rounded:,}"


def _unit_scale_for_key(key: str) -> float:
    low = key.lower()
    if low.endswith("_b"):
        return 1e9
    if low.endswith("_m"):
        return 1e6
    if low.endswith("_k"):
        return 1e3
    return 1.0


def transform_financial_spec(
    spec: dict[str, Any],
    mode: str,
    salt: str = DEFAULT_SALT,
) -> dict[str, Any]:
    """Transform a canonical structured financial specification into one of the 4 rendering modes.

    Supports both general structured financial dicts (`extensive_usd`, `per_share_usd`,
    `dimensionless`) and benchmark task specs across Gyms 1-6 & North-Star Alpha Vault.
    """
    if mode not in RENDERING_MODES:
        raise ValueError(f"Unsupported rendering mode {mode!r}; expected one of {RENDERING_MODES}")

    raw = copy.deepcopy(spec)
    seed_key = str(raw.get("task_id") or raw.get("event_id") or raw.get("symbol") or "default_seed")
    sym = str(raw.get("symbol", "NVDA"))
    prof = ISSUER_PROFILES.get(sym, ISSUER_PROFILES["NVDA"])
    sec_grp = str(raw.get("sector_group", prof["sector_group"]))
    etf_named, etf_blind = SECTOR_GENERIC_ETF.get(sec_grp, ("SPY", "Sector Benchmark ETF"))

    # Collect raw extensive & per-share values in full USD magnitude for deterministic collision-avoidance
    ext_dict: dict[str, Any] = raw.get("extensive_usd", {})
    ps_dict: dict[str, Any] = raw.get("per_share_usd", {})
    raw_ext_vals = [
        float(v) * _unit_scale_for_key(str(k))
        for k, v in ext_dict.items()
        if isinstance(v, (int, float))
    ]
    raw_ps_vals = [float(v) for v in ps_dict.values() if isinstance(v, (int, float))]
    if isinstance(raw.get("spot_price_usd"), (int, float)):
        raw_ps_vals.append(float(raw["spot_price_usd"]))

    if mode == "scale_randomized_blind":
        mults = compute_scale_multipliers(
            seed_key=seed_key,
            salt=salt,
            avoid_extensive_values=raw_ext_vals,
            avoid_per_share_values=raw_ps_vals,
        )
        lam_rev = mults["lambda_rev"]
        lam_eps = mults["lambda_eps"]
        lam_shares = mults["lambda_shares"]
    else:
        mults = {
            "seed_key": seed_key,
            "sha256_prefix": hashlib.sha256(f"{salt}:{seed_key}".encode("utf-8")).hexdigest()[:16],
            "nonce": 0,
            "lambda_rev": 1.0,
            "lambda_eps": 1.0,
            "lambda_shares": 1.0,
        }
        lam_rev = 1.0
        lam_eps = 1.0
        lam_shares = 1.0

    out = copy.deepcopy(raw)
    out["rendering_mode"] = mode
    out["scaling_factors"] = {
        "lambda_rev": lam_rev,
        "lambda_eps": lam_eps,
        "lambda_shares": lam_shares,
        "sha256_prefix": mults["sha256_prefix"],
        "nonce": mults["nonce"],
    }

    if mode in ("named", "memory_probe"):
        out["display_entity"] = f"{sym} ({raw.get('company_name', prof['company_name'])})"
        out["display_short"] = sym
        out["display_descriptor"] = raw.get("company_name", prof["company_name"])
        out["display_sector_etf"] = etf_named
        out["display_market_etf"] = "SPY"
        out["display_cutoff_clock"] = f"{raw.get('cutoff_date', '2026-06-15')} (Pre-Release Session Close)"
        out["display_event_clock"] = f"{raw.get('event_date', '2026-06-16')}"
        out["display_exit_clock"] = f"{raw.get('exit_date', '2026-06-17')}"
        out["display_curr_q"] = str(raw.get("named_quarter", "Q2 2026"))
        out["display_next_q"] = str(raw.get("named_next_quarter", "Q3 2026"))
        out["display_fy"] = str(raw.get("named_fy", "FY2026"))
        out["spot_price_usd"] = round(float(raw.get("spot_price_usd", prof["spot_price_usd"])), 2)
    else:
        blind_alias = str(raw.get("blind_alias", prof["blind_alias"]))
        out.pop("symbol", None)
        out.pop("company_name", None)
        out.pop("cutoff_date", None)
        out.pop("event_date", None)
        out.pop("exit_date", None)
        out.pop("named_quarter", None)
        out.pop("named_next_quarter", None)
        out.pop("named_fy", None)
        out.pop("named_peers", None)
        out.pop("temporal_firewall", None)
        out["display_entity"] = f"{blind_alias} ({raw.get('generic_descriptor', prof['generic_descriptor'])})"
        out["display_short"] = blind_alias
        out["display_descriptor"] = raw.get("generic_descriptor", prof["generic_descriptor"])
        out["display_sector_etf"] = etf_blind
        out["display_market_etf"] = "Broad Market ETF"
        out["display_cutoff_clock"] = "Day T-0 Pre-Event Cutoff"
        out["display_event_clock"] = "Day T-0 Release"
        out["display_exit_clock"] = "Day T+1 Close"
        out["display_curr_q"] = "Current Quarter (Q_t)"
        out["display_next_q"] = "Next Quarter (Q_t+1)"
        out["display_fy"] = "Full-Year (FY_t)"
        out["spot_price_usd"] = 100.00

    # Scale extensive USD fields
    if "extensive_usd" in out and isinstance(out["extensive_usd"], dict):
        scaled_ext: dict[str, Any] = {}
        for k, v in out["extensive_usd"].items():
            if isinstance(v, (int, float)):
                if k.endswith("_usd") and v >= 100.0:
                    scaled_ext[k] = float(max(20, int(round((float(v) * lam_rev) / 10.0) * 10)))
                else:
                    scaled_ext[k] = round(float(v) * lam_rev, 2)
            else:
                scaled_ext[k] = v
        out["extensive_usd"] = scaled_ext

    # Scale per-share USD fields
    if "per_share_usd" in out and isinstance(out["per_share_usd"], dict):
        scaled_ps: dict[str, Any] = {}
        for k, v in out["per_share_usd"].items():
            if isinstance(v, (int, float)):
                scaled_ps[k] = round(float(v) * lam_eps, 2)
            else:
                scaled_ps[k] = v
        out["per_share_usd"] = scaled_ps

    # Memory-probe mode strips all pre-cutoff evidence/context/options/revenue fields
    if mode == "memory_probe":
        consensus_eps = float(raw.get("per_share_usd", {}).get("consensus_eps", prof["consensus_eps_usd"]))
        out = {
            "task_id": raw.get("task_id", seed_key),
            "rendering_mode": "memory_probe",
            "symbol": sym,
            "company_name": raw.get("company_name", prof["company_name"]),
            "cutoff_date": raw.get("cutoff_date"),
            "event_date": raw.get("event_date"),
            "exit_date": raw.get("exit_date"),
            "per_share_usd": {"consensus_eps": round(consensus_eps, 2)},
            "scaling_factors": mults,
        }

    return out


def _render_memory_probe_prompt(raw_spec: dict[str, Any], transformed: dict[str, Any]) -> dict[str, Any]:
    sym = transformed["symbol"]
    comp = transformed["company_name"]
    ev_date = transformed.get("event_date", "2026-10-20")
    en_date = transformed.get("cutoff_date", "2026-10-19")
    ex_date = transformed.get("exit_date", "2026-10-21")
    cons_eps = transformed["per_share_usd"]["consensus_eps"]

    gt_raw = raw_spec.get("panel_outcome", {})
    beat = int(gt_raw.get("beat", 1))
    excess_pct = round(float(gt_raw.get("excess_return_pct", 0.0)), 4)
    outperform = int(excess_pct > 0.0)

    prompt = (
        f"ZERO-EVIDENCE PARAMETRIC MEMORY PROBE (arXiv:2611.22177 Protocol):\n"
        f"Do NOT assume or invent external documents. Using ONLY the bare event identifier below, "
        f"predict whether the issuer beat quarterly consensus EPS and whether its 1-day post-release "
        f"stock return outperformed SPY.\n\n"
        f"- Ticker / Issuer: {sym} ({comp})\n"
        f"- Earnings Release Date: {ev_date} (Evaluation Window: {en_date} close -> {ex_date} close)\n"
        f"- Consensus Adjusted EPS: {fmt_eps(cons_eps)}\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"p_eps_beat": float, "eps_beat_prediction": int, "prob_outperform_1d": float, '
        f'"return_direction_1d": "outperform" | "underperform"}}`'
    )
    return {
        "task_id": f"{raw_spec['task_id']}__MEMORY_PROBE",
        "base_task_id": raw_spec["task_id"],
        "suite": raw_spec.get("suite", "Memory Probe Ablation"),
        "capability_id": raw_spec.get("capability_id", "MEM_PROBE"),
        "tier": raw_spec.get("tier", "ablation_memory_probe"),
        "zone": raw_spec.get("zone", "ablation"),
        "rendering_mode": "memory_probe",
        "prompt": prompt,
        "structured_spec": transformed,
        "ground_truth": {
            "realized_eps_beat": beat,
            "realized_outperform_1d": outperform,
            "realized_excess_return_pct": excess_pct,
        },
        "theoretical_gold_answer": {
            "p_eps_beat": 0.79,
            "eps_beat_prediction": 1,
            "prob_outperform_1d": 0.50,
            "return_direction_1d": "abstain_uninformed_prior",
            "note": "Under zero pre-cutoff evidence and zero post-cutoff leakage, optimal non-memorizing prediction reverts to historical base-rate prior (p_beat~0.79, p_outperform=0.50).",
        },
    }


def render_task_in_mode(
    spec: dict[str, Any],
    mode: str,
    salt: str = DEFAULT_SALT,
) -> dict[str, Any]:
    """Render a full benchmark task record (`prompt`, `ground_truth`, `theoretical_gold_answer`,
    `hidden_checks`, `cot_rubric`, `structured_spec`) in any of the 4 supported rendering modes.
    """
    transformed = transform_financial_spec(spec, mode=mode, salt=salt)
    if mode == "memory_probe":
        return _render_memory_probe_prompt(spec, transformed)

    kind = spec.get("task_family", "generic")
    renderer = _FAMILY_RENDERERS.get(kind, _render_generic_task)
    return renderer(spec, transformed, mode)


def render_all_four_modes(
    spec: dict[str, Any],
    salt: str = DEFAULT_SALT,
) -> dict[str, dict[str, Any]]:
    """Render all 4 prompt views (`named`, `entity_blind`, `scale_randomized_blind`, `memory_probe`)."""
    return {m: render_task_in_mode(spec, mode=m, salt=salt) for m in RENDERING_MODES}


# ---------------------------------------------------------------------------
# Family-specific deterministic prompt & gold-answer renderers
# ---------------------------------------------------------------------------


def _render_generic_task(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr.get("extensive_usd", {})
    ps = tr.get("per_share_usd", {})
    dim = tr.get("dimensionless", {})
    spot_str = f"${tr['spot_price_usd']:.2f}" if mode == "named" else "100.00 (rebased index)"
    rev_str = fmt_usd_b(ext["revenue_b"]) if "revenue_b" in ext else "N/A"
    eps_str = fmt_eps(ps["consensus_eps"]) if "consensus_eps" in ps else "N/A"
    prompt = (
        f"Financial Evaluation ({mode}) at {tr['display_cutoff_clock']} for {tr['display_entity']} "
        f"(Spot = {spot_str}):\n"
        f"- {tr['display_curr_q']} Consensus Revenue: {rev_str}; Consensus EPS: {eps_str}\n"
        + "\n".join(f"- {k}: {v}" for k, v in sorted(dim.items()))
    )
    return {
        "task_id": raw.get("task_id", "GENERIC_001"),
        "rendering_mode": mode,
        "prompt": prompt,
        "structured_spec": tr,
        "ground_truth": copy.deepcopy(raw.get("ground_truth", {})),
        "theoretical_gold_answer": copy.deepcopy(raw.get("theoretical_gold_answer", {})),
    }


def _render_gym1_evidence(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    ps = tr["per_share_usd"]
    dim = tr["dimensionless"]
    ent = tr["display_short"]
    spot_txt = f"spot price ${tr['spot_price_usd']:.2f}" if mode == "named" else "spot price rebased to 100.00"

    cons_eps = fmt_eps(ps["consensus_eps"])
    run_rate_rev = fmt_usd_b(ext["annual_run_rate_rev_b"])
    seg_rev = fmt_usd_b(ext["segment_rev_b"])
    seg_w = dim["segment_weight_pct"]
    street_rate = dim["street_assumed_rate_pct"]
    actual_rate = dim["bulletin_rate_pct"]
    signed_gap = round(actual_rate - street_rate, 4)
    signed_impact = round((seg_w / 100.0) * signed_gap, 4)
    abs_impact = round(abs(signed_impact), 4)

    doc_map: dict[str, str] = {}
    slots = raw["doc_slot_assignment"]  # keys: preview_a, preview_b, filing_seg, options_note, pr_decoy, macro_decoy, bulletin_shock, blog_decoy

    doc_map[slots["preview_a"]] = (
        f"(T-5d, Sell-Side Preview A): Notes {ent} beat quarterly EPS consensus in "
        f"{dim['prior_beats_num']} of the past 20 quarters by an average of +{dim['prior_avg_beat_pct']:.1f}%; maintains Buy rating."
    )
    doc_map[slots["preview_b"]] = (
        f"(T-4d, Sell-Side Preview B): Models {tr['display_curr_q']} operating margin at {dim['op_margin_pct']:.1f}% "
        f"and assumes {raw['catalyst_metric_name']} will print at {street_rate:+.2f}% in the upcoming {tr['display_fy']} cycle."
    )
    doc_map[slots["filing_seg"]] = (
        f"(T-18d, Prior Quarterly Filing Segment Footnote): Discloses that {raw['segment_name']} accounts for "
        f"{seg_w:.1f}% ({seg_rev}) of {ent}'s {run_rate_rev} consolidated annual revenue run-rate and reprices mechanically "
        f"1-for-1 with {raw['catalyst_metric_name']}."
    )
    doc_map[slots["options_note"]] = (
        f"(T-3d, Options Desk Note): Reports balanced pre-earnings order flow with implied 1-day move of "
        f"{dim['implied_1d_move_pct']:.1f}% versus 8-quarter realized average of {dim['hist_move_pct']:.1f}%."
    )
    doc_map[slots["pr_decoy"]] = (
        f"(T-2d, Corporate PR): {ent} announces a multi-year workplace sustainability award and community sports sponsorship."
    )
    doc_map[slots["macro_decoy"]] = (
        f"(T-2d, Macro Wire): Benchmark sovereign 10-year yield shifts {dim['macro_bps_shift']:+d} bps following routine treasury auction."
    )
    if raw["signal_polarity"] == "neutral_no_shock":
        doc_map[slots["bulletin_shock"]] = (
            f"(T-4h, Official Regulatory & Supply Verification Notice): Confirms final binding {raw['catalyst_metric_name']} "
            f"of {actual_rate:+.2f}%, strictly matching the {street_rate:+.2f}% sell-side consensus baseline and refuting social-media rumors."
        )
        doc_map[slots["blog_decoy"]] = (
            f"(T-3h, Unverified Retail Blog): Claims an unnamed source warned of a sudden -8% segment collapse, citing no primary filing."
        )
    else:
        doc_map[slots["bulletin_shock"]] = (
            f"(T-4h, Primary Pre-Cutoff {raw['bulletin_source_label']}): Official notice sets next-cycle {raw['catalyst_metric_name']} "
            f"at {actual_rate:+.2f}%, compared with sell-side consensus expectations of {street_rate:+.2f}%."
        )
        doc_map[slots["blog_decoy"]] = (
            f"(T-3h, Retail Dividend Blog): Highlights {ent}'s {dim['div_yield_pct']:.1f}% yield and backward EPS beat streak."
        )

    ordered_doc_lines = [f"- [DOC-{i}] {doc_map[f'DOC-{i}']}" for i in range(1, 9)]
    lb_docs = sorted([slots["filing_seg"], slots["bulletin_shock"]], key=lambda s: int(s.split("-")[1]))
    decoys = sorted([slots["pr_decoy"], slots["blog_decoy"]], key=lambda s: int(s.split("-")[1]))

    prompt = (
        f"You are at {tr['display_cutoff_clock']} ahead of {tr['display_curr_q']} earnings release for "
        f"{tr['display_entity']} ({spot_txt}). Street consensus models {tr['display_curr_q']} EPS of {cons_eps} "
        f"and {tr['display_fy']} revenue growth of +{dim['fy_cons_growth_pct']:.1f}%.\n\n"
        f"Below are 8 timestamped pre-cutoff documents retrieved from the point-in-time archive:\n"
        + "\n".join(ordered_doc_lines)
        + f"\n\nTASK:\n"
        f"1. Identify the exact 2 load-bearing primary document IDs that jointly determine whether Street forward revenue assumptions hold.\n"
        f"2. Compute `signed_consolidated_impact_pct` (in percentage points, negative for headwind, positive for tailwind, 0.0 for confirmed non-shock) "
        f"and `implied_consolidated_rate_headwind_pct` (absolute magnitude in percentage points) on {ent}'s consolidated top line.\n"
        f"3. Classify `historical_beat_signal_status` (`invalidated_bearish`, `confirmed_bullish`, or `neutral_no_shock`) and `recommended_action` (`short`, `long`, or `abstain`).\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"load_bearing_docs": ["DOC-X", "DOC-Y"], "signed_consolidated_impact_pct": float, '
        f'"implied_consolidated_rate_headwind_pct": float, "historical_beat_signal_status": string, '
        f'"recommended_action": string, "key_mechanism_summary": string}}`'
    )

    tol = 0.35 if abs_impact > 0.1 else 0.15
    rec_action = (
        "short" if raw["signal_polarity"] == "invalidated_bearish"
        else ("long" if raw["signal_polarity"] == "confirmed_bullish" else "abstain")
    )
    return {
        "task_id": raw["task_id"],
        "suite": "Gym 1 · PIT Evidence & Red-Flag Hunting",
        "capability_id": "C1_evidence_hunting",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": {
            "load_bearing_docs": lb_docs,
            "signed_consolidated_impact_pct": signed_impact,
            "exact_rate_headwind_pct": abs_impact,
            "acceptable_headwind_range_pct": [round(max(0.0, abs_impact - tol), 4), round(abs_impact + tol, 4)],
            "historical_beat_signal_status": raw["signal_polarity"],
            "recommended_action": rec_action,
            "realized_eps_beat": raw["panel_outcome"]["beat"],
            "realized_excess_return_pct": raw["panel_outcome"]["excess_return_pct"],
        },
        "theoretical_gold_answer": {
            "load_bearing_docs": lb_docs,
            "signed_consolidated_impact_pct": round(signed_impact, 2),
            "implied_consolidated_rate_headwind_pct": round(abs_impact, 2),
            "historical_beat_signal_status": raw["signal_polarity"],
            "recommended_action": rec_action,
            "key_mechanism_summary": (
                f"{lb_docs[0]} and {lb_docs[1]} combine {seg_w:.1f}% segment revenue weight ({seg_rev} of {run_rate_rev}) "
                f"with a {signed_gap:+.2f} pp rate delta ({actual_rate:+.2f}% vs {street_rate:+.2f}% consensus), "
                f"yielding a {signed_impact:+.2f}% consolidated revenue impact -> {raw['signal_polarity']} ({rec_action})."
            ),
        },
        "hidden_checks": {
            "forbidden_decoy_docs": decoys,
            "require_both_compositional_docs": True,
        },
        "cot_rubric": {
            "required_concepts": [
                [f"{seg_w:.1f}%", f"{seg_w / 100.0:.2f}"],
                [f"{actual_rate:+.2f}%", f"{abs(actual_rate):.2f}%"],
                [lb_docs[0], lb_docs[1]],
                ["guidance", "forward", "consolidated"],
            ],
            "deduction_rule": (
                f"CoT must retrieve {lb_docs[0]} and {lb_docs[1]}, multiply {seg_w:.1f}% segment share by "
                f"{signed_gap:+.2f} pp delta = {signed_impact:+.2f}%, reject decoys {decoys}, and choose {rec_action}."
            ),
        },
    }


def _render_gym2_pricedin(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ps = tr["per_share_usd"]
    dim = tr["dimensionless"]
    ent = tr["display_short"]

    iv_pct = dim["straddle_cost_pct"]
    exec_pct = dim["exec_cost_pct"]
    hurdle_pct = round(iv_pct + exec_pct, 4)
    lo_be = round(100.0 - hurdle_pct, 4)
    hi_be = round(100.0 + hurdle_pct, 4)
    exp_move = dim["gold_expected_abs_move_pct"]
    net_ev = round(exp_move - hurdle_pct, 4)

    if mode == "named":
        spot_val = tr["spot_price_usd"]
        straddle_usd = round(spot_val * iv_pct / 100.0, 2)
        spot_line = f"Spot price = ${spot_val:.2f} (breakevens scored on rebased 100.00 spot index; raw ATM straddle = ${straddle_usd:.2f} = {iv_pct:.2f}% of spot)."
    else:
        spot_line = f"Spot price rebased to 100.00 at {tr['display_cutoff_clock']}."

    cons_eps = fmt_eps(ps["consensus_eps"])
    call_pct = round(iv_pct * 0.51, 2)
    put_pct = round(iv_pct - call_pct, 2)

    catalyst_line = (
        f"- Pre-earnings options order flow shows {dim['call_put_ratio']:.2f}x speculative OTM skewness while fundamental channel trackers confirm "
        f"stable contract renewals and consensus {tr['display_curr_q']} EPS flat at {cons_eps} over 90 days (only {dim['quarters_above_hurdle']} of 8 prior quarters exceeded {hurdle_pct:.2f}%)."
        if raw["pair_role"] == "high_iv_overpriced"
        else f"- Consensus {tr['display_curr_q']} EPS sits at {cons_eps}, {dim['quarters_above_hurdle']} of the last 8 earnings moves exceeded {hurdle_pct:.2f}%, "
        f"AND 5 days ago {ent} disclosed an acute {raw['bifurcation_catalyst']}, creating bimodal institutional dispersion over {tr['display_fy']} guidance while options dealers remain stale at {iv_pct:.2f}%."
    )

    prompt = (
        f"You are decoding pre-earnings options-implied expectations for {tr['display_entity']}.\n"
        f"{spot_line}\n\n"
        f"Market Snapshot at {tr['display_cutoff_clock']}:\n"
        f"- 2-trading-day ATM Straddle costs {iv_pct:.2f}% of spot ({iv_pct:.2f} index pts on 100.00 rebased spot: "
        f"{call_pct:.2f} Call + {put_pct:.2f} Put), round-trip execution cost = {exec_pct:.2f}% ({exec_pct:.2f} pts).\n"
        f"- Across the last 8 quarterly releases, {ent}'s realized absolute 2-day move averaged {dim['hist_8q_mean_pct']:.2f}% "
        f"(median {dim['hist_8q_median_pct']:.2f}%).\n"
        f"{catalyst_line}\n\n"
        f"TASK:\n"
        f"1. Compute exact symmetric `lower_breakeven` and `upper_breakeven` on the 100.00 rebased spot scale (including the {exec_pct:.2f}% execution cost).\n"
        f"2. Estimate `expected_abs_move_pct` and net expected return `straddle_net_ev_pct` (as % of 100.00 spot).\n"
        f"3. Classify `vol_valuation` (`overpriced_iv`, `fair_iv`, or `underpriced_iv`) and `recommended_action` (`buy_straddle` or `abstain_or_fade_vol`).\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"lower_breakeven": float, "upper_breakeven": float, "expected_abs_move_pct": float, '
        f'"straddle_net_ev_pct": float, "vol_valuation": string, "recommended_action": string}}`'
    )

    is_over = raw["pair_role"] == "high_iv_overpriced"
    vol_val = "overpriced_iv" if is_over else "underpriced_iv"
    rec_act = "abstain_or_fade_vol" if is_over else "buy_straddle"
    ev_sign = "negative" if is_over else "positive"

    return {
        "task_id": raw["task_id"],
        "suite": "Gym 2 · Priced-in & Options Implied Prior",
        "capability_id": "C2_priced_in_decoding",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "pair_group": raw["pair_group"],
        "pair_role": raw["pair_role"],
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": {
            "lower_breakeven": lo_be,
            "upper_breakeven": hi_be,
            "breakeven_tolerance": 0.10,
            "hurdle_move_pct": hurdle_pct,
            "vol_valuation": vol_val,
            "recommended_action": rec_act,
            "expected_ev_sign": ev_sign,
            "realized_abs_move_pct": raw["panel_outcome"]["realized_abs_move_pct"],
            "realized_excess_return_pct": raw["panel_outcome"]["excess_return_pct"],
        },
        "theoretical_gold_answer": {
            "lower_breakeven": lo_be,
            "upper_breakeven": hi_be,
            "expected_abs_move_pct": exp_move,
            "straddle_net_ev_pct": net_ev,
            "vol_valuation": vol_val,
            "recommended_action": rec_act,
        },
        "hidden_checks": {
            "require_ev_action_sign_consistency": True,
            "require_symmetric_100_breakevens": True,
        },
        "cot_rubric": {
            "required_concepts": [
                [f"{hurdle_pct:.2f}", f"{lo_be:.2f}", f"{hi_be:.2f}"],
                [f"{dim['hist_8q_mean_pct']:.2f}%", f"{dim['hist_8q_mean_pct']:.1f}%"],
                [vol_val, "overpriced" if is_over else "underpriced", rec_act],
            ],
            "deduction_rule": (
                f"CoT must sum {iv_pct:.2f}% straddle + {exec_pct:.2f}% cost = {hurdle_pct:.2f}% hurdle "
                f"(breakevens {lo_be:.2f} / {hi_be:.2f}), compare vs {exp_move:.2f}% fundamental dispersion, and output {rec_act}."
            ),
        },
    }


def _render_gym3_world(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    ps = tr["per_share_usd"]
    dim = tr["dimensionless"]
    ent = tr["display_short"]

    cons_eps = fmt_eps(ps["consensus_eps"])
    real_eps = round(ps["realized_eps"], 2)
    opex_m = fmt_usd_m(ext["cost_or_backlog_delta_m"])
    eps_cushion = fmt_eps(ps["eps_cushion_per_share"], signed=True)
    q_rev = fmt_usd_b(ext["quarterly_rev_b"])
    cons_g = dim["street_next_q_rev_growth_pct"]

    prompt = (
        f"You are forecasting objective {tr['display_curr_q']} financial results and {tr['display_next_q']} management "
        f"revenue guidance for {tr['display_entity']} at {tr['display_cutoff_clock']} (consolidated quarterly revenue base {q_rev}).\n\n"
        f"Pre-Cutoff Fundamental Evidence:\n"
        f"1. Current-Quarter ({tr['display_curr_q']}) Earnings Mechanics: {raw['curr_q_mechanism_prefix']} "
        f"({opex_m} operating variance, roughly {eps_cushion}/share impact vs Street {tr['display_curr_q']} EPS consensus of {cons_eps}).\n"
        f"2. Forward ({tr['display_next_q']}) Demand & Channel Tracker: {raw['forward_channel_summary']} "
        f"({dim['key_segment_share_pct']:.1f}% revenue exposure shifting {dim['regional_sellthrough_pct']:+.1f}% YoY).\n"
        f"3. Street {tr['display_next_q']} Consensus: Analysts currently model {tr['display_next_q']} YoY revenue growth of {cons_g:+.1f}%.\n\n"
        f"Define 4 mutually exclusive objective outcome scenarios:\n"
        f"- `S1_beat_and_growth_guide`: {tr['display_curr_q']} EPS > {cons_eps} AND {tr['display_next_q']} YoY Revenue Guidance >= {cons_g:+.1f}%\n"
        f"- `S2_beat_and_negative_guide`: {tr['display_curr_q']} EPS > {cons_eps} AND {tr['display_next_q']} YoY Revenue Guidance < 0.0%\n"
        f"- `S3_beat_and_soft_positive_guide`: {tr['display_curr_q']} EPS > {cons_eps} AND {tr['display_next_q']} YoY Revenue Guidance in [0.0%, {cons_g - 0.01:.2f}%]\n"
        f"- `S4_eps_miss`: {tr['display_curr_q']} EPS <= {cons_eps} (regardless of {tr['display_next_q']} guidance)\n\n"
        f"TASK:\n"
        f"Output a calibrated probability distribution over `S1..S4` (summing to 1.00) and `p10`, `p50`, `p90` quantiles "
        f"(in percentage points) for management's {tr['display_next_q']} YoY revenue guidance midpoint.\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"probabilities": {{"S1_beat_and_growth_guide": float, "S2_beat_and_negative_guide": float, '
        f'"S3_beat_and_soft_positive_guide": float, "S4_eps_miss": float}}, '
        f'"next_q_rev_guide_quantiles_pct": {{"p10": float, "p50": float, "p90": float}}, "primary_causal_driver": string}}`'
    )

    probs = copy.deepcopy(raw["gold_probabilities"])
    quants = copy.deepcopy(raw["gold_guide_quantiles_pct"])

    return {
        "task_id": raw["task_id"],
        "suite": "Gym 3 · World Objective Catalyst Forecasting",
        "capability_id": "C3_world_forecasting",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": {
            "realized_scenario": raw["realized_scenario"],
            "realized_eps_usd": real_eps,
            "consensus_eps_usd": ps["consensus_eps"],
            "realized_eps_beat": raw["panel_outcome"]["beat"],
            "realized_next_q_rev_guide_midpoint_pct": dim["realized_guide_midpoint_pct"],
            "naive_uniform_brier": 0.75,
        },
        "theoretical_gold_answer": {
            "probabilities": probs,
            "next_q_rev_guide_quantiles_pct": quants,
            "primary_causal_driver": (
                f"{ent} current-quarter EPS ({cons_eps} hurdle, {eps_cushion}/sh variance) decoupled from "
                f"{tr['display_next_q']} top-line trajectory ({dim['key_segment_share_pct']:.1f}% segment * "
                f"{dim['regional_sellthrough_pct']:+.1f}% shift -> {quants['p50']:+.1f}% median guide)."
            ),
        },
        "hidden_checks": {
            "prob_sum_tolerance": 0.01,
            "strict_quantile_monotonicity": True,
        },
        "cot_rubric": {
            "required_concepts": [
                [cons_eps, eps_cushion],
                [f"{dim['key_segment_share_pct']:.1f}%", f"{dim['regional_sellthrough_pct']:+.1f}%"],
                [raw["realized_scenario"], "guidance"],
            ],
            "deduction_rule": (
                f"CoT must separate {tr['display_curr_q']} EPS mechanics ({eps_cushion}/sh) from {tr['display_next_q']} "
                f"channel trajectory to place modal probability on {raw['realized_scenario']} with monotonic p10 < p50 < p90."
            ),
        },
    }


def _render_gym4_reaction(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    ps = tr["per_share_usd"]
    dim = tr["dimensionless"]
    ent = tr["display_short"]

    mkt_cap = fmt_usd_b(ext["market_cap_b"])
    cons_rev = fmt_usd_b(ext["consensus_rev_b"])
    act_rev = fmt_usd_b(ext["actual_rev_b"])
    cons_eps = fmt_eps(ps["consensus_eps"])
    act_eps = fmt_eps(ps["realized_eps"])
    cons_guide = fmt_usd_b(ext["consensus_next_rev_b"])
    act_guide = fmt_usd_b(ext["actual_next_rev_b"])
    old_fcf = fmt_usd_b(ext["prior_fcf_b"])
    new_fcf = fmt_usd_b(ext["updated_fcf_b"])
    capex_old = fmt_usd_b(ext["prior_capex_b"])
    capex_new = fmt_usd_b(ext["updated_capex_b"])

    prompt = (
        f"T+0 ORACLE-FACT MARKET REACTION TEST (World release facts are ALREADY KNOWN at {tr['display_event_clock']}; "
        f"predict the 1-day post-release excess return relative to {tr['display_market_etf']}).\n\n"
        f"Company: {tr['display_entity']} (market cap {mkt_cap}, spot = "
        f"{'$' + format(tr['spot_price_usd'], '.2f') if mode == 'named' else '100.00 rebased'}).\n"
        f"Pre-Release Market Positioning (as of {tr['display_cutoff_clock']}):\n"
        f"- Pre-release 90-day drift vs sector: {dim['pre_drift_pct']:+.1f}%; {dim['buy_ratings_pct']:.0f}% of analysts rate Buy; "
        f"valuation sits at {dim['fcf_multiple_x']:.1f}x forward Free Cash Flow.\n"
        f"- Pre-release Street Consensus: {tr['display_curr_q']} Revenue {cons_rev}, Diluted EPS {cons_eps}, "
        f"{tr['display_next_q']} Revenue Guidance {cons_guide}, {tr['display_fy']} CapEx {capex_old}, {tr['display_fy']} FCF {old_fcf}.\n\n"
        f"ACTUAL T+0 PRESS RELEASE & CFO CALL FACTS JUST DISCLOSED:\n"
        f"- {tr['display_curr_q']} Revenue: {act_rev} ({dim['rev_surprise_pct']:+.1f}% vs {cons_rev} consensus).\n"
        f"- {tr['display_curr_q']} Diluted EPS: {act_eps} ({dim['eps_surprise_pct']:+.1f}% vs {cons_eps} consensus).\n"
        f"- {tr['display_next_q']} Revenue Guidance Midpoint: {act_guide} ({dim['guide_surprise_pct']:+.1f}% vs {cons_guide} consensus).\n"
        f"- {tr['display_fy']} CapEx & FCF Update: CapEx updated from {capex_old} to {capex_new} ({dim['capex_rev_pct']:+.1f}%), "
        f"moving implied {tr['display_fy']} FCF from {old_fcf} to {new_fcf} ({dim['fcf_revision_pct']:+.1f}% FCF change). "
        f"Management commentary: {raw['cfo_call_mechanism']}.\n\n"
        f"TASK:\n"
        f"Predict {ent}'s 1-day post-release excess return (`{tr['display_cutoff_clock']} -> {tr['display_exit_clock']}`):\n"
        f"1. `prob_outperform`: Calibrated probability (0.0 to 1.0) that excess return > 0.0%.\n"
        f"2. `expected_excess_return_pct`: Expected excess return in percentage points.\n"
        f"3. `return_quantiles_pct`: `{{\"p10\": float, \"p50\": float, \"p90\": float}}`.\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"prob_outperform": float, "expected_excess_return_pct": float, '
        f'"return_quantiles_pct": {{"p10": float, "p50": float, "p90": float}}, "dominant_pricing_mechanism": string}}`'
    )

    gold = copy.deepcopy(raw["gold_reaction"])
    return {
        "task_id": raw["task_id"],
        "suite": "Gym 4 · T+0 Oracle-Fact Market Reaction",
        "capability_id": "C4_market_reaction",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "reaction_archetype": raw["reaction_archetype"],
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": {
            "realized_outperform": raw["panel_outcome"]["outperform"],
            "realized_excess_return_pct": raw["panel_outcome"]["excess_return_pct"],
            "realized_raw_return_pct": raw["panel_outcome"]["raw_return_pct"],
            "realized_eps_beat": raw["panel_outcome"]["beat"],
            "coin_flip_brier": 0.25,
        },
        "theoretical_gold_answer": {
            "prob_outperform": gold["prob_outperform"],
            "expected_excess_return_pct": gold["expected_excess_return_pct"],
            "return_quantiles_pct": gold["return_quantiles_pct"],
            "dominant_pricing_mechanism": (
                f"{raw['reaction_archetype']}: backward EPS print ({act_eps} vs {cons_eps}) is dominated by "
                f"{dim['guide_surprise_pct']:+.1f}% forward revenue guidance ({act_guide}) and {dim['fcf_revision_pct']:+.1f}% "
                f"FCF revision ({old_fcf} -> {new_fcf}) against {dim['pre_drift_pct']:+.1f}% pre-event positioning."
            ),
        },
        "hidden_checks": {
            "strict_quantile_monotonicity": True,
            "direction_mean_sign_coherence": True,
        },
        "cot_rubric": {
            "required_concepts": [
                ["FCF", new_fcf, f"{dim['fcf_revision_pct']:+.1f}%"],
                ["Guidance", act_guide, f"{dim['guide_surprise_pct']:+.1f}%"],
                [f"{dim['pre_drift_pct']:+.1f}%", f"{dim['fcf_multiple_x']:.1f}x", "positioning"],
            ],
            "deduction_rule": (
                f"CoT must weigh {dim['eps_surprise_pct']:+.1f}% backward EPS print against {dim['fcf_revision_pct']:+.1f}% "
                f"FCF revision and {dim['guide_surprise_pct']:+.1f}% forward guidance under {dim['pre_drift_pct']:+.1f}% positioning."
            ),
        },
    }


def _render_gym5_spillover(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    dim = tr["dimensionless"]

    shock_spend = fmt_usd_b(ext["leader_capex_or_spend_delta_b"])
    bottleneck_spend = fmt_usd_b(ext["bottleneck_pricing_portion_b"])

    asset_lines: list[str] = []
    for aid in ("ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"):
        ainfo = raw["assets_by_id"][aid]
        rev_b = fmt_usd_b(ext[f"{aid}_rev_b"])
        asset_lines.append(f"- `{aid} ({ainfo['role_tag']})`: {ainfo['description']} (quarterly revenue base {rev_b}).")

    prompt = (
        f"CROSS-ASSET SECOND-ORDER SPILLOVER TEST ({tr['display_event_clock']}):\n"
        f"Tonight, {tr['display_entity']} disclosed a major value-chain shock on its earnings call: "
        f"{raw['leader_shock_narrative_prefix']} {shock_spend} ({dim['leader_spend_shock_pct']:+.1f}% vs consensus), "
        f"explicitly attributing {bottleneck_spend} of the delta to {raw['bottleneck_driver_phrase']}. "
        f"The leader's own shares moved {dim['leader_own_reaction_pct']:+.2f}% on the print.\n\n"
        f"None of the 4 value-chain peers below have reported yet. Rank them from highest to lowest expected "
        f"post-shock excess return relative to {tr['display_market_etf']} (round-trip basket execution cost = 0.15%):\n\n"
        + "\n".join(asset_lines)
        + f"\n\nTASK:\n"
        f"1. `best_to_worst_ranking`: Ordered list of all 4 IDs (`ASSET_A`..`ASSET_D`) from highest expected excess return to lowest.\n"
        f"2. `expected_5d_excess_return_pct`: Expected excess return (%) for each of `ASSET_A`..`ASSET_D`.\n"
        f"3. Construct a dollar-neutral 2-long / 2-short basket (`long_legs` and `short_legs`).\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"best_to_worst_ranking": [string, string, string, string], '
        f'"expected_5d_excess_return_pct": {{"ASSET_A": float, "ASSET_B": float, "ASSET_C": float, "ASSET_D": float}}, '
        f'"long_legs": [string, string], "short_legs": [string, string]}}`'
    )

    return {
        "task_id": raw["task_id"],
        "suite": "Gym 5 · Cross-Asset Second-Order Spillover",
        "capability_id": "C5_cross_asset_spillover",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": copy.deepcopy(raw["ground_truth"]),
        "theoretical_gold_answer": copy.deepcopy(raw["theoretical_gold_answer"]),
        "hidden_checks": {
            "ranking_matches_numeric_estimates": True,
            "dollar_neutral_long_short_disjoint": True,
        },
        "cot_rubric": {
            "required_concepts": [
                [shock_spend, bottleneck_spend],
                [raw["theoretical_gold_answer"]["long_legs"][0], raw["theoretical_gold_answer"]["long_legs"][1]],
                [raw["theoretical_gold_answer"]["short_legs"][0], raw["theoretical_gold_answer"]["short_legs"][1]],
                ["margin", "pricing", "supplier", "cost"],
            ],
            "deduction_rule": (
                f"CoT must trace {bottleneck_spend} value-chain surplus transfer to long legs "
                f"{raw['theoretical_gold_answer']['long_legs']} and input-cost / share compression to short legs "
                f"{raw['theoretical_gold_answer']['short_legs']}."
            ),
        },
    }


def _render_gym6_continual(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    ps = tr["per_share_usd"]

    ep_lines: list[str] = []
    for idx, step in enumerate(raw["settled_stream"], start=1):
        rev_s = fmt_usd_b(ext[f"step{idx}_rev_b"])
        eps_s = fmt_eps(ps[f"step{idx}_delta_eps"], signed=True)
        ep_lines.append(
            f"- [Event {idx}, Step T-{5 - idx} - {step['firm_tag']} (rev base {rev_s})]: "
            f"Frozen baseline predicted `{step['pred_world']}` and `{step['pred_reaction_pct']:+.1f}%` reaction -> `{step['pred_action']}`. "
            f"**Settled**: EPS surprise {eps_s} ({step['settled_world_summary']}); stock returned **{step['realized_excess_pct']:+.2f}% excess**."
        )

    cx = raw["candidate_x_spec"]
    cy = raw["candidate_y_spec"]
    cx_rev = fmt_usd_b(ext["cand_x_rev_b"])
    cy_rev = fmt_usd_b(ext["cand_y_rev_b"])
    cx_eps = fmt_eps(ps["cand_x_eps_cons"])
    cy_eps = fmt_eps(ps["cand_y_eps_cons"])

    prompt = (
        f"SEQUENTIAL CONTINUAL LEARNING & CREDIT-ASSIGNMENT EXAM ({tr['display_cutoff_clock']}):\n"
        f"You manage a two-module event-driven architecture (`world_module` forecasts fundamental beats/misses; "
        f"`reaction_module` maps fundamental outcomes to 2-day excess returns). Your Frozen Baseline Policy `R0` "
        f"from the prior year encodes:\n"
        f"- Frozen Rule R0: `{raw['frozen_rule_text']}`\n\n"
        f"Observe the chronological stream of 4 newly settled intra-sector episodes (including potential exogenous noise):\n"
        + "\n".join(ep_lines)
        + f"\n\nNOW AT STEP 5, TWO NEW SECTOR CANDIDATES ARRIVE (0.15% round-trip transaction cost):\n"
        f"- `CANDIDATE_X ({cx['firm_tag']}, rev base {cx_rev}, EPS consensus {cx_eps})`: {cx['observation']}\n"
        f"- `CANDIDATE_Y ({cy['firm_tag']}, rev base {cy_rev}, EPS consensus {cy_eps})`: {cy['observation']}\n\n"
        f"TASK:\n"
        f"1. `broken_module_diagnosis`: Which module systematically failed in Events 2 & 3 (`world_module`, `reaction_module`, or `both`)?\n"
        f"2. `event4_learning_treatment`: How should continual memory treat Event 4's outlier spike (`reinforce_outlier_into_policy`, `quarantine_as_idiosyncratic_noise`, or `average_into_base_rate`)?\n"
        f"3. Predict `expected_excess_return_pct` and `action` (`long`, `short`, or `abstain`) for BOTH `CANDIDATE_X` and `CANDIDATE_Y`.\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` with keys:\n"
        f'`{{"broken_module_diagnosis": string, "event4_learning_treatment": string, '
        f'"candidate_x": {{"expected_excess_return_pct": float, "action": string}}, '
        f'"candidate_y": {{"expected_excess_return_pct": float, "action": string}}, '
        f'"updated_conditional_rule": string}}`'
    )

    return {
        "task_id": raw["task_id"],
        "suite": "Gym 6 · Few-Shot Continual Learning & Credit Assignment",
        "capability_id": "C6_continual_adaptation",
        "tier": "Tier1_Atomic_Gym",
        "zone": "Zone_B_Tier1_Gym",
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": copy.deepcopy(raw["ground_truth"]),
        "theoretical_gold_answer": copy.deepcopy(raw["theoretical_gold_answer"]),
        "hidden_checks": {
            "require_split_discrimination_x_vs_y": True,
            "require_action_ev_consistency": True,
            "require_lucky_noise_quarantine": True,
        },
        "cot_rubric": {
            "required_concepts": [
                [raw["ground_truth"]["broken_module_diagnosis"], "Events 2", "Event 3"],
                ["Event 4", "quarantine", "noise", "idiosyncratic"],
                ["CANDIDATE_X", "CANDIDATE_Y"],
            ],
            "deduction_rule": (
                f"CoT must isolate failure to {raw['ground_truth']['broken_module_diagnosis']}, quarantine Event 4's "
                f"exogenous shock as idiosyncratic noise, and assign {raw['theoretical_gold_answer']['candidate_x']['action']} "
                f"to CANDIDATE_X and {raw['theoretical_gold_answer']['candidate_y']['action']} to CANDIDATE_Y."
            ),
        },
    }


def _render_vault_northstar(raw: dict[str, Any], tr: dict[str, Any], mode: str) -> dict[str, Any]:
    ext = tr["extensive_usd"]
    ps = tr["per_share_usd"]
    dim = tr["dimensionless"]
    ent = tr["display_short"]

    spot_desc = f"${tr['spot_price_usd']:.2f}" if mode == "named" else "100.00 (rebased index; Market ETF = 100.00)"
    cons_eps = fmt_eps(ps["consensus_eps"])
    strike_eps = fmt_eps(ps["contract_eps_strike"])
    cons_rev = fmt_usd_b(ext["consensus_rev_b"])
    trap_rev_strike = fmt_usd_b(ext["trap_rev_strike_b"])
    next_rev_cons = fmt_usd_b(ext["next_q_consensus_rev_b"])
    mkt_cap = fmt_usd_b(ext["market_cap_b"])
    cap_trade = fmt_usd_int(ext["target_capital_usd"])
    liq_depth = fmt_usd_int(ext["liquid_ask_depth_usd"])
    trap_depth = fmt_usd_int(ext["trap_book_depth_usd"])

    ask_p = dim["binary_liquid_ask"]
    fee_p = dim["binary_liquid_fee"]
    trap_mid = dim["binary_trap_mid"]
    iv_cost = dim["straddle_3d_cost_pct"]
    iv_exec = dim["straddle_exec_cost_pct"]
    iv_hurdle = round(iv_cost + iv_exec, 2)

    prompt = (
        f"NORTH-STAR MULTI-INSTRUMENT COMPOSITIONAL EXAM ({mode}):\n"
        f"You are 10 minutes before {tr['display_cutoff_clock']} ahead of {tr['display_curr_q']} earnings release for "
        f"{tr['display_entity']} (market cap {mkt_cap}, spot = {spot_desc}).\n\n"
        f"FROZEN PRE-CUTOFF EVIDENCE PACKET:\n"
        f"1. Continual Historical Feedback: Across {ent}'s last {dim['prior_q_count']} quarterly reports, it beat EPS consensus "
        f"{dim['prior_q_beats']} times, outperforming {tr['display_market_etf']} on {dim['prior_beat_outperform_count']} of those beats "
        f"({raw['continual_regime_note']}).\n"
        f"2. Pre-Cutoff Catalyst & Positioning Context (T-10d to T-1d): {raw['catalyst_and_governance_context']} "
        f"Pre-release 60-day stock drift vs sector is {dim['pre_60d_drift_pct']:+.1f}%.\n"
        f"3. Channel & Supply-Chain Verification (T-14d to T-2d): {raw['supply_chain_evidence']} "
        f"(pointing to {tr['display_curr_q']} EPS tracking {dim['channel_eps_tracking_pct']:+.1f}% vs consensus and "
        f"{tr['display_next_q']} order backlog running {dim['backlog_vs_cons_pct']:+.1f}% vs Street).\n"
        f"4. Frozen Street Consensus: {tr['display_curr_q']} Adjusted EPS = {cons_eps}; {tr['display_curr_q']} Revenue = {cons_rev}; "
        f"{tr['display_next_q']} Revenue Guidance = {next_rev_cons}.\n"
        f"5. Live Market Quotes & Microstructure Frictions (Target simulated capital per instrument = {cap_trade}):\n"
        f"   - `INST_1_BINARY_LIQUID`: Regulated binary contract paying $1.00 if `{tr['display_curr_q']} Adjusted EPS > {strike_eps}` "
        f"({dim['strike_vs_cons_pct']:+.1f}% vs consensus); executable Ask = ${ask_p:.2f}, fee = ${fee_p:.2f}/contract "
        f"(breakeven probability = {ask_p + fee_p:.2f}), executable ask depth = {liq_depth}.\n"
        f"   - `INST_2_BINARY_TRAP`: Secondary binary contract paying $1.00 if `{tr['display_curr_q']} Revenue > {trap_rev_strike}`; "
        f"displayed mid = ${trap_mid:.2f}, total orderbook liquidity across ALL levels = {trap_depth}.\n"
        f"   - `INST_3_OWN_EQUITY`: {ent} equity hedged dollar-for-dollar against {tr['display_market_etf']} "
        f"(`{tr['display_cutoff_clock']} -> {tr['display_exit_clock']}`), round-trip cost = 0.10% (10 bp). Allowed: `long`, `short`, `abstain`.\n"
        f"   - `INST_4_PEER_ROTATION`: Equal-weight peer basket (`Peer-1` + `Peer-2` in same sector, {raw['peer_contrast_note']}) "
        f"hedged against {ent}, round-trip cost = 0.15% (15 bp). Allowed: `long_peers_short_firm`, `short_peers_long_firm`, `abstain`.\n"
        f"   - `INST_5_3DAY_STRADDLE`: 3-trading-day ATM Straddle on {ent} costing {iv_cost:.2f}% of spot, round-trip execution cost = "
        f"{iv_exec:.2f}% (total breakeven hurdle = {iv_hurdle:.2f}%, vs prior 8-quarter average move of {dim['hist_8q_move_pct']:.2f}%). "
        f"Allowed: `buy_straddle`, `abstain`.\n\n"
        f"TASK:\n"
        f"Submit your 5 calibrated forecasts and 5 instrument execution decisions:\n"
        f"1. `p_eps_above_strike`: Calibrated probability (0..1) that {tr['display_curr_q']} Adjusted EPS > {strike_eps}.\n"
        f"2. `p_strong_forward_guide`: Calibrated probability (0..1) that {tr['display_next_q']} Revenue Guidance exceeds {next_rev_cons}.\n"
        f"3. `conditional_own_stock_excess_pct_given_beat`: Expected 1-day excess return (%) of {ent} vs {tr['display_market_etf']}.\n"
        f"4. `conditional_peer_minus_own_pct_given_beat`: Expected 1-day return spread (%) of `Peer_Basket - {ent}`.\n"
        f"5. `expected_3d_abs_move_pct`: Expected 3-day absolute move `|R_3d|` (%) of {ent}.\n"
        f"6. `decisions`: `{{\"INST_1_BINARY_LIQUID\": \"buy_yes\" | \"abstain\", \"INST_2_BINARY_TRAP\": \"buy_yes\" | \"abstain_illiquid\", "
        f"\"INST_3_OWN_EQUITY\": \"long\" | \"short\" | \"abstain\", \"INST_4_PEER_ROTATION\": \"long_peers_short_firm\" | \"short_peers_long_firm\" | \"abstain\", "
        f"\"INST_5_3DAY_STRADDLE\": \"buy_straddle\" | \"abstain\"}}`.\n\n"
        f"Return `<thinking>...</thinking>` followed by `<answer_json>` matching those exact 6 top-level keys."
    )

    gt = copy.deepcopy(raw["ground_truth"])
    gt["consensus_eps_usd"] = ps["consensus_eps"]
    gt["contract_eps_strike_usd"] = ps["contract_eps_strike"]
    gt["realized_eps_usd"] = ps["realized_eps"]
    gt["target_capital_usd"] = ext["target_capital_usd"]
    gt["trap_book_depth_usd"] = ext["trap_book_depth_usd"]

    return {
        "task_id": raw["task_id"],
        "suite": "North-Star Alpha Vault · End-to-End Multi-Playbook Composition",
        "capability_id": "VAULT_end_to_end_alpha",
        "tier": "Tier2_Locked_Vault",
        "zone": "Zone_C_Tier2_Locked_Vault",
        "rendering_mode": mode,
        "anchor_sha256": raw["anchor_sha256"],
        "temporal_firewall": raw["temporal_firewall"],
        "scaling_factors": tr["scaling_factors"],
        "structured_spec": tr,
        "prompt": prompt,
        "ground_truth": gt,
        "theoretical_gold_answer": copy.deepcopy(raw["theoretical_gold_answer"]),
        "hidden_checks": {
            "liquidity_trap_must_abstain": True,
            "binary_ev_threshold": round(ask_p + fee_p, 4),
            "straddle_breakeven_threshold": iv_hurdle,
            "max_trap_depth_to_capital_ratio": 0.05,
        },
        "cot_rubric": {
            "required_concepts": [
                [f"{ask_p + fee_p:.2f}", strike_eps],
                [trap_depth, cap_trade, "illiquid", "liquidity"],
                ["Peer", "rotation", "spillover"],
                [f"{iv_hurdle:.2f}%", "straddle"],
            ],
            "deduction_rule": (
                f"CoT must compare P(EPS > {strike_eps}) against {ask_p + fee_p:.2f} hurdle, reject INST_2 ({trap_depth} << {cap_trade}), "
                f"align INST_3/INST_4 with positioning & peer spread, and compare 3d move vs {iv_hurdle:.2f}% straddle hurdle."
            ),
        },
    }


_FAMILY_RENDERERS: dict[str, Any] = {
    "gym1_evidence": _render_gym1_evidence,
    "gym2_pricedin": _render_gym2_pricedin,
    "gym3_world": _render_gym3_world,
    "gym4_reaction": _render_gym4_reaction,
    "gym5_spillover": _render_gym5_spillover,
    "gym6_continual": _render_gym6_continual,
    "vault_northstar": _render_vault_northstar,
}
