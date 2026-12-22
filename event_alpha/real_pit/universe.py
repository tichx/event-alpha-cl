"""Fixed Ex-Ante GICS Universe Metadata & Clean-Room Entity/Date Scrubber for Real-PIT-100.

Enforces two core anti-leakage invariants:
1. `EX_ANTE_SECTOR_PEERS`: Deterministic, purely GICS-industry-based mapping of each of the
   48 panel equities to 4 fixed same-sector peers (zero future return conditioning).
2. `scrub_pit_text` & `scan_equity_prompt_leaks`: Regex entity/ticker/CEO/product/calendar-date
   scrubber replacing corporate identities with sector-coded aliases (`SEMI-Issuer-01`, etc.)
   and calendar dates with relative `Day T-k` labels (or `Release Cycle M_t` for macro tasks)
   while preserving all real pre-cutoff percentages, ratios, growth rates, momentum,
   volatility, factor betas, and news content.

Zero external dependencies (Python 3.12 standard library only).
"""

from __future__ import annotations

from datetime import date
import re
from typing import Any

from event_alpha.anti_leakage.deidentify import (
    CASE_INSENSITIVE_FORBIDDEN_ENTITIES,
    CASE_SENSITIVE_TICKERS,
    ISSUER_PROFILES,
    SECTOR_CODE_MAP,
)

# Fixed ex-ante GICS industry peer mapping (48 symbols -> 4 same-sector peers each).
# Defined strictly by business model and GICS sub-industry; NEVER by realized returns.
EX_ANTE_SECTOR_PEERS: dict[str, tuple[str, str, str, str]] = {
    # --- platform (8) ---
    "AAPL": ("MSFT", "GOOGL", "AMZN", "META"),
    "MSFT": ("AMZN", "GOOGL", "AAPL", "META"),
    "GOOGL": ("META", "MSFT", "AMZN", "NFLX"),
    "META": ("GOOGL", "NFLX", "AMZN", "AAPL"),
    "AMZN": ("MSFT", "GOOGL", "UBER", "AAPL"),
    "NFLX": ("GOOGL", "META", "AAPL", "AMZN"),
    "TSLA": ("UBER", "AAPL", "AMZN", "GOOGL"),
    "UBER": ("AMZN", "TSLA", "GOOGL", "META"),
    # --- chips (8) ---
    "NVDA": ("AMD", "AVGO", "MU", "INTC"),
    "AMD": ("NVDA", "INTC", "AVGO", "MU"),
    "AVGO": ("NVDA", "QCOM", "AMD", "TXN"),
    "INTC": ("AMD", "NVDA", "TXN", "AMAT"),
    "QCOM": ("AVGO", "TXN", "AMD", "NVDA"),
    "MU": ("AMAT", "NVDA", "AMD", "INTC"),
    "TXN": ("QCOM", "AVGO", "INTC", "AMAT"),
    "AMAT": ("MU", "INTC", "TXN", "NVDA"),
    # --- finance (8) ---
    "JPM": ("BAC", "C", "WFC", "GS"),
    "BAC": ("JPM", "WFC", "C", "MS"),
    "C": ("JPM", "BAC", "WFC", "GS"),
    "GS": ("MS", "JPM", "C", "BAC"),
    "MS": ("GS", "JPM", "BAC", "C"),
    "WFC": ("BAC", "JPM", "C", "MS"),
    "V": ("MA", "JPM", "C", "BAC"),
    "MA": ("V", "JPM", "C", "BAC"),
    # --- health (8) ---
    "LLY": ("MRK", "ABBV", "AMGN", "JNJ"),
    "PFE": ("MRK", "JNJ", "ABBV", "GILD"),
    "JNJ": ("ABBV", "MRK", "PFE", "LLY"),
    "UNH": ("JNJ", "PFE", "ABBV", "MRK"),
    "ABBV": ("AMGN", "JNJ", "LLY", "GILD"),
    "MRK": ("PFE", "LLY", "JNJ", "ABBV"),
    "AMGN": ("GILD", "ABBV", "LLY", "MRK"),
    "GILD": ("AMGN", "ABBV", "PFE", "MRK"),
    # --- consumer (8) ---
    "WMT": ("COST", "TGT", "HD", "LOW"),
    "COST": ("WMT", "TGT", "HD", "LOW"),
    "TGT": ("WMT", "COST", "LOW", "NKE"),
    "HD": ("LOW", "WMT", "COST", "TGT"),
    "LOW": ("HD", "TGT", "WMT", "COST"),
    "MCD": ("SBUX", "WMT", "COST", "NKE"),
    "SBUX": ("MCD", "NKE", "TGT", "COST"),
    "NKE": ("SBUX", "TGT", "MCD", "COST"),
    # --- energy_industry (8) ---
    "XOM": ("CVX", "COP", "SLB", "CAT"),
    "CVX": ("XOM", "COP", "SLB", "CAT"),
    "COP": ("XOM", "CVX", "SLB", "DE"),
    "SLB": ("XOM", "CVX", "COP", "CAT"),
    "CAT": ("DE", "GE", "BA", "SLB"),
    "DE": ("CAT", "GE", "BA", "COP"),
    "GE": ("BA", "CAT", "DE", "SLB"),
    "BA": ("GE", "CAT", "DE", "XOM"),
}


def get_issuer_alias(symbol: str) -> str:
    """Return canonical anonymized alias such as `SEMI-Issuer-01`."""
    prof = ISSUER_PROFILES[symbol]
    raw_alias = str(prof["blind_alias"])  # e.g. SEMI-Firm-01
    return raw_alias.replace("-Firm-", "-Issuer-")


def get_issuer_descriptor(symbol: str) -> str:
    """Return generic business-model descriptor without brand or executive names."""
    return str(ISSUER_PROFILES[symbol]["generic_descriptor"])


def get_issuer_label(symbol: str) -> str:
    """Return `ALIAS (generic descriptor)` display string."""
    return f"{get_issuer_alias(symbol)} ({get_issuer_descriptor(symbol)})"


ISSUER_ALIASES: dict[str, str] = {sym: get_issuer_alias(sym) for sym in ISSUER_PROFILES}

# Map corporate names, brands, products, and executives -> anonymized replacement tokens.
_COMPANY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple Inc.", "Apple Inc", "Apple Computer", "Apple", "iPhone", "iPad", "MacBook", "AirPods", "Apple Watch", "App Store", "Tim Cook", "Luca Maestri", "Kevan Parekh", "Cupertino"),
    "MSFT": ("Microsoft Corporation", "Microsoft Corp.", "Microsoft Corp", "Microsoft", "Azure", "Copilot", "Windows", "Office 365", "Microsoft 365", "LinkedIn", "Xbox", "GitHub", "Satya Nadella", "Amy Hood", "Redmond"),
    "GOOGL": ("Alphabet Inc.", "Alphabet Inc", "Alphabet", "Google Cloud", "Google", "YouTube", "Waymo", "DeepMind", "Android", "Sundar Pichai", "Anat Ashkenazi", "Ruth Porat", "Mountain View"),
    "META": ("Meta Platforms, Inc.", "Meta Platforms Inc", "Meta Platforms", "Facebook", "Instagram", "WhatsApp", "Threads", "Reality Labs", "Mark Zuckerberg", "Zuckerberg", "Susan Li", "Menlo Park"),
    "AMZN": ("Amazon.com, Inc.", "Amazon.com Inc", "Amazon.com", "Amazon Web Services", "Amazon", "AWS", "Prime Video", "Andy Jassy", "Brian Olsavsky", "Jeff Bezos"),
    "NFLX": ("Netflix, Inc.", "Netflix Inc", "Netflix", "Ted Sarandos", "Greg Peters", "Reed Hastings", "Spencer Neumann"),
    "TSLA": ("Tesla, Inc.", "Tesla Inc", "Tesla Motors", "Tesla", "Cybertruck", "Model Y", "Model 3", "Megapack", "Powerwall", "Full Self-Driving", "Elon Musk", "Vaibhav Taneja"),
    "UBER": ("Uber Technologies, Inc.", "Uber Technologies Inc", "Uber Technologies", "Uber Eats", "Uber", "Dara Khosrowshahi", "Prashanth Mahendra-Rajah"),
    "NVDA": ("NVIDIA Corporation", "Nvidia Corp.", "Nvidia Corp", "NVIDIA", "Nvidia", "Blackwell", "Vera Rubin", "Hopper", "GeForce", "CUDA", "NVLink", "Jensen Huang", "Colette Kress", "Santa Clara"),
    "AMD": ("Advanced Micro Devices, Inc.", "Advanced Micro Devices Inc", "Advanced Micro Devices", "Instinct MI300", "Instinct MI325", "Instinct MI350", "Ryzen", "EPYC", "Lisa Su", "Jean Hu"),
    "AVGO": ("Broadcom Inc.", "Broadcom Inc", "Broadcom Corp", "Broadcom", "VMware", "Hock Tan", "Kirsten Spears"),
    "INTC": ("Intel Corporation", "Intel Corp.", "Intel Corp", "Intel Foundry", "Intel", "Xeon", "Core Ultra", "Gaudi", "Pat Gelsinger", "Lip-Bu Tan", "David Zinsner"),
    "QCOM": ("QUALCOMM Incorporated", "Qualcomm Inc.", "Qualcomm Inc", "Qualcomm", "Snapdragon", "Cristiano Amon", "Akash Palkhiwala"),
    "MU": ("Micron Technology, Inc.", "Micron Technology Inc", "Micron Technology", "Micron", "Sanjay Mehrotra", "Mark Murphy"),
    "TXN": ("Texas Instruments Incorporated", "Texas Instruments Inc", "Texas Instruments", "Haviv Ilan", "Rafael Lizardi"),
    "AMAT": ("Applied Materials, Inc.", "Applied Materials Inc", "Applied Materials", "Gary Dickerson", "Brice Hill"),
    "JPM": ("JPMorgan Chase & Co.", "JPMorgan Chase", "JP Morgan Chase", "J.P. Morgan", "JPMorgan", "JP Morgan", "Jamie Dimon", "Jeremy Barnum"),
    "BAC": ("Bank of America Corporation", "Bank of America Corp", "Bank of America", "BofA", "Merrill Lynch", "Brian Moynihan", "Alastair Borthwick"),
    "C": ("Citigroup Inc.", "Citigroup Inc", "Citigroup", "Citibank", "Citi", "Jane Fraser", "Mark Mason"),
    "GS": ("The Goldman Sachs Group, Inc.", "Goldman Sachs Group", "Goldman Sachs", "Goldman", "David Solomon", "Denis Coleman"),
    "MS": ("Morgan Stanley", "Ted Pick", "Sharon Yeshaya", "James Gorman"),
    "WFC": ("Wells Fargo & Company", "Wells Fargo & Co.", "Wells Fargo & Co", "Wells Fargo", "Charlie Scharf", "Mike Santomassimo"),
    "V": ("Visa Inc.", "Visa Inc", "Ryan McInerney", "Chris Suh"),
    "MA": ("Mastercard Incorporated", "Mastercard Inc.", "Mastercard Inc", "Mastercard", "MasterCard", "Michael Miebach", "Sachin Mehra"),
    "LLY": ("Eli Lilly and Company", "Eli Lilly & Co", "Eli Lilly", "Lilly", "Mounjaro", "Zepbound", "Trulicity", "Verzenio", "Kisunla", "David Ricks", "Dave Ricks", "Lucas Montarce"),
    "PFE": ("Pfizer Inc.", "Pfizer Inc", "Pfizer", "Comirnaty", "Paxlovid", "Eliquis", "Prevnar", "Seagen", "Albert Bourla", "Dave Denton"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "Darzalex", "Stelara", "Tremfya", "Abiomed", "Joaquin Duato", "Joe Wolk"),
    "UNH": ("UnitedHealth Group Incorporated", "UnitedHealth Group", "UnitedHealthcare", "UnitedHealth", "OptumRx", "OptumHealth", "Optum", "Andrew Witty", "Stephen Hemsley", "John Rex"),
    "ABBV": ("AbbVie Inc.", "AbbVie Inc", "AbbVie", "Humira", "Skyrizi", "Rinvoq", "Botox", "Rob Davis", "Robert Michael", "Scott Reents"),
    "MRK": ("Merck & Co., Inc.", "Merck & Co.", "Merck & Co", "Merck", "Keytruda", "Gardasil", "Winrevair", "Rob Davis", "Caroline Litchfield"),
    "AMGN": ("Amgen Inc.", "Amgen Inc", "Amgen", "MariTide", "Repatha", "Tezspire", "Horizon Therapeutics", "Robert Bradway", "Peter Griffith"),
    "GILD": ("Gilead Sciences, Inc.", "Gilead Sciences Inc", "Gilead Sciences", "Gilead", "Biktarvy", "Yeztugo", "Lenacapavir", "Trodelvy", "Daniel O'Day", "Andrew Dickinson"),
    "WMT": ("Walmart Inc.", "Walmart Inc", "Wal-Mart", "Walmart", "Sam's Club", "Doug McMillon", "John David Rainey"),
    "COST": ("Costco Wholesale Corporation", "Costco Wholesale", "Costco", "Kirkland Signature", "Ron Vachris", "Gary Millerchip"),
    "TGT": ("Target Corporation", "Target Corp.", "Target Corp", "Brian Cornell", "Jim Lee", "Michael Fiddelke"),
    "HD": ("The Home Depot, Inc.", "The Home Depot", "Home Depot", "Ted Decker", "Richard McPhail"),
    "LOW": ("Lowe's Companies, Inc.", "Lowe's Companies", "Lowe's", "Lowes", "Marvin Ellison", "Brandon Sink"),
    "MCD": ("McDonald's Corporation", "McDonald's Corp", "McDonald's", "McDonalds", "Chris Kempczinski", "Ian Borden"),
    "SBUX": ("Starbucks Corporation", "Starbucks Corp", "Starbucks", "Brian Niccol", "Laxman Narasimhan", "Rachel Ruggeri"),
    "NKE": ("NIKE, Inc.", "Nike, Inc.", "Nike Inc", "NIKE", "Nike", "Air Jordan", "Converse", "Elliott Hill", "John Donahoe", "Matthew Friend"),
    "XOM": ("Exxon Mobil Corporation", "Exxon Mobil Corp", "ExxonMobil", "Exxon Mobil", "Exxon", "Darren Woods", "Kathryn Mikells"),
    "CVX": ("Chevron Corporation", "Chevron Corp.", "Chevron Corp", "Chevron", "Hess Corp", "Mike Wirth", "Eimear Bonner"),
    "COP": ("ConocoPhillips", "Conoco Phillips", "Marathon Oil", "Ryan Lance", "Bill Bullock"),
    "SLB": ("SLB N.V.", "SLB NV", "Schlumberger Limited", "Schlumberger", "ChampionX", "Olivier Le Peuch", "Stephane Biguet"),
    "CAT": ("Caterpillar Inc.", "Caterpillar Inc", "Caterpillar", "Jim Umpleby", "Joe Creed", "Andrew Bonfield"),
    "DE": ("Deere & Company", "Deere & Co.", "Deere & Co", "John Deere", "Deere", "John May", "Josh Jepsen"),
    "GE": ("GE Aerospace", "General Electric Company", "General Electric", "GE Vernova", "Larry Culp", "Rahul Ghai"),
    "BA": ("The Boeing Company", "Boeing Co.", "Boeing Co", "Boeing", "737 MAX", "787 Dreamliner", "777X", "Kelly Ortberg", "Dave Calhoun", "Brian West"),
}

_ETF_REPLACEMENTS: dict[str, str] = {
    "SPY": "the US large-cap market benchmark",
    "QQQ": "the large-cap growth index benchmark",
    "XLK": "the technology sector ETF",
    "XLC": "the communications sector ETF",
    "XLF": "the financial sector ETF",
    "XLV": "the healthcare sector ETF",
    "XLY": "the consumer discretionary sector ETF",
    "XLE": "the energy sector ETF",
    "XLI": "the industrials sector ETF",
    "SOXX": "the semiconductor sector ETF",
    "SMH": "the semiconductor sector ETF",
    "IWM": "the small-cap factor ETF",
    "MTUM": "the momentum factor ETF",
    "VLUE": "the value factor ETF",
    "QUAL": "the quality factor ETF",
    "GOOG": get_issuer_alias("GOOGL"),
}

# Build case-insensitive phrase replacement table (longest phrases first).
_CI_REPLACEMENTS: list[tuple[str, str]] = []
for _sym, _terms in _COMPANY_SYNONYMS.items():
    _alias = get_issuer_alias(_sym)
    for _term in _terms:
        _CI_REPLACEMENTS.append((_term, _alias))
# Also include every entry from CASE_INSENSITIVE_FORBIDDEN_ENTITIES as defense-in-depth.
_KNOWN_CI_LOWER = {k.lower() for k, _ in _CI_REPLACEMENTS}
for _extra in CASE_INSENSITIVE_FORBIDDEN_ENTITIES:
    if _extra.lower() not in _KNOWN_CI_LOWER:
        if _extra.lower() in ("polymarket", "kalshi"):
            _CI_REPLACEMENTS.append((_extra, "regulated binary prediction exchange"))
        else:
            _CI_REPLACEMENTS.append((_extra, "Issuer-Entity"))

# Add Visa / Target single-word capitalized forms handled carefully + CI sorting
_CI_REPLACEMENTS.sort(key=lambda kv: len(kv[0]), reverse=True)
_CI_MAP_LOWER: dict[str, str] = {}
for _k, _v in _CI_REPLACEMENTS:
    _CI_MAP_LOWER.setdefault(_k.lower(), _v)

_CI_ENTITY_REGEX = re.compile(
    r"(?<![A-Za-z0-9-])(?:"
    + "|".join(re.escape(k) for k, _ in _CI_REPLACEMENTS)
    + r")(?![A-Za-z0-9-])",
    flags=re.IGNORECASE,
)

# Case-sensitive uppercase ticker replacements (48 stocks + ETFs).
# Exclude single-letter tickers right after 'Series ', 'Class ', 'Schedule ', 'Vitamin ', 'Type '.
_CS_TICKER_MAP: dict[str, str] = {sym: get_issuer_alias(sym) for sym in ISSUER_PROFILES}
_CS_TICKER_MAP.update(_ETF_REPLACEMENTS)
_CS_ALL_KEYS = sorted(set(_CS_TICKER_MAP.keys()) | set(CASE_SENSITIVE_TICKERS), key=len, reverse=True)
for _k in _CS_ALL_KEYS:
    _CS_TICKER_MAP.setdefault(_k, "Index-Benchmark")

_CS_TICKER_REGEX = re.compile(
    r"(?<![A-Za-z0-9_-])(?:" + "|".join(re.escape(k) for k in _CS_ALL_KEYS) + r")(?![A-Za-z0-9_-])"
)

# URL / domain scrubbers (e.g. apple.com, investor.nvidia.com)
_DOMAIN_REGEX = re.compile(
    r"https?://[^\s)\]>\"']+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    flags=re.IGNORECASE,
)

# Date & calendar regexes
_ISO_TIMESTAMP_RE = re.compile(
    r"\b(20\d{2}-\d{2}-\d{2})(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_SLASH_DATE_RE = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/20\d{2}\b")

_MONTH_PATTERN = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
)
_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*20\d{{2}}|\s+20\d{{2}})?\b",
    flags=re.IGNORECASE,
)
_DAY_MONTH_YEAR_RE = re.compile(
    rf"\b\d{{1,2}}\s+{_MONTH_PATTERN}(?:,?\s*20\d{{2}})?\b",
    flags=re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    rf"\b{_MONTH_PATTERN}\s+20\d{{2}}\b",
    flags=re.IGNORECASE,
)
_MONTH_STANDALONE_RE = re.compile(
    r"\b(?:January|February|March|April|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)\b",
    flags=re.IGNORECASE,
)
_FISCAL_YEAR_RE = re.compile(r"\b(?:FY\s*20\d{2}|FY\s*'\d{2}|FY\d{2}|CY20\d{2}|CY\d{2})\b", flags=re.IGNORECASE)
_QUARTER_YEAR_RE = re.compile(r"\b([1-4]Q|Q[1-4])\s*(?:FY)?\s*(?:20\d{2}|'\d{2}|\d{2})\b", flags=re.IGNORECASE)
_BARE_YEAR_RE = re.compile(r"\b(?:201[5-9]|202[0-9]|203[0-2])\b")


def relative_day_label(target_iso_date: str, cutoff_iso_date: str) -> str:
    """Convert `YYYY-MM-DD` relative to `cutoff_iso_date` into `Day T-k` (or `Day T+k`)."""
    try:
        d_target = date.fromisoformat(target_iso_date[:10])
        d_cut = date.fromisoformat(cutoff_iso_date[:10])
        delta = (d_target - d_cut).days
        if delta == 0:
            return "Day T-0 Cutoff"
        if delta < 0:
            return f"Day T-{abs(delta)}"
        return f"Day T+{delta}"
    except Exception:
        return "Prior Period"


def scrub_pit_text(
    text: str,
    *,
    cutoff_date: str | None = None,
    focal_symbol: str | None = None,
    is_kalshi_macro: bool = False,
) -> str:
    """Scrub corporate identities, tickers, executives, URLs, and calendar dates from text.

    - For equity tasks (`is_kalshi_macro=False`): replaces all 48 company names, brands,
      executives, and tickers with `SECTOR-Issuer-XX` aliases, and converts ISO/written
      calendar dates & years into relative `Day T-k` / `Current Fiscal Cycle` labels.
    - For Kalshi macro tasks (`is_kalshi_macro=True`): replaces exact month/year release
      labels and calendar dates with `Release Cycle M_t` so the model must reason from
      pre-release news + multi-strike orderbook quotes rather than memorizing historical prints.
    """
    if not text:
        return ""

    out = str(text)
    out = _DOMAIN_REGEX.sub("[time-portal-url]", out)

    if focal_symbol == "V":
        out = re.sub(r"\bVisa\b", get_issuer_alias("V"), out)
    if focal_symbol == "TGT":
        out = re.sub(r"\bTarget\b", get_issuer_alias("TGT"), out)

    # Always scrub capitalized 'Visa' when used as proper noun Payment network
    out = re.sub(r"\bVisa(?:'s)?\b", get_issuer_alias("V"), out)

    if not is_kalshi_macro:
        def _ci_repl(m: re.Match[str]) -> str:
            matched = m.group(0)
            return _CI_MAP_LOWER.get(matched.lower(), "Issuer-Entity")

        out = _CI_ENTITY_REGEX.sub(_ci_repl, out)

        def _cs_repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            return _CS_TICKER_MAP.get(tok, "Index-Benchmark")

        out = _CS_TICKER_REGEX.sub(_cs_repl, out)

    # Scrub ISO timestamps/dates using relative day offset when cutoff_date is provided
    def _iso_repl(m: re.Match[str]) -> str:
        d_part = m.group(1)
        if is_kalshi_macro:
            return "Release Cycle M_t"
        if cutoff_date:
            return relative_day_label(d_part, cutoff_date)
        return "Day T-k"

    out = _ISO_TIMESTAMP_RE.sub(_iso_repl, out)
    out = _SLASH_DATE_RE.sub("Release Cycle M_t" if is_kalshi_macro else "Prior Filing Date", out)

    if is_kalshi_macro:
        # Scrub Kalshi contract/event tickers like KXCPI-26NOV-T0.2 or KXU3-26OCT
        out = re.sub(r"\bKX[A-Z0-9._-]+\b", "MACRO_CONTRACT_SERIES", out)
        out = _QUARTER_YEAR_RE.sub("Release Cycle M_t", out)
        out = _MONTH_DAY_YEAR_RE.sub("Release Cycle M_t", out)
        out = _DAY_MONTH_YEAR_RE.sub("Release Cycle M_t", out)
        out = _MONTH_YEAR_RE.sub("Release Cycle M_t", out)
        out = _MONTH_STANDALONE_RE.sub("Cycle M_t", out)
        out = _FISCAL_YEAR_RE.sub("Cycle M_t", out)
        out = _BARE_YEAR_RE.sub("Cycle_Year", out)
    else:
        out = _QUARTER_YEAR_RE.sub(lambda m: f"{m.group(1).upper()} Fiscal Cycle", out)
        out = _MONTH_DAY_YEAR_RE.sub("Recent Pre-Cutoff Session", out)
        out = _DAY_MONTH_YEAR_RE.sub("Recent Pre-Cutoff Session", out)
        out = _MONTH_YEAR_RE.sub("Recent Fiscal Period", out)
        out = _FISCAL_YEAR_RE.sub("Current Fiscal Year", out)
        out = _BARE_YEAR_RE.sub("Current_Cycle", out)

    # Collapse excessive whitespace while preserving newlines
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def scan_equity_prompt_leaks(prompt_text: str) -> dict[str, Any]:
    """Audit a scrubbed equity prompt for any leaked ticker, company/CEO name, or calendar date."""
    leaked_entities: list[str] = []
    leaked_tickers: list[str] = []
    leaked_dates: list[str] = []

    for m in _CI_ENTITY_REGEX.finditer(prompt_text):
        val = m.group(0)
        if val not in leaked_entities:
            leaked_entities.append(val)

    for m in _CS_TICKER_REGEX.finditer(prompt_text):
        tok = m.group(0)
        if tok not in leaked_tickers:
            leaked_tickers.append(tok)

    for m in _ISO_TIMESTAMP_RE.finditer(prompt_text):
        d = m.group(0)
        if d not in leaked_dates:
            leaked_dates.append(d)

    for y in _BARE_YEAR_RE.findall(prompt_text):
        if y not in leaked_dates:
            leaked_dates.append(y)

    passed = not leaked_entities and not leaked_tickers and not leaked_dates
    return {
        "passed": passed,
        "leaked_entities": leaked_entities,
        "leaked_tickers": leaked_tickers,
        "leaked_dates": leaked_dates,
    }
