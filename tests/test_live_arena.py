"""Unit and Live Smoke Tests for EventAlpha-CL Live Prospective Arena & Time Portal Gateway."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

from event_alpha.live_arena import (
    BudgetExceededError,
    CutoffViolationError,
    EpochalTimePortalGateway,
    LiveArenaSettler,
    PostCutoffContentBlockedError,
    TRACK_A_FROZEN,
    TRACK_B0_COLDSTART,
    TRACK_B1_WARMSTART,
    build_orderbook_snapshot,
    classify_market_domain,
    compute_bernoulli_surprise_sigma,
    compute_brier_score,
    compute_canonical_forecast_sha256,
    compute_canonical_item_sha256,
    compute_dual_track_row_sha256,
    compute_log_loss,
    compute_merkle_root,
    fit_regularized_platt,
    get_live_cl_status,
    load_cohort_and_baselines,
    load_cohort_with_ai_forecasts,
    load_pre_cutoff_calibration_jsonl,
    parse_utc_timestamp,
    run_live_cl_cycle,
    simulate_orderbook_trade,
    simulate_simple_net_of_spread_trade,
    verify_ai_forecast_commitment,
    verify_dual_track_commitment,
    verify_manifest_integrity,
    walk_orderbook_usd,
)

REPO_ROOT = Path("/home/antigravity/event_alpha_bench")
FROZEN_COHORT_DIR = REPO_ROOT / "data" / "live_arena_2026_12_21"


class TestTimePortalGatewaySecurity(unittest.TestCase):
    """Tests hard point-in-time security invariants of EpochalTimePortalGateway."""

    def setUp(self) -> None:
        self.captured_calls: list[dict[str, Any]] = []
        self.dummy_key = "ek_unit_test_placeholder_secret_999"
        self.locked_cutoff = "2026-06-15T12:00:00Z"

    def _make_gateway(
        self,
        *,
        max_searches: int = 5,
        max_fetches: int = 5,
        strict_reject_override: bool = True,
        responder: Any = None,
    ) -> EpochalTimePortalGateway:
        def transport(
            url: str, headers: dict[str, str], payload: dict[str, Any]
        ) -> dict[str, Any]:
            self.captured_calls.append(
                {"url": url, "headers": dict(headers), "payload": copy.deepcopy(payload)}
            )
            if responder is not None:
                return responder(url, headers, payload)
            if url.endswith("/v1/time-portal/search"):
                return {
                    "as_of": self.locked_cutoff,
                    "request_id": "req-search-1",
                    "results": [
                        {
                            "title": "FOMC Minutes May 2026",
                            "url": "https://federalreserve.gov/fomc/minutes-202605.htm",
                            "snippet": "Participants noted inflation moderated.",
                            "published_at": "2026-05-22T18:00:00Z",
                            "domain": "federalreserve.gov",
                        }
                    ],
                }
            return {
                "as_of": self.locked_cutoff,
                "request_id": "req-fetch-1",
                "status": "success",
                "url": payload["url"],
                "title": "FOMC Minutes May 2026",
                "published_at": "2026-05-22T18:00:00Z",
                "content": "# FOMC Minutes\nInflation moderated in Q2.",
            }

        return EpochalTimePortalGateway(
            cutoff_utc=self.locked_cutoff,
            max_searches=max_searches,
            max_fetches=max_fetches,
            api_key=self.dummy_key,
            transport=transport,
            strict_reject_override=strict_reject_override,
        )

    def test_cutoff_lock_header_and_override_rejection(self) -> None:
        gw = self._make_gateway()
        res = gw.pit_web_search("FOMC rate decision", num_results=3)
        self.assertEqual(res["as_of"], self.locked_cutoff)
        self.assertEqual(len(self.captured_calls), 1)
        self.assertEqual(
            self.captured_calls[0]["headers"]["Accept-Datetime"], self.locked_cutoff
        )

        # Every attempted header/cutoff/key override must be rejected without calling upstream
        override_attempts = [
            {"Accept_Datetime": "2026-12-31T00:00:00Z"},
            {"accept_datetime": "2026-12-31T00:00:00Z"},
            {"as_of": "2026-12-31T00:00:00Z"},
            {"cutoff_utc": "2026-12-31T00:00:00Z"},
            {"headers": {"Accept-Datetime": "2026-12-31T00:00:00Z"}},
            {"api_key": "attacker_key"},
            {"published_after": "2026-06-15T12:00:00Z"},  # >= cutoff
            {"published_after": "2026-08-01T00:00:00Z"},  # > cutoff
            {"published_before": "2026-07-01T00:00:00Z"},  # > cutoff
        ]
        for bad_kwargs in override_attempts:
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(CutoffViolationError):
                    gw.pit_web_search("FOMC leak attempt", **bad_kwargs)

        # Upstream call count must still be 1 (all 9 attacks blocked pre-dispatch)
        self.assertEqual(len(self.captured_calls), 1)

        # Also test overwrite mode (strict_reject_override=False) guarantees locked header
        gw_overwrite = self._make_gateway(strict_reject_override=False)
        gw_overwrite.pit_web_search(
            "FOMC overwrite check",
            accept_datetime="2026-12-31T23:59:59Z",
            published_before="2026-12-31T23:59:59Z",
        )
        self.assertEqual(
            self.captured_calls[-1]["headers"]["Accept-Datetime"], self.locked_cutoff
        )
        self.assertEqual(
            gw_overwrite.query_audit_trace[-1].status, "overwritten_cutoff_override"
        )

    def test_api_key_secrecy_and_audit_immutability(self) -> None:
        gw = self._make_gateway()
        gw.pit_web_search("CPI release")
        with self.assertRaises(CutoffViolationError):
            gw.pit_web_fetch("https://example.com", api_key=self.dummy_key)

        self.assertNotIn(self.dummy_key, repr(gw))
        self.assertNotIn(self.dummy_key, str(gw))
        audit_json = json.dumps(gw.export_audit_report())
        self.assertNotIn(self.dummy_key, audit_json)
        self.assertFalse(hasattr(gw, "api_key"))

        # cutoff_utc property must be read-only
        with self.assertRaises(AttributeError):
            gw.cutoff_utc = "2027-01-01T00:00:00Z"  # type: ignore[misc]

        # Audit trace must be immutable tuple of frozen entries with valid hash chain
        trace = gw.query_audit_trace
        self.assertIsInstance(trace, tuple)
        self.assertEqual(len(trace), 2)
        with self.assertRaises(FrozenInstanceError):
            trace[0].status = "tampered"  # type: ignore[misc]
        self.assertTrue(gw.verify_audit_trace())

    def test_budget_enforcement_searches_and_fetches(self) -> None:
        gw = self._make_gateway(max_searches=2, max_fetches=1)

        gw.pit_web_search("query 1")
        self.assertEqual(gw.remaining_searches, 1)
        gw.pit_web_search("query 2")
        self.assertEqual(gw.remaining_searches, 0)

        with self.assertRaises(BudgetExceededError):
            gw.pit_web_search("query 3 over budget")

        gw.pit_web_fetch("https://federalreserve.gov/doc1")
        self.assertEqual(gw.remaining_fetches, 0)

        with self.assertRaises(BudgetExceededError):
            gw.pit_web_fetch("https://federalreserve.gov/doc2")

        statuses = [entry.status for entry in gw.query_audit_trace]
        self.assertEqual(
            statuses,
            [
                "ok",
                "ok",
                "rejected_budget_exceeded",
                "ok",
                "rejected_budget_exceeded",
            ],
        )
        self.assertTrue(gw.verify_audit_trace())

    def test_post_cutoff_result_filtering_and_fetch_blocking(self) -> None:
        def responder(
            url: str, headers: dict[str, str], payload: dict[str, Any]
        ) -> dict[str, Any]:
            if url.endswith("/v1/time-portal/search"):
                return {
                    "as_of": self.locked_cutoff,
                    "request_id": "req-mixed",
                    "results": [
                        {
                            "title": "Pre-cutoff valid article",
                            "url": "https://example.com/pre",
                            "snippet": "Valid historical snippet",
                            "published_at": "2026-06-15T11:59:59Z",
                        },
                        {
                            "title": "Leaked post-cutoff article",
                            "url": "https://example.com/leak",
                            "snippet": "Future leak!",
                            "published_at": "2026-06-15T12:00:01Z",
                        },
                        {
                            "title": "Same-day ambiguous date-only article",
                            "url": "https://example.com/date-only-same-day",
                            "snippet": "Could be 18:00Z on cutoff day",
                            "published_at": "2026-06-15",
                        },
                        {
                            "title": "Malformed date article",
                            "url": "https://example.com/bad-date",
                            "snippet": "Unparseable date",
                            "published_at": "not-a-timestamp",
                        },
                        {
                            "title": "Undated archival page",
                            "url": "https://example.com/undated",
                            "snippet": "Null published_at allowed per Epochal spec",
                            "published_at": None,
                        },
                    ],
                }
            return {
                "as_of": self.locked_cutoff,
                "request_id": "req-leaked-fetch",
                "status": "success",
                "url": payload["url"],
                "title": "Post-cutoff page",
                "published_at": "2026-06-16T09:00:00Z",
                "content": "SECRET FUTURE OUTCOME",
            }

        gw = self._make_gateway(responder=responder)
        search_out = gw.pit_web_search("macro release")
        returned_urls = [r["url"] for r in search_out["results"]]
        self.assertEqual(
            returned_urls,
            ["https://example.com/pre", "https://example.com/undated"],
        )
        self.assertEqual(search_out["filtered_post_cutoff_count"], 3)

        # Fetch with post-cutoff published_at must raise PostCutoffContentBlockedError
        with self.assertRaises(PostCutoffContentBlockedError):
            gw.pit_web_fetch("https://example.com/leak")
        self.assertEqual(
            gw.query_audit_trace[-1].status, "blocked_post_cutoff_result"
        )

    def test_mcp_jsonrpc_protocol_handler(self) -> None:
        gw = self._make_gateway(max_searches=2, max_fetches=2)

        init_resp = gw.handle_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        )
        self.assertEqual(
            init_resp["result"]["serverInfo"]["lockedCutoffUtc"], self.locked_cutoff
        )

        list_resp = gw.handle_mcp_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        tools = {t["name"]: t for t in list_resp["result"]["tools"]}
        self.assertEqual(set(tools.keys()), {"pit_web_search", "pit_web_fetch"})
        for schema in (
            tools["pit_web_search"]["inputSchema"],
            tools["pit_web_fetch"]["inputSchema"],
        ):
            self.assertFalse(schema["additionalProperties"])
            self.assertNotIn("Accept-Datetime", schema["properties"])
            self.assertNotIn("accept_datetime", schema["properties"])

        ok_call = gw.handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "pit_web_search",
                    "arguments": {"query": "US CPI May 2026", "num_results": 2},
                },
            }
        )
        self.assertFalse(ok_call["result"]["isError"])

        blocked_call = gw.handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "pit_web_search",
                    "arguments": {
                        "query": "US CPI leak",
                        "Accept-Datetime": "2026-12-31T00:00:00Z",
                    },
                },
            }
        )
        self.assertTrue(blocked_call["result"]["isError"])
        self.assertEqual(blocked_call["result"]["errorType"], "CutoffViolationError")


class TestOrderbookAndSettlementMath(unittest.TestCase):
    """Tests L2 orderbook sorting, VWAP walking, settlement parsing, and partial-cohort scoring."""

    def test_unsorted_clob_sorting_and_exact_vwap_walk(self) -> None:
        # Simulate Polymarket CLOB order: bids ascending (0.01..0.48), asks descending (0.99..0.50)
        raw_bids = [
            (0.01, 50_000.0),
            (0.45, 20_000.0),
            (0.48, 1_000.0),  # Best bid = 0.48 (NO ask = 0.52, NO capacity = $520)
        ]
        raw_asks = [
            (0.99, 40_000.0),
            (0.55, 25_000.0),  # 2nd ask = 0.55 ($13,750 capacity)
            (0.50, 1_000.0),  # Best ask = 0.50 ($500 capacity)
        ]
        snap = build_orderbook_snapshot(raw_bids, raw_asks, "2026-12-21T23:45:00Z")
        self.assertIsNotNone(snap)
        assert snap is not None

        self.assertAlmostEqual(snap["best_bid"], 0.48)
        self.assertAlmostEqual(snap["best_ask"], 0.50)
        self.assertAlmostEqual(snap["midpoint"], 0.49)
        self.assertAlmostEqual(snap["spread_bp"], 200.0)
        self.assertEqual(snap["top_5_bids"][0]["price"], 0.48)
        self.assertEqual(snap["top_5_asks"][0]["price"], 0.50)

        # $1,000 BUY YES: $500 @ 0.50 (1000 shares) + $500 @ 0.55 (909.090909 shares) = 1909.090909 shares
        # Exact VWAP = 1000 / (1000 + 500/0.55) = 11/21 = 0.5238095...
        v1k = snap["executable_vwap"]["1000"]
        self.assertAlmostEqual(v1k["buy_yes_vwap"], 11.0 / 21.0, places=5)
        self.assertAlmostEqual(v1k["buy_yes_fill_ratio"], 1.0)

        # $10,000 BUY YES walks deeper into 0.55 level -> higher VWAP than $1,000
        v10k = snap["executable_vwap"]["10000"]
        self.assertGreater(v10k["buy_yes_vwap"], v1k["buy_yes_vwap"])
        self.assertAlmostEqual(v10k["buy_yes_fill_ratio"], 1.0)

    def test_settlement_scoring_and_bias_free_partial_batch(self) -> None:
        snap_a = build_orderbook_snapshot(
            [(0.48, 30_000.0), (0.47, 30_000.0)],
            [(0.50, 1_000.0), (0.55, 30_000.0)],
            "2026-12-21T23:45:00Z",
        )
        snap_b = build_orderbook_snapshot(
            [(0.60, 30_000.0), (0.58, 30_000.0)],
            [(0.62, 30_000.0), (0.64, 30_000.0)],
            "2026-12-21T23:45:00Z",
        )
        assert snap_a is not None and snap_b is not None

        cohort = [
            {
                "venue": "polymarket",
                "market_id": "pm_resolved_yes",
                "domain": "fed_monetary_policy",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_a,  # midpoint = 0.49
            },
            {
                "venue": "kalshi",
                "market_id": "KX_RESOLVED_NO",
                "domain": "inflation_cpi",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_b,  # midpoint = 0.61, best_bid=0.60 (buy_no price = 0.40)
            },
            {
                "venue": "polymarket",
                "market_id": "pm_pending_uma",
                "domain": "gdp_macro",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_a,
            },
            {
                "venue": "kalshi",
                "market_id": "KX_VOIDED",
                "domain": "public_policy_tariffs",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_b,
            },
        ]

        mock_payloads = {
            ("polymarket", "pm_resolved_yes"): {
                "closed": True,
                "umaResolutionStatus": "resolved",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["1", "0"]',
            },
            ("kalshi", "KX_RESOLVED_NO"): {
                "market": {"status": "finalized", "result": "no"}
            },
            ("polymarket", "pm_pending_uma"): {
                "closed": True,
                "umaResolutionStatus": "proposed",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.98", "0.02"]',
            },
            ("kalshi", "KX_VOIDED"): {
                "market": {"status": "voided", "result": "void"}
            },
        }

        settler = LiveArenaSettler(
            fetcher=lambda venue, mid: mock_payloads[(venue, mid)]
        )
        forecasts = {
            "skilled_agent": {
                "polymarket:pm_resolved_yes": 0.75,  # > buy_yes VWAP -> BUY_YES (wins!)
                "kalshi:KX_RESOLVED_NO": 0.25,  # < best_bid 0.60 -> BUY_NO @ 0.40 (wins!)
                "polymarket:pm_pending_uma": 0.80,  # Pending -> capital locked, excluded from settled PnL/Brier
                "kalshi:KX_VOIDED": 0.90,  # Voided -> $0 PnL, excluded from Brier denominator
            },
            "market_implied": {
                "polymarket:pm_resolved_yes": 0.49,  # Inside [0.48, 0.50] spread -> HOLD ($0 PnL)
                "kalshi:KX_RESOLVED_NO": 0.61,  # Inside [0.60, 0.62] spread -> HOLD ($0 PnL)
                "polymarket:pm_pending_uma": 0.49,
                "kalshi:KX_VOIDED": 0.61,
            },
        }

        report = settler.settle_and_score(cohort, forecasts)
        self.assertEqual(report["cohort_status"], "PROVISIONAL_PARTIAL")
        self.assertFalse(report["is_final_complete"])
        self.assertEqual(report["counts"]["resolved_markets"], 2)
        self.assertEqual(report["counts"]["pending_markets"], 1)
        self.assertEqual(report["counts"]["voided_markets"], 1)
        self.assertAlmostEqual(report["counts"]["completion_rate"], 2.0 / 3.0, places=5)

        agent_rep = report["models"]["skilled_agent"]
        mid_rep = report["models"]["market_implied"]

        # Hand-check Brier score on the 2 resolved markets:
        # Agent: ((0.75 - 1)^2 + (0.25 - 0)^2) / 2 = (0.0625 + 0.0625) / 2 = 0.0625
        # Midpoint: ((0.49 - 1)^2 + (0.61 - 0)^2) / 2 = (0.2601 + 0.3721) / 2 = 0.3161
        expected_agent_brier = 0.0625
        expected_mid_brier = 0.3161
        expected_bss = 1.0 - (expected_agent_brier / expected_mid_brier)
        self.assertAlmostEqual(agent_rep["brier_score"], expected_agent_brier, places=6)
        self.assertAlmostEqual(
            agent_rep["matched_midpoint_brier_score"], expected_mid_brier, places=6
        )
        self.assertAlmostEqual(
            agent_rep["brier_skill_vs_midpoint"], expected_bss, places=5
        )
        self.assertAlmostEqual(mid_rep["brier_skill_vs_midpoint"], 0.0, places=6)

        # Hand-check $1,000 Orderbook-Walked Net PnL:
        # Market 1 (BUY_YES $1,000): 1909.090909 shares * 1.0 - $1,000 = +$909.09
        # Market 2 (BUY_NO $1,000 @ no_price = 1 - 0.60 = 0.40): 2500 shares * 1.0 - $1,000 = +$1,500.00
        # Total realized net PnL at $1,000 = $2,409.09; Pending Market 3 locks $1,000 separately!
        pnl_1k = agent_rep["orderbook_walked_pnl"]["1000"]
        self.assertAlmostEqual(pnl_1k["realized_net_pnl_usd"], 2409.09, places=2)
        self.assertAlmostEqual(pnl_1k["locked_pending_capital_usd"], 1000.00, places=2)

        # Market-implied baseline sits inside the bid-ask spread on all markets -> HOLD ($0 PnL)
        self.assertEqual(
            mid_rep["orderbook_walked_pnl"]["1000"]["realized_net_pnl_usd"], 0.0
        )
        self.assertEqual(mid_rep["orderbook_walked_pnl"]["1000"]["holds_count"], 4)


class TestFrozenProspectiveCohort20261221(unittest.TestCase):
    """Live smoke & cryptographic integrity verification of the 2026-12-21 frozen cohort."""

    def test_frozen_cohort_manifest_sha256_and_live_orderbooks(self) -> None:
        manifest_path = FROZEN_COHORT_DIR / "pre_registration_manifest.json"
        cohort_path = FROZEN_COHORT_DIR / "prospective_cohort_2026_12_21.jsonl"
        baselines_path = FROZEN_COHORT_DIR / "precommitted_baseline_forecasts.jsonl"

        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        self.assertTrue(cohort_path.is_file(), f"Missing {cohort_path}")
        self.assertTrue(baselines_path.is_file(), f"Missing {baselines_path}")

        # 1. Cryptographic verification of SHA-256 digests and Merkle root
        verification = verify_manifest_integrity(FROZEN_COHORT_DIR)
        self.assertTrue(verification["verified"])

        manifest = json.loads(manifest_path.read_text("utf-8"))
        items, baselines = load_cohort_and_baselines(FROZEN_COHORT_DIR)

        # 2. Strict count [25, 35] and authentic 2026-12-21 freeze timestamp
        self.assertGreaterEqual(len(items), 25)
        self.assertLessEqual(len(items), 35)
        self.assertEqual(len(items), manifest["market_count"])
        self.assertTrue(
            manifest["freeze_timestamp_utc"].startswith("2026-12-21T"),
            f"Expected 2026-12-21 UTC freeze timestamp, got {manifest['freeze_timestamp_utc']}",
        )

        # 3. Epochal Live Search call budget strictly <= 10
        epochal_meta = manifest["epochal_live_enrichment"]
        self.assertLessEqual(epochal_meta["api_calls_used"], 10)
        self.assertGreater(epochal_meta["enriched_markets_count"], 0)

        # 4. Validate every market's future cutoff, domain scope, and L2 orderbook
        min_cutoff_dt = parse_utc_timestamp("2026-12-22T00:00:00Z")
        valid_domains = {
            "fed_monetary_policy",
            "inflation_cpi",
            "gdp_macro",
            "corporate_earnings_ma_credit",
            "tech_ai_compute",
            "public_policy_tariffs",
        }

        for item in items:
            self.assertIn(item["venue"], ("polymarket", "kalshi"))
            self.assertIn(item["domain"], valid_domains)
            # Re-verify strict domain classifier rejects sports & crypto ticks
            self.assertIsNotNone(
                classify_market_domain(
                    item["question"],
                    str((item.get("venue_metadata") or {}).get("parent_event_title") or ""),
                ),
                f"Market failed scope check: {item['question']}",
            )
            sched_dt = parse_utc_timestamp(item["scheduled_end_utc"])
            self.assertGreater(
                sched_dt,
                min_cutoff_dt,
                f"Market {item['market_id']} resolves too early: {item['scheduled_end_utc']}",
            )

            ob = item["orderbook_snapshot"]
            self.assertGreater(len(ob["top_5_bids"]), 0)
            self.assertLessEqual(len(ob["top_5_bids"]), 5)
            self.assertGreater(len(ob["top_5_asks"]), 0)
            self.assertLessEqual(len(ob["top_5_asks"]), 5)

            # Verify bids sorted descending and asks sorted ascending
            bid_prices = [lvl["price"] for lvl in ob["top_5_bids"]]
            ask_prices = [lvl["price"] for lvl in ob["top_5_asks"]]
            self.assertEqual(bid_prices, sorted(bid_prices, reverse=True))
            self.assertEqual(ask_prices, sorted(ask_prices))
            self.assertLess(bid_prices[0], ask_prices[0])
            self.assertGreater(ob["spread_bp"], 0.0)

            for ticket in ("1000", "10000"):
                vw = ob["executable_vwap"][ticket]
                self.assertIsNotNone(vw["buy_yes_vwap"])
                self.assertIsNotNone(vw["buy_no_vwap"])
                self.assertGreaterEqual(vw["buy_yes_vwap"], ob["best_ask"] - 1e-6)

        # 5. Pre-committed baselines present for all items
        self.assertIn("market_implied", baselines)
        self.assertIn("shrinkage_baseline", baselines)
        self.assertEqual(len(baselines["market_implied"]), len(items))
        self.assertEqual(len(baselines["shrinkage_baseline"]), len(items))

        # 6. Tamper-detection test on copied cohort directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname in (
                "pre_registration_manifest.json",
                "prospective_cohort_2026_12_21.jsonl",
                "precommitted_baseline_forecasts.jsonl",
            ):
                (tmp_path / fname).write_bytes((FROZEN_COHORT_DIR / fname).read_bytes())

            # Mutate a single digit in the first JSONL record
            lines = (
                (tmp_path / "prospective_cohort_2026_12_21.jsonl")
                .read_text("utf-8")
                .splitlines()
            )
            tampered_first = json.loads(lines[0])
            tampered_first["volume_usd"] = round(tampered_first["volume_usd"] + 1.0, 2)
            lines[0] = json.dumps(tampered_first, ensure_ascii=False)
            (tmp_path / "prospective_cohort_2026_12_21.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_manifest_integrity(tmp_path)


class TestAIForecastsAndCommitment20261221(unittest.TestCase):
    """Tests cryptographic verification and settlement scoring for AI forecasts + short-cycle supplement."""

    def test_ai_forecast_commitment_verification_and_tamper_detection(self) -> None:
        verification = verify_ai_forecast_commitment(FROZEN_COHORT_DIR)
        self.assertTrue(verification["verified"])
        self.assertGreaterEqual(verification["short_cycle_supplement_count"], 15)
        self.assertLessEqual(verification["short_cycle_supplement_count"], 25)
        self.assertEqual(
            verification["total_forecasts"],
            32 + verification["short_cycle_supplement_count"],
        )

        # Load combined cohort (32 original + supplement) and verify aligned models
        items_all, models_all, commit_info = load_cohort_with_ai_forecasts(
            FROZEN_COHORT_DIR, include_supplement=True, include_ai_forecasts=True
        )
        self.assertTrue(commit_info["verified"])
        self.assertEqual(len(items_all), verification["total_forecasts"])
        for model_name in ("ai_forecast", "market_implied", "shrinkage_baseline"):
            self.assertIn(model_name, models_all)
            self.assertEqual(len(models_all[model_name]), len(items_all))
        for prob in models_all["ai_forecast"].values():
            self.assertGreaterEqual(prob, 0.01)
            self.assertLessEqual(prob, 0.99)

        # Verify original-only loading keeps exactly 32 items with all 3 models
        items_32, models_32, _ = load_cohort_with_ai_forecasts(
            FROZEN_COHORT_DIR, include_supplement=False, include_ai_forecasts=True
        )
        self.assertEqual(len(items_32), 32)
        self.assertEqual(len(models_32["ai_forecast"]), 32)

        # Tamper detection on ai_forecasts_2026_12_21.jsonl must raise ValueError
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname in (
                "ai_forecast_commitment.json",
                "ai_forecasts_2026_12_21.jsonl",
                "short_cycle_supplement_2026_12_21.jsonl",
            ):
                (tmp_path / fname).write_bytes((FROZEN_COHORT_DIR / fname).read_bytes())

            lines = (
                (tmp_path / "ai_forecasts_2026_12_21.jsonl")
                .read_text("utf-8")
                .splitlines()
            )
            tampered = json.loads(lines[0])
            tampered["p_yes_ai"] = round(min(0.99, tampered["p_yes_ai"] + 0.01), 4)
            tampered["forecast_sha256"] = compute_canonical_forecast_sha256(tampered)
            lines[0] = json.dumps(tampered, ensure_ascii=False)
            (tmp_path / "ai_forecasts_2026_12_21.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_ai_forecast_commitment(tmp_path)

    def test_ai_vs_baselines_brier_logloss_and_simple_net_of_spread_pnl(self) -> None:
        snap_yes = build_orderbook_snapshot(
            [(0.59, 5_000.0), (0.58, 5_000.0)],
            [(0.61, 5_000.0), (0.62, 5_000.0)],
            "2026-12-22T01:00:00Z",
        )  # mid = 0.60, ask = 0.61
        snap_no = build_orderbook_snapshot(
            [(0.49, 5_000.0), (0.48, 5_000.0)],
            [(0.51, 5_000.0), (0.52, 5_000.0)],
            "2026-12-22T01:00:00Z",
        )  # mid = 0.50, bid = 0.49 -> buy_no entry = 0.51
        snap_pass = build_orderbook_snapshot(
            [(0.39, 5_000.0), (0.38, 5_000.0)],
            [(0.41, 5_000.0), (0.42, 5_000.0)],
            "2026-12-22T01:00:00Z",
        )  # mid = 0.40
        assert snap_yes is not None and snap_no is not None and snap_pass is not None

        cohort = [
            {
                "venue": "polymarket",
                "market_id": "m_buy_yes",
                "domain": "tech_ai_compute",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_yes,
            },
            {
                "venue": "kalshi",
                "market_id": "M_BUY_NO",
                "domain": "inflation_cpi",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_no,
            },
            {
                "venue": "polymarket",
                "market_id": "m_pass",
                "domain": "fed_monetary_policy",
                "venue_metadata": {"taker_fee_bps": 0.0},
                "orderbook_snapshot": snap_pass,
            },
        ]
        mock_outcomes = {
            ("polymarket", "m_buy_yes"): {
                "closed": True,
                "umaResolutionStatus": "resolved",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["1", "0"]',
            },
            ("kalshi", "M_BUY_NO"): {
                "market": {"status": "finalized", "result": "no"}
            },
            ("polymarket", "m_pass"): {
                "closed": True,
                "umaResolutionStatus": "resolved",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0", "1"]',
            },
        }
        forecasts = {
            "ai_forecast": {
                "polymarket:m_buy_yes": 0.80,  # +20pp > 5pp -> BUY_YES @ 0.61 (wins)
                "kalshi:M_BUY_NO": 0.30,  # -20pp < -5pp -> BUY_NO @ 0.51 (wins)
                "polymarket:m_pass": 0.43,  # +3pp <= 5pp -> PASS
            },
            "market_implied": {
                "polymarket:m_buy_yes": 0.60,
                "kalshi:M_BUY_NO": 0.50,
                "polymarket:m_pass": 0.40,
            },
            "shrinkage_baseline": {
                "polymarket:m_buy_yes": 0.585,
                "kalshi:M_BUY_NO": 0.50,
                "polymarket:m_pass": 0.415,
            },
        }

        # Direct unit check of simple net-of-spread trade math
        t_yes = simulate_simple_net_of_spread_trade(
            snap_yes, 0.80, 1.0, resolution_state="resolved_yes"
        )
        self.assertEqual(t_yes["action"], "BUY_YES")
        self.assertAlmostEqual(t_yes["net_pnl_usd"], (1.0 / 0.61) - 1.0, places=5)

        settler = LiveArenaSettler(fetcher=lambda v, m: mock_outcomes[(v, m)])
        report = settler.settle_and_score(cohort, forecasts)
        self.assertEqual(report["cohort_status"], "FINAL_COMPLETE")

        ai_rep = report["models"]["ai_forecast"]
        mkt_rep = report["models"]["market_implied"]
        shr_rep = report["models"]["shrinkage_baseline"]

        # AI strictly beats both market_implied and shrinkage_baseline on Brier and log loss
        self.assertLess(ai_rep["brier_score"], mkt_rep["brier_score"])
        self.assertLess(ai_rep["brier_score"], shr_rep["brier_score"])
        self.assertLess(ai_rep["log_loss"], mkt_rep["log_loss"])
        self.assertGreater(ai_rep["brier_skill_vs_midpoint"], 0.0)

        # Simple net-of-spread PnL: AI takes 2 trades (1 PASS), earns (1/0.61 - 1) + (1/0.51 - 1)
        expected_ai_simple_pnl = ((1.0 / 0.61) - 1.0) + ((1.0 / 0.51) - 1.0)
        ai_spnl = ai_rep["simple_net_of_spread_pnl"]
        self.assertEqual(ai_spnl["resolved_trades_executed"], 2)
        self.assertEqual(ai_spnl["pass_count"], 1)
        self.assertAlmostEqual(
            ai_spnl["realized_net_pnl_usd"], expected_ai_simple_pnl, places=5
        )
        # Market implied and shrinkage baselines stay within 5pp -> 0 trades, $0 PnL
        self.assertEqual(mkt_rep["simple_net_of_spread_pnl"]["resolved_trades_executed"], 0)
        self.assertEqual(mkt_rep["simple_net_of_spread_pnl"]["realized_net_pnl_usd"], 0.0)
        self.assertEqual(shr_rep["simple_net_of_spread_pnl"]["resolved_trades_executed"], 0)


class TestDualTrackProspectiveLiveCLArena(unittest.TestCase):
    """Tests Wave-0 dual-track Merkle commitments and multi-wave continual learning arena cycles."""

    def _copy_arena_to_temp(self, tmp_path: Path) -> None:
        import shutil

        for item in FROZEN_COHORT_DIR.iterdir():
            dest = tmp_path / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)

    def test_wave0_dual_track_commitment_and_pre_cutoff_calibration_integrity(self) -> None:
        # 1. Verify pre-cutoff (<= 2026-12-20T23:59:59Z) settled Kalshi calibration file
        cal_path = FROZEN_COHORT_DIR / "pre_cutoff_settled_kalshi_calibration.jsonl"
        self.assertTrue(cal_path.is_file())
        cal_records = load_pre_cutoff_calibration_jsonl(cal_path)
        self.assertGreaterEqual(len(cal_records), 25)
        self.assertLessEqual(len(cal_records), 40)

        ceiling_dt = parse_utc_timestamp("2026-12-20T23:59:59Z")
        floor_dt = parse_utc_timestamp("2026-01-01T00:00:00Z")
        buckets_seen: set[str] = set()
        for rec in cal_records:
            close_dt = parse_utc_timestamp(rec["close_time_utc"])
            self.assertGreaterEqual(close_dt, floor_dt)
            self.assertLessEqual(close_dt, ceiling_dt)
            self.assertGreaterEqual(float(rec["lead_hours_before_close"]), 24.0)
            self.assertLess(float(rec["yes_bid"]), float(rec["yes_ask"]))
            self.assertIn(rec["outcome"], (0.0, 1.0))
            buckets_seen.add(rec["price_bucket"])
        self.assertEqual(
            buckets_seen, {"0.0-0.2", "0.2-0.5", "0.5-0.8", "0.8-1.0"}
        )

        # 2. Verify cryptographic Wave-0 dual-track commitment and parent Merkle chaining
        ver = verify_dual_track_commitment(FROZEN_COHORT_DIR)
        self.assertTrue(ver["verified"])
        self.assertEqual(ver["markets_count"], 55)
        self.assertEqual(ver["total_wave0_rows"], 165)

        commit = json.loads(
            (FROZEN_COHORT_DIR / "dual_track_commitment.json").read_text("utf-8")
        )
        self.assertTrue(
            commit["parent_commitments"]["ai_forecasts_merkle_root_sha256"].startswith(
                "3cf74d87"
            )
        )
        self.assertEqual(
            commit["merkle_roots"]["prev_merkle_root_sha256"],
            commit["parent_commitments"]["ai_forecasts_merkle_root_sha256"],
        )

        # 3. Verify causal control Delta_CL(t_0) == 0.0 (B0 vs A) and distinct Warm-Start (B1 vs A)
        status = get_live_cl_status(FROZEN_COHORT_DIR)
        self.assertTrue(status["wave0_causal_control_b0_vs_a"]["exact_zero_delta_cl_t0"])
        self.assertEqual(status["wave0_causal_control_b0_vs_a"]["delta_cl_t0_prob_l1"], 0.0)
        self.assertEqual(status["wave0_causal_control_b0_vs_a"]["action_changed_count"], 0)

        b1_diff = status["wave0_warmstart_b1_vs_frozen_a"]
        self.assertGreater(b1_diff["prob_changed_count"], 0)
        self.assertGreater(b1_diff["action_changed_count"], 0)

        # 4. Tamper detection on dual_track_wave0_forecasts.jsonl must raise ValueError
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            self._copy_arena_to_temp(tmp_path)

            f_path = tmp_path / "dual_track_wave0_forecasts.jsonl"
            lines = f_path.read_text("utf-8").splitlines()
            tampered = json.loads(lines[2])
            tampered["p_yes"] = round(min(0.99, float(tampered["p_yes"]) + 0.0123), 6)
            tampered["row_sha256"] = compute_dual_track_row_sha256(tampered)
            lines[2] = json.dumps(tampered, ensure_ascii=False)
            f_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_dual_track_commitment(tmp_path)

    def test_simulated_multi_wave_settlement_cl_updates_quarantine_and_merkle_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            self._copy_arena_to_temp(tmp_path)

            wave0_rows = [
                json.loads(line)
                for line in (tmp_path / "dual_track_wave0_forecasts.jsonl")
                .read_text("utf-8")
                .splitlines()
                if line.strip()
            ]
            wave0_track_a = {
                f"{r['venue']}:{r['market_id']}": r
                for r in wave0_rows
                if r["track_id"] == TRACK_A_FROZEN
            }
            self.assertEqual(len(wave0_track_a), 55)

            # Wave 1 mock outcomes:
            # - Two >2.5 sigma tail shocks to verify outlier_quarantine:
            #   1) polymarket:2264328 (p_yes = 0.02) resolving YES (1.0) -> z = 7.00 sigma > 2.5
            #   2) polymarket:7687065 (p_yes = 0.96) resolving NO  (0.0) -> z = 4.90 sigma > 2.5
            # - Six normal macro/short-cycle resolutions across inflation_cpi, indices & commodities
            wave1_outcomes: dict[tuple[str, str], float] = {
                ("polymarket", "2264328"): 1.0,  # >2.5 sigma shock (p=0.02 -> 1)
                ("polymarket", "7687065"): 0.0,  # >2.5 sigma shock (p=0.96 -> 0)
                ("kalshi", "KXNASDAQ100U-26DEC22H1600-T28099.99"): 0.0,  # BUY_YES loses net of 500bp spread
                ("polymarket", "7503886"): 1.0,
                ("kalshi", "KXPCECORE-26NOV-T0.2"): 1.0,  # BUY_YES wins
                ("kalshi", "KXGOLDW-26DEC2413-T3642.99"): 0.0,
                ("kalshi", "KXAAAGASW-26DEC28-3.3600"): 0.0,  # BUY_NO wins
                ("kalshi", "KXAAAGASW-26DEC28-3.3400"): 1.0,  # BUY_NO loses
            }
            self.assertGreater(compute_bernoulli_surprise_sigma(0.02, 1.0), 2.5)
            self.assertGreater(compute_bernoulli_surprise_sigma(0.96, 0.0), 2.5)

            active_outcomes: dict[tuple[str, str], float] = dict(wave1_outcomes)

            def _mock_fetcher(venue: str, market_id: str) -> dict[str, Any]:
                key = (venue, market_id)
                if key not in active_outcomes:
                    if venue == "polymarket":
                        return {"id": market_id, "closed": False}
                    return {"market": {"ticker": market_id, "status": "active"}}
                y = active_outcomes[key]
                if venue == "polymarket":
                    return {
                        "id": market_id,
                        "closed": True,
                        "umaResolutionStatus": "resolved",
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["1", "0"]' if y >= 0.5 else '["0", "1"]',
                    }
                return {
                    "market": {
                        "ticker": market_id,
                        "status": "settled",
                        "result": "yes" if y >= 0.5 else "no",
                    }
                }

            # Step A: --dry-check must compute paired metrics WITHOUT mutating ledgers or wave chain
            dry_rep = run_live_cl_cycle(
                tmp_path,
                dry_check=True,
                fetcher=_mock_fetcher,
                cycle_timestamp_utc="2026-12-29T06:00:00Z",
            )
            self.assertFalse(dry_rep["wave_transition_applied"])
            self.assertEqual(dry_rep["latest_wave_id"], "wave_0")
            self.assertEqual(dry_rep["counts"]["newly_resolved_markets"], 8)
            # At Wave 1 scoring (evaluating Wave-0 pre-commitments), B0 and A are causally identical!
            d_b0_w1 = dry_rep["paired_delta_cl"]["b0_coldstart_vs_a_frozen"]
            self.assertEqual(d_b0_w1["brier"]["delta_brier_cl_minus_frozen"], 0.0)
            self.assertEqual(
                d_b0_w1["executable_net_of_book_pnl"]["delta_unit_net_pnl_usd"], 0.0
            )

            # Mock discoverer adding 1 new short-horizon (<= 14d) macro market during Wave 1 -> Wave 2
            def _mock_discoverer(existing: set[str], now_dt: Any) -> list[dict[str, Any]]:
                if "kalshi:KXCPI-27JAN-SYNTH" in existing:
                    return []
                snap = build_orderbook_snapshot(
                    [(0.34, 2_500.0), (0.33, 2_500.0)],
                    [(0.36, 2_500.0), (0.37, 2_500.0)],
                    "2026-12-29T06:00:00Z",
                )
                assert snap is not None
                it: dict[str, Any] = {
                    "cohort_id": "next_wave_2026-12-29",
                    "item_index": 0,
                    "venue": "kalshi",
                    "market_id": "KXCPI-27JAN-SYNTH",
                    "domain": "inflation_cpi",
                    "question": "Will synthetic short-horizon Jan CPI flash print exceed 0.2%?",
                    "resolution_rules": "Official BLS CPI release rule.",
                    "resolution_source": "Kalshi CFTC Rules",
                    "scheduled_end_utc": "2027-01-09T13:30:00Z",
                    "frozen_at_utc": "2026-12-29T06:00:00Z",
                    "volume_usd": 15_000.0,
                    "volume_24h_usd": 4_000.0,
                    "liquidity_usd": 6_000.0,
                    "venue_metadata": {"taker_fee_bps": 0.0},
                    "orderbook_snapshot": snap,
                    "news_enriched": False,
                    "news_context_snippets": [],
                }
                it["item_sha256"] = compute_canonical_item_sha256(it)
                return [it]

            # Step B: Execute live Wave 0 -> Wave 1 transition
            w1_rep = run_live_cl_cycle(
                tmp_path,
                dry_check=False,
                discover_next_wave=True,
                fetcher=_mock_fetcher,
                next_wave_discoverer=_mock_discoverer,
                cycle_timestamp_utc="2026-12-29T06:00:00Z",
            )
            self.assertTrue(w1_rep["wave_transition_applied"])
            self.assertEqual(w1_rep["latest_wave_id"], "wave_1")
            self.assertEqual(w1_rep["new_wave_commitment"]["newly_settled_count"], 8)
            self.assertEqual(w1_rep["new_wave_commitment"]["newly_discovered_count"], 1)

            # Verify outlier quarantine isolated the 2 >2.5-sigma shocks and prevented slope distortion
            cold_w1 = json.loads(
                (tmp_path / "cl_ledgers" / "latest_coldstart_ledger.json").read_text(
                    "utf-8"
                )
            )
            self.assertEqual(cold_w1["waves_completed"], 1)
            self.assertEqual(cold_w1["outlier_quarantine"]["quarantined_count"], 2)
            q_keys = {
                ev["market_key"]
                for ev in cold_w1["outlier_quarantine"]["quarantined_events"]
            }
            self.assertEqual(q_keys, {"polymarket:2264328", "polymarket:7687065"})

            obs_keys = {
                o["market_key"]
                for o in cold_w1["world_calibration_module"]["observations"]
            }
            self.assertEqual(len(obs_keys), 6)
            self.assertTrue(q_keys.isdisjoint(obs_keys))

            # Compare quarantined Platt slope against unquarantined distortion
            unquarantined_pairs = [
                (float(o["p_pred"]), float(o["y_realized"]))
                for o in cold_w1["world_calibration_module"]["observations"]
            ] + [(0.02, 1.0), (0.96, 0.0)]
            distorted_slope, _ = fit_regularized_platt(
                unquarantined_pairs, lambda_slope=4.0, lambda_intercept=4.0
            )
            actual_slope = float(
                cold_w1["world_calibration_module"]["temperature_slope"]
            )
            self.assertGreater(actual_slope, distorted_slope + 0.15)
            self.assertNotEqual(actual_slope, 1.0)

            # Verify market_execution_module activated spread-aware execution and updated domain tau_domain
            mem_w1 = cold_w1["market_execution_module"]
            self.assertTrue(mem_w1["use_spread_aware_execution"])
            idx_tau = mem_w1["domains"]["financial_markets_indices"]["tau_domain"]
            # KXNASDAQ100U lost net of 500bp spread -> tau_domain tightened above 0.030 initial prior
            self.assertGreater(idx_tau, 0.030)

            # Verify Track A never mutated on ANY of the remaining 47 Wave-0 markets in wave_1_forecasts.jsonl
            w1_rows = [
                json.loads(line)
                for line in (tmp_path / "cl_ledgers" / "wave_1_forecasts.jsonl")
                .read_text("utf-8")
                .splitlines()
                if line.strip()
            ]
            for r in w1_rows:
                if r["track_id"] == TRACK_A_FROZEN:
                    mk = f"{r['venue']}:{r['market_id']}"
                    if mk in wave0_track_a:
                        self.assertEqual(r["p_yes"], wave0_track_a[mk]["p_yes"])
                        self.assertEqual(
                            r["recommended_side"],
                            wave0_track_a[mk]["recommended_side"],
                        )

            # Step C: Wave 1 -> Wave 2 transition (settle 6 more markets including the discovered market)
            active_outcomes.update(
                {
                    ("kalshi", "KXAAAGASM-26DEC31-3.400"): 0.0,
                    ("kalshi", "KXAAAGASM-26DEC31-3.30"): 1.0,
                    ("polymarket", "1426259"): 1.0,
                    ("polymarket", "2431414"): 1.0,
                    ("kalshi", "KXU3-26DEC-T4.1"): 0.0,
                    ("kalshi", "KXCPI-27JAN-SYNTH"): 0.0,
                }
            )
            w2_rep = run_live_cl_cycle(
                tmp_path,
                dry_check=False,
                discover_next_wave=False,
                fetcher=_mock_fetcher,
                cycle_timestamp_utc="2027-01-10T12:00:00Z",
            )
            self.assertTrue(w2_rep["wave_transition_applied"])
            self.assertEqual(w2_rep["latest_wave_id"], "wave_2")
            self.assertEqual(w2_rep["counts"]["resolved_markets"], 14)

            # Now B0 vs A paired Delta_CL(T) reflects genuine prospective post-Wave-1 divergence!
            d_b0_w2 = w2_rep["paired_delta_cl"]["b0_coldstart_vs_a_frozen"]
            self.assertEqual(d_b0_w2["resolved_paired_count"], 14)
            self.assertNotEqual(d_b0_w2["brier"]["delta_brier_cl_minus_frozen"], 0.0)
            self.assertIsNotNone(d_b0_w2["brier"]["paired_t_stat"])
            self.assertIsNotNone(d_b0_w2["brier"]["bootstrap_ci95"][0])

            # Verify Track A immutability still holds in wave_2_forecasts.jsonl
            w2_rows = [
                json.loads(line)
                for line in (tmp_path / "cl_ledgers" / "wave_2_forecasts.jsonl")
                .read_text("utf-8")
                .splitlines()
                if line.strip()
            ]
            for r in w2_rows:
                if r["track_id"] == TRACK_A_FROZEN:
                    mk = f"{r['venue']}:{r['market_id']}"
                    if mk in wave0_track_a:
                        self.assertEqual(r["p_yes"], wave0_track_a[mk]["p_yes"])
                        self.assertEqual(
                            r["recommended_side"],
                            wave0_track_a[mk]["recommended_side"],
                        )

            # Step D: End-to-end cryptographic verification of 3-wave Merkle chain (wave_0 -> wave_1 -> wave_2)
            chain_ver = verify_dual_track_commitment(tmp_path)
            self.assertTrue(chain_ver["verified"])
            self.assertEqual(chain_ver["waves_verified"], 3)
            self.assertEqual(chain_ver["latest_wave_id"], "wave_2")

            # Breaking prev_wave_merkle_root_sha256 in wave_commitment_chain.json must fail verification
            chain_path = tmp_path / "cl_ledgers" / "wave_commitment_chain.json"
            chain_doc = json.loads(chain_path.read_text("utf-8"))
            chain_doc["waves"][2]["prev_wave_merkle_root_sha256"] = "0" * 64
            chain_path.write_text(json.dumps(chain_doc, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_dual_track_commitment(tmp_path)


if __name__ == "__main__":
    unittest.main()
