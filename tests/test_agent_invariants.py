"""Invariant and boundary-condition tests for AdaptiveToxicMM."""

from __future__ import annotations

import unittest

from mm_engine.agents import AdaptiveToxicMM, RiskLimits
from mm_engine.types import BookSnapshot, Side


class TestAgentInvariants(unittest.TestCase):
    def test_hard_inventory_bounds_clamp_exposure(self) -> None:
        limits = RiskLimits(max_inventory=20, max_order_size=5, min_spread_ticks=2)
        agent = AdaptiveToxicMM(limits=limits)
        snap = BookSnapshot(1, 9998, 10, 10002, 10, 10000, 2, Side.BUY)

        # Warm up estimators.
        agent.on_market_event(snap, [], inventory=0, drawdown_pct=0.0)

        q_max = agent.on_market_event(snap, [], inventory=20, drawdown_pct=0.0)
        self.assertEqual(q_max.bid_size, 0)
        self.assertIsNone(q_max.bid_price_ticks)

        q_near_max = agent.on_market_event(snap, [], inventory=18, drawdown_pct=0.0)
        self.assertLessEqual(q_near_max.bid_size, 2)

        q_min = agent.on_market_event(snap, [], inventory=-20, drawdown_pct=0.0)
        self.assertEqual(q_min.ask_size, 0)
        self.assertIsNone(q_min.ask_price_ticks)

    def test_drawdown_circuit_breaker_switches_to_liquidation_only(self) -> None:
        limits = RiskLimits(max_inventory=30, max_drawdown_pct=0.05)
        agent = AdaptiveToxicMM(limits=limits)
        snap = BookSnapshot(1, 9998, 10, 10002, 10, 10000, 1, Side.BUY)
        agent.on_market_event(snap, [], inventory=0, drawdown_pct=0.0)

        q_long = agent.on_market_event(snap, [], inventory=12, drawdown_pct=0.06)
        self.assertEqual(q_long.regime, "LIQUIDATION_ONLY")
        self.assertEqual(q_long.bid_size, 0)
        self.assertGreater(q_long.ask_size, 0)

        q_short = agent.on_market_event(snap, [], inventory=-12, drawdown_pct=0.06)
        self.assertEqual(q_short.regime, "LIQUIDATION_ONLY")
        self.assertEqual(q_short.ask_size, 0)
        self.assertGreater(q_short.bid_size, 0)

        q_flat = agent.on_market_event(snap, [], inventory=0, drawdown_pct=0.06)
        self.assertEqual(q_flat.bid_size, 0)
        self.assertEqual(q_flat.ask_size, 0)

    def test_degenerate_book_inputs_never_cross_or_crash(self) -> None:
        limits = RiskLimits(max_inventory=25, min_spread_ticks=2)
        agent = AdaptiveToxicMM(limits=limits)
        snapshots = [
            BookSnapshot(1, None, 0, None, 0, None, 0, None),
            BookSnapshot(2, None, 0, None, 0, 5, 1, Side.BUY),
            BookSnapshot(3, 1, 0, 2, 0, 1, 1, Side.SELL),
            BookSnapshot(4, 1000, 10000, 1001, 1, 1001, 50, Side.BUY),
            BookSnapshot(5, 200, 5, 202, 5, 201, 1, Side.SELL),
        ]
        for snap in snapshots:
            q = agent.on_market_event(snap, [], inventory=0, drawdown_pct=0.0)
            if q.bid_price_ticks is not None and q.ask_price_ticks is not None:
                self.assertGreater(q.bid_price_ticks, 0)
                self.assertLess(q.bid_price_ticks, q.ask_price_ticks)
                self.assertGreaterEqual(q.ask_price_ticks - q.bid_price_ticks, limits.min_spread_ticks)


if __name__ == "__main__":
    unittest.main()
