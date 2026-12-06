"""Tests for exact integer cash conservation, double-fill rejection, and markout PnL."""

from __future__ import annotations

import random
import unittest

from mm_engine.portfolio import AgentLedger
from mm_engine.types import Fill, Side


class TestPortfolioInvariants(unittest.TestCase):
    def test_exact_cash_conservation_across_random_fills(self) -> None:
        rng = random.Random(99)
        ledger = AgentLedger(
            agent_id="MM",
            initial_cash_ticks=500_000,
            maker_fee_bps=-0.5,
            taker_fee_bps=2.0,
        )
        for tid in range(1, 501):
            is_maker = rng.random() < 0.85
            agg_side = Side.BUY if rng.random() < 0.5 else Side.SELL
            fill = Fill(
                trade_id=tid,
                maker_order_id=tid * 2,
                taker_order_id=tid * 2 + 1,
                maker_id="MM" if is_maker else "EXT",
                taker_id="EXT" if is_maker else "MM",
                aggressor_side=agg_side,
                price_ticks=10_000 + rng.randint(-50, 50),
                qty=rng.randint(1, 10),
                timestamp=tid,
            )
            ledger.apply_fill(fill)
            ledger.mark_to_market(tid, 10_000.0)
            ledger.verify_conservation()

    def test_duplicate_trade_id_and_self_trade_raise(self) -> None:
        ledger = AgentLedger("MM", 100_000, -0.5, 2.0)
        fill = Fill(1, 10, 11, "MM", "TAKER", Side.BUY, 10_000, 2, 1)
        ledger.apply_fill(fill)
        with self.assertRaises(AssertionError):
            ledger.apply_fill(fill)

        self_fill = Fill(2, 12, 13, "MM", "MM", Side.BUY, 10_000, 1, 2)
        with self.assertRaises(AssertionError):
            ledger.apply_fill(self_fill)

    def test_markout_attribution_measures_adverse_selection(self) -> None:
        ledger = AgentLedger("MM", 100_000, 0.0, 0.0, markout_horizons=(5,))
        # MM sells at 10000 (aggressor is BUY) and price jumps to 10006 -> -6 ticks markout.
        fill = Fill(1, 1, 2, "MM", "SNIPER", Side.BUY, 10_000, 3, timestamp=10)
        ledger.apply_fill(fill)
        for ts in range(11, 16):
            ledger.mark_to_market(ts, 10_006.0)
        self.assertAlmostEqual(ledger.average_markout_ticks(5), -6.0, places=6)


if __name__ == "__main__":
    unittest.main()
