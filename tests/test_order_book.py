"""Unit and invariant tests for LimitOrderBook."""

from __future__ import annotations

import random
import unittest

from mm_engine.order_book import LimitOrderBook
from mm_engine.types import OrderType, Side, TimeInForce


class TestLimitOrderBook(unittest.TestCase):
    def test_fifo_price_time_priority_and_partial_fills(self) -> None:
        book = LimitOrderBook()
        oid1, f1 = book.submit_order("M1", Side.SELL, 5, 100, 1)
        oid2, f2 = book.submit_order("M2", Side.SELL, 7, 100, 2)
        oid3, f3 = book.submit_order("M3", Side.SELL, 4, 101, 3)
        self.assertIsNotNone(oid1)
        self.assertIsNotNone(oid2)
        self.assertIsNotNone(oid3)
        self.assertEqual(f1 + f2 + f3, [])
        self.assertEqual(book.best_ask, 100)
        self.assertEqual(book.best_ask_size, 12)

        resting_id, fills = book.submit_order("T1", Side.BUY, 8, 100, 4)
        self.assertIsNone(resting_id)
        self.assertEqual(len(fills), 2)
        self.assertEqual((fills[0].maker_id, fills[0].qty, fills[0].price_ticks), ("M1", 5, 100))
        self.assertEqual((fills[1].maker_id, fills[1].qty, fills[1].price_ticks), ("M2", 3, 100))
        self.assertEqual(book.best_ask, 100)
        self.assertEqual(book.best_ask_size, 4)
        book.verify_invariants()

    def test_post_only_rejects_crossing_orders(self) -> None:
        book = LimitOrderBook()
        book.submit_order("M1", Side.SELL, 5, 100, 1)
        oid, fills = book.submit_order("MM", Side.BUY, 3, 100, 2, OrderType.LIMIT, TimeInForce.POST_ONLY)
        self.assertIsNone(oid)
        self.assertEqual(fills, [])
        self.assertEqual(book.best_ask_size, 5)
        self.assertIsNone(book.best_bid)

        oid_ok, fills_ok = book.submit_order("MM", Side.BUY, 3, 99, 3, OrderType.LIMIT, TimeInForce.POST_ONLY)
        self.assertIsNotNone(oid_ok)
        self.assertEqual(fills_ok, [])
        self.assertEqual(book.best_bid, 99)
        book.verify_invariants()

    def test_ioc_never_rests_remainder(self) -> None:
        book = LimitOrderBook()
        book.submit_order("M1", Side.BUY, 4, 99, 1)
        oid, fills = book.submit_order("T1", Side.SELL, 10, 99, 2, OrderType.LIMIT, TimeInForce.IOC)
        self.assertIsNone(oid)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].qty, 4)
        self.assertIsNone(book.best_bid)
        self.assertIsNone(book.best_ask)
        self.assertEqual(book.active_order_count, 0)
        book.verify_invariants()

    def test_self_trade_prevention_cancels_resting_order(self) -> None:
        book = LimitOrderBook(prevent_self_trade=True)
        book.submit_order("MM", Side.SELL, 5, 100, 1)
        book.submit_order("OTHER", Side.SELL, 5, 101, 2)
        _, fills = book.submit_order("MM", Side.BUY, 6, 101, 3, OrderType.LIMIT, TimeInForce.IOC)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].maker_id, "OTHER")
        self.assertEqual(fills[0].price_ticks, 101)
        self.assertEqual(fills[0].qty, 5)
        book.verify_invariants()

    def test_randomized_order_stream_maintains_book_invariants(self) -> None:
        rng = random.Random(12345)
        book = LimitOrderBook(prevent_self_trade=True)
        live_ids: list[int] = []
        agents = ["A", "B", "C", "D"]

        for t in range(1, 2001):
            action = rng.random()
            if action < 0.25 and live_ids:
                idx = rng.randrange(len(live_ids))
                book.cancel_order(live_ids.pop(idx))
            elif action < 0.80:
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                px = 1000 + rng.randint(-15, 15)
                qty = rng.randint(1, 8)
                tif = rng.choice([TimeInForce.GTC, TimeInForce.IOC, TimeInForce.POST_ONLY])
                oid, _ = book.submit_order(rng.choice(agents), side, qty, px, t, OrderType.LIMIT, tif)
                if oid is not None:
                    live_ids.append(oid)
            else:
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                book.submit_order(rng.choice(agents), side, rng.randint(1, 5), None, t, OrderType.MARKET, TimeInForce.IOC)

            if t % 25 == 0:
                book.verify_invariants()
        book.verify_invariants()


if __name__ == "__main__":
    unittest.main()
