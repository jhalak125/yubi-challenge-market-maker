"""Deterministic continuous double-auction Limit Order Book (LOB)."""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass, field

from mm_engine.types import BookSnapshot, Fill, Order, OrderType, Side, TimeInForce


@dataclass(slots=True)
class _PriceLevel:
    orders: deque[Order] = field(default_factory=deque)
    total_qty: int = 0


class LimitOrderBook:
    """Price-time priority (FIFO) limit order book with integer tick levels.

    Bid prices are stored ascending so the best bid sits at the list tail (`[-1]`).
    Ask prices are stored descending so the best ask sits at the list tail (`[-1]`).
    """

    def __init__(self, prevent_self_trade: bool = True) -> None:
        self._prevent_self_trade = prevent_self_trade
        self._bids: dict[int, _PriceLevel] = {}
        self._asks: dict[int, _PriceLevel] = {}
        self._bid_prices: list[int] = []  # ascending; best bid at [-1]
        self._ask_prices: list[int] = []  # descending; best ask at [-1]
        self._orders: dict[int, Order] = {}
        self._next_order_id: int = 1
        self._next_trade_id: int = 1
        self._last_trade_ticks: int | None = None
        self._last_trade_size: int = 0
        self._last_trade_side: Side | None = None

    @property
    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask(self) -> int | None:
        return self._ask_prices[-1] if self._ask_prices else None

    @property
    def best_bid_size(self) -> int:
        if not self._bid_prices:
            return 0
        return self._bids[self._bid_prices[-1]].total_qty

    @property
    def best_ask_size(self) -> int:
        if not self._ask_prices:
            return 0
        return self._asks[self._ask_prices[-1]].total_qty

    @property
    def active_order_count(self) -> int:
        return len(self._orders)

    def snapshot(self, timestamp: int) -> BookSnapshot:
        return BookSnapshot(
            timestamp=timestamp,
            best_bid_ticks=self.best_bid,
            best_bid_size=self.best_bid_size,
            best_ask_ticks=self.best_ask,
            best_ask_size=self.best_ask_size,
            last_trade_ticks=self._last_trade_ticks,
            last_trade_size=self._last_trade_size,
            last_trade_side=self._last_trade_side,
        )

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        qty: int,
        price_ticks: int | None,
        timestamp: int,
        order_type: OrderType = OrderType.LIMIT,
        tif: TimeInForce = TimeInForce.GTC,
    ) -> tuple[int | None, list[Fill]]:
        """Submit an order and return `(order_id_if_resting, fills)`.

        Invalid quantities or crossing POST_ONLY orders are rejected cleanly with
        `(None, [])`.
        """
        if qty <= 0:
            return None, []
        if order_type is OrderType.LIMIT and (price_ticks is None or price_ticks <= 0):
            return None, []

        if tif is TimeInForce.POST_ONLY:
            if order_type is not OrderType.LIMIT or price_ticks is None:
                return None, []
            if side is Side.BUY and self.best_ask is not None and price_ticks >= self.best_ask:
                return None, []
            if side is Side.SELL and self.best_bid is not None and price_ticks <= self.best_bid:
                return None, []

        order_id = self._next_order_id
        self._next_order_id += 1

        effective_price = 0 if price_ticks is None else price_ticks
        order = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=effective_price,
            qty=qty,
            remaining_qty=qty,
            timestamp=timestamp,
            order_type=order_type,
            tif=tif,
        )

        fills = self._match(order, timestamp)

        if order.remaining_qty > 0 and order_type is OrderType.LIMIT and tif is not TimeInForce.IOC:
            self._rest_order(order)
            return order_id, fills

        return None, fills

    def cancel_order(self, order_id: int) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None or order.remaining_qty <= 0:
            return False

        book, prices = self._side_book(order.side)
        level = book.get(order.price_ticks)
        if level is not None:
            level.total_qty -= order.remaining_qty
            if level.total_qty <= 0:
                del book[order.price_ticks]
                self._remove_price(prices, order.price_ticks, order.side)
        order.remaining_qty = 0
        return True

    def cancel_agent_orders(self, agent_id: str, side: Side | None = None) -> int:
        to_cancel = [
            oid
            for oid, order in self._orders.items()
            if order.agent_id == agent_id and (side is None or order.side is side)
        ]
        for oid in to_cancel:
            self.cancel_order(oid)
        return len(to_cancel)

    def depth(self, side: Side, levels: int = 5) -> list[tuple[int, int]]:
        book, prices = self._side_book(side)
        out: list[tuple[int, int]] = []
        for price in reversed(prices[-levels:]):
            out.append((price, book[price].total_qty))
        return out

    def verify_invariants(self) -> None:
        """Assert strict structural and economic LOB invariants."""
        if self.best_bid is not None and self.best_ask is not None:
            if self.best_bid >= self.best_ask:
                raise AssertionError(
                    f"Crossed book invariant violated: best_bid={self.best_bid} >= best_ask={self.best_ask}"
                )

        if self._bid_prices != sorted(self._bid_prices):
            raise AssertionError("Bid price index out of ascending order")
        if self._ask_prices != sorted(self._ask_prices, reverse=True):
            raise AssertionError("Ask price index out of descending order")

        seen_orders: set[int] = set()
        for side, book, prices in (
            (Side.BUY, self._bids, self._bid_prices),
            (Side.SELL, self._asks, self._ask_prices),
        ):
            if len(book) != len(prices):
                raise AssertionError(f"Price index mismatch on {side.value}")
            for price in prices:
                level = book[price]
                if level.total_qty <= 0:
                    raise AssertionError(f"Empty price level retained at {price}")
                active_sum = 0
                for order in level.orders:
                    if order.remaining_qty > 0:
                        if order.order_id not in self._orders:
                            raise AssertionError(f"Resting order {order.order_id} missing from index")
                        active_sum += order.remaining_qty
                        seen_orders.add(order.order_id)
                if active_sum != level.total_qty:
                    raise AssertionError(
                        f"Level volume mismatch at {price}: {active_sum} != {level.total_qty}"
                    )

        if seen_orders != set(self._orders.keys()):
            raise AssertionError("Orphaned orders detected in _orders index")

    def _match(self, taker: Order, timestamp: int) -> list[Fill]:
        fills: list[Fill] = []
        opp_side = taker.side.opposite
        opp_book, opp_prices = self._side_book(opp_side)

        while taker.remaining_qty > 0 and opp_prices:
            best_opp_price = opp_prices[-1]
            if taker.order_type is OrderType.LIMIT:
                if taker.side is Side.BUY and taker.price_ticks < best_opp_price:
                    break
                if taker.side is Side.SELL and taker.price_ticks > best_opp_price:
                    break

            level = opp_book[best_opp_price]
            while taker.remaining_qty > 0 and level.orders:
                maker = level.orders[0]
                if maker.remaining_qty <= 0:
                    level.orders.popleft()
                    continue

                if self._prevent_self_trade and maker.agent_id == taker.agent_id:
                    level.orders.popleft()
                    level.total_qty -= maker.remaining_qty
                    maker.remaining_qty = 0
                    self._orders.pop(maker.order_id, None)
                    continue

                exec_qty = min(taker.remaining_qty, maker.remaining_qty)
                taker.remaining_qty -= exec_qty
                maker.remaining_qty -= exec_qty
                level.total_qty -= exec_qty

                trade_id = self._next_trade_id
                self._next_trade_id += 1
                fill = Fill(
                    trade_id=trade_id,
                    maker_order_id=maker.order_id,
                    taker_order_id=taker.order_id,
                    maker_id=maker.agent_id,
                    taker_id=taker.agent_id,
                    aggressor_side=taker.side,
                    price_ticks=best_opp_price,
                    qty=exec_qty,
                    timestamp=timestamp,
                )
                fills.append(fill)
                self._last_trade_ticks = best_opp_price
                self._last_trade_size = exec_qty
                self._last_trade_side = taker.side

                if maker.remaining_qty == 0:
                    level.orders.popleft()
                    self._orders.pop(maker.order_id, None)

            if level.total_qty <= 0:
                del opp_book[best_opp_price]
                opp_prices.pop()

        return fills

    def _rest_order(self, order: Order) -> None:
        book, prices = self._side_book(order.side)
        level = book.get(order.price_ticks)
        if level is None:
            level = _PriceLevel()
            book[order.price_ticks] = level
            self._insert_price(prices, order.price_ticks, order.side)
        level.orders.append(order)
        level.total_qty += order.remaining_qty
        self._orders[order.order_id] = order

    def _side_book(self, side: Side) -> tuple[dict[int, _PriceLevel], list[int]]:
        if side is Side.BUY:
            return self._bids, self._bid_prices
        return self._asks, self._ask_prices

    @staticmethod
    def _insert_price(prices: list[int], price: int, side: Side) -> None:
        if side is Side.BUY:
            bisect.insort(prices, price)
            return
        # _ask_prices is kept descending so best ask is at [-1].
        lo, hi = 0, len(prices)
        while lo < hi:
            mid = (lo + hi) // 2
            if prices[mid] > price:
                lo = mid + 1
            else:
                hi = mid
        prices.insert(lo, price)

    @staticmethod
    def _remove_price(prices: list[int], price: int, side: Side) -> None:
        if side is Side.BUY:
            idx = bisect.bisect_left(prices, price)
            if idx < len(prices) and prices[idx] == price:
                prices.pop(idx)
            return
        lo, hi = 0, len(prices)
        while lo < hi:
            mid = (lo + hi) // 2
            if prices[mid] > price:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(prices) and prices[lo] == price:
            prices.pop(lo)
