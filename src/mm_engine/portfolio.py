"""Exact integer cash/inventory ledger and post-fill markout attribution."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from mm_engine.types import Fill, Side

CASH_SCALE = 1_000_000  # 1 tick-lot = 1_000_000 sub-units (1e-6 precision; 0.01 bps exact)


@dataclass(slots=True)
class _PendingMarkout:
    timestamp: int
    side_sign: int
    price_ticks: int
    qty: int
    horizon_target: int


class AgentLedger:
    """Tracks position, exact cash conservation, drawdown, and markout PnL."""

    def __init__(
        self,
        agent_id: str,
        initial_cash_ticks: int,
        maker_fee_bps: float,
        taker_fee_bps: float,
        markout_horizons: tuple[int, ...] = (1, 5, 20),
    ) -> None:
        self.agent_id = agent_id
        self.initial_cash_ticks = initial_cash_ticks
        self._maker_fee_ppm = round(maker_fee_bps * 100)
        self._taker_fee_ppm = round(taker_fee_bps * 100)
        self._markout_horizons = markout_horizons

        self.cash_scaled: int = initial_cash_ticks * CASH_SCALE
        self.inventory: int = 0
        self.signed_cashflow_scaled: int = 0
        self.fees_paid_scaled: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.maker_volume: int = 0
        self.taker_volume: int = 0
        self.seen_trade_ids: set[int] = set()

        self.peak_equity_ticks: float = float(initial_cash_ticks)
        self.max_drawdown_ticks: float = 0.0
        self.max_drawdown_pct: float = 0.0
        self.equity_history: list[float] = []
        self.inventory_history: list[int] = []

        self._pending_markouts: dict[int, deque[_PendingMarkout]] = {
            h: deque() for h in markout_horizons
        }
        self._markout_sum: dict[int, float] = {h: 0.0 for h in markout_horizons}
        self._markout_qty: dict[int, int] = {h: 0 for h in markout_horizons}

    @property
    def total_volume(self) -> int:
        return self.maker_volume + self.taker_volume

    @property
    def total_fills(self) -> int:
        return self.maker_fills + self.taker_fills

    @property
    def cash_ticks(self) -> float:
        return self.cash_scaled / CASH_SCALE

    @property
    def fees_ticks(self) -> float:
        return self.fees_paid_scaled / CASH_SCALE

    def apply_fill(self, fill: Fill) -> None:
        is_maker = fill.maker_id == self.agent_id
        is_taker = fill.taker_id == self.agent_id
        if not (is_maker or is_taker):
            return
        if is_maker and is_taker:
            raise AssertionError(f"Self-trade detected on trade_id={fill.trade_id}")
        if fill.trade_id in self.seen_trade_ids:
            raise AssertionError(f"Duplicate fill detected: trade_id={fill.trade_id}")
        self.seen_trade_ids.add(fill.trade_id)

        if is_maker:
            agent_side = fill.aggressor_side.opposite
            fee_ppm = self._maker_fee_ppm
            self.maker_fills += 1
            self.maker_volume += fill.qty
        else:
            agent_side = fill.aggressor_side
            fee_ppm = self._taker_fee_ppm
            self.taker_fills += 1
            self.taker_volume += fill.qty

        notional_scaled = fill.price_ticks * fill.qty * CASH_SCALE
        fee_scaled = fill.price_ticks * fill.qty * fee_ppm

        signed_cash = -agent_side.sign * notional_scaled
        self.cash_scaled += signed_cash - fee_scaled
        self.signed_cashflow_scaled += signed_cash
        self.fees_paid_scaled += fee_scaled
        self.inventory += agent_side.sign * fill.qty

        if is_maker:
            for horizon in self._markout_horizons:
                self._pending_markouts[horizon].append(
                    _PendingMarkout(
                        timestamp=fill.timestamp,
                        side_sign=agent_side.sign,
                        price_ticks=fill.price_ticks,
                        qty=fill.qty,
                        horizon_target=fill.timestamp + horizon,
                    )
                )

    def mark_to_market(self, timestamp: int, mid_ticks: float) -> float:
        equity = self.cash_ticks + self.inventory * mid_ticks
        if equity > self.peak_equity_ticks:
            self.peak_equity_ticks = equity
        drawdown = self.peak_equity_ticks - equity
        if drawdown > self.max_drawdown_ticks:
            self.max_drawdown_ticks = drawdown
        if self.peak_equity_ticks > 0:
            dd_pct = drawdown / self.peak_equity_ticks
            if dd_pct > self.max_drawdown_pct:
                self.max_drawdown_pct = dd_pct

        self.equity_history.append(equity)
        self.inventory_history.append(self.inventory)

        for horizon, queue in self._pending_markouts.items():
            while queue and queue[0].horizon_target <= timestamp:
                item = queue.popleft()
                edge = item.side_sign * (mid_ticks - item.price_ticks) * item.qty
                self._markout_sum[horizon] += edge
                self._markout_qty[horizon] += item.qty

        return equity

    def net_pnl_ticks(self, mid_ticks: float) -> float:
        return (self.cash_ticks + self.inventory * mid_ticks) - self.initial_cash_ticks

    def average_markout_ticks(self, horizon: int) -> float:
        qty = self._markout_qty.get(horizon, 0)
        if qty <= 0:
            return 0.0
        return self._markout_sum[horizon] / qty

    def verify_conservation(self) -> None:
        expected = self.initial_cash_ticks * CASH_SCALE + self.signed_cashflow_scaled - self.fees_paid_scaled
        if self.cash_scaled != expected:
            raise AssertionError(
                f"Cash conservation violated for {self.agent_id}: {self.cash_scaled} != {expected}"
            )
