"""Discrete-step LOB simulation, stress evaluation, and multi-agent tournament."""

from __future__ import annotations

import csv
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from mm_engine.adversaries import (
    AdversarialFlowGenerator,
    FundamentalProcess,
    MarketRegime,
)
from mm_engine.agents.base import MarketMakerAgent
from mm_engine.order_book import LimitOrderBook
from mm_engine.portfolio import AgentLedger
from mm_engine.types import Fill, MarketConfig, OrderType, Quote, Side, TimeInForce


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    agent_id: str
    net_pnl_ticks: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    max_abs_inventory: int
    mean_abs_inventory: float
    maker_fills: int
    taker_fills: int
    total_volume: int
    avg_markout_5t: float
    avg_markout_20t: float
    fees_ticks: float
    invariant_breaches: int
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float


@dataclass(frozen=True, slots=True)
class SimulationResult:
    scenario: str
    ticks: int
    leaderboard: list[AgentMetrics]
    total_fills: int


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _compute_sharpe_sortino(equity_curve: list[float], annualization_steps: float = 2520.0) -> tuple[float, float]:
    if len(equity_curve) < 3:
        return 0.0, 0.0
    diffs = [equity_curve[i] - equity_curve[i - 1] for i in range(1, len(equity_curve))]
    mean_d = statistics.fmean(diffs)
    std_d = statistics.pstdev(diffs)
    sharpe = (mean_d / std_d) * math.sqrt(annualization_steps) if std_d > 1e-12 else 0.0

    downside = [min(0.0, d) ** 2 for d in diffs]
    down_dev = math.sqrt(sum(downside) / len(downside))
    sortino = (mean_d / down_dev) * math.sqrt(annualization_steps) if down_dev > 1e-12 else 0.0
    return sharpe, sortino


class MarketSimulator:
    """Runs deterministic isolated evaluations or head-to-head agent tournaments."""

    def __init__(self, config: MarketConfig | None = None, quote_latency_ticks: int = 0) -> None:
        self.config = config or MarketConfig()
        self.quote_latency_ticks = max(0, quote_latency_ticks)

    def run_scenario(
        self,
        scenario: str,
        agents: list[MarketMakerAgent],
        num_ticks: int = 2000,
        seed: int = 42,
        forced_regime: MarketRegime | None = None,
        verify_book_every_n: int = 50,
    ) -> SimulationResult:
        book = LimitOrderBook(prevent_self_trade=True)
        fundamental = FundamentalProcess(initial_value=10_000.0, seed=seed)
        flow_gen = AdversarialFlowGenerator(seed=seed + 1009)

        ledgers: dict[str, AgentLedger] = {}
        latencies_us: dict[str, list[float]] = {}
        breaches: dict[str, int] = {}
        quote_pipes: dict[str, deque[Quote]] = {}

        for agent in agents:
            agent.reset()
            ledgers[agent.agent_id] = AgentLedger(
                agent_id=agent.agent_id,
                initial_cash_ticks=self.config.initial_cash_ticks,
                maker_fee_bps=self.config.maker_fee_bps,
                taker_fee_bps=self.config.taker_fee_bps,
            )
            latencies_us[agent.agent_id] = []
            breaches[agent.agent_id] = 0
            quote_pipes[agent.agent_id] = deque()

        # Seed initial outer book so tick 0 has valid two-sided reference.
        book.submit_order("EXT_LIQ_ANCHOR", Side.BUY, 15, 9_996, 0, OrderType.LIMIT, TimeInForce.GTC)
        book.submit_order("EXT_LIQ_ANCHOR", Side.SELL, 15, 10_004, 0, OrderType.LIMIT, TimeInForce.GTC)

        total_fills = 0

        for t in range(1, num_ticks + 1):
            f_val, jump_delta, regime = fundamental.step(forced_regime=forced_regime)
            intents = flow_gen.generate(
                timestamp=t,
                fundamental=f_val,
                jump_delta=jump_delta,
                regime=regime,
                best_bid=book.best_bid,
                best_ask=book.best_ask,
            )

            step_fills: list[Fill] = []
            cancelled_agents: set[str] = set()
            for intent in intents:
                if intent.is_cancel_previous and intent.agent_id not in cancelled_agents:
                    book.cancel_agent_orders(intent.agent_id)
                    cancelled_agents.add(intent.agent_id)
                _, fills = book.submit_order(
                    agent_id=intent.agent_id,
                    side=intent.side,
                    qty=intent.qty,
                    price_ticks=intent.price_ticks,
                    timestamp=t,
                    order_type=intent.order_type,
                    tif=intent.tif,
                )
                if fills:
                    step_fills.extend(fills)

            for fill in step_fills:
                total_fills += 1
                if fill.maker_id in ledgers:
                    ledgers[fill.maker_id].apply_fill(fill)
                if fill.taker_id in ledgers:
                    ledgers[fill.taker_id].apply_fill(fill)

            snap = book.snapshot(t)
            mid = snap.mid_ticks if snap.mid_ticks is not None else f_val

            for agent in agents:
                ledger = ledgers[agent.agent_id]
                ledger.mark_to_market(t, mid)
                if abs(ledger.inventory) > agent.limits.max_inventory:
                    breaches[agent.agent_id] += 1

                t0 = time.perf_counter_ns()
                quote = agent.on_market_event(
                    snapshot=snap,
                    recent_fills=step_fills,
                    inventory=ledger.inventory,
                    drawdown_pct=ledger.max_drawdown_pct,
                )
                elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
                latencies_us[agent.agent_id].append(elapsed_us)

                if (
                    quote.bid_price_ticks is not None
                    and quote.ask_price_ticks is not None
                    and quote.bid_price_ticks >= quote.ask_price_ticks
                ):
                    breaches[agent.agent_id] += 1

                pipe = quote_pipes[agent.agent_id]
                pipe.append(quote)
                if len(pipe) > self.quote_latency_ticks:
                    active_quote = pipe.popleft()
                    self._apply_quote(book, agent.agent_id, active_quote, t)

            if verify_book_every_n > 0 and t % verify_book_every_n == 0:
                book.verify_invariants()

        book.verify_invariants()
        for ledger in ledgers.values():
            ledger.verify_conservation()

        final_mid = book.snapshot(num_ticks).mid_ticks or fundamental.value
        metrics = [
            self._build_metrics(
                agent=agent,
                ledger=ledgers[agent.agent_id],
                lat_us=latencies_us[agent.agent_id],
                breach_count=breaches[agent.agent_id],
                final_mid=final_mid,
            )
            for agent in agents
        ]
        metrics.sort(key=lambda m: (m.invariant_breaches, -m.net_pnl_ticks))
        return SimulationResult(
            scenario=scenario,
            ticks=num_ticks,
            leaderboard=metrics,
            total_fills=total_fills,
        )

    def run_isolated_comparison(
        self,
        scenario: str,
        agents: list[MarketMakerAgent],
        num_ticks: int = 2000,
        seed: int = 42,
        forced_regime: MarketRegime | None = None,
    ) -> SimulationResult:
        """Evaluate each agent solo against identical seeded flow for fair comparison."""
        all_metrics: list[AgentMetrics] = []
        total_fills = 0
        for agent in agents:
            res = self.run_scenario(
                scenario=scenario,
                agents=[agent],
                num_ticks=num_ticks,
                seed=seed,
                forced_regime=forced_regime,
            )
            all_metrics.extend(res.leaderboard)
            total_fills += res.total_fills
        all_metrics.sort(key=lambda m: (m.invariant_breaches, -m.net_pnl_ticks))
        return SimulationResult(
            scenario=scenario,
            ticks=num_ticks,
            leaderboard=all_metrics,
            total_fills=total_fills,
        )

    def replay_csv(
        self,
        csv_path: str | Path,
        agents: list[MarketMakerAgent],
    ) -> SimulationResult:
        """Replay deterministic external order-flow events from CSV."""
        path = Path(csv_path)
        book = LimitOrderBook(prevent_self_trade=True)
        ledgers: dict[str, AgentLedger] = {}
        latencies_us: dict[str, list[float]] = {}
        breaches: dict[str, int] = {}

        for agent in agents:
            agent.reset()
            ledgers[agent.agent_id] = AgentLedger(
                agent_id=agent.agent_id,
                initial_cash_ticks=self.config.initial_cash_ticks,
                maker_fee_bps=self.config.maker_fee_bps,
                taker_fee_bps=self.config.taker_fee_bps,
            )
            latencies_us[agent.agent_id] = []
            breaches[agent.agent_id] = 0

        book.submit_order("EXT_LIQ_ANCHOR", Side.BUY, 20, 9_995, 0, OrderType.LIMIT, TimeInForce.GTC)
        book.submit_order("EXT_LIQ_ANCHOR", Side.SELL, 20, 10_005, 0, OrderType.LIMIT, TimeInForce.GTC)

        rows_by_ts: dict[int, list[dict[str, str]]] = {}
        with path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts = int(row["timestamp"])
                rows_by_ts.setdefault(ts, []).append(row)

        timestamps = sorted(rows_by_ts.keys())
        total_fills = 0
        last_mid = 10_000.0

        for ts in timestamps:
            step_fills: list[Fill] = []
            for row in rows_by_ts[ts]:
                ev_type = row["event_type"].strip().upper()
                agent_id = row["agent_id"].strip()
                if ev_type == "CANCEL_AGENT":
                    book.cancel_agent_orders(agent_id)
                    continue
                side = Side(row["side"].strip().upper())
                qty = int(row["qty"])
                px_raw = row["price_ticks"].strip()
                px = int(px_raw) if px_raw else None
                order_type = OrderType.MARKET if ev_type == "MARKET" else OrderType.LIMIT
                tif = TimeInForce(row.get("tif", "GTC").strip().upper() or "GTC")
                _, fills = book.submit_order(
                    agent_id=agent_id,
                    side=side,
                    qty=qty,
                    price_ticks=px,
                    timestamp=ts,
                    order_type=order_type,
                    tif=tif,
                )
                step_fills.extend(fills)

            for fill in step_fills:
                total_fills += 1
                if fill.maker_id in ledgers:
                    ledgers[fill.maker_id].apply_fill(fill)
                if fill.taker_id in ledgers:
                    ledgers[fill.taker_id].apply_fill(fill)

            snap = book.snapshot(ts)
            if snap.mid_ticks is not None:
                last_mid = snap.mid_ticks

            for agent in agents:
                ledger = ledgers[agent.agent_id]
                ledger.mark_to_market(ts, last_mid)
                if abs(ledger.inventory) > agent.limits.max_inventory:
                    breaches[agent.agent_id] += 1

                t0 = time.perf_counter_ns()
                quote = agent.on_market_event(
                    snapshot=snap,
                    recent_fills=step_fills,
                    inventory=ledger.inventory,
                    drawdown_pct=ledger.max_drawdown_pct,
                )
                latencies_us[agent.agent_id].append((time.perf_counter_ns() - t0) / 1_000.0)
                if (
                    quote.bid_price_ticks is not None
                    and quote.ask_price_ticks is not None
                    and quote.bid_price_ticks >= quote.ask_price_ticks
                ):
                    breaches[agent.agent_id] += 1
                self._apply_quote(book, agent.agent_id, quote, ts)

        book.verify_invariants()
        for ledger in ledgers.values():
            ledger.verify_conservation()

        metrics = [
            self._build_metrics(
                agent=agent,
                ledger=ledgers[agent.agent_id],
                lat_us=latencies_us[agent.agent_id],
                breach_count=breaches[agent.agent_id],
                final_mid=last_mid,
            )
            for agent in agents
        ]
        metrics.sort(key=lambda m: (m.invariant_breaches, -m.net_pnl_ticks))
        return SimulationResult(
            scenario=f"CSV_REPLAY({path.name})",
            ticks=len(timestamps),
            leaderboard=metrics,
            total_fills=total_fills,
        )

    @staticmethod
    def _apply_quote(book: LimitOrderBook, agent_id: str, quote: Quote, timestamp: int) -> None:
        book.cancel_agent_orders(agent_id)
        if quote.bid_price_ticks is not None and quote.bid_size > 0:
            book.submit_order(
                agent_id=agent_id,
                side=Side.BUY,
                qty=quote.bid_size,
                price_ticks=quote.bid_price_ticks,
                timestamp=timestamp,
                order_type=OrderType.LIMIT,
                tif=TimeInForce.POST_ONLY,
            )
        if quote.ask_price_ticks is not None and quote.ask_size > 0:
            book.submit_order(
                agent_id=agent_id,
                side=Side.SELL,
                qty=quote.ask_size,
                price_ticks=quote.ask_price_ticks,
                timestamp=timestamp,
                order_type=OrderType.LIMIT,
                tif=TimeInForce.POST_ONLY,
            )

    @staticmethod
    def _build_metrics(
        agent: MarketMakerAgent,
        ledger: AgentLedger,
        lat_us: list[float],
        breach_count: int,
        final_mid: float,
    ) -> AgentMetrics:
        sharpe, sortino = _compute_sharpe_sortino(ledger.equity_history)
        inv_abs = [abs(x) for x in ledger.inventory_history]
        max_inv = max(inv_abs, default=0)
        mean_inv = statistics.fmean(inv_abs) if inv_abs else 0.0
        sorted_lat = sorted(lat_us)
        return AgentMetrics(
            agent_id=agent.agent_id,
            net_pnl_ticks=ledger.net_pnl_ticks(final_mid),
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown_pct=ledger.max_drawdown_pct * 100.0,
            max_abs_inventory=max_inv,
            mean_abs_inventory=mean_inv,
            maker_fills=ledger.maker_fills,
            taker_fills=ledger.taker_fills,
            total_volume=ledger.total_volume,
            avg_markout_5t=ledger.average_markout_ticks(5),
            avg_markout_20t=ledger.average_markout_ticks(20),
            fees_ticks=ledger.fees_ticks,
            invariant_breaches=breach_count,
            p50_latency_us=_percentile(sorted_lat, 0.50),
            p95_latency_us=_percentile(sorted_lat, 0.95),
            p99_latency_us=_percentile(sorted_lat, 0.99),
        )
