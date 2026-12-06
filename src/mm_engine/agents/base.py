"""Base abstractions, risk limits, and quote-invariant enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from mm_engine.types import BookSnapshot, Fill, Quote


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Hard non-negotiable operational risk boundaries for a market maker."""

    max_inventory: int = 40
    max_order_size: int = 5
    min_spread_ticks: int = 2
    max_spread_ticks: int = 80
    max_drawdown_pct: float = 0.08
    toxicity_halt_threshold: float = 0.78


def sanitize_quote(
    bid_ticks: int | None,
    bid_size: int,
    ask_ticks: int | None,
    ask_size: int,
    inventory: int,
    limits: RiskLimits,
    regime: str = "NORMAL",
) -> Quote:
    """Enforce hard inventory, size, positivity, and non-crossing invariants."""
    safe_bid_size = max(0, min(bid_size, limits.max_order_size))
    safe_ask_size = max(0, min(ask_size, limits.max_order_size))

    # Hard inventory boundary clamps: zero passive exposure on breaching side.
    if inventory >= limits.max_inventory:
        safe_bid_size = 0
    elif inventory + safe_bid_size > limits.max_inventory:
        safe_bid_size = max(0, limits.max_inventory - inventory)

    if inventory <= -limits.max_inventory:
        safe_ask_size = 0
    elif inventory - safe_ask_size < -limits.max_inventory:
        safe_ask_size = max(0, limits.max_inventory + inventory)

    if bid_ticks is None or bid_ticks <= 0 or safe_bid_size <= 0:
        bid_ticks = None
        safe_bid_size = 0

    if ask_ticks is None or ask_ticks <= 0 or safe_ask_size <= 0:
        ask_ticks = None
        safe_ask_size = 0

    if bid_ticks is not None and ask_ticks is not None:
        if ask_ticks - bid_ticks < limits.min_spread_ticks:
            mid = 0.5 * (bid_ticks + ask_ticks)
            half = max(1, (limits.min_spread_ticks + 1) // 2)
            bid_ticks = max(1, int(mid) - half)
            ask_ticks = bid_ticks + max(limits.min_spread_ticks, 1)
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + max(limits.min_spread_ticks, 1)

    return Quote(
        bid_price_ticks=bid_ticks,
        bid_size=safe_bid_size,
        ask_price_ticks=ask_ticks,
        ask_size=safe_ask_size,
        regime=regime,
    )


class MarketMakerAgent(ABC):
    """Interface implemented by all market-making strategies."""

    def __init__(self, agent_id: str, limits: RiskLimits | None = None) -> None:
        self.agent_id = agent_id
        self.limits = limits or RiskLimits()

    @abstractmethod
    def on_market_event(
        self,
        snapshot: BookSnapshot,
        recent_fills: list[Fill],
        inventory: int,
        drawdown_pct: float,
    ) -> Quote:
        """Observe market state and return a sanitized two-sided quote."""

    def reset(self) -> None:
        """Reset any stateful estimators between independent runs."""
