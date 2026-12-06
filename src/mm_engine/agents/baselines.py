"""Baseline and competing market-making agents for benchmark comparison."""

from __future__ import annotations

import math

from mm_engine.agents.base import MarketMakerAgent, RiskLimits, sanitize_quote
from mm_engine.signals import RealizedVolEstimator
from mm_engine.types import BookSnapshot, Fill, Quote


class NaiveSymmetricMM(MarketMakerAgent):
    """Fixed-spread symmetric quoter with mild linear inventory skew."""

    def __init__(
        self,
        agent_id: str = "NaiveSymmetricMM",
        limits: RiskLimits | None = None,
        half_spread_ticks: int = 3,
        skew_per_lot: float = 0.12,
        quote_size: int = 3,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits)
        self._half_spread = half_spread_ticks
        self._skew_per_lot = skew_per_lot
        self._quote_size = quote_size
        self._last_mid: float | None = None

    def reset(self) -> None:
        self._last_mid = None

    def on_market_event(
        self,
        snapshot: BookSnapshot,
        recent_fills: list[Fill],
        inventory: int,
        drawdown_pct: float,
    ) -> Quote:
        mid = snapshot.mid_ticks or self._last_mid
        if mid is None:
            return Quote(None, 0, None, 0, regime="WARMUP")
        self._last_mid = mid

        skew = inventory * self._skew_per_lot
        bid_ticks = max(1, math.floor(mid - self._half_spread - skew))
        ask_ticks = max(bid_ticks + self.limits.min_spread_ticks, math.ceil(mid + self._half_spread - skew))
        return sanitize_quote(
            bid_ticks=bid_ticks,
            bid_size=self._quote_size,
            ask_ticks=ask_ticks,
            ask_size=self._quote_size,
            inventory=inventory,
            limits=self.limits,
            regime="STATIC",
        )


class AvellanedaStoikovMM(MarketMakerAgent):
    """Classical Avellaneda-Stoikov MM without adverse-selection or toxicity filters."""

    def __init__(
        self,
        agent_id: str = "AvellanedaStoikovMM",
        limits: RiskLimits | None = None,
        gamma: float = 0.08,
        tau: float = 8.0,
        kappa: float = 0.45,
        quote_size: int = 4,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits)
        self._gamma = gamma
        self._tau = tau
        self._kappa = kappa
        self._quote_size = quote_size
        self._vol = RealizedVolEstimator()
        self._last_mid: float | None = None

    def reset(self) -> None:
        self._vol = RealizedVolEstimator()
        self._last_mid = None

    def on_market_event(
        self,
        snapshot: BookSnapshot,
        recent_fills: list[Fill],
        inventory: int,
        drawdown_pct: float,
    ) -> Quote:
        mid = snapshot.mid_ticks or self._last_mid
        if mid is None:
            return Quote(None, 0, None, 0, regime="WARMUP")
        self._last_mid = mid

        sigma = self._vol.update(mid)
        sigma_sq = sigma * sigma
        r = mid - inventory * self._gamma * sigma_sq * self._tau
        half = 0.5 * self._gamma * sigma_sq * self._tau + (1.0 / self._gamma) * math.log1p(
            self._gamma / self._kappa
        )
        half = max(0.5 * self.limits.min_spread_ticks, min(0.5 * self.limits.max_spread_ticks, half))

        bid_ticks = max(1, math.floor(r - half))
        ask_ticks = max(bid_ticks + self.limits.min_spread_ticks, math.ceil(r + half))
        return sanitize_quote(
            bid_ticks=bid_ticks,
            bid_size=self._quote_size,
            ask_ticks=ask_ticks,
            ask_size=self._quote_size,
            inventory=inventory,
            limits=self.limits,
            regime="AS_STANDARD",
        )


class PredatoryUndercutMM(MarketMakerAgent):
    """Aggressive rival MM that undercuts touch spreads in calm markets."""

    def __init__(
        self,
        agent_id: str = "PredatoryUndercutMM",
        limits: RiskLimits | None = None,
        quote_size: int = 3,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits)
        self._quote_size = quote_size
        self._vol = RealizedVolEstimator()
        self._last_mid: float | None = None

    def reset(self) -> None:
        self._vol = RealizedVolEstimator()
        self._last_mid = None

    def on_market_event(
        self,
        snapshot: BookSnapshot,
        recent_fills: list[Fill],
        inventory: int,
        drawdown_pct: float,
    ) -> Quote:
        mid = snapshot.mid_ticks or self._last_mid
        if mid is None:
            return Quote(None, 0, None, 0, regime="WARMUP")
        self._last_mid = mid

        sigma = self._vol.update(mid)
        skew = inventory * 0.25 * sigma
        half = max(1.0, 1.2 * sigma)
        bid_ticks = max(1, math.floor(mid - half - skew))
        ask_ticks = max(bid_ticks + self.limits.min_spread_ticks, math.ceil(mid + half - skew))

        if snapshot.best_bid_ticks is not None and snapshot.best_ask_ticks is not None:
            spread = snapshot.best_ask_ticks - snapshot.best_bid_ticks
            if spread >= 5 and self._vol.regime_ratio < 1.3:
                bid_ticks = max(bid_ticks, snapshot.best_bid_ticks + 1)
                ask_ticks = min(ask_ticks, snapshot.best_ask_ticks - 1)
                if bid_ticks >= ask_ticks:
                    ask_ticks = bid_ticks + self.limits.min_spread_ticks

        return sanitize_quote(
            bid_ticks=bid_ticks,
            bid_size=self._quote_size,
            ask_ticks=ask_ticks,
            ask_size=self._quote_size,
            inventory=inventory,
            limits=self.limits,
            regime="AGGRESSIVE",
        )
