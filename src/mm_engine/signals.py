"""Online O(1) microstructure and adverse-selection signal estimators."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from mm_engine.types import BookSnapshot, Fill, Side


class RealizedVolEstimator:
    """Dual-horizon EWMA tick volatility with jump-z detection."""

    def __init__(
        self,
        fast_alpha: float = 0.18,
        slow_alpha: float = 0.03,
        min_sigma: float = 0.35,
        max_sigma: float = 40.0,
        clip_z: float = 4.5,
    ) -> None:
        self._fast_alpha = fast_alpha
        self._slow_alpha = slow_alpha
        self._min_var = min_sigma * min_sigma
        self._max_var = max_sigma * max_sigma
        self._clip_z = clip_z

        self._prev_mid: float | None = None
        self._var_fast: float = max(1.0, self._min_var)
        self._var_slow: float = max(1.0, self._min_var)
        self.last_jump_z: float = 0.0

    @property
    def sigma_fast(self) -> float:
        return math.sqrt(self._var_fast)

    @property
    def sigma_slow(self) -> float:
        return math.sqrt(self._var_slow)

    @property
    def sigma(self) -> float:
        return max(self.sigma_fast, self.sigma_slow)

    @property
    def regime_ratio(self) -> float:
        if self._var_slow <= 1e-12:
            return 1.0
        return self.sigma_fast / self.sigma_slow

    def update(self, mid_ticks: float | None) -> float:
        if mid_ticks is None or not math.isfinite(mid_ticks):
            return self.sigma
        if self._prev_mid is None:
            self._prev_mid = mid_ticks
            return self.sigma

        diff = mid_ticks - self._prev_mid
        self._prev_mid = mid_ticks

        ref_sigma = max(self.sigma_slow, math.sqrt(self._min_var))
        self.last_jump_z = abs(diff) / ref_sigma

        clipped = max(-self._clip_z * ref_sigma, min(self._clip_z * ref_sigma, diff))
        sq = clipped * clipped

        self._var_fast = (1.0 - self._fast_alpha) * self._var_fast + self._fast_alpha * sq
        self._var_slow = (1.0 - self._slow_alpha) * self._var_slow + self._slow_alpha * sq
        self._var_fast = max(self._min_var, min(self._max_var, self._var_fast))
        self._var_slow = max(self._min_var, min(self._max_var, self._var_slow))
        return self.sigma


class OrderFlowImbalance:
    """Cont-Kukanov-Stoikov L1 order-flow imbalance smoothed via EWMA."""

    def __init__(self, ewma_alpha: float = 0.25, depth_alpha: float = 0.10) -> None:
        self._alpha = ewma_alpha
        self._depth_alpha = depth_alpha
        self._prev: BookSnapshot | None = None
        self._avg_depth: float = 10.0
        self.ofi_ewma: float = 0.0

    def update(self, snap: BookSnapshot) -> float:
        if (
            snap.best_bid_ticks is None
            or snap.best_ask_ticks is None
            or snap.best_bid_size <= 0
            or snap.best_ask_size <= 0
        ):
            self._prev = snap
            return self.ofi_ewma

        depth = 0.5 * (snap.best_bid_size + snap.best_ask_size)
        self._avg_depth = (1.0 - self._depth_alpha) * self._avg_depth + self._depth_alpha * max(1.0, depth)

        if (
            self._prev is None
            or self._prev.best_bid_ticks is None
            or self._prev.best_ask_ticks is None
        ):
            self._prev = snap
            return self.ofi_ewma

        if snap.best_bid_ticks > self._prev.best_bid_ticks:
            bid_ofi = float(snap.best_bid_size)
        elif snap.best_bid_ticks == self._prev.best_bid_ticks:
            bid_ofi = float(snap.best_bid_size - self._prev.best_bid_size)
        else:
            bid_ofi = -float(self._prev.best_bid_size)

        if snap.best_ask_ticks < self._prev.best_ask_ticks:
            ask_ofi = float(snap.best_ask_size)
        elif snap.best_ask_ticks == self._prev.best_ask_ticks:
            ask_ofi = float(snap.best_ask_size - self._prev.best_ask_size)
        else:
            ask_ofi = -float(self._prev.best_ask_size)

        raw_ofi = (bid_ofi - ask_ofi) / max(1.0, self._avg_depth)
        clipped = max(-2.0, min(2.0, raw_ofi))
        self.ofi_ewma = (1.0 - self._alpha) * self.ofi_ewma + self._alpha * clipped
        self.ofi_ewma = max(-1.0, min(1.0, self.ofi_ewma))
        self._prev = snap
        return self.ofi_ewma


class VPINEstimator:
    """Volume-Synchronized Probability of Informed Trading (O(1) per trade)."""

    def __init__(self, bucket_volume: int = 25, window_buckets: int = 20) -> None:
        if bucket_volume <= 0 or window_buckets <= 0:
            raise ValueError("bucket_volume and window_buckets must be positive")
        self.bucket_volume = bucket_volume
        self.window_buckets = window_buckets
        self._buckets: deque[float] = deque(maxlen=window_buckets)
        self._bucket_sum: float = 0.0
        self._cur_buy: int = 0
        self._cur_sell: int = 0
        self._cur_vol: int = 0

    @property
    def vpin(self) -> float:
        if not self._buckets:
            if self._cur_vol <= 0:
                return 0.0
            return min(1.0, abs(self._cur_buy - self._cur_sell) / self._cur_vol)
        return max(0.0, min(1.0, self._bucket_sum / len(self._buckets)))

    def on_trade(self, side: Side, qty: int) -> float:
        if qty <= 0:
            return self.vpin

        remaining = qty
        while remaining > 0:
            space = self.bucket_volume - self._cur_vol
            take = min(remaining, space)
            if side is Side.BUY:
                self._cur_buy += take
            else:
                self._cur_sell += take
            self._cur_vol += take
            remaining -= take

            if self._cur_vol >= self.bucket_volume:
                imbalance = abs(self._cur_buy - self._cur_sell) / self.bucket_volume
                if len(self._buckets) == self.window_buckets:
                    self._bucket_sum -= self._buckets[0]
                self._buckets.append(imbalance)
                self._bucket_sum += imbalance
                self._cur_buy = 0
                self._cur_sell = 0
                self._cur_vol = 0

        return self.vpin


class ArrivalIntensityEstimator:
    """Online MLE of Avellaneda-Stoikov fill intensity decay kappa."""

    def __init__(
        self,
        window: int = 80,
        default_kappa: float = 1.20,
        min_kappa: float = 0.25,
        max_kappa: float = 4.00,
    ) -> None:
        self._distances: deque[float] = deque(maxlen=window)
        self._dist_sum: float = 0.0
        self._default_kappa = default_kappa
        self._min_kappa = min_kappa
        self._max_kappa = max_kappa

    @property
    def kappa(self) -> float:
        if len(self._distances) < 5:
            return self._default_kappa
        mean_dist = self._dist_sum / len(self._distances)
        if mean_dist <= 1e-6:
            return self._max_kappa
        raw = 1.0 / mean_dist
        return max(self._min_kappa, min(self._max_kappa, raw))

    def on_trade(self, trade_price_ticks: int, mid_ticks: float | None) -> float:
        if mid_ticks is None or not math.isfinite(mid_ticks):
            return self.kappa
        dist = max(0.25, abs(trade_price_ticks - mid_ticks) - 0.5)
        if len(self._distances) == self._distances.maxlen:
            self._dist_sum -= self._distances[0]
        self._distances.append(dist)
        self._dist_sum += dist
        return self.kappa


@dataclass(slots=True)
class _TrackedFill:
    side_sign: int
    price_ticks: int
    qty: int
    eval_time: int


class AdverseSelectionTracker:
    """Measures short-horizon realized markout loss on maker fills."""

    def __init__(self, horizon_ticks: int = 5, ewma_alpha: float = 0.20) -> None:
        self._horizon = horizon_ticks
        self._alpha = ewma_alpha
        self._pending: deque[_TrackedFill] = deque()
        self.ewma_markout_ticks: float = 0.0

    @property
    def toxicity_penalty_ticks(self) -> float:
        """Positive penalty when recent fills suffer negative post-fill markout."""
        return max(0.0, -self.ewma_markout_ticks)

    def record_fill(self, fill: Fill, agent_id: str) -> None:
        if fill.maker_id != agent_id:
            return
        maker_side = fill.aggressor_side.opposite
        self._pending.append(
            _TrackedFill(
                side_sign=maker_side.sign,
                price_ticks=fill.price_ticks,
                qty=fill.qty,
                eval_time=fill.timestamp + self._horizon,
            )
        )

    def on_tick(self, timestamp: int, mid_ticks: float | None) -> float:
        if mid_ticks is None or not math.isfinite(mid_ticks):
            return self.toxicity_penalty_ticks
        while self._pending and self._pending[0].eval_time <= timestamp:
            item = self._pending.popleft()
            unit_markout = item.side_sign * (mid_ticks - item.price_ticks)
            self.ewma_markout_ticks = (
                (1.0 - self._alpha) * self.ewma_markout_ticks + self._alpha * unit_markout
            )
        return self.toxicity_penalty_ticks
