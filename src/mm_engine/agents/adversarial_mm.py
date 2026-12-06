"""Adversarial-resilient market-making agent with online toxicity defense."""

from __future__ import annotations

import math

from mm_engine.agents.base import MarketMakerAgent, RiskLimits, sanitize_quote
from mm_engine.signals import (
    AdverseSelectionTracker,
    ArrivalIntensityEstimator,
    OrderFlowImbalance,
    RealizedVolEstimator,
    VPINEstimator,
)
from mm_engine.types import BookSnapshot, Fill, Quote


class AdaptiveToxicMM(MarketMakerAgent):
    """Avellaneda-Stoikov market maker fortified against toxic flow and squeezes.

    Combines:
    1. Microprice-blended reservation price with quadratic inventory pressure.
    2. Online arrival intensity (kappa) and dual-EWMA realized volatility.
    3. VPIN + L1 Order Flow Imbalance (OFI) + post-fill markout toxicity defense
       for asymmetric spread widening on the exposed side.
    4. Jump-z stale-quote cooldown and hard drawdown liquidation circuit breaker.
    """

    def __init__(
        self,
        agent_id: str = "AdaptiveToxicMM",
        limits: RiskLimits | None = None,
        base_gamma: float = 0.065,
        horizon_tau: float = 2.0,
        vpin_bucket_vol: int = 25,
        vpin_window: int = 16,
        c_vpin: float = 1.10,
        ofi_alpha: float = 0.45,
        ofi_weight: float = 0.95,
        markout_weight: float = 1.40,
        jump_z_halt: float = 3.0,
        jump_cooldown_ticks: int = 2,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits)
        self._base_gamma = base_gamma
        self._tau = horizon_tau
        self._vpin_bucket_vol = vpin_bucket_vol
        self._vpin_window = vpin_window
        self._c_vpin = c_vpin
        self._ofi_alpha = ofi_alpha
        self._ofi_weight = ofi_weight
        self._markout_weight = markout_weight
        self._jump_z_halt = jump_z_halt
        self._jump_cooldown_ticks = jump_cooldown_ticks

        self._init_estimators()

    def _init_estimators(self) -> None:
        self.vol = RealizedVolEstimator()
        self.ofi = OrderFlowImbalance()
        self.vpin = VPINEstimator(
            bucket_volume=self._vpin_bucket_vol,
            window_buckets=self._vpin_window,
        )
        self.arrival = ArrivalIntensityEstimator()
        self.adverse = AdverseSelectionTracker(horizon_ticks=4, ewma_alpha=0.22)
        self._last_ref_mid: float | None = None
        self._cooldown_remaining: int = 0

    def reset(self) -> None:
        self._init_estimators()

    def on_market_event(
        self,
        snapshot: BookSnapshot,
        recent_fills: list[Fill],
        inventory: int,
        drawdown_pct: float,
    ) -> Quote:
        ref_mid = self._reference_price(snapshot)
        if ref_mid is None:
            return Quote(None, 0, None, 0, regime="WARMUP")

        sigma = self.vol.update(ref_mid)
        ofi_val = self.ofi.update(snapshot)

        for fill in recent_fills:
            self.vpin.on_trade(fill.aggressor_side, fill.qty)
            self.arrival.on_trade(fill.price_ticks, ref_mid)
            self.adverse.record_fill(fill, self.agent_id)

        markout_penalty = self.adverse.on_tick(snapshot.timestamp, ref_mid)
        vpin_val = self.vpin.vpin
        kappa = self.arrival.kappa
        vol_ratio = self.vol.regime_ratio

        # Circuit breaker 1: Hard drawdown limit -> liquidation-only unilateral quoting.
        if drawdown_pct >= self.limits.max_drawdown_pct:
            return self._liquidation_quote(ref_mid, sigma, inventory, regime="LIQUIDATION_ONLY")

        # Circuit breaker 2: Sudden price jump -> brief cooldown to prevent sniping.
        if self.vol.last_jump_z >= self._jump_z_halt:
            self._cooldown_remaining = self._jump_cooldown_ticks

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return self._liquidation_quote(ref_mid, sigma, inventory, regime="DEFENSIVE_JUMP")

        inv_ratio = abs(inventory) / max(1, self.limits.max_inventory)
        gamma_eff = self._base_gamma * (
            1.0 + 1.4 * max(0.0, vpin_val - 0.30) + 0.45 * markout_penalty + 3.0 * (inv_ratio * inv_ratio)
        )

        # Mild OFI fair-value adjustment; avoids overreacting to transient queue noise.
        fair_mid = ref_mid + self._ofi_alpha * ofi_val * max(0.8, sigma)

        # Avellaneda-Stoikov reservation price & optimal base half-spread.
        # Bound reservation skew so sigma^2 spikes cannot push passive quotes across fair value.
        sigma_sq = sigma * sigma
        raw_skew = inventory * gamma_eff * sigma_sq * self._tau
        max_skew = min(0.45 * self.limits.max_spread_ticks, max(2.0, 2.2 * sigma))
        clamped_skew = max(-max_skew, min(max_skew, raw_skew))
        reservation = fair_mid - clamped_skew
        base_half = (
            0.5 * gamma_eff * sigma_sq * self._tau
            + (1.0 / gamma_eff) * math.log1p(gamma_eff / max(0.5, kappa))
        )
        # Keep calm-regime base half-spread competitive while letting toxic/jump regimes expand it.
        if vpin_val < 0.46 and markout_penalty < 0.45 and vol_ratio < 1.45:
            base_half = min(base_half, 1.15 + 0.40 * sigma)

        # Toxicity widening + directional OFI anti-sniping skew.
        tox_mult = (
            1.0
            + self._c_vpin * max(0.0, vpin_val - 0.44)
            + 0.55 * max(0.0, vol_ratio - 1.30)
            + 0.25 * markout_penalty
        )
        mark_add = self._markout_weight * markout_penalty
        ofi_scale = self._ofi_weight * max(0.8, sigma)

        bid_half = base_half * tox_mult + mark_add + ofi_scale * max(0.0, -ofi_val)
        ask_half = base_half * tox_mult + mark_add + ofi_scale * max(0.0, ofi_val)

        max_half = 0.5 * self.limits.max_spread_ticks
        min_half = 0.5 * self.limits.min_spread_ticks
        bid_half = max(min_half, min(max_half, bid_half))
        ask_half = max(min_half, min(max_half, ask_half))

        regime = "NORMAL"
        size_scale = 1.0
        if vpin_val >= self.limits.toxicity_halt_threshold or markout_penalty >= 1.2:
            regime = "DEFENSIVE_TOXIC"
            bid_half = min(max_half, bid_half * 1.55)
            ask_half = min(max_half, ask_half * 1.55)
            size_scale = 0.40
        elif vpin_val >= 0.45 or vol_ratio >= 1.45 or markout_penalty >= 0.45:
            regime = "CAUTIOUS"
            size_scale = 0.65

        bid_ticks = max(1, min(math.floor(fair_mid), math.floor(reservation - bid_half)))
        ask_ticks = max(
            bid_ticks + self.limits.min_spread_ticks,
            math.ceil(fair_mid),
            math.ceil(reservation + ask_half),
        )

        # Taper order size smoothly as inventory approaches hard limits.
        max_sz = self.limits.max_order_size
        bid_taper = max(0.0, 1.0 - max(0, inventory) / max(1, self.limits.max_inventory)) ** 1.3
        ask_taper = max(0.0, 1.0 - max(0, -inventory) / max(1, self.limits.max_inventory)) ** 1.3

        bid_size = int(round(max_sz * size_scale * bid_taper))
        ask_size = int(round(max_sz * size_scale * ask_taper))
        if bid_taper > 0.05 and bid_size == 0 and inventory < self.limits.max_inventory:
            bid_size = 1
        if ask_taper > 0.05 and ask_size == 0 and inventory > -self.limits.max_inventory:
            ask_size = 1

        # In high toxicity, lean against accumulating more inventory in the wrong direction.
        if regime == "DEFENSIVE_TOXIC":
            if inventory > 0:
                bid_size = 0
            elif inventory < 0:
                ask_size = 0

        return sanitize_quote(
            bid_ticks=bid_ticks,
            bid_size=bid_size,
            ask_ticks=ask_ticks,
            ask_size=ask_size,
            inventory=inventory,
            limits=self.limits,
            regime=regime,
        )

    def _liquidation_quote(
        self,
        ref_mid: float,
        sigma: float,
        inventory: int,
        regime: str,
    ) -> Quote:
        spread_pad = max(1, math.ceil(0.8 * sigma))
        if inventory > 0:
            ask_ticks = max(2, math.ceil(ref_mid + spread_pad))
            qty = min(self.limits.max_order_size, max(1, inventory // 3 or 1))
            return sanitize_quote(None, 0, ask_ticks, qty, inventory, self.limits, regime=regime)
        if inventory < 0:
            bid_ticks = max(1, math.floor(ref_mid - spread_pad))
            qty = min(self.limits.max_order_size, max(1, (-inventory) // 3 or 1))
            return sanitize_quote(bid_ticks, qty, None, 0, inventory, self.limits, regime=regime)
        return Quote(None, 0, None, 0, regime=regime)

    def _reference_price(self, snapshot: BookSnapshot) -> float | None:
        mid = snapshot.mid_ticks
        micro = snapshot.microprice_ticks
        if mid is not None and micro is not None:
            # Blend mid & microprice to preserve queue-imbalance signal while
            # dampening top-of-book spoof flashes.
            ref = 0.55 * mid + 0.45 * micro
            self._last_ref_mid = ref
            return ref
        if snapshot.last_trade_ticks is not None:
            self._last_ref_mid = float(snapshot.last_trade_ticks)
            return self._last_ref_mid
        return self._last_ref_mid
