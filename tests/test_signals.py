"""Tests for streaming microstructure signals and edge-case bounds."""

from __future__ import annotations

import math
import unittest

from mm_engine.signals import (
    AdverseSelectionTracker,
    ArrivalIntensityEstimator,
    OrderFlowImbalance,
    RealizedVolEstimator,
    VPINEstimator,
)
from mm_engine.types import BookSnapshot, Fill, Side


class TestSignals(unittest.TestCase):
    def test_vpin_bounds_and_imbalance_response(self) -> None:
        vpin = VPINEstimator(bucket_volume=10, window_buckets=4)
        self.assertEqual(vpin.vpin, 0.0)

        for _ in range(4):
            vpin.on_trade(Side.BUY, 10)
        self.assertAlmostEqual(vpin.vpin, 1.0, places=9)

        # Balanced buckets drive VPIN back toward 0.
        for _ in range(4):
            vpin.on_trade(Side.BUY, 5)
            vpin.on_trade(Side.SELL, 5)
        self.assertAlmostEqual(vpin.vpin, 0.0, places=9)

    def test_ofi_directionality_and_saturation(self) -> None:
        ofi = OrderFlowImbalance(ewma_alpha=0.5)
        s0 = BookSnapshot(1, 100, 10, 102, 10, None, 0, None)
        s1 = BookSnapshot(2, 101, 15, 103, 8, None, 0, None)  # Bid moved up, ask moved up
        ofi.update(s0)
        val = ofi.update(s1)
        self.assertGreater(val, 0.0)
        self.assertLessEqual(val, 1.0)

    def test_volatility_handles_jumps_and_nan(self) -> None:
        vol = RealizedVolEstimator()
        for px in [100.0, 100.5, 99.8, 100.2, 120.0]:
            sigma = vol.update(px)
            self.assertTrue(math.isfinite(sigma))
            self.assertGreater(sigma, 0.0)
        self.assertGreater(vol.last_jump_z, 5.0)
        self.assertTrue(math.isfinite(vol.update(float("nan"))))
        self.assertTrue(math.isfinite(vol.update(None)))

    def test_arrival_intensity_and_adverse_tracker(self) -> None:
        arr = ArrivalIntensityEstimator(min_kappa=0.25, max_kappa=4.0)
        for px in [101, 99, 102, 98, 101, 99]:
            k = arr.on_trade(px, 100.0)
            self.assertGreaterEqual(k, 0.25)
            self.assertLessEqual(k, 4.0)

        adv = AdverseSelectionTracker(horizon_ticks=3, ewma_alpha=0.5)
        # MM buys at 100 (taker SELL), mid drops to 96 -> negative markout -> positive penalty.
        adv.record_fill(Fill(1, 1, 2, "MM", "SNIPER", Side.SELL, 100, 2, 1), "MM")
        pen = adv.on_tick(4, 96.0)
        self.assertGreater(pen, 0.0)


if __name__ == "__main__":
    unittest.main()
