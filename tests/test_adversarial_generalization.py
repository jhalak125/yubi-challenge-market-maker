"""Out-of-sample adversarial stress, CSV replay, and latency bound tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from mm_engine.adversaries import MarketRegime
from mm_engine.agents import AdaptiveToxicMM, AvellanedaStoikovMM, RiskLimits
from mm_engine.simulator import MarketSimulator


class TestAdversarialGeneralization(unittest.TestCase):
    def test_out_of_sample_seeds_maintain_zero_breaches_and_outperform_baseline(self) -> None:
        limits = RiskLimits(max_inventory=35, max_drawdown_pct=0.08)
        for latency_ticks in (0, 1):
            sim = MarketSimulator(quote_latency_ticks=latency_ticks)
            adaptive_pnl = 0.0
            baseline_pnl = 0.0
            adaptive_sharpe = 0.0
            baseline_sharpe = 0.0

            for seed in (7, 13, 101):
                res = sim.run_isolated_comparison(
                    scenario=f"OOS_LAT{latency_ticks}_SEED_{seed}",
                    agents=[AdaptiveToxicMM(limits=limits), AvellanedaStoikovMM(limits=limits)],
                    num_ticks=1500,
                    seed=seed,
                )
                by_id = {m.agent_id: m for m in res.leaderboard}
                adaptive = by_id["AdaptiveToxicMM"]
                baseline = by_id["AvellanedaStoikovMM"]

                self.assertEqual(adaptive.invariant_breaches, 0)
                self.assertLessEqual(adaptive.max_abs_inventory, limits.max_inventory)
                self.assertLess(adaptive.max_drawdown_pct, baseline.max_drawdown_pct)
                self.assertLess(adaptive.p99_latency_us, 500.0)

                adaptive_pnl += adaptive.net_pnl_ticks
                baseline_pnl += baseline.net_pnl_ticks
                adaptive_sharpe += adaptive.sharpe_ratio
                baseline_sharpe += baseline.sharpe_ratio

            self.assertGreater(adaptive_pnl, baseline_pnl)
            self.assertGreater(adaptive_sharpe, baseline_sharpe)

    def test_flash_crash_skew_clamp_prevents_blowup(self) -> None:
        limits = RiskLimits(max_inventory=30)
        sim = MarketSimulator()
        res = sim.run_isolated_comparison(
            scenario="FLASH_CRASH_OOS",
            agents=[AdaptiveToxicMM(limits=limits), AvellanedaStoikovMM(limits=limits)],
            num_ticks=1200,
            seed=77,
            forced_regime=MarketRegime.FLASH_CRASH,
        )
        by_id = {m.agent_id: m for m in res.leaderboard}
        self.assertEqual(by_id["AdaptiveToxicMM"].invariant_breaches, 0)
        self.assertGreater(
            by_id["AdaptiveToxicMM"].net_pnl_ticks,
            by_id["AvellanedaStoikovMM"].net_pnl_ticks,
        )

    def test_sample_csv_replay_succeeds(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_order_flow.csv"
        self.assertTrue(sample_path.exists(), f"Missing sample dataset at {sample_path}")
        sim = MarketSimulator()
        res = sim.replay_csv(sample_path, [AdaptiveToxicMM(), AvellanedaStoikovMM()])
        self.assertEqual(res.ticks, 1200)
        for m in res.leaderboard:
            self.assertEqual(m.invariant_breaches, 0)


if __name__ == "__main__":
    unittest.main()
