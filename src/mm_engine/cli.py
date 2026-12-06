"""Command-line interface for running tournaments, CSV replays, and benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from mm_engine.adversaries import MarketRegime
from mm_engine.agents import (
    AdaptiveToxicMM,
    AvellanedaStoikovMM,
    NaiveSymmetricMM,
    PredatoryUndercutMM,
    RiskLimits,
)
from mm_engine.simulator import AgentMetrics, MarketSimulator, SimulationResult


def _make_agents(limits: RiskLimits) -> list:
    return [
        AdaptiveToxicMM(agent_id="AdaptiveToxicMM", limits=limits),
        AvellanedaStoikovMM(agent_id="AvellanedaStoikovMM", limits=limits),
        PredatoryUndercutMM(agent_id="PredatoryUndercutMM", limits=limits),
        NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def _format_table(result: SimulationResult) -> str:
    lines = [
        f"\n=== {result.scenario} (ticks={result.ticks}, total_fills={result.total_fills}) ===",
        (
            f"{'Agent':<22} {'PnL(tks)':>10} {'Sharpe':>8} {'MaxDD%':>8} "
            f"{'Max|Q|':>7} {'Fills':>7} {'MktOut5':>9} {'p99(us)':>9} {'Breach':>7}"
        ),
        "-" * 96,
    ]
    for m in result.leaderboard:
        lines.append(
            f"{m.agent_id:<22} {m.net_pnl_ticks:>10.1f} {m.sharpe_ratio:>8.2f} "
            f"{m.max_drawdown_pct:>7.3f}% {m.max_abs_inventory:>7d} {m.maker_fills:>7d} "
            f"{m.avg_markout_5t:>9.3f} {m.p99_latency_us:>9.2f} {m.invariant_breaches:>7d}"
        )
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    limits = RiskLimits(max_inventory=args.max_inventory)
    sim = MarketSimulator(quote_latency_ticks=args.latency_ticks)

    results: list[SimulationResult] = []
    t_start = time.perf_counter()

    isolated_mixed = sim.run_isolated_comparison(
        scenario="ISOLATED_MIXED_BENCHMARK",
        agents=_make_agents(limits),
        num_ticks=args.ticks,
        seed=args.seed,
    )
    results.append(isolated_mixed)
    print(_format_table(isolated_mixed))

    head_to_head = sim.run_scenario(
        scenario="HEAD_TO_HEAD_TOURNAMENT",
        agents=_make_agents(limits),
        num_ticks=args.ticks,
        seed=args.seed,
    )
    results.append(head_to_head)
    print(_format_table(head_to_head))

    stress_scenarios: list[tuple[str, MarketRegime, int]] = [
        ("TOXIC_INFORMED_STRESS", MarketRegime.TOXIC_INFORMED, args.stress_ticks),
        ("INVENTORY_SQUEEZE_STRESS", MarketRegime.INVENTORY_SQUEEZE, args.stress_ticks),
        ("FLASH_CRASH_STRESS", MarketRegime.FLASH_CRASH, args.stress_ticks),
    ]

    for name, regime, n_ticks in stress_scenarios:
        res = sim.run_isolated_comparison(
            scenario=name,
            agents=_make_agents(limits),
            num_ticks=n_ticks,
            seed=args.seed,
            forced_regime=regime,
        )
        results.append(res)
        print(_format_table(res))

    sample_csv = Path(args.sample_csv)
    if sample_csv.exists():
        csv_res = sim.replay_csv(sample_csv, _make_agents(limits))
        results.append(csv_res)
        print(_format_table(csv_res))

    elapsed = time.perf_counter() - t_start
    total_breaches = sum(m.invariant_breaches for r in results for m in r.leaderboard)
    print(f"\nCompleted {len(results)} evaluation suites in {elapsed:.2f}s | Total invariant breaches: {total_breaches}")

    if args.json_out:
        payload = {
            "elapsed_sec": round(elapsed, 4),
            "results": [
                {
                    "scenario": r.scenario,
                    "ticks": r.ticks,
                    "total_fills": r.total_fills,
                    "leaderboard": [asdict(m) for m in r.leaderboard],
                }
                for r in results
            ],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 1 if total_breaches > 0 else 0


def cmd_replay(args: argparse.Namespace) -> int:
    limits = RiskLimits(max_inventory=args.max_inventory)
    sim = MarketSimulator()
    res = sim.replay_csv(args.data, _make_agents(limits))
    print(_format_table(res))
    breaches = sum(m.invariant_breaches for m in res.leaderboard)
    return 1 if breaches > 0 else 0


def cmd_bench(args: argparse.Namespace) -> int:
    limits = RiskLimits(max_inventory=args.max_inventory)
    sim = MarketSimulator(quote_latency_ticks=0)
    agent = AdaptiveToxicMM(agent_id="AdaptiveToxicMM", limits=limits)
    t0 = time.perf_counter()
    res = sim.run_scenario(
        scenario="THROUGHPUT_BENCHMARK",
        agents=[agent],
        num_ticks=args.ticks,
        seed=args.seed,
        verify_book_every_n=500,
    )
    elapsed = time.perf_counter() - t0
    m: AgentMetrics = res.leaderboard[0]
    tps = args.ticks / max(elapsed, 1e-9)
    print(_format_table(res))
    print(
        f"\nThroughput: {tps:,.0f} ticks/sec | Quote latency p50={m.p50_latency_us:.2f}us "
        f"p95={m.p95_latency_us:.2f}us p99={m.p99_latency_us:.2f}us"
    )
    return 1 if m.invariant_breaches > 0 else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm-engine", description="Adversarial market-making simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full adversarial tournament and sample data evaluation")
    p_run.add_argument("--ticks", type=int, default=3000)
    p_run.add_argument("--stress-ticks", type=int, default=1500)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--max-inventory", type=int, default=40)
    p_run.add_argument("--latency-ticks", type=int, default=0)
    p_run.add_argument("--sample-csv", type=str, default="data/sample_order_flow.csv")
    p_run.add_argument("--json-out", type=str, default="")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("replay", help="Replay an external order-flow CSV file")
    p_rep.add_argument("--data", type=str, required=True)
    p_rep.add_argument("--max-inventory", type=int, default=40)
    p_rep.set_defaults(func=cmd_replay)

    p_bench = sub.add_parser("bench", help="Run high-throughput latency benchmark")
    p_bench.add_argument("--ticks", type=int, default=25000)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--max-inventory", type=int, default=40)
    p_bench.set_defaults(func=cmd_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
