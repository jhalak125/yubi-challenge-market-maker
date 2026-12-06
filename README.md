# Adversarial Market-Making Agent

Deterministic limit-order-book (LOB) market-making engine engineered for toxic order flow resilience, strict inventory/accounting invariants, and head-to-head algorithmic trading tournaments.

## One-Command Execution

Run the full multi-regime tournament, adversarial stress suite, sample CSV replay, and invariant checks locally:

```bash
make run
```

Or via Docker (pinned `python:3.12.8-slim-bookworm`, zero external runtime dependencies):

```bash
docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent
```

Additional commands:

```bash
make test     # Run unit, edge-case, and invariant verification suite
make bench    # Run 25,000-tick throughput & latency percentile benchmark
make replay   # Replay bundled data/sample_order_flow.csv
```

## Execution Architecture

```text
  Market Stream / Adversarial Flow (Noise, Informed Sniper, Squeeze, Spoofer)
                                    │
                                    ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ LimitOrderBook (FIFO Price-Time Priority, STP, POST_ONLY, Integer Ticks)│
  └─────────────────────────────────┬───────────────────────────────────────┘
                                    │ BookSnapshot + Fills
                                    ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Online Microstructure Estimators (O(1) bounded ring buffers)            │
  │  • RealizedVolEstimator (dual-EWMA + jump-z detector)                   │
  │  • OrderFlowImbalance (Cont-Kukanov-Stoikov L1 OFI)                     │
  │  • VPINEstimator (volume-synchronized toxicity)                         │
  │  • ArrivalIntensityEstimator (online MLE kappa)                         │
  │  • AdverseSelectionTracker (short-horizon post-fill markout)            │
  └─────────────────────────────────┬───────────────────────────────────────┘
                                    │
                                    ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ AdaptiveToxicMM Decision & Risk Layer                                   │
  │  • Clamped Avellaneda-Stoikov reservation price + OFI fair-value shift  │
  │  • Asymmetric VPIN/OFI/markout spread widening & inventory-tapered size │
  │  • Jump cooldown & drawdown liquidation circuit breaker                 │
  │  • sanitize_quote(): non-crossing, positivity, hard |Q| <= Q_max        │
  └─────────────────────────────────────────────────────────────────────────┘
```

## Repository Layout

- `src/mm_engine/types.py`: Slotted domain models (`Order`, `Fill`, `Quote`, `BookSnapshot`, `MarketConfig`).
- `src/mm_engine/order_book.py`: Price-time priority LOB with `POST_ONLY`, `IOC`, `MARKET`, STP, and structural invariant checks.
- `src/mm_engine/portfolio.py`: Exact integer scaled-tick cash ledger (`CASH_SCALE = 1e6`), double-fill guard, drawdown tracker, and markout attribution.
- `src/mm_engine/signals.py`: Streaming O(1) volatility, OFI, VPIN, fill-intensity, and adverse-selection estimators.
- `src/mm_engine/agents/`: `AdaptiveToxicMM` alongside `AvellanedaStoikovMM`, `PredatoryUndercutMM`, and `NaiveSymmetricMM` baselines.
- `src/mm_engine/adversaries.py`: Regime-switching jump-diffusion fundamental process (`CALM`, `TOXIC_INFORMED`, `INVENTORY_SQUEEZE`, `FLASH_CRASH`) and adversarial traders.
- `src/mm_engine/simulator.py`: Isolated stress evaluator, head-to-head tournament engine, and CSV replay runner.
- `tests/`: Automated unit, edge-case, out-of-sample generalization, and invariant tests.
- `data/sample_order_flow.csv`: Deterministic 1,200-tick evaluation order flow dataset.
