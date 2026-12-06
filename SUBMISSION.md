# Technical Submission Report

**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Jhalak Verma  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE10903  
**GitHub Repository Link:** https://github.com/jhalak125/yubi-challenge-market-maker  
**Target Commit Hash:** Frozen on `main` (verified via `git rev-parse HEAD` prior to cutoff)

## 1. Problem Definition
Automated market makers quote two-sided limit orders to earn the bid-ask spread. Their primary risk is adverse selection: informed counterparties exploit informational leads to snipe stale quotes ahead of fundamental repricing, while directional sweeps trap passive agents in toxic inventory. The goal is a deterministic matching and quoting system that captures spread on uninformed flow while surviving informed snipers, inventory squeezes, spoofing flashes, and flash crashes without violating hard risk boundaries.

## 2. Solution Approach with Use Case
**Use Case:** Passive liquidity provision on a fixed-income order book (`YUBI-CORP-10Y`, integer ticks).
1. Participants submit `LIMIT`, `MARKET`, `IOC`, and `POST_ONLY` orders to a price-time priority `LimitOrderBook`.
2. Each step, `AdaptiveToxicMM` ingests the `BookSnapshot` and trade `Fill`s.
3. Streaming O(1) estimators update volatility, L1 Order Flow Imbalance (OFI), VPIN, fill intensity ($\hat{\kappa}$), and short-horizon markout loss.
4. The agent computes an inventory-adjusted reservation price and asymmetric half-spreads, clamps sizes against inventory limits, and submits `POST_ONLY` quotes.
5. **Trade-off:** `POST_ONLY` quoting avoids 2.0 bps taker fees and earns -0.5 bps rebates, relying on asymmetric skew rather than crossing the spread.

## 3. User Interface Design
The CLI (`mm_engine`) supports `run` (isolated benchmarks, head-to-head tournament, regime stress tests, CSV replay), `replay`, and `bench`. Output prints leaderboard tables covering Net PnL, Sharpe, Sortino, MaxDD %, Max `|Inventory|`, Fills, 5-tick Markout PnL, p99 latency, and invariant breaches, with optional `--json-out` export.

## 4. System Architecture & Technical Approach
- **Matching & Accounting:** Prices use integer ticks (`int`) and cash uses scaled integers (`CASH_SCALE = 1_000_000`) to prevent floating-point drift. Price levels use `bisect` arrays with `deque` FIFO queues.
- **Mathematical Formulation:** Reference price blends mid and microprice ($0.55\,\text{mid} + 0.45\,\text{micro}$), shifted by OFI ($\hat{V}_t = m_t + \alpha_{\text{ofi}}\,\text{OFI}_t\,\sigma_t$). Risk aversion scales dynamically: $\gamma_{\text{eff}} = \gamma_0(1 + 1.4\max(0, \text{VPIN}-0.30) + 0.45\,\text{pen}_{\text{mark}} + 3(q_t/Q_{\max})^2)$. Reservation price $r_t = \hat{V}_t - \text{clamp}(q_t\gamma_{\text{eff}}\sigma_t^2\tau, \pm S_{\max})$ and half-spreads add asymmetric OFI anti-sniping and markout penalties to $\delta_t^*$.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** Strict `best_bid < best_ask`, exact cash conservation (`cash + signed_cashflow - fees == initial_cash`), zero double-fills/self-trades, `bid_ticks < ask_ticks`, and hard inventory clamping (`q >= Q_max -> bid_size = 0`).
- **Edge & Adversarial Conditions:** Verified on `NaN`/`None` snapshots, empty one-sided books, 1-tick spreads, transient L2 spoofs, jump-z spikes (`> 3.0 sigma` -> `DEFENSIVE_JUMP`), and drawdown breaches (`>= 8%` -> `LIQUIDATION_ONLY`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.15 (macOS arm64, `seed=42`, `initial_cash=1,000,000` ticks, `maker=-0.5 bps`, `taker=+2.0 bps`, `Q_max=40`):
- **Isolated Mixed (3,000 ticks):** `AdaptiveToxicMM` achieved `+893.7` ticks, Sharpe `1.82`, MaxDD `0.036%`, 5-tick markout `+0.306`, `0` breaches, outperforming `AvellanedaStoikovMM` (`-6138.5` ticks, Sharpe `-1.21`, MaxDD `0.729%`).
- **Inventory Squeeze (1,500 ticks):** `+1372.5` ticks, Sharpe `3.76`, MaxDD `0.024%` (vs `AvellanedaStoikovMM` `-2064.2`, `PredatoryUndercutMM` `-3184.5`).
- **Sample CSV Replay (`data/sample_order_flow.csv`, 1,200 ticks):** `+437.7` ticks, Sharpe `4.57`, markout `+0.989` (vs `NaiveSymmetricMM` `-187.2`).
- **25,000-Tick Throughput Benchmark:** `16,675 ticks/sec`, `+9479.4` ticks PnL, Sharpe `3.32`, MaxDD `0.059%`; quote latency `p50=13.71us`, `p95=18.83us`, `p99=29.54us`.
- **Automated Verification:** All 18 unit, invariant, and out-of-sample tests (`seeds 7, 13, 101`, `latency_ticks in {0, 1}`) pass with `0` breaches.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Pure-Python stdlib (`collections.deque`, `bisect`, `__slots__`) trades raw C-extension speed for zero-dependency container reproducibility and deterministic accounting. `POST_ONLY` submission trades fill rate during directional runs for guaranteed maker fee rebates.
- **10x Bottlenecks & Remediation:** At 10x scale (~170k ticks/sec), Python object dispatch, `dict` order-book hashing, and per-tick `cancel_agent_orders` sweeps become CPU-bound. Remediation requires porting the LOB and ring-buffer estimators to Rust/C++20 with flat-array price ladders, lock-free SPSC ring buffers, and incremental order-amend instead of full cancel-replace.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Gemini coding assistant for module scaffolding, test generation, and iterative profiling.
- **Flawed Logic Diagnosed & Fixed:** Initial Avellaneda-Stoikov implementation left reservation skew unbounded ($q_t \gamma \sigma_t^2 \tau$). During `FLASH_CRASH_STRESS`, volatility spikes ($\sigma \approx 7$) pushed `bid_price_ticks` over 200 ticks above fair value when the opposite book temporarily emptied (`MktOut5 = -281.78` on the baseline). Diagnosed via fill-level trace inspection and fixed by clamping reservation skew to $\max(2.0, 2.2\sigma)$ and bounding passive bids/asks at $\lfloor\hat{V}_t\rfloor$ / $\lceil\hat{V}_t\rceil$, cutting flash-crash MaxDD from `2.947%` (baseline) to `0.134%`.
