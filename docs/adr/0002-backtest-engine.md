# ADR 0002: Backtest engine design

**Status:** Accepted, 2026-12-11

## Context
We need a backtester that is fast enough for thousands of runs, honest about
costs and gaps, and that cannot drift from live trading. The long-term goal is a
multi-coin portfolio system, but v1 trades one coin at a time.

## Decision
- **Portfolio-first:** one cash pot, positions keyed by symbol. A single-coin
  backtest is a portfolio of one.
- **Layers:** Strategy (per symbol, decides what) → Allocator (decides how much)
  → Broker (executes) → Portfolio (books). Each is tested on its own.
- **Timing:** decide on the close of candle T, fill at the open of T+1.
- **Stops:** if the open gaps through the stop, fill at the open; otherwise at the
  stop price. Slippage and fees on every fill (defaults 0.05% and 0.1% per side).
- **Indicators:** computed once over the full history, then read row by row.
  Safe because every indicator passes a no-look-ahead property test; a parity
  test checks the strategy gives identical decisions on truncated history.
- **Sizing:** risk 1% of equity per trade; refuse when the stop distance is zero
  or negative; never exceed available cash (spot, no leverage).
- **Scope v1:** long only, whole-position exits, backtests from 2018-01-01.

## Consequences
- Adding the multi-coin portfolio later means a new Allocator, not a new engine.
- Live trading can recompute indicators on full history each candle and use the
  last row: exactly what the backtest saw.