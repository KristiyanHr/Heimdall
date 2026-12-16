# ADR 0004: Bitvavo, EUR, small starting capital

**Status:** Accepted, 2026-12-16

## Context
Binance stopped serving EEA residents on 1 July 2026 (MiCA). Heimdall needs an
EU-licensed exchange. The owner's currency is EUR. Starting live capital is
EUR 500-1,000. v1 is long-only spot.

## Decision
- Live trading on Bitvavo (MiCA licence, AFM), EUR pairs.
- Costs modelled at 0.25% taker per side (Bitvavo base tier) plus slippage.
- Research keeps Binance BTC/USDT history (2017+); validate on Bitvavo EUR
  candles before going live. Live decisions use Bitvavo's own EUR candles.
- All exchange-specific code stays inside one Broker adapter, so migrating
  (e.g. to Kraken for perpetuals) means writing a new adapter only.

## Consequences
- Fees are about 2.5x the original Binance assumption; strategies must trade less.
- At this capital, success means live matching paper, not absolute profit.