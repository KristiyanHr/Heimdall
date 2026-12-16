# ADR 0003: Heimdall trades automatically

**Status:** Accepted, 2026-12-11

## Context
Signals that a person acts on arrive at all hours (4h candles close at 02:00 and
06:00 Sofia time) and get skipped or delayed, so live results stop matching the
backtest. The owner cannot be present around the clock.

## Decision
Heimdall is a fully automated trading system. It is rolled out in stages:
backtest → automated paper trading (several weeks) → a small real amount →
scale up only if live matches paper.

## Safety requirements (before any real money)
- API keys with trading permission only: withdrawals disabled, IP-whitelisted.
- Every open position has a stop order on the exchange itself, not only in the bot.
- An independent risk guard (max position, max daily loss, drawdown kill switch)
  that overrides the strategy.
- Phone notifications for trades, errors and a missing heartbeat.
- Fail-safe default: on anything unexpected, place no new orders and alert.

## Consequences
- More engineering: uptime, monitoring, crash recovery, secret management.
- Notifications are built anyway, as the monitoring layer.