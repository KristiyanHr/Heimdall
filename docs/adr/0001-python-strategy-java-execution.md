# ADR 0001: Python for strategy, Java for execution

**Status:** Accepted, 2026-12-02

## Context
We want fast strategy research and a safe, reliable execution layer.
Two codebases risk the backtest and live trading drifting apart.

## Decision
- All indicator and strategy logic lives **only** in Python.
- Java handles data ingest, the risk guard, orders, state and crash recovery.
- Java **never** recomputes an indicator; it calls the Python signal API.
- The backtester and the live service call the **same** strategy function.

## Consequences
- Fast iteration on strategies; no porting step.
- A network boundary between services: needs timeouts and a fail-safe default (do nothing).
- Two languages to maintain and test.