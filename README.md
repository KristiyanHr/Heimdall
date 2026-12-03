# Heimdall

[![CI](https://github.com/KristiyanHr/heimdall/actions/workflows/ci.yml/badge.svg)](https://github.com/KristiyanHr/heimdall/actions/workflows/ci.yml)

Algorithmic crypto trading system: **Python** strategy research and signals, **Java** execution with an independent risk guard, and a **React + TypeScript** dashboard.

> ⚠️ **Status:** early development. Paper trading only. Nothing here is financial advice.

## Repository layout

| Folder       | What lives there                                        |
|--------------|---------------------------------------------------------|
| `strategy/`  | Python: indicators, strategies, backtester, signal API  |
| `platform/`  | Java/Spring Boot: data ingest, risk guard, orders, state |
| `dashboard/` | React + TypeScript UI                                   |
| `contracts/` | OpenAPI contract between the services                   |
| `docs/`      | Design specs and architecture decision records (ADRs)   |

## Design

See [`docs/specs/2026-12-02-heimdall-design.md`](docs/specs/2026-12-02-heimdall-design.md).

## Evolution

**v1** was a time-boxed interview project ([backend](https://github.com/KristiyanHr/Trading-Bot-Backend), [frontend](https://github.com/KristiyanHr/Trading-Bot-Frontend)): a single Spring Boot service with an SMA/RSI demo strategy. Heimdall is a ground-up redesign built around honest backtesting, one shared strategy implementation for backtest and live, and an independent risk guard.