"""
Strategy Registry (Per-Timeframe, Separate Accounts)
====================================================
Registers `ultimate_relvol` together with its four standalone component sleeve
strategies and the intraday `qqq_orb_15m` day-trading strategy, each running
inside its own isolated $100,000 Daily (1D) account
(`data/accounts/<account_id>/portfolio_state.json`):

- `ultimate_relvol` (default) — 4 equal `25%` sleeves inside one account (zero drift-rebalance tax).
- `tqqq_qqq_stay_relvol` — `QQQ` `SMA50/200` stay-in-equity (`TQQQ` 3x calm / `QQQ` 1x elevated & death cross).
- `tqqq_qqq_ema_relvol` — `QQQ` `EMA50/200` hedged (`TQQQ` 3x calm / `QQQ` 1x elevated / `50% GLD + 50% SHY` death cross).
- `upro_spy_ema_relvol` — `SPY` `EMA50/200` (`UPRO` 3x calm / `SPY` 1x elevated / `SHY` death cross).
- `ugl_gld_ema_relvol` — `GLD` `EMA50/200` (`UGL` 2x calm / `GLD` 1x elevated / `SHY` death cross).
- `qqq_orb_15m` — Intraday `QQQ` 15m Opening Range Breakout (`TQQQ` above OR high / `SQQQ` below OR low, exit EOD flat).
"""

from __future__ import annotations

import os

from strategies.base import VALID_TIMEFRAMES, BaseStrategy, BaseStrategyConfig
from strategies.qqq_orb_15m import QqqOrb15mStrategy
from strategies.regime_leverage import (
    TqqqQqqEmaRelVolStrategy,
    TqqqQqqStayRelVolStrategy,
    UglGldEmaRelVolStrategy,
    UltimateRelVolStrategy,
    UproSpyEmaRelVolStrategy,
)

STRATEGIES: dict[str, type[BaseStrategy]] = {
    QqqOrb15mStrategy.name: QqqOrb15mStrategy,
    TqqqQqqEmaRelVolStrategy.name: TqqqQqqEmaRelVolStrategy,
    TqqqQqqStayRelVolStrategy.name: TqqqQqqStayRelVolStrategy,
    UglGldEmaRelVolStrategy.name: UglGldEmaRelVolStrategy,
    UltimateRelVolStrategy.name: UltimateRelVolStrategy,
    UproSpyEmaRelVolStrategy.name: UproSpyEmaRelVolStrategy,
}

DEFAULT_STRATEGY: str | None = UltimateRelVolStrategy.name


def register_strategy(strategy_cls: type[BaseStrategy], name: str | None = None) -> None:
    key = (name or strategy_cls.name).strip().lower()
    if not key:
        raise ValueError("Strategy name cannot be empty.")
    tf = str(getattr(strategy_cls, "timeframe", "")).strip().lower()
    if tf not in VALID_TIMEFRAMES:
        raise ValueError(
            f"Strategy '{key}' must define a valid single timeframe ('daily' or 'weekly'), got '{tf}'."
        )
    STRATEGIES[key] = strategy_cls


def unregister_strategy(name: str) -> None:
    key = str(name).strip().lower()
    STRATEGIES.pop(key, None)


def list_strategies() -> list[str]:
    return sorted(STRATEGIES.keys())


def get_strategy(name: str | None = None) -> BaseStrategy:
    if not STRATEGIES:
        raise ValueError(
            "No strategies are currently registered in bot/strategies/. "
            "Register one or more BaseStrategy subclasses first."
        )
    selected = (name or os.environ.get("BOT_STRATEGY", "") or DEFAULT_STRATEGY or "").strip().lower()
    if not selected:
        if len(STRATEGIES) == 1:
            selected = next(iter(STRATEGIES))
        else:
            raise ValueError(
                f"Multiple strategies are registered ({', '.join(list_strategies())}); "
                "pass --strategy <name> or --all to run them together."
            )
    cls = STRATEGIES.get(selected)
    if cls is None:
        raise ValueError(
            f"Unknown strategy '{selected}'. Available strategies: {', '.join(list_strategies())}"
        )
    inst = cls()
    inst.enforce_timeframe()
    return inst


def get_all_strategies(timeframe_filter: str | None = None) -> list[BaseStrategy]:
    """Instantiate every registered strategy (optionally filtered by its native timeframe)."""
    tf_filt = timeframe_filter.strip().lower() if timeframe_filter else None
    if tf_filt is not None and tf_filt not in VALID_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe filter '{timeframe_filter}'. Expected 'daily' or 'weekly'.")

    out: list[BaseStrategy] = []
    for key in sorted(STRATEGIES.keys()):
        inst = STRATEGIES[key]()
        own_tf = inst.enforce_timeframe()
        if tf_filt is None or own_tf == tf_filt:
            out.append(inst)
    return out


__all__ = [
    "BaseStrategy",
    "BaseStrategyConfig",
    "VALID_TIMEFRAMES",
    "DEFAULT_STRATEGY",
    "STRATEGIES",
    "get_all_strategies",
    "get_strategy",
    "list_strategies",
    "register_strategy",
    "unregister_strategy",
]