"""
Strategy Registry (Per-Timeframe, Separate Account)
===================================================
Registers active `BaseStrategy` implementations. Currently includes:
- `reversal_breakout` (Daily 1D) — Downtrend → No-New-Lows Squeeze Base →
  Breakout (`>=40` death-cross bars & `>=20%` decline, trough age `>=30b`,
  `BBW20 <= med126` & `ATR14 < ATR252`, `close > 20b high & SMA200`, `ret_126 > 0`,
  ranked by `excess_ret_126 × near_52w` or `rs_126_sharpe × near_52w` via `RB_RANK_MODE`,
  `1.5%` risk / `15%` cap across `10` slots, net `+2.5R` breakeven lock +
  `4.0× ATR14` ZigZag trail + `90b` dead-money time stop, `QQQ` sweep >= `max($10k, 5% equity)`).
- `fundamental_turnaround` (Daily 1D) — Causal SEC EDGAR layer atop
  `reversal_breakout` (`FT_MODE=boost` default scoring/distressed veto; `FT_MODE=strict`
  hard F-Score/revenue/cash-flow gates for A/B testing).

Each strategy runs on its fixed native timeframe inside its isolated $100,000
account (`data/accounts/<account_id>/portfolio_state.json`).
"""

from __future__ import annotations

import os

from strategies.base import VALID_TIMEFRAMES, BaseStrategy, BaseStrategyConfig
from strategies.fundamental_turnaround import FundamentalTurnaroundStrategy
from strategies.reversal_breakout import ReversalBreakoutStrategy

STRATEGIES: dict[str, type[BaseStrategy]] = {
    ReversalBreakoutStrategy.name: ReversalBreakoutStrategy,
    FundamentalTurnaroundStrategy.name: FundamentalTurnaroundStrategy,
}

DEFAULT_STRATEGY: str | None = ReversalBreakoutStrategy.name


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