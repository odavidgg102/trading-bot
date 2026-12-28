"""
Strategy Registry (Per-Timeframe, Separate Accounts)
====================================================
Registers the seven daily strategies, each running inside its own isolated
$100,000 Daily (1D) account (`data/accounts/<account_id>/portfolio_state.json`):

Nasdaq-100 (`QQQ -> TQQQ`):
- `tqqq_qqq_split_hedged_relvol` (default) — 50/50 split of `tqqq_qqq_stay_relvol` + `tqqq_qqq_ema_relvol`.
- `tqqq_qqq_stay_relvol` — Scale-free `QQQ SMA50/200 Golden Cross + vol20/vol252 <= 1.0 (±0.30)`:
  `TQQQ` (3x) calm / `QQQ` (1x) elevated & death cross (no GLD/SHY exit).
- `tqqq_qqq_ema_relvol` — Scale-free `QQQ EMA50/200 Golden Cross + vol20/vol252 <= 1.0 (±0.30)`:
  `TQQQ` (3x) calm / `QQQ` (1x) elevated / `50% GLD + 50% SHY` death cross.
- `tqqq_qqq_split_growth_relvol` — 50/50 split of `tqqq_qqq_stay_relvol` + pure relative-vol (no MA filter).

Leveraged Cross-Asset Trend Rotation (2x/3x ETFs, low-turnover):
- `xasset_3x_split_relvol` — Equal-weight 3-pillar split (`SPY->UPRO`, `GLD->UGL`, `TLT->TMF`), `SHY` death cross.
- `xasset_lev_top2_relvol` — Top-2 non-Nasdaq macro rotator (`SPY/IWM/GLD/TLT/EEM` 3x/2x calm, 1x high-vol, `SHY` sweep).
- `xasset_global_top2_relvol` — Top-2 global macro rotator adding `QQQ->TQQQ` (`QQQ/SPY/IWM/GLD/TLT/EEM`).
"""

from __future__ import annotations

import os

from strategies.base import VALID_TIMEFRAMES, BaseStrategy, BaseStrategyConfig
from strategies.regime_leverage import (
    TqqqQqqEmaRelVolStrategy,
    TqqqQqqSplitGrowthRelVolStrategy,
    TqqqQqqSplitHedgedRelVolStrategy,
    TqqqQqqStayRelVolStrategy,
    Xasset3xSplitRelVolStrategy,
)
from strategies.xasset_trend import (
    XassetGlobalTop2RelVolStrategy,
    XassetLevTop2RelVolStrategy,
)

STRATEGIES: dict[str, type[BaseStrategy]] = {
    TqqqQqqEmaRelVolStrategy.name: TqqqQqqEmaRelVolStrategy,
    TqqqQqqSplitGrowthRelVolStrategy.name: TqqqQqqSplitGrowthRelVolStrategy,
    TqqqQqqSplitHedgedRelVolStrategy.name: TqqqQqqSplitHedgedRelVolStrategy,
    TqqqQqqStayRelVolStrategy.name: TqqqQqqStayRelVolStrategy,
    Xasset3xSplitRelVolStrategy.name: Xasset3xSplitRelVolStrategy,
    XassetGlobalTop2RelVolStrategy.name: XassetGlobalTop2RelVolStrategy,
    XassetLevTop2RelVolStrategy.name: XassetLevTop2RelVolStrategy,
}

DEFAULT_STRATEGY: str | None = TqqqQqqSplitHedgedRelVolStrategy.name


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