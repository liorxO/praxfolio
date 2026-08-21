from __future__ import annotations

from .base import Strategy
from .composer_holy_grail import ComposerHolyGrailStrategy
from .indicator_threshold import IndicatorThresholdStrategy
from .sma_threshold import SMAThresholdStrategy
from .tactical_allocation import TacticalAllocationStrategy

STRATEGIES: dict[str, type[Strategy]] = {
    "sma-threshold": SMAThresholdStrategy,
    "composer-the-holy-grail": ComposerHolyGrailStrategy,
    "indicator-threshold": IndicatorThresholdStrategy,
    "tactical-allocation": TacticalAllocationStrategy,
}


def resolve_strategy(name: str) -> type[Strategy]:
    if name not in STRATEGIES:
        valid = ", ".join(STRATEGIES)
        raise ValueError(f"Unknown strategy '{name}'. Valid options: {valid}")
    return STRATEGIES[name]
