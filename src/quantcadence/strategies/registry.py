from __future__ import annotations

from .base import Strategy
from .sma_threshold import SMAThresholdStrategy

STRATEGIES: dict[str, type[Strategy]] = {
    "sma-threshold": SMAThresholdStrategy,
}


def resolve_strategy(name: str) -> type[Strategy]:
    if name not in STRATEGIES:
        valid = ", ".join(STRATEGIES)
        raise ValueError(f"Unknown strategy '{name}'. Valid options: {valid}")
    return STRATEGIES[name]
