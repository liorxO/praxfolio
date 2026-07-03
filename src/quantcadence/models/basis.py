from __future__ import annotations

from enum import Enum


class Basis(str, Enum):
    """Comparison basis for a multi-symbol overlay chart.

    Owns per-basis knowledge (axis label, parsing) so the chart and CLI
    layers stay agnostic to how each basis is computed or labeled.
    """

    PRICE = "price"
    INDEXED = "indexed"
    RETURN = "return"
    LOG_RETURN = "log-return"

    @property
    def axis_label(self) -> str:
        return _AXIS_LABEL[self]

    @classmethod
    def parse(cls, value: str) -> Basis:
        try:
            return cls(value.strip().lower())
        except ValueError:
            valid = ", ".join(b.value for b in cls)
            raise ValueError(f"Unknown basis '{value}'. Valid bases: {valid}") from None


_AXIS_LABEL: dict[Basis, str] = {
    Basis.PRICE: "Close price",
    Basis.INDEXED: "Indexed price (start = 100)",
    Basis.RETURN: "Cumulative return (%)",
    Basis.LOG_RETURN: "Cumulative log return",
}
