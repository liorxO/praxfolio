from __future__ import annotations

import numpy as np
import pandas as pd

from quantcadence.models import Basis


def apply_basis(prices: pd.Series, basis: Basis) -> pd.Series:
    """Transform a close-price series onto the given comparison basis."""
    if basis is Basis.PRICE:
        return prices
    relative = prices / prices.iloc[0]
    if basis is Basis.INDEXED:
        return relative * 100
    if basis is Basis.RETURN:
        return (relative - 1) * 100
    return np.log(relative)  # Basis.LOG_RETURN
