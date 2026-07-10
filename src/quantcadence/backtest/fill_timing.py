from __future__ import annotations

from enum import Enum


class FillTiming(str, Enum):
    """When a confirmed signal actually executes.

    CLOSE fills at the same bar's close that confirmed the signal (matches
    an end-of-day process that decides and executes close to that print).
    NEXT_OPEN fills at the following bar's open (more conservative -- you
    only know a bar closed after it closes).
    """

    CLOSE = "close"
    NEXT_OPEN = "next_open"
