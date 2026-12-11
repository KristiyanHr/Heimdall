"""Smoothing helpers shared by indicators."""

from __future__ import annotations

import numpy as np


def wilder(values: np.ndarray, period: int, start: int = 0) -> np.ndarray:
    """Wilder's smoothing (an EMA with alpha = 1 / period).

        out[t] = (out[t - 1] * (period - 1) + values[t]) / period

    The first value is the simple average of values[start : start + period],
    placed at index start + period - 1. Everything before it is NaN.
    """
    out = np.full(len(values), np.nan)
    first = start + period - 1
    if len(values) <= first:
        return out
    out[first] = values[start : start + period].mean()
    for t in range(first + 1, len(values)):
        out[t] = (out[t - 1] * (period - 1) + values[t]) / period
    return out
