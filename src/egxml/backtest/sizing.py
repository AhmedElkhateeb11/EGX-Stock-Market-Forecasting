"""Bet sizing from predicted probabilities (AFML ch. 10).

Ported from afml-multi-stock-pipeline/src/bet_sizing.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def discrete_signal(signal: pd.Series, step: float = 0.1) -> pd.Series:
    """Round sizes to multiples of `step` to avoid tiny trades (AFML Snippet 10.3)."""
    return (signal / step).round() * step


def size_from_prob(prob: pd.Series, side: pd.Series | float = 1.0, n_classes: int = 2,
                   step: float = 0.0) -> pd.Series:
    """size = side x (2 Phi(z) - 1), z = (p - 1/K) / sqrt(p(1-p))  (AFML Snippet 10.1).

    p = 1/K gives 0; p -> 1 gives a full position. For long-only use side = 1 and
    clip negative sizes to 0.
    """
    p = prob.clip(1e-6, 1 - 1e-6)
    z = (p - 1.0 / n_classes) / np.sqrt(p * (1 - p))
    s = side * (2 * norm.cdf(z) - 1)
    s = pd.Series(s, index=prob.index)
    return discrete_signal(s, step) if step > 0 else s
