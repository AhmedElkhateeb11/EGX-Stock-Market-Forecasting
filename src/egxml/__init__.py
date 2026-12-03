"""egxml: leakage-aware ML forecasting and backtesting for Egyptian Exchange (EGX) equities.

Panel conventions used across the package
-----------------------------------------
prices  : dict[str, DataFrame] - one frame per ticker, DatetimeIndex (trading days),
          lowercase columns open, high, low, close, volume.
events  : DataFrame, one row per labelled event, columns
          ticker, t0 (event date), t1 (exit date), trgt (barrier width), ret, bin, barrier.
          t0 and t1 are always dates on that ticker's own trading calendar.
"""

__version__ = "0.1.0"
