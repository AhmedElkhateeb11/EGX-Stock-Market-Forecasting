"""Triple-barrier labelling (AFML ch. 3), per ticker and for a whole panel.

Ported from afml-multi-stock-pipeline/src/labeling.py with these changes:
- the vertical barrier counts TRADING days on the ticker's own calendar
  (the old version added calendar days, so "10 days" was about 7 trading days);
- barrier width can scale with sqrt(horizon): width = mult x sigma_daily x sqrt(h),
  so the horizontal barriers are reachable within the holding period;
- events whose vertical barrier lies beyond the end of the data are dropped,
  because their label would depend on prices nobody has seen yet;
- the output records which barrier was touched first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import get_daily_vol


def triple_barrier(close: pd.Series, t0: pd.DatetimeIndex, trgt: pd.Series,
                   horizon: int, pt_sl: tuple[float, float] = (1.0, 1.0),
                   scale_by_sqrt_h: bool = True) -> pd.DataFrame:
    """Label events on one price series.

    close   : prices on the ticker's trading calendar
    t0      : event dates (subset of close.index)
    trgt    : daily volatility estimate at each event date (aligned to close.index)
    horizon : vertical barrier, in trading days after t0
    pt_sl   : profit-taking / stop-loss multipliers (0 disables that barrier)

    Returns one row per event: t0, t1 (first touch), trgt (barrier width as a return),
    ret (close[t1]/close[t0]-1), bin (sign of ret), barrier ('pt', 'sl' or 'vb').
    """
    idx = close.index
    px = close.to_numpy(dtype=float)
    pos0 = idx.get_indexer(t0)
    if (pos0 < 0).any():
        raise ValueError("every event date must be in close.index")
    scale = np.sqrt(horizon) if scale_by_sqrt_h else 1.0
    tg = trgt.reindex(idx).to_numpy(dtype=float)

    rows = []
    for p0 in pos0:
        pv = p0 + horizon
        if pv >= len(px) or np.isnan(tg[p0]) or tg[p0] <= 0:
            continue
        width = tg[p0] * scale
        path = px[p0 + 1: pv + 1] / px[p0] - 1.0
        hit_pt = np.flatnonzero(path >= pt_sl[0] * width) if pt_sl[0] > 0 else np.array([], int)
        hit_sl = np.flatnonzero(path <= -pt_sl[1] * width) if pt_sl[1] > 0 else np.array([], int)
        first_pt = hit_pt[0] if hit_pt.size else np.inf
        first_sl = hit_sl[0] if hit_sl.size else np.inf
        if first_pt == np.inf and first_sl == np.inf:
            k, barrier = len(path) - 1, "vb"
        elif first_pt <= first_sl:
            k, barrier = int(first_pt), "pt"
        else:
            k, barrier = int(first_sl), "sl"
        ret = path[k]
        rows.append((idx[p0], idx[p0 + 1 + k], width, ret, barrier))

    out = pd.DataFrame(rows, columns=["t0", "t1", "trgt", "ret", "barrier"])
    out["bin"] = np.sign(out["ret"]).astype(int)
    return out


def panel_triple_barrier(prices: dict[str, pd.DataFrame], events: dict[str, pd.DatetimeIndex],
                         horizon: int = 10, pt_sl: tuple[float, float] = (1.0, 1.0),
                         vol_span: int = 50, scale_by_sqrt_h: bool = True,
                         min_ret: float = 0.0) -> pd.DataFrame:
    """Triple-barrier labels for every ticker, stacked into one events table.

    Rows are sorted by (t0, ticker) and indexed 0..n-1. Events with |ret| <= min_ret
    and zero-return events (bin == 0) are dropped.
    """
    frames = []
    for ticker, t0 in events.items():
        if len(t0) == 0:
            continue
        close = prices[ticker]["close"]
        lab = triple_barrier(close, t0, get_daily_vol(close, vol_span), horizon,
                             tuple(pt_sl), scale_by_sqrt_h)
        lab.insert(0, "ticker", ticker)
        frames.append(lab)
    if not frames:
        return pd.DataFrame(columns=["ticker", "t0", "t1", "trgt", "ret", "barrier", "bin"])
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["bin"] != 0) & (out["ret"].abs() > min_ret)]
    return out.sort_values(["t0", "ticker"]).reset_index(drop=True)
