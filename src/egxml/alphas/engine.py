"""Compute registered alphas on an AlphaInputs panel and attach them to events."""
from __future__ import annotations

import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd

from .inputs import AlphaInputs

AlphaFn = Callable[[AlphaInputs], pd.DataFrame]


def compute_alphas(inp: AlphaInputs, registry: dict[str, AlphaFn], names: list[str] | None = None,
                   verbose: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return ({name: wide panel}, report). Failed alphas are reported, not raised."""
    out, rows = {}, []
    for name in names or list(registry):
        t = time.perf_counter()
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                a = registry[name](inp)
            a = a.reindex(index=inp.close.index, columns=inp.close.columns).astype(float)
            a = a.replace([np.inf, -np.inf], np.nan)
            out[name] = a
            rows.append({"alpha": name, "ok": True, "nan_share": float(a.isna().to_numpy().mean()),
                         "seconds": time.perf_counter() - t, "error": ""})
        except Exception as e:  # noqa: BLE001 - an alpha failing must not stop the others
            rows.append({"alpha": name, "ok": False, "nan_share": np.nan,
                         "seconds": time.perf_counter() - t, "error": f"{type(e).__name__}: {e}"})
        if verbose:
            print(rows[-1]["alpha"], "ok" if rows[-1]["ok"] else rows[-1]["error"])
    return out, pd.DataFrame(rows)


def event_alpha_features(alphas: dict[str, pd.DataFrame], events: pd.DataFrame) -> pd.DataFrame:
    """Value of every alpha for each event's ticker at its event date t0 (known at that close)."""
    t0 = pd.DatetimeIndex(events["t0"])
    cols = {}
    for name, a in alphas.items():
        stacked = a.stack(future_stack=True)
        key = pd.MultiIndex.from_arrays([t0, events["ticker"].to_numpy()])
        cols[name] = stacked.reindex(key).to_numpy()
    return pd.DataFrame(cols, index=events.index)
