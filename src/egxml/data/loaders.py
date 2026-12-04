"""Read the price cache written by notebooks/00_fetch_egx_data_colab.ipynb.

Cache layout: one parquet per symbol, named <EXCHANGE>_<SYMBOL>.parquet
(e.g. EGX_COMI.parquet, EGX_EGX30.parquet, FX_IDC_USDEGP.parquet), each with a
DatetimeIndex and lowercase open/high/low/close/volume columns.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise any OHLCV frame: lowercase columns, naive daily DatetimeIndex, sorted,
    de-duplicated, adjusted for 'adj close' when present, positive closes only."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if "adj close" in df.columns:
        f = df["adj close"] / df["close"]
        for c in ("open", "high", "low", "close"):
            if c in df.columns:
                df[c] = df[c] * f
    df = df[[c for c in OHLCV if c in df.columns]].astype(float)
    df.index.name = "date"
    return df[df["close"] > 0]


def symbol_from_filename(path: Path) -> tuple[str, str]:
    """'EGX_COMI.parquet' -> ('EGX', 'COMI'); 'FX_IDC_USDEGP.parquet' -> ('FX_IDC', 'USDEGP')."""
    exchange, _, symbol = path.stem.rpartition("_")
    return exchange, symbol


def load_cache(cache_dir: str | Path, exchange: str | None = "EGX",
               symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load cached series as {symbol: frame}. exchange=None loads every exchange."""
    out = {}
    for p in sorted(Path(cache_dir).glob("*.parquet")):
        ex, sym = symbol_from_filename(p)
        if exchange is not None and ex != exchange:
            continue
        if symbols is not None and sym not in symbols:
            continue
        out[sym] = clean_ohlcv(pd.read_parquet(p))
    return out


def load_csv_folder(folder: str | Path) -> dict[str, pd.DataFrame]:
    """{<file stem>: frame} for a folder of CSVs with a Date column (used for small samples/tests)."""
    return {p.stem: clean_ohlcv(pd.read_csv(p)) for p in sorted(Path(folder).glob("*.csv"))}
