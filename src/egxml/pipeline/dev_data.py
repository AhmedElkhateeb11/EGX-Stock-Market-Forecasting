"""Development-period data for Phase B: everything before the locked holdout, and nothing after.

load_development_data cuts EVERY series (stocks, index, USD/EGP) at the day before
validation.holdout_start before anything is computed. Labels whose vertical barrier
would reach into the holdout are therefore dropped by the triple-barrier code itself
(it never labels an event without a full horizon of data), and no feature, alpha,
universe screen or model can see a holdout price. The audit checks this (audit/).

Universe: point in time. Every stock in today's screener list is loaded, and an event
is kept only if its stock was eligible on the event date (data/universe.py,
point_in_time_eligibility: trailing liquidity in USD, zero-volume share, history).
A static screen on 2022-2023 liquidity would keep only 75 stocks, because a fixed EGP
hurdle is much higher in real terms before the devaluations. Candidates are still
today's listed stocks (survivorship bias, stated in the documentation).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..alphas.engine import compute_alphas
from ..alphas.formulas import ALPHAS
from ..alphas.funnel import select_alphas
from ..alphas.inputs import build_inputs
from ..data.calendar import align_to_calendar
from ..data.loaders import load_cache
from ..data.universe import point_in_time_eligibility
from ..features.build import FeatureMatrix, build_event_features
from ..features.market import asof_before, market_features
from ..labeling.barriers import panel_triple_barrier
from ..labeling.events import attach_cusum_side, panel_cusum_sides


@dataclass
class DevData:
    cfg: dict
    prices: dict[str, pd.DataFrame]          # aligned to the index calendar, cut before the holdout
    eligible: pd.DataFrame                   # date x ticker, point-in-time tradability
    universe: list[str]                      # stocks eligible at least once from dev_start on
    index_close: pd.Series
    fx_close: pd.Series
    snapshot: pd.DataFrame
    holdout_start: pd.Timestamp
    last_date: pd.Timestamp
    fill_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    manifest_hash: str = ""

    @property
    def trade_prices(self) -> dict[str, pd.DataFrame]:
        """Rows with a price only (long suspensions removed), for labels and per-stock features."""
        return {t: df.dropna(subset=["close"]) for t, df in self.prices.items()}


def file_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_development_data(cfg: dict, data_dir: str | Path, snapshot_path: str | Path) -> DevData:
    data_dir = Path(data_dir)
    holdout = pd.Timestamp(cfg["validation"]["holdout_start"])
    cut = holdout - pd.Timedelta(days=1)
    every = {k: v.loc[:cut] for k, v in load_cache(data_dir, exchange=None).items()}
    snap = pd.read_csv(snapshot_path)
    stocks = {k: v.loc[:cut] for k, v in load_cache(data_dir).items() if k in set(snap["name"])}
    stocks = {k: v for k, v in stocks.items() if len(v)}
    index_close = every[cfg["data"]["index_symbol"]]["close"]
    cal = index_close.index
    prices, fills = align_to_calendar(stocks, cal, cfg["phase_b"]["max_fill_days"])
    fx_close = every[cfg["data"]["fx_symbol"]]["close"]
    u = cfg["universe"]
    elig = point_in_time_eligibility(prices, asof_before(fx_close, cal), min_value_usd=u["pit_min_value_usd"],
                                     lookback=u["pit_lookback_days"],
                                     max_zero_volume_share=u["max_zero_volume_share"],
                                     min_history=u["min_history_days"])
    ever = elig.loc[pd.Timestamp(cfg["phase_b"]["dev_start"]):].any()
    files = list(data_dir.glob("*.parquet"))
    return DevData(cfg=cfg, prices=prices, eligible=elig, universe=sorted(ever[ever].index),
                   index_close=index_close, fx_close=fx_close, snapshot=snap, holdout_start=holdout,
                   last_date=max(df.index.max() for df in every.values()), fill_summary=fills,
                   manifest_hash=file_hash(files))


def build_events(dev: DevData) -> pd.DataFrame:
    """CUSUM events with direction + triple-barrier labels, from dev_start on."""
    lab = dev.cfg["labeling"]
    trade = dev.trade_prices
    sides = panel_cusum_sides(trade, k=lab["cusum_k"], vol_span=lab["vol_span"])
    ev = panel_triple_barrier(trade, {t: s.index for t, s in sides.items()}, horizon=lab["horizon_days"],
                              pt_sl=tuple(lab["pt_sl"]), vol_span=lab["vol_span"],
                              scale_by_sqrt_h=lab["scale_barriers_by_sqrt_h"], min_ret=lab["min_ret"])
    ev = attach_cusum_side(ev, sides)
    ev = ev[ev["t0"] >= pd.Timestamp(dev.cfg["phase_b"]["dev_start"])]
    el = dev.eligible.stack()
    ok = el.reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(ev["t0"]), ev["ticker"]])).fillna(False).to_numpy(bool)
    return ev[ok].sort_values(["t0", "ticker"]).reset_index(drop=True)


def feature_matrix(dev: DevData, events: pd.DataFrame, cut: pd.Timestamp | None = None
                   ) -> tuple[FeatureMatrix, dict[str, pd.DataFrame]]:
    """Feature matrix for the events; with cut, every input is first cut at that date (causality audit)."""
    pb = dev.cfg["phase_b"]
    prices = dev.prices if cut is None else {t: d.loc[:cut] for t, d in dev.prices.items()}
    prices = {t: d for t, d in prices.items() if len(d)}
    index_close = dev.index_close if cut is None else dev.index_close.loc[:cut]
    fx_close = dev.fx_close if cut is None else dev.fx_close.loc[:cut]
    ev = events if cut is None else events[pd.DatetimeIndex(events["t0"]) <= cut]
    closes = pd.DataFrame({t: df["close"] for t, df in prices.items()})
    market = market_features(index_close, closes, fx_close, bsadf_step=5)
    inp = build_inputs(prices, dev.snapshot, start=dev.cfg["data"]["start"])   # all listed stocks
    alphas, _ = compute_alphas(inp, ALPHAS)
    trade = {t: d.dropna(subset=["close"]) for t, d in prices.items()}
    fm = build_event_features(trade, ev, market=market, alpha_panels=alphas,
                              fracdiff_burn_in=pb["fracdiff_burn_in"], bsadf_step=pb["bsadf_step"])
    return fm, alphas


def build_features(dev: DevData, events: pd.DataFrame) -> tuple[FeatureMatrix, pd.DataFrame, dict]:
    """Feature matrix + alpha funnel log + alpha lists {'alpha_all': [...], 'alpha33': [...]}."""
    fm, alphas = feature_matrix(dev, events)
    keep33, log = select_alphas(fm.X[fm.families["alpha"]], alphas)
    usable = [a for a in fm.families["alpha"] if log.at[a, "stage_removed"] in ("selected", "4 ADF budget")]
    return fm, log, {"alpha_all": usable, "alpha33": keep33}


def synthetic_development_data(cfg: dict, n_tickers: int = 30, n_days: int = 1500, seed: int = 0) -> DevData:
    """A DevData built from a synthetic random-walk panel, for tests and dry runs of the pipeline."""
    import numpy as np

    from ..synthetic import random_walk_panel
    p = random_walk_panel(n_tickers=n_tickers, n_days=n_days, seed=seed)
    cal = p["S00"].index
    rng = np.random.default_rng(seed + 1)
    index_close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(cal)))), index=cal, name="close")
    fx_close = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.003, len(cal)))), index=cal, name="close")
    holdout = cal[-1] + pd.Timedelta(days=30)
    cfg = {**cfg, "validation": {**cfg["validation"], "holdout_start": str(holdout.date())},
           "phase_b": {**cfg["phase_b"], "dev_start": str(cal[300].date())}}
    elig = pd.DataFrame(True, index=cal, columns=list(p))
    elig.iloc[:250] = False
    return DevData(cfg=cfg, prices=p, eligible=elig, universe=sorted(p), index_close=index_close,
                   fx_close=fx_close, snapshot=None, holdout_start=holdout, last_date=cal[-1],
                   fill_summary=pd.DataFrame(), manifest_hash="synthetic")


def run_fingerprint(cfg: dict, dev: DevData) -> dict:
    return {"config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16],
            "data_hash": dev.manifest_hash, "universe": len(dev.universe),
            "last_price_date": str(dev.last_date.date()), "holdout_start": str(dev.holdout_start.date())}
