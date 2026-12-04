"""Compute the 101 Formulaic Alphas on the EGX panel and run the selection funnel.

    python scripts/run_alphas_egx.py --data data/egx_repaired \
        --snapshot data/egx_repaired/screener_snapshot_2026-12-04.csv --out results/alphas

Everything that chooses or ranks alphas uses the development period only
(events whose label ends before validation.holdout_start). The holdout is not read.

Outputs (in --out):
  alpha_report.csv   one row per alpha: missing data, ADF p, funnel stage, descriptive IC
  selected.txt       the alphas kept by the funnel, in ADF order
  run_info.json      universe, dates and counts of this run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from egxml.alphas.engine import compute_alphas, event_alpha_features  # noqa: E402
from egxml.alphas.formulas import ALPHAS, INDUSTRY_NEUTRALIZED, UNAVAILABLE  # noqa: E402
from egxml.alphas.funnel import select_alphas  # noqa: E402
from egxml.alphas.inputs import build_inputs  # noqa: E402
from egxml.config import load_config  # noqa: E402
from egxml.data.calendar import align_to_calendar  # noqa: E402
from egxml.data.loaders import load_cache  # noqa: E402
from egxml.data.universe import screen_universe  # noqa: E402
from egxml.labeling.barriers import panel_triple_barrier  # noqa: E402
from egxml.labeling.events import panel_cusum_events  # noqa: E402


def rank_ic(alpha: pd.DataFrame, fwd: pd.DataFrame, dates: pd.DatetimeIndex, min_names: int = 20) -> tuple[float, float, int]:
    """Mean cross-sectional Spearman IC on the given dates, its t-stat and the number of dates."""
    a, f = alpha.reindex(dates), fwd.reindex(dates)
    ok = a.notna() & f.notna()
    a, f = a.where(ok).rank(axis=1), f.where(ok).rank(axis=1)
    a, f = a.sub(a.mean(axis=1), axis=0), f.sub(f.mean(axis=1), axis=0)
    ic = (a * f).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (f ** 2).sum(axis=1))
    ic = ic[(ok.sum(axis=1) >= min_names)].replace([np.inf, -np.inf], np.nan).dropna()
    if len(ic) < 3:
        return np.nan, np.nan, len(ic)
    return float(ic.mean()), float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))), len(ic)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/egx_daily.yaml")
    ap.add_argument("--data", default="data/egx_repaired")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", default="results/alphas")
    ap.add_argument("--dev-start", default="2010-01-01", help="first event date used (alpha warm-up before it)")
    ap.add_argument("--max-fill", type=int, default=5, help="no-trade days filled per gap (forward only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    holdout = pd.Timestamp(cfg["validation"]["holdout_start"])
    lab = cfg["labeling"]
    t_start = time.time()

    # ---- universe and calendar
    series = load_cache(args.data)
    snap = pd.read_csv(args.snapshot)
    stocks = {k: v for k, v in series.items() if k in set(snap["name"])}
    _, passed = screen_universe(stocks, **{k: v for k, v in cfg["universe"].items() if not k.startswith("pit_")})
    calendar = series[cfg["data"]["index_symbol"]].index
    prices, fill_summary = align_to_calendar({t: stocks[t] for t in passed}, calendar, args.max_fill)
    print(f"universe: {len(passed)} stocks; filled no-trade days: {fill_summary.filled.sum():,}; "
          f"still missing: {fill_summary.still_missing.sum():,}")

    # ---- alphas on the whole sample (operators are causal; tested in tests/test_alpha_formulas.py)
    inp = build_inputs(prices, snap, start=cfg["data"]["start"])
    alphas, report = compute_alphas(inp, ALPHAS)
    print(f"computed {report.ok.sum()} alphas, {(~report.ok).sum()} failed ({time.time() - t_start:.0f}s)")

    # ---- development events: CUSUM + triple barrier, label must end before the holdout
    trade = {t: df.dropna(subset=["close"]) for t, df in prices.items()}
    ev_idx = panel_cusum_events(trade, k=lab["cusum_k"], vol_span=lab["vol_span"])
    events = panel_triple_barrier(trade, ev_idx, horizon=lab["horizon_days"], pt_sl=tuple(lab["pt_sl"]),
                                  vol_span=lab["vol_span"], scale_by_sqrt_h=lab["scale_barriers_by_sqrt_h"],
                                  min_ret=lab["min_ret"])
    dev = events[(events.t0 >= args.dev_start) & (events.t1 < holdout)].reset_index(drop=True)
    print(f"events: {len(events):,} total, {len(dev):,} in development ({args.dev_start} .. label end < {holdout.date()})")

    X_dev = event_alpha_features(alphas, dev)
    panels_dev = {k: v.loc[v.index < holdout] for k, v in alphas.items()}
    keep, log = select_alphas(X_dev, panels_dev)

    # ---- descriptive only (not used for selection): rank IC vs next-h-day return, non-overlapping dates
    h = lab["horizon_days"]
    close = inp.close
    fwd = close.shift(-h) / close - 1
    dates = close.index[(close.index >= args.dev_start) & (close.index < holdout - pd.Timedelta(days=2 * h))][::h]
    ic = pd.DataFrame([(n, *rank_ic(a, fwd, dates)) for n, a in alphas.items()],
                      columns=["alpha", "ic_mean", "ic_t", "ic_dates"]).set_index("alpha")

    rep = report.set_index("alpha")[["ok", "error"]].join(log).join(ic)
    has_price = inp.close.loc[inp.close.index >= args.dev_start].notna()
    rep["nan_panel"] = [float((alphas[a].loc[has_price.index].isna() & has_price).to_numpy().sum() / has_price.to_numpy().sum())
                        for a in rep.index]
    rep["industry_neutralized"] = [int(a[5:]) in INDUSTRY_NEUTRALIZED for a in rep.index]
    for a, why in UNAVAILABLE.items():
        rep.loc[a, ["ok", "stage_removed", "reason"]] = [False, "0 unavailable", why]
    rep = rep.sort_index()
    rep.to_csv(out / "alpha_report.csv")
    (out / "selected.txt").write_text("\n".join(keep) + "\n")
    info = {"universe": len(passed), "tickers": passed, "calendar": cfg["data"]["index_symbol"],
            "data_start": cfg["data"]["start"], "dev_start": args.dev_start, "holdout_start": str(holdout.date()),
            "events_total": len(events), "events_dev": len(dev), "filled_days": int(fill_summary.filled.sum()),
            "alphas_computed": int(report.ok.sum()), "selected": keep,
            "funnel_counts": rep["stage_removed"].value_counts().to_dict(),
            "seconds": round(time.time() - t_start)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(rep["stage_removed"].value_counts().sort_index().to_string())
    print(f"selected {len(keep)}: {', '.join(keep)}")


if __name__ == "__main__":
    main()
