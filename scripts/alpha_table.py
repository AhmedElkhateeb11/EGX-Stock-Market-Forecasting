"""Write docs/alphas.md: how each alpha was implemented and how it fared on EGX.

    python scripts/alpha_table.py --report results/alphas/alpha_report.csv --info results/alphas/run_info.json

The flags are read from the source of each alpha function, so the table always
matches the code. Formulas themselves are not reproduced (see Kakushadze 2016, App. A).
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egxml.alphas import formulas  # noqa: E402

FLAGS = [  # (column, test on source)
    ("vwap proxy", lambda s: "vwap" in s),
    ("adv (EGP)", lambda s: "i.adv(" in s),
    ("adv (shares)", lambda s: "adv_shares" in s),
    ("industry neutral", lambda s: "_ind(" in s),
    ("condition", lambda s: "where(" in s or "B(" in s),
    ("fractional window", lambda s: re.search(r"\b\d+\.\d{3,}\b", s) is not None),
]


def flags(name: str) -> dict[str, str]:
    src = inspect.getsource(getattr(formulas, name)).split("\n", 1)[1]
    return {col: ("x" if test(src) else "") for col, test in FLAGS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="results/alphas/alpha_report.csv")
    ap.add_argument("--info", default="results/alphas/run_info.json")
    ap.add_argument("--out", default="docs/alphas.md")
    args = ap.parse_args()
    rep = pd.read_csv(args.report, index_col=0)
    info = json.loads(Path(args.info).read_text())

    rows = []
    for a in rep.index:
        r = rep.loc[a]
        f = flags(a) if a in formulas.ALPHAS else {c: "" for c, _ in FLAGS}
        rows.append({"alpha": a[5:].lstrip("0"), **f,
                     "missing on events": "" if pd.isna(r.nan_rate) else f"{r.nan_rate:.1%}",
                     "ADF stat": "" if pd.isna(r.adf_stat) else f"{r.adf_stat:.1f}",
                     "funnel": str(r.stage_removed).split(" ", 1)[-1],
                     "detail": "" if pd.isna(r.reason) else str(r.reason).replace("|", "\\|"),
                     "IC (t)": "" if pd.isna(r.ic_mean) else f"{r.ic_mean:+.3f} ({r.ic_t:+.1f})"})
    table = pd.DataFrame(rows)
    counts = info["funnel_counts"]
    kept, cut = rep[rep.stage_removed == "selected"], rep[rep.stage_removed == "4 ADF budget"]
    ic_kept, ic_cut = kept.ic_t.abs().mean(), cut.ic_t.abs().mean()

    md = f"""# The 101 Formulaic Alphas on EGX

Source: Z. Kakushadze, *101 Formulaic Alphas*, Wilmott 2016(84), arXiv:1601.00991. The formulas
are WorldQuant's; this file does not reproduce them. Code: `src/egxml/alphas/`.

## How the paper's inputs were mapped to EGX

| Paper | Here | Why |
|---|---|---|
| vwap | (high + low + close) / 3 | no intraday data for EGX |
| adv{{d}} | mean daily value traded (EGP) over d days | the paper's definition |
| adv{{d}} set against volume (alphas 7, 17, 21, 39, 43, 47, 100) | mean daily **shares** traded | volume / adv20 is meant as relative volume; EGP over shares would make it 1 / price |
| cap | not available | only today's market cap is known, so **alpha 56 is skipped** |
| IndClass sector / industry | TradingView sector / industry | industry groups with < 3 stocks fall back to their sector, sectors with < 3 stocks to "Other" |
| IndClass subindustry | = industry | TradingView has no finer level |
| non-integer window d | floor(d) | the paper's rule |
| `a ? b : c`, `(x < y)` used as a number | NaN-aware: unknown condition gives NaN; true/false = 1/0 | |
| `x < a \\|\\| x == a` (alphas 21, 24) | `x <= a` | same truth table |
| min/max(x, d) with integer d | ts_min / ts_max | the paper's definition |
| correlation on a window where one input is constant | 0 | undefined otherwise; ranks of price levels are often flat for weeks |
| days a stock did not trade | no-trade bar: price = previous close, volume = 0, at most 5 days per gap, forward only | otherwise one missing day blanks every long window |

Every alpha is tested for look-ahead: changing all prices after a date never changes an
alpha value up to that date (`tests/test_alpha_formulas.py`).

## Selection funnel (development period only)

Universe: {info['universe']} EGX stocks that pass the liquidity and quality screen. Alphas are
computed from {info['data_start']}; events from {info['dev_start']} whose label ends before the
holdout ({info['holdout_start']}): {info['events_dev']:,} of {info['events_total']:,} events. The
holdout was not read.

| Stage | Rule | Alphas removed |
|---|---|---|
| 0 | input not available | {counts.get('0 unavailable', 0)} |
| 1 | more than 40% missing on events | {counts.get('1 NaN rate', 0)} |
| 2 | constant | {counts.get('2 constant', 0)} |
| 3 | \\|Spearman rho\\| > 0.85 with another alpha: keep the more stationary | {counts.get('3 redundant', 0)} |
| 4 | keep the 33 most stationary (most negative median ADF statistic) | {counts.get('4 ADF budget', 0)} |
| | **selected** | **{counts.get('selected', 0)}** |

Note on stage 4: the course paper ranked by ADF p-value, but here 99 of 100 alphas have
p ~ 0, so a p-value ranking is all ties and the "top 33" would be the first 33 by name. The
ADF statistic keeps the same idea without ties. Stationarity does not measure usefulness:
the mean |IC t-stat| is {ic_kept:.2f} for the alphas kept and {ic_cut:.2f} for the alphas cut. Usefulness is
judged later inside the purged cross-validation (MDA / SFI feature importance).

IC = mean cross-sectional rank correlation between the alpha and the next
{10}-day return, development period, every 10th day (non-overlapping), t-stat in brackets.
Descriptive only: it was not used to select anything. Today's listed stocks only
(survivorship bias), before costs.

## Per alpha

{table.to_markdown(index=False)}

Flags: *vwap proxy* = uses the (H+L+C)/3 stand-in; *adv* = uses average traded value (EGP)
or shares; *industry neutral* = demeaned within TradingView groups; *condition* = uses a
condition or comparison; *fractional window* = has non-integer windows (floored).
"""
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md)
    print(f"wrote {args.out} ({len(table)} rows)")


if __name__ == "__main__":
    main()
