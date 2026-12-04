"""Write docs/phase_b.md from a Phase B run folder (results/phase_b/run_*).

    python scripts/phase_b_report.py --run results/phase_b/run_20261204_2200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def pct(x, d=1):
    return "" if pd.isna(x) else f"{100 * x:.{d}f}%"


def num(x, d=3):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs/phase_b.md"))
    ap.add_argument("--notes", default=str(ROOT / "docs/phase_b_notes.md"), help="hand-written findings to include")
    args = ap.parse_args()
    run = Path(args.run)
    info = json.loads((run / "run.json").read_text())
    audit = json.loads((run / "audit.json").read_text())
    meta = pd.read_csv(run / "meta_reports.csv").set_index("run")
    curves = pd.read_csv(run / "coverage_curves.csv")
    base = pd.read_csv(run / "strategies_base.csv", index_col=0)
    stress = pd.read_csv(run / "strategies_stress.csv", index_col=0)
    era = pd.read_csv(run / "strategies_by_era.csv")
    table = pd.read_csv(run / "importance_table.csv", index_col=0)
    fam = pd.read_csv(run / "importance_mda_family.csv", index_col=0)
    clus = pd.read_csv(run / "importance_mda_clustered.csv", index_col=0)
    clusters = json.loads((run / "clusters.json").read_text())

    def at_cov(r, c):
        cv = curves[curves.run == r]
        row = cv.iloc[(cv["coverage"] - c).abs().argmin()]
        return row

    lines = ["# Phase B on EGX: meta-labeling, bet sizing, feature importance, audit", "",
             f"Run `{run.name}`, commit `{info['fingerprint'].get('git_commit', '')[:8]}`, config "
             f"`{info['fingerprint']['config_hash']}`, data `{info['fingerprint']['data_hash']}`. "
             f"Development period only: prices up to {info['fingerprint']['last_price_date']}; the holdout from "
             f"{info['fingerprint']['holdout_start']} was not loaded.", "",
             f"**Audit: {'FINAL' if audit['final'] else 'NOT FINAL'}** "
             f"({', '.join(f'{k} {v}' for k, v in audit['counts'].items())}); details in the run's `audit.md`.", ""]
    notes = Path(args.notes)
    if notes.exists():
        lines += [notes.read_text().strip(), ""]
    lines += ["## 1. Meta-labeling", "",
             f"{info['n_events']:,} development events from {info['fingerprint']['universe']} stocks that were eligible at "
             f"the time; {info['n_candidates']:,} are upward CUSUM events (buy candidates of the rule primary). "
             "Out-of-sample probabilities from 5-fold purged CV with nested tuning and isotonic calibration.", "",
             "| run | proposals | taking all: win rate | meta AUC pooled | meta AUC within fold | log loss (base) | top 30%: win rate | top 30%: mean return | all: mean return |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"rule_main": "rule + meta, AFML + regime + 93 alphas", "rule_alpha33": "rule + meta, AFML + regime + 33 alphas",
             "rule_no_alpha": "rule + meta, AFML + regime only", "ml_main": "ML primary + nested meta, 93 alphas"}
    for r, label in names.items():
        if r not in meta.index:
            continue
        m = meta.loc[r]
        c30 = at_cov(r, 0.30)
        c100 = at_cov(r, 1.0)
        lines.append(f"| {label} | {int(m['primary_n']):,} | {pct(m['primary_precision'])} | {num(m['meta_auc'])} | {num(m['meta_auc_within_fold'])} | "
                     f"{num(m['meta_log_loss'], 4)} ({num(m['meta_log_loss_base'], 4)}) | {pct(c30['precision'])} | "
                     f"{pct(c30['mean_ret'], 2)} | {pct(c100['mean_ret'], 2)} |")
    if "ml_main" in meta.index and "primary_auc" in meta.columns:
        lines += ["", f"ML primary alone: AUC {num(meta.loc['ml_main', 'primary_auc'])} on the direction of all events; "
                  f"it proposes a buy for {pct(meta.loc['ml_main', 'primary_coverage'])} of them."]
    lines += ["", "## 2. Portfolios (development period, out-of-sample signals)", "",
              "Equal capital per position (at most 1/20 each, gross exposure at most 100%), trades at the next open, "
              "cash earns nothing. Costs 15 bps per side (30 in the stress column). DSR counts "
              f"{info['n_trials_for_dsr']} trials for the model strategies.", "",
              "| strategy | CAGR | Sharpe | DSR | max drawdown | exposure | turnover / yr | Sharpe at 30 bps |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, r in base.iterrows():
        lines.append(f"| {s} | {pct(r['CAGR'])} | {num(r['Sharpe'], 2)} | {num(r['DSR'], 2)} | {pct(r['max_DD'])} | "
                     f"{pct(r['exposure'], 0)} | {num(r['turnover_yr'], 1)} | {num(stress.loc[s, 'Sharpe'], 2)} |")
    lines += ["", "By era (15 bps):", "", "| strategy | era | CAGR | Sharpe | max drawdown |", "|---|---|---:|---:|---:|"]
    for _, r in era.iterrows():
        lines.append(f"| {r['strategy']} | {r['era']} | {pct(r['CAGR'])} | {num(r['Sharpe'], 2)} | {pct(r['max_DD'])} |")

    lines += ["", "## 3. Feature importance (main meta task)", "",
              "MDI: random forest, one random feature per split (in-sample). MDA and SFI: purged CV, weighted log loss "
              "(higher = more useful). Clustered MDA shuffles whole groups of correlated features.", "",
              "By family (MDA, the whole family shuffled at once):", "", "| family | MDA | t |", "|---|---:|---:|"]
    for f, r in fam.iterrows():
        lines.append(f"| {f} | {r['mean']:.5f} | {num(r['t'], 1)} |")
    top = table.head(20)
    lines += ["", "Top 20 features by average rank of MDI, MDA and SFI:", "",
              "| feature | family | in ADF-33 | MDI rank | MDA rank | SFI rank | MDA t | SFI t |", "|---|---|:-:|---:|---:|---:|---:|---:|"]
    for f, r in top.iterrows():
        lines.append(f"| {f} | {r['family']} | {'yes' if r['alpha33'] else ''} | {r['MDI_rank']:.0f} | {r['MDA_rank']:.0f} | "
                     f"{r['SFI_rank']:.0f} | {num(r['MDA_t'], 1)} | {num(r['SFI_t'], 1)} |")
    lines += ["", f"Clustered MDA ({len(clusters)} clusters), top 8:", "", "| cluster | MDA | t | members |", "|---|---:|---:|---|"]
    for g, r in clus.head(8).iterrows():
        mem = clusters[g]
        lines.append(f"| {g} | {r['mean']:.5f} | {num(r['t'], 1)} | {', '.join(mem[:8])}{' ...' if len(mem) > 8 else ''} ({len(mem)}) |")
    a = table[table.family == "alpha"]
    sig = a[(a["MDA_t"] > 2) | (a["SFI_t"] > 2)]
    lines += ["", f"Alphas with MDA t > 2 or SFI t > 2: {len(sig)} of {len(a)}; of these, {int(sig['alpha33'].sum())} are in "
              "the ADF-33 set (which holds 33 of the 93 usable alphas)."]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
