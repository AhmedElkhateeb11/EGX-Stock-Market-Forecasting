"""Phase B on the EGX development period: meta-labeling, bet sizing, feature importance, audit.

    python scripts/run_phase_b.py --data data/egx_repaired \
        --snapshot data/egx_repaired/screener_snapshot_2026-12-04.csv --out results/phase_b

    --dry-run   the same pipeline on a synthetic panel with small models (about 30 s)

Prices on or after validation.holdout_start are never loaded. Outputs go to
<out>/run_<timestamp>/; the audit report (audit.md) says whether the run is final.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egxml.config import load_config  # noqa: E402
from egxml.pipeline.dev_data import load_development_data, synthetic_development_data  # noqa: E402
from egxml.pipeline.phase_b import run_phase_b, write_outputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/egx_daily.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data/egx_repaired"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--out", default=str(ROOT / "results/phase_b"))
    ap.add_argument("--cache", default=None, help="folder to reuse/store events and features")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    cfg = load_config(args.config)
    if args.dry_run:
        dev = synthetic_development_data(cfg)
    else:
        snap = args.snapshot or sorted(Path(args.data).glob("screener_snapshot_*.csv"))[-1]
        dev = load_development_data(cfg, args.data, snap)
        log(f"development data: {len(dev.universe)} stocks ever eligible, prices to {dev.last_date.date()}")
    res = run_phase_b(dev, repo=ROOT, quick=args.dry_run, log=log,
                      cache=Path(args.cache) if args.cache else None)
    folder = write_outputs(res, Path(args.out) / time.strftime("run_%Y%m%d_%H%M"))
    log(f"outputs in {folder}")
    print(res.strategies["base"][["CAGR", "Sharpe", "DSR", "max_DD", "exposure", "turnover_yr"]].round(3).to_string())
    print((folder / "audit.md").read_text().splitlines()[0])


if __name__ == "__main__":
    main()
