#!/usr/bin/env python
"""Timeline step 2c: full ERA5 download via the CDS API (resumable, parallel, newest first).

    python scripts/03_download_era5.py                 # ~8 big GRIB requests, 2 at a time
    python scripts/03_download_era5.py --status        # which requests are complete
    python scripts/03_download_era5.py --costs         # ask Copernicus how big it thinks sample requests are
    python scripts/03_download_era5.py --probe         # ONE small request only (apr01): does Copernicus accept it?
    python scripts/03_download_era5.py --status        # what is already on disk
    python scripts/03_download_era5.py --jobs          # what is queued/running on Copernicus and which request each is

A re-run attaches to requests that are already queued or finished on Copernicus (same data requested) instead of
queueing duplicates, so stopping and restarting the script is safe.

Requests are queued on Copernicus servers, so this can take hours (when its queue is full the script waits and
retries by itself); the newest winters finish first, and an interrupted run simply continues (existing files are skipped). If you run out of
time, the analysis still works on whichever winters are complete (see 04_build_era5_features.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import era5  # noqa: E402
from gallatin.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None, help="request tags, e.g. apr01 y2026")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-reader", action="store_true", help="only test that GRIB files can be read on this machine")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--costs", action="store_true", help="ask Copernicus how big it thinks a few sample requests are (no download)")
    ap.add_argument("--jobs", action="store_true", help="list this account's queued/running/finished Copernicus jobs and which planned request each matches (no changes)")
    ap.add_argument("--probe", action="store_true", help="download only the small 1-April request, then stop")
    a = ap.parse_args()
    if a.check_reader:
        print("GRIB READER OK:", era5.check_grib_reader())
        return
    cfg = load_config()
    reqs = era5.bulk_requests(cfg)
    if a.jobs:
        print("Jobs on your Copernicus account (queued, running or finished):")
        era5.list_jobs_report(cfg)
        return
    if a.costs:
        era5.print_cost_report(cfg)
        return
    have = [r["tag"] for r in reqs if era5.is_done(cfg, r["tag"])]
    print(f"{len(have)}/{len(reqs)} requests already complete")
    if a.status:
        missing = [r["tag"] for r in reqs if r["tag"] not in have]
        print(f"missing ({len(missing)}):", missing[:12], "..." if len(missing) > 12 else "")
        return
    if a.probe:
        a.only = ["apr01"]
    (Path(cfg["_root"]) / "data" / "raw" / "era5").mkdir(parents=True, exist_ok=True)
    status = era5.download_bulk(cfg, workers=a.workers, only_tags=a.only, force=a.force)
    bad = {k: v for k, v in status.items() if v != "ok"}
    if bad:
        print("\nFAILED requests (re-run the same command to retry):")
        for k, v in bad.items():
            print(" ", k, v[:200])
        sys.exit(1)
    print("\nAll requested files downloaded.")


if __name__ == "__main__":
    main()
