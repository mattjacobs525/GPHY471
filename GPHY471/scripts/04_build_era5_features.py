#!/usr/bin/env python
"""Analysis step A: ERA5 -> SNOTEL-day composites -> anomalies. Uses whichever winters are downloaded.

Writes data/processed/era5_anomalies.nc and era5_coverage.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import features  # noqa: E402
from gallatin.config import load_config  # noqa: E402


def main():
    cfg = load_config()
    proc = Path(cfg["_root"]) / "data" / "processed"
    print("Building SNOTEL-day composites from raw ERA5 files:")
    comp, report = features.load_all_composites(cfg)
    anom = features.build_anomalies(comp, cfg)
    enc = {v: {"zlib": True, "complevel": 3, "dtype": "float32"} for v in anom.data_vars}
    anom.to_netcdf(proc / "era5_anomalies.nc", encoding=enc)
    report["n_days"] = int(anom.sizes["date"])
    (proc / "era5_coverage.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n{anom.sizes['date']} days in {len(report['available'])} winters  "
          f"(missing winters: {report['missing'] or 'none'}; too incomplete to use: {report['too_incomplete'] or 'none'})")
    for v in anom.data_vars:
        print(f"  {v:22s} anomaly SD per level:", [round(float(anom[v].sel(level=l).std()), 3) for l in anom['level'].values])


if __name__ == "__main__":
    main()
