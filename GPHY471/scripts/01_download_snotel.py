#!/usr/bin/env python
"""Timeline step 2a (Nov 16-22): full SNOTEL download, raw and untouched.

Saves the unmodified AWDB JSON per station plus a manifest (retrieval time, parameters,
checksum). SNOTEL data are provisional and revised, so the manifest is what lets a later
reader know exactly which version of the data produced the results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import snotel  # noqa: E402
from gallatin.config import load_config, station_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    a = ap.parse_args()
    cfg = load_config()
    sn = cfg["snotel"]
    raw = Path(cfg["_root"]) / "data" / "raw" / "snotel"
    raw.mkdir(parents=True, exist_ok=True)
    st = station_table(cfg)
    session = requests.Session()

    meta = snotel.fetch_station_metadata(cfg, st["triplet"], session)
    meta.to_csv(raw / "station_metadata.csv", index=False)

    manifest = {"retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "api_base": sn["api_base"], "period_ref": sn["period_ref"], "elements": sn["elements"],
                "begin": sn["fetch_begin"], "end": sn["fetch_end"], "files": {}}
    for _, r in st.iterrows():
        out = raw / f"{r['id']}_daily.json"
        if out.exists() and not a.force:
            print(f"skip   {r['name']:<18s} (exists)")
        else:
            payload = snotel.fetch_daily_payload(cfg, r["triplet"], sn["fetch_begin"], sn["fetch_end"], session=session)
            snotel.save_payload(payload, out)
            print(f"saved  {r['name']:<18s} -> {out.name}")
        manifest["files"][out.name] = hashlib.sha256(out.read_bytes()).hexdigest()
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nManifest: {raw / 'manifest.json'}")


if __name__ == "__main__":
    main()
